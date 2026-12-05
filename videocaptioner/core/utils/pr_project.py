"""Premiere Pro 工程（.prproj）版本降级。

.prproj 本质是 gzip 压缩的 XML。Premiere 在根节点
``<Project ... Version="NN">`` 里记录工程格式版本，旧版本只认
小于等于自己的版本号。这里做的就是把根节点的 Version 改小，
再把 XML 压回 gzip。

参考：
- https://pr.jianjimi.cn/（只把第一个 Version 改成 1）
- Vakago / premiere-version-changer 的版本对照表

注意：只改版本号不能让高版本新增的功能凭空出现。复杂工程、
尤其是 Premiere 2025/2026 的新序列化格式，仍可能打不开或丢效果。
本工具始终生成新文件，不改原文件。
"""

import gzip
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.transcoder import unique_path

logger = setup_logger("pr_project")

# Premiere 年份 → 工程内部版本号
# 2022=40, 2023=41, 2024=42, 2025=43, 2026=45；
# 1 是"通用"版本，几乎所有 Premiere 都愿意打开。
PR_TARGETS = [
    # 2019 的工程版本是 35；比它更低的 1 仍保留为“通用”选项。
    ("Premiere 2019（Version 35，最兼容）", 35),
    ("Premiere 2020（Version 37）", 37),
    ("Premiere 2021（Version 39）", 39),
    ("Premiere 2022（Version 40）", 40),
    ("Premiere 2023（Version 41）", 41),
    ("Premiere 2024（Version 42）", 42),
    ("Premiere 2025（Version 43）", 43),
    ("Premiere 2026（Version 45）", 45),
    ("通用（Version 1）", 1),
]

_VERSION_YEAR = {
    1: "通用",
    35: "2019",
    36: "2019.1",
    37: "2020",
    38: "2020.1",
    39: "2021",
    40: "2022",
    41: "2023",
    42: "2024",
    43: "2025",
    44: "2025",
    45: "2026",
}

_PROJECT_TAG_RE = re.compile(r"<Project\b[^>]*>", re.IGNORECASE)
# 真正的版本在 <Project ObjectID="1" ... Version="43"> 上；
# 文件开头还有 <Project ObjectRef="1"/>，不能改它。
_PROJECT_VERSION_TAG_RE = re.compile(
    r"<Project\b[^>]*\bVersion\s*=\s*\"(\d+)\"[^>]*>", re.IGNORECASE
)
_VERSION_ATTR_RE = re.compile(r'(\bVersion\s*=\s*")(\d+)(")', re.IGNORECASE)


@dataclass
class PRProjectInfo:
    path: str
    version: Optional[int] = None
    compressed: bool = True
    size: int = 0

    @property
    def year_label(self) -> str:
        if self.version is None:
            return "未知"
        return _VERSION_YEAR.get(self.version, f"未知（{self.version}）")

    def display_name(self) -> str:
        if self.version is None:
            return f"Premiere 工程 · {self.year_label}"
        return (
            f"Premiere {self.year_label} · 工程版本 {self.version}"
            f" · {'gzip' if self.compressed else 'XML'}"
        )


def _read_project_bytes(path: str) -> Tuple[bytes, bool]:
    data = Path(path).read_bytes()
    compressed = data[:2] == b"\x1f\x8b"
    if compressed:
        try:
            data = gzip.decompress(data)
        except OSError as e:
            raise RuntimeError(f"gzip 解压失败：{e}") from e
    return data, compressed


def _decode(data: bytes) -> Tuple[str, str]:
    """返回 (文本, 编码)。尽量保留原来的编码。"""
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        # 极少数工程会用本地编码；不要让整个工具直接失败
        return data.decode("gb18030", errors="replace"), "gb18030"


def inspect_prproj(path: str) -> PRProjectInfo:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    data, compressed = _read_project_bytes(str(p))
    text, _ = _decode(data)
    info = PRProjectInfo(path=str(p), compressed=compressed, size=p.stat().st_size)

    match = _PROJECT_VERSION_TAG_RE.search(text)
    if match:
        info.version = int(match.group(1))
    return info


def downgrade_prproj(src: str, dst: str, target_version: int = 1) -> PRProjectInfo:
    """把 .prproj 的根 Project 版本号改成 target_version，写到 dst。"""
    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(f"文件不存在：{src}")
    target_version = int(target_version)
    if target_version < 1:
        raise ValueError("目标版本必须大于 0")

    data, compressed = _read_project_bytes(str(src_path))
    text, encoding = _decode(data)

    tag_match = _PROJECT_VERSION_TAG_RE.search(text)
    if tag_match:
        tag = tag_match.group(0)
        version_match = _VERSION_ATTR_RE.search(tag)
        new_tag = (
            tag[: version_match.start(2)]
            + str(target_version)
            + tag[version_match.end(2):]
        )
    else:
        # 没有现成 Version 时，找真正的 Project 节点（ObjectID/ClassID），
        # 绝不能改开头的 <Project ObjectRef="1"/>。
        candidate = None
        for match in _PROJECT_TAG_RE.finditer(text):
            tag = match.group(0)
            if tag.rstrip().endswith("/>"):
                continue
            if "ObjectID" in tag or "ClassID" in tag:
                candidate = match
                break
        if candidate is None:
            raise RuntimeError(
                "没有找到可降级的 Project 节点，可能不是有效的 Premiere 工程"
            )
        tag = candidate.group(0)
        new_tag = tag[:-1].rstrip() + f' Version="{target_version}">'
        tag_match = candidate

    new_text = text[: tag_match.start()] + new_tag + text[tag_match.end():]
    new_bytes = new_text.encode(encoding, errors="replace")

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dst_path.with_name(dst_path.name + ".vctmp")
    try:
        if compressed:
            # mtime=0 让输出可复现，也避免把当前时间写进 gzip 头
            payload = gzip.compress(new_bytes, compresslevel=6, mtime=0)
        else:
            payload = new_bytes
        temp_path.write_bytes(payload)
        os.replace(temp_path, dst_path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass

    logger.info("PR 工程降级 %s → Version %s", src_path.name, target_version)
    return inspect_prproj(str(dst_path))


def suggested_output(src: str, target_version: int, out_dir: str = "") -> Path:
    stem = Path(src).stem
    directory = Path(out_dir) if out_dir else Path(src).parent
    return unique_path(directory / f"{stem} (v{target_version}).prproj")
