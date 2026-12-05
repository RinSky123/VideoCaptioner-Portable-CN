"""After Effects 工程（.aep / .aepx）版本降级。

参考 talkae.com/downgrader 与 Downframe 的做法：
- .aep 是 RIFX 容器，head 块里的版本字节决定 AE 是否愿意打开；
- 把版本字节改成目标 AE 的版本，并同步 XMP 里的年份；
- 不翻译高版本专属效果/插件，复杂工程仍可能丢效果。

本工具只生成新文件，不修改原工程。
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.transcoder import unique_path

logger = setup_logger("ae_project")

AE_TARGETS = [
    ("After Effects 2026（最新）", 2026),
    ("After Effects 2025", 2025),
    ("After Effects 2024", 2024),
    ("After Effects 2023（推荐）", 2023),
    ("After Effects 2022", 2022),
    ("After Effects 2021", 2021),
    ("After Effects 2020", 2020),
    ("After Effects 2019", 2019),
    ("After Effects 2018（最兼容）", 2018),
]

_AE_EXTS = {".aep", ".aepx", ".aet"}

# 目标 AE 年份 → head 里的 (major, minor)。
# 2018 是 92.14；2019–2022 共用 major 93，minor 越大越新；
# 2023 起 major 每年 +1。
_AE_TARGET_VERSIONS = {
    2018: (92, 14),
    2019: (93, 0),
    2020: (93, 0),
    2021: (93, 0),
    2022: (93, 40),
    2023: (94, 9),
    2024: (95, 6),
    2025: (96, 9),
    2026: (97, 7),
}

_XMP_YEAR_RE = re.compile(r"Adobe After Effects (20\d{2})")
_BVA_RE = re.compile(r'(bva|app_version)\s*=\s*"([0-9.]+)"', re.IGNORECASE)


@dataclass
class AEProjectInfo:
    path: str
    year: Optional[int] = None
    major: Optional[int] = None
    minor: Optional[int] = None
    build: Optional[int] = None
    os_name: str = ""
    format: str = "aep"
    size: int = 0

    @property
    def year_label(self) -> str:
        return str(self.year) if self.year else "未知"

    def display_name(self) -> str:
        parts = [f"After Effects {self.year_label}"]
        if self.major is not None:
            version = f"{self.major}"
            if self.minor is not None:
                version += f".{self.minor}"
            parts.append(f"文件版本 {version}")
        if self.build is not None:
            parts.append(f"Build {self.build}")
        if self.os_name:
            parts.append(self.os_name)
        parts.append(self.format.upper())
        return " · ".join(parts)


def _find_head(data: bytes) -> Optional[Tuple[int, int, int, str]]:
    """返回 (head chunk 偏移, body 偏移, body 长度, 字节序)。"""
    if len(data) < 12 or data[:4] not in (b"RIFX", b"RIFF"):
        return None
    endian = "big" if data[:4] == b"RIFX" else "little"
    pos = 12
    limit = min(len(data), 4096)
    while pos + 8 <= limit:
        tag = data[pos:pos + 4]
        size = int.from_bytes(data[pos + 4:pos + 8], endian)
        if tag == b"head":
            return pos, pos + 8, size, endian
        pos += 8 + size + (size & 1)
    # 兜底：在前 4KB 里找 head 标记
    idx = data.find(b"head", 12, limit)
    if idx >= 0 and idx + 8 <= len(data):
        size = int.from_bytes(data[idx + 4:idx + 8], endian)
        return idx, idx + 8, size, endian
    return None


def _decode_build(raw: bytes, endian: str) -> Tuple[Optional[int], Optional[int], Optional[int], str]:
    if len(raw) < 4:
        return None, None, None, ""
    value = int.from_bytes(raw[:4], endian)
    bits = f"{value:032b}"
    try:
        major = int(bits[1:6] + bits[10:13], 2)
        minor = int(bits[13:17], 2)
        patch = int(bits[17:21], 2)
        build = int(bits[24:], 2)
    except ValueError:
        return None, None, None, ""
    os_code = bits[6:10]
    os_name = {
        "1110": "Mac ARM64",
        "1100": "Windows",
        "1101": "Mac Intel",
    }.get(os_code, "")
    # 文件版本里的 minor 与 build 信息里的 minor 不总是同一个；
    # 这里返回 build 信息，供界面展示。
    return major, minor, build, os_name


def _year_from_version(major: int, minor: int, data: bytes) -> Optional[int]:
    if major == 92:
        return 2018
    if major == 93:
        # 2019–2022 共用 major 93；优先看 XMP 年份，没有就按 2022 处理
        xmp = _xmp_year(data)
        if xmp and 2019 <= xmp <= 2022:
            return xmp
        return 2022 if minor >= 40 else 2021
    if 94 <= major <= 97:
        return major + 1929
    return _xmp_year(data)


def _xmp_year(data: bytes) -> Optional[int]:
    try:
        text = data[-60000:].decode("latin-1", errors="ignore")
    except Exception:
        return None
    matches = _XMP_YEAR_RE.findall(text)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except ValueError:
        return None


def inspect_aep(path: str) -> AEProjectInfo:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    data = p.read_bytes()
    suffix = p.suffix.lower()
    info = AEProjectInfo(path=str(p), size=p.stat().st_size)

    if suffix == ".aepx" or data.lstrip()[:5] == b"<?xml":
        info.format = "aepx"
        text = data.decode("utf-8", errors="replace")
        match = _BVA_RE.search(text)
        if match:
            try:
                major = int(float(match.group(2).split(".")[0]))
                info.major = major
                info.year = major if major >= 2000 else 2000 + major
            except ValueError:
                pass
        if info.year is None:
            info.year = _xmp_year(data)
        return info

    info.format = "aet" if suffix == ".aet" else "aep"
    head = _find_head(data)
    if head is not None:
        _, body_off, body_size, endian = head
        body = data[body_off:body_off + body_size]
        if len(body) >= 4:
            if endian == "big":
                info.major = body[1]
                info.minor = int.from_bytes(body[2:4], "big")
            else:
                info.major = int.from_bytes(body[0:2], "little")
                info.minor = int.from_bytes(body[2:4], "little")
        if info.major is not None:
            info.year = _year_from_version(
                info.major, info.minor or 0, data
            )
        if len(body) >= 8:
            _, _, build, os_name = _decode_build(body[4:8], endian)
            info.build = build
            info.os_name = os_name
    if info.year is None:
        info.year = _xmp_year(data)
    return info


def _target_version(target_year: int) -> Tuple[int, int]:
    target_year = int(target_year)
    if target_year not in _AE_TARGET_VERSIONS:
        raise ValueError("目标版本只支持 After Effects 2018–2026")
    return _AE_TARGET_VERSIONS[target_year]


def _patch_xmp(data: bytearray, target_year: int) -> int:
    patched = 0
    for year in range(2027, target_year, -1):
        for prefix in (b"Adobe After Effects ", b"After Effects "):
            old = prefix + str(year).encode("ascii")
            new = prefix + str(target_year).encode("ascii")
            if old in data:
                patched += data.count(old)
                data[:] = data.replace(old, new)
    return patched


def downgrade_aep(src: str, dst: str, target_year: int = 2023) -> AEProjectInfo:
    """把 AE 工程版本头改成 target_year，写出新文件。"""
    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(f"文件不存在：{src}")
    target_year = int(target_year)
    target_major, target_minor = _target_version(target_year)
    data = bytearray(src_path.read_bytes())
    suffix = src_path.suffix.lower()

    if suffix == ".aepx" or data.lstrip()[:5] == b"<?xml":
        text = data.decode("utf-8", errors="replace")
        target_ver = f"{target_year - 2000}.0"

        def repl(match):
            return f'{match.group(1)}="{target_ver}"'

        text, count = _BVA_RE.subn(repl, text)
        for year in range(2027, target_year, -1):
            text = text.replace(
                f"Adobe After Effects {year}", f"Adobe After Effects {target_year}"
            )
        if count == 0 and text == data.decode("utf-8", errors="replace"):
            raise RuntimeError("没有找到 AE 工程版本字段，可能不是有效的 .aepx 工程")
        payload = text.encode("utf-8")
    else:
        head = _find_head(bytes(data))
        if head is None:
            raise RuntimeError("没有找到 head 块，可能不是有效的 AE 工程")
        _, body_off, body_size, endian = head
        if body_size < 4 or body_off + 4 > len(data):
            raise RuntimeError("AE 工程 head 块不完整")
        data[body_off:body_off + 2] = target_major.to_bytes(2, endian)
        data[body_off + 2:body_off + 4] = target_minor.to_bytes(2, endian)
        _patch_xmp(data, target_year)
        payload = bytes(data)

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dst_path.with_name(dst_path.name + ".vctmp")
    try:
        temp_path.write_bytes(payload)
        os.replace(temp_path, dst_path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass

    logger.info("AE 工程降级 %s → AE %s", src_path.name, target_year)
    return inspect_aep(str(dst_path))


def suggested_output(src: str, target_year: int, out_dir: str = "") -> Path:
    stem = Path(src).stem
    suffix = Path(src).suffix.lower()
    if suffix not in _AE_EXTS:
        suffix = ".aep"
    directory = Path(out_dir) if out_dir else Path(src).parent
    return unique_path(directory / f"{stem} (AE{target_year}){suffix}")
