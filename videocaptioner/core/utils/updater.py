"""便携版增量更新。

设计目标：
- 只下载改动的文件，不重下 328 MB
- 不动 app\\AppData（设置、缓存、模型）和 app\\work-dir（工作文件）
- 更新失败能回滚，不会留下半新半旧的程序

工作方式：
1. 更新包是一个 zip，内含 update_manifest.json + 变更的文件
2. 清单记录每个文件的相对路径、大小、SHA-256
3. 先全部解压到临时目录并校验，通过后再逐个替换
4. 替换前把原文件备份，全部成功后删除备份
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("updater")

MANIFEST_NAME = "update_manifest.json"
BACKUP_SUFFIX = ".vcupdate-backup"
OLD_SUFFIX = ".vcupdate-old"

# 这些目录属于用户数据，更新时绝对不碰
PROTECTED_PREFIXES = (
    "app/AppData/",
    "app/work-dir/",
    "app/resource/bin/Faster-Whisper-XXL/",
)


@dataclass
class UpdateFile:
    path: str       # 相对便携根目录，正斜杠
    size: int
    sha256: str


@dataclass
class UpdateManifest:
    version: str
    files: List[UpdateFile]
    notes: str = ""
    min_from_version: str = ""

    @staticmethod
    def from_dict(data: dict) -> "UpdateManifest":
        files = [
            UpdateFile(
                path=f["path"],
                size=int(f.get("size", 0)),
                sha256=(f.get("sha256") or "").lower(),
            )
            for f in data.get("files", [])
        ]
        return UpdateManifest(
            version=str(data.get("version", "")),
            files=files,
            notes=str(data.get("notes", "")),
            min_from_version=str(data.get("min_from_version", "")),
        )


def portable_root() -> Path:
    """便携版根目录（含 app/ 与 runtime/ 的那一层）。"""
    here = Path(__file__).resolve()
    # <root>/app/videocaptioner/core/utils/updater.py
    return here.parents[4]


def app_version() -> str:
    try:
        from videocaptioner._version import __version__

        return __version__.split(".dev")[0]
    except Exception:
        return "0.0.0"


def is_protected(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/").lstrip("/")
    return any(normalized.startswith(prefix) for prefix in PROTECTED_PREFIXES)


def is_safe_package_path(path: str) -> bool:
    """拒绝绝对路径、盘符和 ..，防止更新包把文件写到程序目录外。"""
    raw = path.replace("\\", "/")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        return False
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    return bool(parts) and all(p != ".." for p in parts)


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def read_manifest_from_zip(zip_path: str) -> UpdateManifest:
    """读取更新包的清单，不解压文件。"""
    with zipfile.ZipFile(zip_path) as zf:
        if MANIFEST_NAME not in zf.namelist():
            raise ValueError(
                f"更新包里没有 {MANIFEST_NAME}，可能不是有效的增量更新包"
            )
        data = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
    return UpdateManifest.from_dict(data)


def verify_update_zip(
    zip_path: str,
    progress: Optional[Callable[[str], None]] = None,
) -> tuple[bool, str, Optional[UpdateManifest]]:
    """校验更新包完整性与哈希。"""
    try:
        manifest = read_manifest_from_zip(zip_path)
    except Exception as e:
        return False, f"读取清单失败：{e}", None

    if not manifest.files:
        return False, "更新包里没有任何文件", manifest

    unsafe = [
        f.path for f in manifest.files if not is_safe_package_path(f.path)
    ]
    if unsafe:
        logger.warning("更新包包含非法路径，已拒绝: %s", unsafe[:3])
        return False, "更新包包含非法路径（绝对路径或 ..）", manifest

    bad = [f.path for f in manifest.files if is_protected(f.path)]
    if bad:
        logger.warning("更新包试图修改受保护路径，已拒绝: %s", bad[:3])
        return False, "更新包包含不允许修改的路径（用户数据区）", manifest

    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            for i, item in enumerate(manifest.files, 1):
                if item.path not in names:
                    return False, f"更新包缺少文件：{item.path}", manifest
                if progress:
                    progress(f"正在校验 {i}/{len(manifest.files)}：{item.path}")
                with zf.open(item.path) as fh:
                    digest = hashlib.sha256()
                    size = 0
                    while True:
                        chunk = fh.read(1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
                        size += len(chunk)
                if item.size and size != item.size:
                    return False, f"文件大小不符：{item.path}", manifest
                if item.sha256 and digest.hexdigest().lower() != item.sha256:
                    return False, f"文件校验失败：{item.path}", manifest
    except zipfile.BadZipFile as e:
        return False, f"更新包已损坏：{e}", manifest

    return True, "", manifest


def apply_update(
    zip_path: str,
    root: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> tuple[bool, str]:
    """应用增量更新包。

    流程：解压到临时目录 -> 再次校验 -> 备份原文件 -> 替换 -> 清理。
    任一环节失败都会把已替换的文件还原。

    Args:
        zip_path: 更新包路径
        root: 便携版根目录，默认自动推断
        progress: 进度回调

    Returns:
        (是否成功, 说明)
    """
    root = Path(root or portable_root()).resolve()
    if not root.is_dir():
        return False, f"找不到程序目录：{root}"
    # 必须真的是便携版/安装版根目录，避免从源码目录运行时写错地方
    if not (root / "app").is_dir() or not (root / "runtime").is_dir():
        return False, f"目标目录不是有效的程序目录：{root}"

    ok, reason, manifest = verify_update_zip(zip_path, progress)
    if not ok or manifest is None:
        return False, reason

    if progress:
        progress("正在解压更新文件…")

    staging = Path(tempfile.mkdtemp(prefix="vcupdate-", dir=str(root.parent)))
    backups: List[tuple[Path, Optional[Path]]] = []
    rel_paths = {}
    try:
        for item in manifest.files:
            rel = entry_rel_path(item.path, root)
            dest = (root / rel).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(f"更新包路径越界：{item.path}")
            rel_paths[item.path] = rel
    except ValueError as e:
        shutil.rmtree(staging, ignore_errors=True)
        return False, str(e)

    try:
        with zipfile.ZipFile(zip_path) as zf:
            for item in manifest.files:
                target = staging / rel_paths[item.path]
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(item.path) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        # 再核对一次解压结果，防止解压过程中出错
        for item in manifest.files:
            target = staging / rel_paths[item.path]
            if not target.is_file():
                raise RuntimeError(f"解压后缺少文件：{item.path}")
            if item.sha256 and sha256_file(target) != item.sha256:
                raise RuntimeError(f"解压后校验失败：{item.path}")

        # 备份并替换
        for i, item in enumerate(manifest.files, 1):
            if progress:
                progress(f"正在更新 {i}/{len(manifest.files)}：{item.path}")

            dest = root / rel_paths[item.path]
            dest.parent.mkdir(parents=True, exist_ok=True)

            # 内容已经一致就不碰它。正在运行的 exe 虽然不能覆盖，
            # 但只要它没变化，就完全不需要更新。
            if (
                dest.is_file()
                and item.sha256
                and sha256_file(dest) == item.sha256
            ):
                continue

            backup = None
            if dest.exists():
                backup = dest.with_name(dest.name + BACKUP_SUFFIX)
                if backup.exists():
                    backup.unlink()
                shutil.copy2(dest, backup)
            backups.append((dest, backup))

            _install_file(staging / rel_paths[item.path], dest)

        # 全部成功：删除备份
        for _, backup in backups:
            if backup and backup.exists():
                try:
                    backup.unlink()
                except OSError:
                    pass

        # 顺手清理旧版更新器误建的嵌套目录
        cleanup_leftovers(root)

        logger.info("增量更新完成，版本 %s，共 %d 个文件", manifest.version, len(manifest.files))
        return True, f"已更新到 {manifest.version}，共 {len(manifest.files)} 个文件"

    except Exception as e:
        logger.exception("增量更新失败，开始回滚")
        if progress:
            progress("更新失败，正在还原…")

        for dest, backup in reversed(backups):
            try:
                if backup and backup.exists():
                    shutil.copy2(backup, dest)
                    backup.unlink()
                elif not backup and dest.exists():
                    dest.unlink()
            except Exception as rollback_error:
                logger.error("回滚 %s 失败: %s", dest, rollback_error)

        return False, f"更新失败（已还原）：{e}"

    finally:
        shutil.rmtree(staging, ignore_errors=True)


def entry_rel_path(path: str, root: Path) -> str:
    """把更新包里的路径换算成"相对程序根目录"的路径。

    完整包的结构是 ``VideoCaptioner-1.4.2-Portable-Win64/app/...``，
    而增量包既可以带这层顶层目录，也可以直接从 ``app/...`` 开始。
    旧版更新器没有处理这层前缀，导致文件被写到
    ``<root>/<root>/app/...`` 这个嵌套目录里，程序看起来"更新了但没变化"。
    这里统一剥掉：只有当所有文件都位于同一个顶层目录、且这个目录不是
    ``app`` / ``runtime`` 时才认为是打包前缀。
    """
    if not is_safe_package_path(path):
        raise ValueError(f"更新包包含非法路径：{path}")
    normalized = path.replace("\\", "/").lstrip("/")
    parts = [p for p in normalized.split("/") if p]
    if len(parts) < 2:
        return "/".join(parts)

    top = parts[0]
    # app / runtime 是真正的顶层目录，不能剥
    if top in ("app", "runtime"):
        return "/".join(parts)

    # 顶层目录名与程序目录同名，或者是完整包那种带版本号的目录名
    if top == root.name or top.startswith("VideoCaptioner-"):
        return "/".join(parts[1:])

    return "/".join(parts)


def cleanup_leftovers(root: Optional[Path] = None) -> None:
    """清理更新残留。

    1. 旧版更新器误建出来的 <root>/<root.name>/ 嵌套目录
    2. 替换正在运行的程序文件时留下的 *.vcupdate-old

    只有确认嵌套目录像一份程序目录（含 app/videocaptioner）时才删，
    避免误删用户自己放进去的同名文件夹。
    启动时和更新成功后都会调用一次。
    """
    root = Path(root or portable_root())

    # 清理被改名腾位置的旧程序文件（此时旧进程已退出，可以删了）
    for base in (root, root / "runtime"):
        if not base.is_dir():
            continue
        for old in base.glob("*" + OLD_SUFFIX):
            try:
                old.unlink()
                logger.info("已清理更新残留文件: %s", old)
            except Exception as e:
                logger.warning("清理更新残留失败: %s (%s)", old, e)

    nested = root / root.name
    if nested == root or not nested.is_dir():
        return
    if not (nested / "app" / "videocaptioner").is_dir():
        return
    try:
        shutil.rmtree(nested)
        logger.info("已清理增量更新误建的嵌套目录: %s", nested)
    except Exception as e:
        logger.warning("清理嵌套目录失败: %s (%s)", nested, e)


def _install_file(src: Path, dest: Path) -> None:
    """把 src 写到 dest；目标被占用时先改名再写。

    Windows 不允许覆盖正在运行的 exe/dll，但允许给它改名。
    于是把旧文件改成 .vcupdate-old 腾出位置，下次启动时再删除。
    """
    try:
        shutil.copy2(src, dest)
        return
    except PermissionError:
        pass

    old = dest.with_name(dest.name + OLD_SUFFIX)
    try:
        if old.exists():
            old.unlink()
        os.replace(dest, old)
    except OSError as e:
        raise PermissionError(
            f"文件正在被使用，无法更新：{dest.name}。请完全退出程序后重试。（{e}）"
        ) from e

    shutil.copy2(src, dest)
    logger.info("已替换正在使用的文件: %s", dest)


def pending_restart_needed(zip_manifest: UpdateManifest) -> bool:
    """更新涉及可执行文件时需要重启程序才生效。"""
    for item in zip_manifest.files:
        if item.path.lower().endswith((".exe", ".dll", ".pyd")):
            return True
    return False


# ---------------------------------------------------------------------------
# GitHub Releases 远程更新源
# ---------------------------------------------------------------------------

GITHUB_REPO = "RinSky123/VideoCaptioner-Portable-CN"
GITHUB_RELEASES_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases"
GITHUB_RELEASES_PAGE = f"https://github.com/{GITHUB_REPO}/releases"


@dataclass
class UpdateRelease:
    tag: str
    title: str
    notes: str
    prerelease: bool
    published_at: str
    version: str
    asset_name: str
    download_url: str
    size: int


def _version_key(version: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", version or ""))


def release_is_newer(version: str, current: Optional[str] = None) -> bool:
    current = current or app_version()
    return _version_key(version) > _version_key(current)


def _asset_version(name: str) -> str:
    stem = name[:-4] if name.lower().endswith(".zip") else name
    match = re.match(r"VideoCaptioner-(.+)-Update$", stem, re.I)
    return match.group(1) if match else ""


def fetch_latest_github_release(timeout: float = 15.0) -> UpdateRelease:
    """查询 GitHub Releases，返回最新一个带头增量更新包的发布。"""
    try:
        import requests
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"缺少网络请求库：{exc}") from exc

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "VideoCaptioner-Portable-CN-Updater",
    }
    try:
        response = requests.get(
            GITHUB_RELEASES_API,
            params={"per_page": 30},
            headers=headers,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"连接 GitHub 失败：{exc}") from exc

    if response.status_code == 403:
        raise RuntimeError(
            "GitHub API 访问受限（HTTP 403，可能是请求过于频繁），请稍后重试"
        )
    if response.status_code == 404:
        raise RuntimeError("找不到 GitHub 仓库或 Releases（HTTP 404）")
    if response.status_code != 200:
        raise RuntimeError(f"GitHub 返回错误：HTTP {response.status_code}")
    try:
        releases = response.json()
    except ValueError as exc:
        raise RuntimeError("GitHub 返回的数据格式异常") from exc
    if not isinstance(releases, list):
        raise RuntimeError("GitHub Releases 数据格式异常")

    for item in releases:
        if not isinstance(item, dict):
            continue
        # 只检查正式版，忽略草稿和预发布（测试版）
        if item.get("draft") or item.get("prerelease"):
            continue
        assets = item.get("assets") or []
        best = None
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            lower = name.lower()
            if not url or not lower.endswith(".zip"):
                continue
            if lower.endswith("-update.zip"):
                score = 2
            elif lower == "update.zip":
                score = 1
            else:
                continue
            if best is None or score > best[0]:
                best = (score, name, url, asset)
        if best is None:
            continue

        _score, asset_name, download_url, asset = best
        tag = str(item.get("tag_name") or "")
        version = _asset_version(asset_name) or tag.lstrip("v")
        if version.lower().endswith("-portable-cn"):
            version = version[: -len("-portable-cn")]
        return UpdateRelease(
            tag=tag,
            title=str(item.get("name") or tag),
            notes=str(item.get("body") or ""),
            prerelease=bool(item.get("prerelease")),
            published_at=str(item.get("published_at") or ""),
            version=version,
            asset_name=asset_name,
            download_url=download_url,
            size=int(asset.get("size") or 0),
        )

    raise RuntimeError("GitHub 上没有找到可用的增量更新包")


def download_update_asset(
    release: UpdateRelease,
    dest_dir: Optional[Path] = None,
    progress: Optional[Callable[[str, int], None]] = None,
) -> Path:
    """下载 GitHub Release 里的增量更新包到缓存目录。"""
    try:
        import requests
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"缺少网络请求库：{exc}") from exc

    if dest_dir is None:
        try:
            from videocaptioner.config import CACHE_PATH

            dest_dir = Path(CACHE_PATH) / "updates"
        except Exception:
            dest_dir = Path(tempfile.gettempdir()) / "VideoCaptioner-updates"
    folder = Path(dest_dir)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / release.asset_name

    if (
        dest.is_file()
        and release.size > 0
        and dest.stat().st_size == release.size
    ):
        if progress:
            progress(f"已找到下载缓存：{dest.name}", 100)
        return dest

    temp = dest.with_name(dest.name + ".part")
    headers = {
        "Accept": "application/octet-stream",
        "User-Agent": "VideoCaptioner-Portable-CN-Updater",
    }
    try:
        if progress:
            progress("正在连接 GitHub 下载更新包…", 0)
        with requests.get(
            release.download_url,
            headers=headers,
            stream=True,
            timeout=(15, 120),
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"下载更新包失败：HTTP {response.status_code}"
                )
            total = int(
                response.headers.get("Content-Length")
                or release.size
                or 0
            )
            downloaded = 0
            last_percent = -1
            with open(temp, "wb") as fh:
                for chunk in response.iter_content(1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress:
                        percent = (
                            int(downloaded * 100 / total)
                            if total > 0
                            else -1
                        )
                        if percent != last_percent:
                            last_percent = percent
                            total_text = (
                                f" / {total / 1024 / 1024:.1f} MB"
                                if total > 0
                                else ""
                            )
                            progress(
                                f"正在下载更新包：{downloaded / 1024 / 1024:.1f} MB"
                                + total_text,
                                percent,
                            )
        if temp.stat().st_size <= 0:
            raise RuntimeError("下载的更新包为空文件")
        if release.size and temp.stat().st_size != release.size:
            raise RuntimeError(
                "下载文件大小不一致（可能网络中断），请重试"
            )
        os.replace(temp, dest)
        if progress:
            progress("更新包下载完成", 100)
        return dest
    except Exception as exc:  # noqa: BLE001
        try:
            if temp.exists():
                temp.unlink()
        except Exception:
            pass
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"下载更新包失败：{exc}") from exc
