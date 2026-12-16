"""视频 / 音频 / 图片格式转换，以及多音轨提取。

全部依赖随程序附带的 ffmpeg/ffprobe；图片转码用 Pillow。
不做花哨的编辑，只负责"换容器/换编码/挑轨道"，保证普通用户
不用装任何第三方工具。
"""

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

from videocaptioner.core.subtitle.subtitle_extractor import (
    ffmpeg_path,
    ffprobe_path,
)
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("transcoder")

# ---------------------------------------------------------------- 格式表

VIDEO_TARGETS = {
    ".mp4": "MP4",
    ".mkv": "MKV",
    ".mov": "MOV",
    ".m4v": "M4V",
    ".webm": "WebM",
    ".avi": "AVI",
    ".flv": "FLV",
    ".ts": "TS",
    ".wmv": "WMV",
    ".ogv": "OGV",
}

AUDIO_TARGETS = {
    ".mp3": "MP3",
    ".m4a": "M4A（AAC）",
    ".aac": "AAC",
    ".wav": "WAV",
    ".flac": "FLAC",
    ".ogg": "OGG",
    ".opus": "OPUS",
    ".wma": "WMA",
    ".ac3": "AC3",
    ".aiff": "AIFF",
}

IMAGE_TARGETS = {
    ".jpg": "JPG",
    ".png": "PNG",
    ".webp": "WebP",
    ".bmp": "BMP",
    ".gif": "GIF",
    ".tiff": "TIFF",
    ".ico": "ICO",
}

_VIDEO_ENCODE_ARGS = {
    ".mp4": ["-c:v", "libx264", "-preset", "medium", "-crf", "23",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"],
    ".m4v": ["-c:v", "libx264", "-preset", "medium", "-crf", "23",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"],
    ".mov": ["-c:v", "libx264", "-preset", "medium", "-crf", "23",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"],
    ".mkv": ["-c:v", "libx264", "-preset", "medium", "-crf", "23",
             "-c:a", "aac", "-b:a", "192k"],
    ".webm": ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0",
              "-c:a", "libopus", "-b:a", "128k"],
    ".avi": ["-c:v", "mpeg4", "-q:v", "3", "-c:a", "libmp3lame", "-b:a", "192k"],
    ".flv": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-c:a", "aac", "-b:a", "192k"],
    ".ts": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "192k"],
    ".wmv": ["-c:v", "wmv2", "-q:v", "3", "-c:a", "wmav2", "-b:a", "192k"],
    ".ogv": ["-c:v", "libtheora", "-q:v", "6", "-c:a", "libvorbis", "-q:a", "5"],
}

# 这些容器可以直接复制音视频流（源编码兼容时最快）。
_COPY_FRIENDLY = {".mkv", ".ts", ".flv"}

# MP4 家族：随包的 ffmpeg 直接把 MKV 的视频流复制进 MP4 会崩溃
# （0xC0000005），但「MKV → TS → MP4」两段复制是稳定的，
# 而且多条字幕也能正常封装（NUT 中转在多字幕时会崩）。
# 视频流始终不重编码，所以只换容器 / 增删音轨时依然接近秒转。
_MP4_FAMILY = {".mp4", ".m4v", ".mov"}
_MP4_VIDEO_COPY = {"h264", "hevc", "mpeg4"}
# 只复制 AAC。AC3 / EAC3 / DTS / ALAC / MP3 虽然技术上能塞进 MP4，
# 但 Premiere 对它们的识别并不稳定，表现就是「导入后没有音频声道」。
# 为保证 PR 能正常显示音频，非 AAC 音轨统一转成 AAC（视频流仍然复制）。
_MP4_AUDIO_COPY = {"aac"}
_TS_AUDIO_COPY = {"aac"}
_TEXT_SUB_CODECS = {
    "subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text", "eia_608",
}

_AUDIO_ENCODE_ARGS = {
    ".mp3": ("libmp3lame", True),
    ".m4a": ("aac", True),
    ".aac": ("aac", True),
    ".wav": ("pcm_s16le", False),
    ".flac": ("flac", False),
    ".ogg": ("libvorbis", True),
    ".opus": ("libopus", True),
    ".wma": ("wmav2", True),
    ".ac3": ("ac3", True),
    ".aiff": ("pcm_s16be", False),
}

_AUDIO_COPY_EXT = {
    "aac": ".m4a",
    "mp3": ".mp3",
    "ac3": ".ac3",
    "eac3": ".eac3",
    "flac": ".flac",
    "opus": ".opus",
    "vorbis": ".ogg",
    "alac": ".m4a",
    "pcm_s16le": ".wav",
    "pcm_s24le": ".wav",
    "pcm_s16be": ".aiff",
    "dts": ".dts",
    "truehd": ".thd",
}

_LANG_NAMES = {
    "chi": "中文", "zho": "中文", "zh": "中文", "cmn": "中文",
    "en": "英语", "eng": "英语",
    "ja": "日语", "jpn": "日语",
    "ko": "韩语", "kor": "韩语",
    "fr": "法语", "fre": "法语", "fra": "法语",
    "de": "德语", "ger": "德语", "deu": "德语",
    "es": "西班牙语", "spa": "西班牙语",
    "ru": "俄语", "rus": "俄语",
    "pt": "葡萄牙语", "por": "葡萄牙语",
    "it": "意大利语", "ita": "意大利语",
    "th": "泰语", "tha": "泰语",
    "vi": "越南语", "vie": "越南语",
    "ar": "阿拉伯语", "ara": "阿拉伯语",
    "hi": "印地语", "hin": "印地语",
    "id": "印度尼西亚语", "ind": "印度尼西亚语",
    "ms": "马来语", "msa": "马来语", "may": "马来语",
    "tr": "土耳其语", "tur": "土耳其语",
    "pl": "波兰语", "pol": "波兰语",
    "nl": "荷兰语", "dut": "荷兰语", "nld": "荷兰语",
    "sv": "瑞典语", "swe": "瑞典语",
    "da": "丹麦语", "dan": "丹麦语",
    "no": "挪威语", "nor": "挪威语",
    "fi": "芬兰语", "fin": "芬兰语",
    "cs": "捷克语", "cze": "捷克语", "ces": "捷克语",
    "el": "希腊语", "gre": "希腊语", "ell": "希腊语",
    "he": "希伯来语", "heb": "希伯来语",
    "uk": "乌克兰语", "ukr": "乌克兰语",
    "ro": "罗马尼亚语", "rum": "罗马尼亚语", "ron": "罗马尼亚语",
    "hu": "匈牙利语", "hun": "匈牙利语",
    "fa": "波斯语", "per": "波斯语", "fas": "波斯语",
}

# 文件里轨道自带的默认名称通常是英文（如 English / Japanese）。
_LANG_NAMES_EN = {
    "chi": "Chinese", "zho": "Chinese", "zh": "Chinese", "cmn": "Chinese",
    "en": "English", "eng": "English",
    "ja": "Japanese", "jpn": "Japanese",
    "ko": "Korean", "kor": "Korean",
    "fr": "French", "fre": "French", "fra": "French",
    "de": "German", "ger": "German", "deu": "German",
    "es": "Spanish", "spa": "Spanish",
    "ru": "Russian", "rus": "Russian",
    "pt": "Portuguese", "por": "Portuguese",
    "it": "Italian", "ita": "Italian",
    "th": "Thai", "tha": "Thai",
    "vi": "Vietnamese", "vie": "Vietnamese",
    "ar": "Arabic", "ara": "Arabic",
    "hi": "Hindi", "hin": "Hindi",
    "id": "Indonesian", "ind": "Indonesian",
    "ms": "Malay", "msa": "Malay", "may": "Malay",
    "tr": "Turkish", "tur": "Turkish",
    "pl": "Polish", "pol": "Polish",
    "nl": "Dutch", "dut": "Dutch", "nld": "Dutch",
    "sv": "Swedish", "swe": "Swedish",
    "da": "Danish", "dan": "Danish",
    "no": "Norwegian", "nor": "Norwegian",
    "fi": "Finnish", "fin": "Finnish",
    "cs": "Czech", "cze": "Czech", "ces": "Czech",
    "el": "Greek", "gre": "Greek", "ell": "Greek",
    "he": "Hebrew", "heb": "Hebrew",
    "uk": "Ukrainian", "ukr": "Ukrainian",
    "ro": "Romanian", "rum": "Romanian", "ron": "Romanian",
    "hu": "Hungarian", "hun": "Hungarian",
    "fa": "Persian", "per": "Persian", "fas": "Persian",
}

_IMAGE_BASED_SUBS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}


def _language_label(code: str) -> str:
    if not code or code == "und":
        return "未标注语言"
    return _LANG_NAMES.get(code.lower(), code)


def _language_display(code: str, title: str = "") -> str:
    """原文件里的默认名称 + 括号里的中文名。

    例如 English（英语）、Japanese 5.1（日语）。
    文件自带名称本身就是中文时，不再重复加括号。
    """
    chinese = _language_label(code)
    default_name = (title or "").strip()
    if default_name.lower() in _LANG_NAMES_EN:
        default_name = _LANG_NAMES_EN[default_name.lower()]
    if not default_name:
        default_name = _LANG_NAMES_EN.get((code or "").lower(), "")
    if not default_name:
        return chinese
    # 轨道名本身已经是中文（例如「英文 [原始]」）时不再重复加中文括号
    if any("一" <= ch <= "鿿" for ch in default_name):
        return default_name
    if default_name == chinese or (chinese != "未标注语言" and chinese in default_name):
        return default_name
    return f"{default_name}（{chinese}）"


def _ffmpeg() -> str:
    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("找不到 ffmpeg，无法转码")
    return exe


def _ffprobe() -> str:
    exe = ffprobe_path()
    if not exe:
        raise RuntimeError("找不到 ffprobe，无法读取媒体信息")
    return exe


def _run_hidden(cmd: List[str], timeout: int = 60) -> subprocess.CompletedProcess:
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout, **kwargs,
    )


# ---------------------------------------------------------------- 媒体信息


@dataclass
class MediaStream:
    index: int
    ordinal: int
    kind: str  # video / audio / subtitle
    codec: str
    language: str = ""
    title: str = ""
    channels: int = 0
    width: int = 0
    height: int = 0
    rotation: int = 0
    bit_rate: int = 0
    duration_ms: int = 0
    is_default: bool = False
    is_forced: bool = False

    @property
    def is_image_based(self) -> bool:
        return self.kind == "subtitle" and self.codec in _IMAGE_BASED_SUBS

    @property
    def language_label(self) -> str:
        return _language_label(self.language)

    @property
    def language_display(self) -> str:
        """表格里显示的语言：原文件默认名称（中文名）。"""
        return _language_display(self.language, self.title)

    def display_name(self) -> str:
        if self.kind == "audio":
            parts = [f"音轨 {self.ordinal + 1}", self.language_label,
                     self.codec or "未知"]
            if self.channels:
                parts.append(f"{self.channels} 声道")
        elif self.kind == "subtitle":
            parts = [f"字幕 {self.ordinal + 1}", self.language_label,
                     self.codec or "未知"]
        else:
            parts = [f"视频 {self.ordinal + 1}", self.codec or "未知"]
            if self.width and self.height:
                parts.append(f"{self.width}x{self.height}")
        if self.title:
            parts.insert(1, f"「{self.title}」")
        if self.is_default:
            parts.append("默认")
        if self.is_forced:
            parts.append("强制")
        if self.is_image_based:
            parts.append("图形字幕")
        return " · ".join(parts)


@dataclass
class MediaInfo:
    path: str
    duration_ms: int = 0
    format_name: str = ""
    format_bit_rate: int = 0
    size: int = 0
    streams: List[MediaStream] = field(default_factory=list)

    @property
    def video_streams(self) -> List[MediaStream]:
        return [s for s in self.streams if s.kind == "video"]

    @property
    def audio_streams(self) -> List[MediaStream]:
        return [s for s in self.streams if s.kind == "audio"]

    @property
    def subtitle_streams(self) -> List[MediaStream]:
        return [s for s in self.streams if s.kind == "subtitle"]


def probe_media(path: str) -> MediaInfo:
    """读取容器里的视频/音频/字幕轨。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")

    result = _run_hidden([
        _ffprobe(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(p),
    ])
    if result.returncode != 0:
        detail = (result.stderr or "").strip()[:300]
        raise RuntimeError(f"读取媒体信息失败：{detail or 'ffprobe 返回错误'}")

    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"解析媒体信息失败：{e}") from e

    info = MediaInfo(path=str(p))
    fmt = data.get("format") or {}
    try:
        info.duration_ms = int(float(fmt.get("duration") or 0) * 1000)
    except (TypeError, ValueError):
        info.duration_ms = 0
    info.format_name = fmt.get("format_name") or ""
    try:
        info.format_bit_rate = int(float(fmt.get("bit_rate") or 0))
    except (TypeError, ValueError):
        info.format_bit_rate = 0
    try:
        info.size = int(float(fmt.get("size") or p.stat().st_size))
    except (TypeError, ValueError, OSError):
        info.size = 0

    ordinals = {"video": 0, "audio": 0, "subtitle": 0}
    for stream in data.get("streams", []):
        kind = stream.get("codec_type")
        if kind not in ordinals:
            continue
        tags = stream.get("tags") or {}
        disp = stream.get("disposition") or {}
        try:
            stream_duration_ms = int(float(stream.get("duration") or 0) * 1000)
        except (TypeError, ValueError):
            stream_duration_ms = 0
        rotation = 0
        try:
            rotation = int(float(tags.get("rotate") or 0))
        except (TypeError, ValueError):
            rotation = 0
        for side in stream.get("side_data_list") or []:
            if not isinstance(side, dict):
                continue
            try:
                if side.get("rotation") is not None:
                    rotation = int(float(side.get("rotation") or 0))
            except (TypeError, ValueError):
                pass
        info.streams.append(MediaStream(
            index=int(stream.get("index", len(info.streams))),
            ordinal=ordinals[kind],
            kind=kind,
            codec=(stream.get("codec_name") or "").lower(),
            language=(tags.get("language") or "").strip(),
            # MKV 用 title，MP4/MOV 把标题写在 name 里
            title=(tags.get("title") or tags.get("name") or "").strip(),
            channels=int(stream.get("channels") or 0),
            width=int(stream.get("width") or 0),
            height=int(stream.get("height") or 0),
            rotation=rotation,
            bit_rate=int(float(stream.get("bit_rate") or 0)),
            duration_ms=stream_duration_ms,
            is_default=bool(disp.get("default")),
            is_forced=bool(disp.get("forced")),
        ))
        ordinals[kind] += 1

    logger.info(
        "媒体信息 %s：视频 %d / 音频 %d / 字幕 %d",
        p.name, len(info.video_streams), len(info.audio_streams),
        len(info.subtitle_streams),
    )
    return info


# ---------------------------------------------------------------- 工具函数


def unique_path(path: Path) -> Path:
    """避免覆盖已有文件，重名时加 (2)、(3)……"""
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem} ({index}){path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1
        if index > 999:
            raise RuntimeError("无法生成唯一的输出文件名")


def _sanitize(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name or "")
    return cleaned.strip().strip(".") or "未命名"


def sanitize_output_name(name: str) -> str:
    """清理用户输入的输出名，防止 \\ / : 把文件写到别的目录。

    返回空字符串表示无法使用，调用方应退回原片名。
    """
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name or "")
    cleaned = cleaned.strip().strip(".")
    if not cleaned or cleaned in {".", ".."}:
        return ""
    if cleaned.upper().split(".")[0] in {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }:
        cleaned = "_" + cleaned
    return cleaned


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _touch_now(path: Path) -> None:
    """把输出文件的文件系统时间改成当前时间，别沿用源片的 2022 年日期。"""
    try:
        os.utime(path, None)
    except OSError:
        pass


def _temp_output(dst: Path) -> Path:
    """临时文件沿用「原片名.vctmp.mp4」，写完统一改名并在结束后删除。"""
    return dst.with_name(f"{dst.stem}.vctmp{dst.suffix}")


def _temp_with_suffix(dst: Path, suffix: str) -> Path:
    return dst.with_name(f"{dst.stem}.vctmp{suffix}")


def _safe_unlink(path: Path) -> None:
    """删临时文件；被占用时解除只读、短暂等待后重试，绝不留 .vctmp。"""
    for attempt in range(8):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            try:
                os.chmod(path, 0o666)
            except OSError:
                pass
            if attempt < 7:
                time.sleep(0.15)
    logger.warning("临时文件删除失败：%s", path)


def _finalize_output(temp_path: Path, dst_path: Path) -> Path:
    """把临时文件改名成最终文件；失败时换一个更短的名字再试。"""
    try:
        os.replace(temp_path, dst_path)
        return dst_path
    except OSError as first_error:
        fallback = dst_path.with_name(
            f"转换结果_{datetime.now().strftime('%Y%m%d_%H%M%S')}{dst_path.suffix}"
        )
        fallback = unique_path(fallback)
        try:
            os.replace(temp_path, fallback)
            logger.warning("最终文件名改名失败，已改存为：%s", fallback)
            return fallback
        except OSError:
            raise RuntimeError(
                f"无法把临时文件改名为最终文件：{first_error}"
            ) from first_error


def _run_ffmpeg(
    args: List[str],
    duration_ms: int = 0,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> None:
    """运行 ffmpeg，解析 -progress 输出并回报百分比。"""
    # 全局参数必须放在输入/输出之前，否则 -progress 会被当成输出参数
    cmd = [
        _ffmpeg(), "-hide_banner", "-v", "error", "-y",
        "-progress", "pipe:1", "-nostats",
        *args,
    ]
    logger.debug("ffmpeg: %s", " ".join(cmd))

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        creationflags=creationflags,
    )

    errors: List[str] = []
    last_pct = -1
    try:
        for raw in proc.stdout or []:
            if cancel_token is not None and cancel_token.cancelled:
                proc.kill()
                proc.wait(timeout=10)
                raise CancelledError("任务已取消")

            line = raw.strip()
            if line.startswith("out_time_ms="):
                try:
                    ms = int(line.split("=", 1)[1]) // 1000
                except (ValueError, IndexError):
                    continue
                if duration_ms > 0 and progress:
                    pct = max(0, min(99, int(ms / duration_ms * 100)))
                    if pct != last_pct:
                        last_pct = pct
                        progress(pct, f"{pct}%")
            elif line.startswith((
                "frame=", "fps=", "bitrate=", "total_size=", "out_time=",
                "dup_frames=", "drop_frames=", "speed=", "progress=",
                "stream_", "out_time_us=",
            )):
                continue
            elif line:
                errors.append(line)
    finally:
        try:
            proc.stdout and proc.stdout.close()
        except Exception:
            pass

    returncode = proc.wait()
    if returncode != 0:
        detail = "\n".join(errors[-6:])[:600]
        raise RuntimeError(detail or f"ffmpeg 返回码 {returncode}")
    if progress:
        progress(100, "100%")


# ---------------------------------------------------------------- 视频转码


def _channel_selection(stream: MediaStream, selection) -> Optional[dict]:
    """整理某条音轨的声道选择；返回 None 表示原样保留全部声道。

    支持两种格式：
    - 列表 [0, 2]：旧格式，按顺序保留这些源声道；
    - 字典 {"format": "5.1", "rows": [[0], [1], ...]}：
      类似 Premiere 的声道映射，每个输出声道取用哪些源声道。
    """
    if not selection or not stream.channels:
        return None

    if isinstance(selection, dict):
        rows = []
        for sources in selection.get("rows") or []:
            clean: List[int] = []
            for value in sources or []:
                try:
                    index = int(value)
                except (TypeError, ValueError):
                    continue
                if 0 <= index < stream.channels and index not in clean:
                    clean.append(index)
            rows.append(clean)
        if not rows:
            return None
        fmt = str(selection.get("format") or "keep")
        identity = (
            len(rows) == stream.channels
            and all(rows[i] == [i] for i in range(stream.channels))
        )
        if fmt == "keep" and identity:
            return None
        if fmt == "mono" and stream.channels == 1 and rows == [[0]]:
            return None
        return {"format": fmt, "rows": rows}

    picked: List[int] = []
    for value in selection:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= index < stream.channels and index not in picked:
            picked.append(index)
    picked.sort()
    if not picked or len(picked) == stream.channels:
        return None
    return {"format": "legacy", "rows": [[index] for index in picked]}


_LAYOUT_BY_CHANNELS = {
    1: "mono", 2: "stereo", 3: "3.0", 4: "4.0",
    5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1",
}


def _audio_channel_filter(
    input_spec: str, channels: List[int], out_label: str
) -> str:
    """旧格式：保留指定源声道。

    单个声道输出 mono；多个声道先用 asplit + pan 拆成 mono，
    再用 amerge 按选择顺序合成一条新音轨。
    """
    if len(channels) == 1:
        return f"[{input_spec}]pan=mono|c0=c{channels[0]}[{out_label}]"

    split_labels = [f"{out_label}s{i}" for i in range(len(channels))]
    parts = [
        f"[{input_spec}]asplit={len(channels)}"
        + "".join(f"[{label}]" for label in split_labels)
    ]
    mono_labels = []
    for index, (channel, split_label) in enumerate(zip(channels, split_labels)):
        mono_label = f"{out_label}m{index}"
        parts.append(
            f"[{split_label}]pan=mono|c0=c{channel}[{mono_label}]"
        )
        mono_labels.append(f"[{mono_label}]")
    parts.append(
        "".join(mono_labels)
        + f"amerge=inputs={len(channels)}[{out_label}]"
    )
    return ";".join(parts)


def _audio_matrix_filter(
    input_spec: str, plan: dict, out_label: str
) -> str:
    """按输出声道映射表生成 pan 滤镜。"""
    rows: List[List[int]] = plan.get("rows") or []
    layout = _LAYOUT_BY_CHANNELS.get(len(rows))
    if layout is None:
        # 非常规声道数：退化成按每行第一个源声道输出。
        flat = [row[0] if row else 0 for row in rows]
        return _audio_channel_filter(input_spec, flat, out_label)

    parts = []
    for index, sources in enumerate(rows):
        if not sources:
            expr = "0*c0"
        elif len(sources) == 1:
            expr = f"c{sources[0]}"
        else:
            weight = 1.0 / len(sources)
            expr = "+".join(
                f"{weight:g}*c{source}" for source in sources
            )
        parts.append(f"c{index}={expr}")
    return f"[{input_spec}]pan={layout}|" + "|".join(parts) + f"[{out_label}]"


def _channel_filter(input_spec: str, selection, out_label: str) -> str:
    if isinstance(selection, dict) and selection.get("format") != "legacy":
        return _audio_matrix_filter(input_spec, selection, out_label)
    channels = selection["rows"] if isinstance(selection, dict) else selection
    flat = [row[0] if row else 0 for row in channels]
    return _audio_channel_filter(input_spec, flat, out_label)


def _channel_note(stream: MediaStream, selection) -> str:
    from videocaptioner.ui.common.display_names import (
        audio_channel_name,
        short_audio_channel_name,
    )

    if isinstance(selection, dict) and selection.get("format") != "legacy":
        fmt = selection.get("format") or "keep"
        rows = selection.get("rows") or []
        labels = {
            "mono": ["M"], "stereo": ["L", "R"],
            "5.1": ["L", "R", "C", "LFE", "Ls", "Rs"],
        }.get(fmt)
        if labels is None:
            labels = [
                short_audio_channel_name(i, stream.channels)
                for i in range(len(rows))
            ]
        detail_parts = []
        for label, sources in zip(labels, rows):
            if not sources:
                detail_parts.append(f"{label}←静音")
            else:
                detail_parts.append(
                    label + "←" + "+".join(
                        short_audio_channel_name(i, stream.channels)
                        for i in sources
                    )
                )
        layout_name = {
            "mono": "单声道", "stereo": "立体声", "5.1": "5.1",
        }.get(fmt, f"{len(rows)} 声道")
        return (
            f"{stream.display_name()}：输出 {layout_name}"
            f"（{'，'.join(detail_parts)}），已重新编码为 AAC"
        )

    channels = selection["rows"] if isinstance(selection, dict) else selection
    flat = [row[0] if row else 0 for row in channels]
    names = "、".join(
        audio_channel_name(index, stream.channels) for index in flat
    )
    return (
        f"{stream.display_name()}：只保留 {names}，"
        f"已重新编码为 {'单声道' if len(flat) == 1 else f'{len(flat)} 声道'} AAC"
    )


def _audio_disposition(stream: MediaStream) -> int:
    return (1 if stream.is_default else 0) | (64 if stream.is_forced else 0)


def _audio_metadata_args(
    info: MediaInfo,
    audio_list: List[int],
    input_index: int = 0,
    extra_audio: Optional[List[str]] = None,
    extra_input_base: Optional[int] = None,
) -> List[str]:
    """把源音轨的语言、标题和默认/强制标记带到输出。

    -map_metadata:s:a:N 0:s:a:M 会整条复制源音轨的元数据，
    比只写 language 更完整（例如「导演评论」「国语配音」这类标题）。
    """
    args: List[str] = []
    for out_index, ordinal in enumerate(audio_list):
        stream = info.audio_streams[ordinal]
        args += [
            f"-map_metadata:s:a:{out_index}",
            f"{input_index}:s:a:{ordinal}",
        ]
        disposition = _audio_disposition(stream)
        if disposition:
            args += [f"-disposition:a:{out_index}", str(disposition)]

    if extra_audio and extra_input_base is not None:
        for offset in range(len(extra_audio)):
            out_index = len(audio_list) + offset
            args += [
                f"-map_metadata:s:a:{out_index}",
                f"{extra_input_base + offset}:s:a:0",
            ]
    return args


def _subtitle_metadata_args(
    info: MediaInfo,
    subtitle_list: List[int],
    input_index: int = 0,
    extra_subtitles: Optional[List[str]] = None,
    extra_input_base: Optional[int] = None,
) -> List[str]:
    """把源字幕轨的语言、标题和默认/强制标记带到输出。"""
    args: List[str] = []
    for out_index, ordinal in enumerate(subtitle_list):
        stream = info.subtitle_streams[ordinal]
        args += [
            f"-map_metadata:s:s:{out_index}",
            f"{input_index}:s:s:{ordinal}",
        ]
        disposition = _audio_disposition(stream)
        if disposition:
            args += [f"-disposition:s:{out_index}", str(disposition)]

    if extra_subtitles and extra_input_base is not None:
        for offset in range(len(extra_subtitles)):
            out_index = len(subtitle_list) + offset
            args += [
                f"-map_metadata:s:s:{out_index}",
                f"{extra_input_base + offset}:s:s:0",
            ]
    return args


def _external_audio_metadata_args(
    extra_audio: Optional[List[str]], start_out_index: int
) -> List[str]:
    """给附加音轨补语言/标题（快速换封装时 TS 会丢标题）。"""
    args: List[str] = []
    for offset, path in enumerate(extra_audio or []):
        try:
            extra_info = probe_media(path)
            if not extra_info.audio_streams:
                continue
            stream = extra_info.audio_streams[0]
        except Exception:
            continue
        out_index = start_out_index + offset
        if stream.language:
            args += [
                f"-metadata:s:a:{out_index}",
                f"language={stream.language}",
            ]
        if stream.title:
            args += [
                f"-metadata:s:a:{out_index}",
                f"title={stream.title}",
            ]
    return args


def _video_args(
    info: MediaInfo,
    target_ext: str,
    audio_ordinals: Optional[List[int]],
    subtitle_ordinals: Optional[List[int]],
    copy_streams: bool,
    extra_audio: Optional[List[str]] = None,
    extra_subtitles: Optional[List[str]] = None,
    audio_channels: Optional[dict] = None,
    audio_names: Optional[dict] = None,
    subtitle_names: Optional[dict] = None,
) -> tuple[List[str], List[str]]:
    """构造映射/编码参数，返回 (args, 提示信息)。"""
    notes: List[str] = []
    extra_audio = extra_audio or []
    extra_subtitles = extra_subtitles or []
    audio_channels = audio_channels or {}
    audio_names = audio_names or {}
    subtitle_names = subtitle_names or {}
    args: List[str] = ["-i", info.path]
    for path in extra_audio:
        args += ["-i", path]
    for path in extra_subtitles:
        args += ["-i", path]

    if audio_ordinals is None:
        audio_list = list(range(len(info.audio_streams)))
    else:
        audio_list = [
            ordinal for ordinal in audio_ordinals
            if 0 <= ordinal < len(info.audio_streams)
        ]

    filter_parts: List[str] = []
    filtered_outputs: set = set()
    audio_maps: List[str] = []
    for out_index, ordinal in enumerate(audio_list):
        stream = info.audio_streams[ordinal]
        picked = _channel_selection(stream, audio_channels.get(ordinal))
        if picked:
            label = f"vcac{out_index}"
            filter_parts.append(
                _channel_filter(f"0:a:{ordinal}", picked, label)
            )
            audio_maps.append(f"[{label}]")
            filtered_outputs.add(out_index)
            notes.append(_channel_note(stream, picked))
        else:
            audio_maps.append(f"0:a:{ordinal}")

    if filter_parts:
        args += ["-filter_complex", ";".join(filter_parts)]
    args += ["-map", "0:v:0"]
    if audio_ordinals is None:
        # 全选且没有声道过滤时仍用 0:a?，
        # 这样后续文件多出来的音轨也不会被漏掉。
        if not filter_parts and audio_list:
            args += ["-map", "0:a?"]
        else:
            for target in audio_maps:
                args += ["-map", target]
    else:
        for target in audio_maps:
            args += ["-map", target]

    # 外部附加音轨：每个文件取第 1 条音轨
    for index, path in enumerate(extra_audio, start=1):
        args += ["-map", f"{index}:a:0?"]
        notes.append(f"已附加音轨：{Path(path).name}")

    # 音轨语言/标题/默认标记：普通转码和重新编码都必须显式带过去，
    # 否则输出文件里只剩「音轨 1 / 音轨 2」，分不清英语还是法语。
    args += _audio_metadata_args(
        info, audio_list,
        input_index=0,
        extra_audio=extra_audio,
        extra_input_base=1,
    )
    for out_index, ordinal in enumerate(audio_list):
        name = (audio_names.get(ordinal) or "").strip()
        if name:
            args += [f"-metadata:s:a:{out_index}", f"title={name}"]

    # 字幕：只有部分容器可靠支持。None = 全部，[] = 不要字幕
    sub_container_ok = target_ext in {".mp4", ".m4v", ".mov", ".mkv", ".webm"}
    selected_subs: List[int] = []
    if subtitle_ordinals is None:
        wanted_subs = list(range(len(info.subtitle_streams)))
    else:
        wanted_subs = list(subtitle_ordinals)

    if wanted_subs and not sub_container_ok:
        notes.append(f"{target_ext.upper()} 容器不支持内嵌字幕，已只转换视频和音频")
    elif sub_container_ok:
        for ordinal in wanted_subs:
            if not (0 <= ordinal < len(info.subtitle_streams)):
                continue
            stream = info.subtitle_streams[ordinal]
            if target_ext in {".mp4", ".m4v", ".mov"} and stream.is_image_based:
                notes.append(f"{stream.display_name()}：MP4 不支持图形字幕，已跳过")
                continue
            if target_ext == ".webm" and stream.is_image_based:
                notes.append(f"{stream.display_name()}：WebM 不支持图形字幕，已跳过")
                continue
            selected_subs.append(ordinal)
            args += ["-map", f"0:s:{ordinal}"]

    # 外部字幕：每个文件取第 1 条字幕轨
    external_sub_count = 0
    external_sub_base = 1 + len(extra_audio)
    if extra_subtitles:
        if sub_container_ok:
            for i, path in enumerate(extra_subtitles):
                args += ["-map", f"{external_sub_base + i}:s:0?"]
                external_sub_count += 1
                notes.append(f"已添加软字幕：{Path(path).name}")
        else:
            notes.append(f"{target_ext.upper()} 容器不支持内嵌字幕，已跳过外部字幕")

    # 字幕语言/标题/默认标记：软字幕同样不能只剩「字幕 1 / 字幕 2」
    if selected_subs:
        args += _subtitle_metadata_args(info, selected_subs, input_index=0)
    if external_sub_count:
        args += _subtitle_metadata_args(
            info, [],
            extra_subtitles=extra_subtitles,
            extra_input_base=external_sub_base,
        )
    for out_index, ordinal in enumerate(selected_subs):
        name = (subtitle_names.get(ordinal) or "").strip()
        if name:
            args += [f"-metadata:s:s:{out_index}", f"title={name}"]

    if copy_streams:
        args += ["-c:v", "copy"]
        if filtered_outputs:
            # 选择声道必须重新编码；没选声道的音轨仍然可以复制。
            for out_index in range(len(audio_list)):
                if out_index in filtered_outputs:
                    args += [
                        f"-c:a:{out_index}", "aac",
                        f"-b:a:{out_index}", "192k",
                    ]
                else:
                    args += [f"-c:a:{out_index}", "copy"]
            for offset in range(len(audio_list), len(audio_list) + len(extra_audio)):
                args += [f"-c:a:{offset}", "aac", f"-b:a:{offset}", "192k"]
        else:
            args += ["-c:a", "copy"]
    else:
        args += _VIDEO_ENCODE_ARGS.get(target_ext, _VIDEO_ENCODE_ARGS[".mp4"])

    if selected_subs or external_sub_count:
        if target_ext in {".mp4", ".m4v", ".mov"}:
            args += ["-c:s", "mov_text"]
        elif target_ext == ".webm":
            args += ["-c:s", "webvtt"]
        else:
            args += ["-c:s", "copy"]

    args += [
        "-map_metadata", "0", "-map_chapters", "0",
        "-metadata", f"creation_time={_now_iso()}",
    ]
    if target_ext in {".mp4", ".m4v", ".mov"}:
        args += ["-movflags", "+faststart"]
    return args, notes


def _scaled_progress(
    callback: Optional[Callable[[int, str], None]], start: int, end: int
):
    """把一段 ffmpeg 进度映射到总进度的 [start, end] 区间。"""
    if callback is None:
        return None

    def inner(pct: int, message: str):
        pct = max(0, min(100, int(pct)))
        callback(start + int((end - start) * pct / 100), message)

    return inner


def _remux_mp4_fast(
    info: MediaInfo,
    target_ext: str,
    audio_ordinals: Optional[List[int]],
    subtitle_ordinals: Optional[List[int]],
    dst_path: Path,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
    extra_audio: Optional[List[str]] = None,
    copy_audio: bool = False,
    extra_subtitles: Optional[List[str]] = None,
    audio_channels: Optional[dict] = None,
    audio_names: Optional[dict] = None,
    subtitle_names: Optional[dict] = None,
) -> List[str]:
    """不重编码视频，把 MKV/其他容器快速换封装成 MP4/MOV/M4V。

    随包 ffmpeg 直接「MKV 视频流 + 音频 → MP4」会崩溃，所以先用 TS
    做一次无损中转，再把 TS 封装成 MP4。两段都是 `-c:v copy`，
    只换封装/轨道时速度接近文件复制；多条字幕也能正常带上。

    返回提示信息（例如某些音轨被转成 AAC、图形字幕被跳过）。
    """
    notes: List[str] = []
    extra_audio = extra_audio or []
    extra_subtitles = extra_subtitles or []
    audio_names = audio_names or {}
    subtitle_names = subtitle_names or {}
    if not info.video_streams:
        raise RuntimeError("文件里没有视频轨")
    video = info.video_streams[0]
    if video.codec not in _MP4_VIDEO_COPY:
        raise RuntimeError(f"视频编码 {video.codec} 不适合直接复制")

    if audio_ordinals is None:
        audio_list = list(range(len(info.audio_streams)))
    else:
        audio_list = [
            o for o in audio_ordinals if 0 <= o < len(info.audio_streams)
        ]

    if subtitle_ordinals is None:
        wanted_subs = list(range(len(info.subtitle_streams)))
    else:
        wanted_subs = list(subtitle_ordinals)

    sub_list: List[int] = []
    for ordinal in wanted_subs:
        if not (0 <= ordinal < len(info.subtitle_streams)):
            continue
        stream = info.subtitle_streams[ordinal]
        if stream.is_image_based:
            notes.append(f"{stream.display_name()}：MP4 不支持图形字幕，已跳过")
            continue
        if stream.codec not in _TEXT_SUB_CODECS:
            notes.append(
                f"{stream.display_name()}：{stream.codec} 无法转为 MP4 文本字幕，已跳过"
            )
            continue
        sub_list.append(ordinal)

    ts_path = _temp_with_suffix(dst_path, ".ts")
    temp_out = _temp_output(dst_path)
    try:
        # 第一段：源文件 + 附加音轨 → TS。视频始终复制，
        # 只有 TS/MP4 不支持的音轨、或用户选择了声道的音轨转 AAC。
        audio_channels = audio_channels or {}
        filter_parts: List[str] = []
        filtered_outputs: set = set()
        audio_maps: List[str] = []
        for out_index, ordinal in enumerate(audio_list):
            stream = info.audio_streams[ordinal]
            picked = _channel_selection(stream, audio_channels.get(ordinal))
            if picked:
                label = f"vcac{out_index}"
                filter_parts.append(
                    _channel_filter(f"0:a:{ordinal}", picked, label)
                )
                audio_maps.append(f"[{label}]")
                filtered_outputs.add(out_index)
                notes.append(_channel_note(stream, picked))
            else:
                audio_maps.append(f"0:a:{ordinal}")

        args1 = ["-i", info.path]
        for path in extra_audio:
            args1 += ["-i", path]
        if filter_parts:
            args1 += ["-filter_complex", ";".join(filter_parts)]
        args1 += ["-map", "0:v:0"]
        for target in audio_maps:
            args1 += ["-map", target]
        for index, path in enumerate(extra_audio, start=1):
            args1 += ["-map", f"{index}:a:0?"]
            notes.append(f"已附加音轨：{Path(path).name}（转为 AAC 192k）")
        # 第一段 TS 也带上音轨元数据，避免中转时丢掉语言标记
        args1 += _audio_metadata_args(
            info, audio_list,
            input_index=0,
            extra_audio=extra_audio,
            extra_input_base=1,
        )
        args1 += [
            "-c:v", "copy", "-sn", "-dn",
            "-map_metadata", "0", "-map_chapters", "-1",
        ]
        if not copy_audio and not filtered_outputs:
            notes.append("音轨已统一转为 AAC 192k（保证 Premiere 识别）")
        for out_index, ordinal in enumerate(audio_list):
            stream = info.audio_streams[ordinal]
            if out_index in filtered_outputs:
                args1 += [
                    f"-c:a:{out_index}", "aac", f"-b:a:{out_index}", "192k",
                ]
            elif copy_audio and stream.codec in _TS_AUDIO_COPY:
                args1 += [f"-c:a:{out_index}", "copy"]
            else:
                args1 += [
                    f"-c:a:{out_index}", "aac", f"-b:a:{out_index}", "192k",
                ]
                if copy_audio:
                    notes.append(
                        f"{stream.display_name()}：为保证 Premiere 兼容，"
                        f"{stream.codec} 已转为 AAC 192k"
                    )
        # 附加音轨统一编码成 AAC，保证能进 MP4
        for out_index in range(len(audio_list), len(audio_list) + len(extra_audio)):
            args1 += [
                f"-c:a:{out_index}", "aac", f"-b:a:{out_index}", "192k",
            ]
        args1 += ["-f", "mpegts", str(ts_path)]
        _run_ffmpeg(
            args1, info.duration_ms,
            _scaled_progress(progress, 0, 45), cancel_token,
        )

        # 第二段：TS → 目标容器。视频/音频复制，字幕转 mov_text。
        args2 = [
            "-i", str(ts_path),
            "-i", info.path,
        ]
        for path in extra_subtitles:
            args2 += ["-i", path]
        args2 += ["-map", "0:v:0", "-map", "0:a?"]
        for ordinal in sub_list:
            args2 += ["-map", f"1:s:{ordinal}"]
        for i, path in enumerate(extra_subtitles):
            args2 += ["-map", f"{2 + i}:s:0?"]
            notes.append(f"已添加软字幕：{Path(path).name}")
        # 音轨语言/标题从原始文件恢复；TS 中转只保留语言，标题会丢
        args2 += _audio_metadata_args(info, audio_list, input_index=1)
        args2 += _external_audio_metadata_args(extra_audio, len(audio_list))
        # 字幕语言/标题/默认标记：从原始文件恢复，不从中转 TS 拿
        args2 += _subtitle_metadata_args(
            info, sub_list,
            input_index=1,
            extra_subtitles=extra_subtitles,
            extra_input_base=2,
        )
        for out_index, ordinal in enumerate(audio_list):
            name = (audio_names.get(ordinal) or "").strip()
            if name:
                args2 += [f"-metadata:s:a:{out_index}", f"title={name}"]
        for out_index, ordinal in enumerate(sub_list):
            name = (subtitle_names.get(ordinal) or "").strip()
            if name:
                args2 += [f"-metadata:s:s:{out_index}", f"title={name}"]
        args2 += ["-c:v", "copy", "-c:a", "copy"]
        if sub_list or extra_subtitles:
            args2 += ["-c:s", "mov_text"]
            notes.append("字幕已转为 MP4 文本字幕（ASS 样式会简化）")
        args2 += [
            "-map_metadata", "1", "-map_chapters", "1",
            "-metadata", f"creation_time={_now_iso()}",
        ]
        if target_ext in _MP4_FAMILY:
            args2 += ["-movflags", "+faststart"]
        args2 += [str(temp_out)]
        _run_ffmpeg(
            args2, info.duration_ms,
            _scaled_progress(progress, 45, 100), cancel_token,
        )
        return notes
    finally:
        _safe_unlink(ts_path)


def transcode_video(
    src: str,
    dst: str,
    target_ext: str,
    audio_ordinals: Optional[List[int]] = None,
    subtitle_ordinals: Optional[List[int]] = None,
    mode: str = "auto",  # auto / copy / encode
    info: Optional[MediaInfo] = None,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
    extra_audio: Optional[List[str]] = None,
    extra_subtitles: Optional[List[str]] = None,
    audio_channels: Optional[dict] = None,
    audio_names: Optional[dict] = None,
    subtitle_names: Optional[dict] = None,
) -> tuple[Path, List[str]]:
    """视频转码。

    Args:
        audio_ordinals: 要保留的音频轨序号；None 表示全部，[] 表示不要音频
        subtitle_ordinals: 要保留的字幕轨序号；None 表示全部，[] 表示不要字幕
        mode: auto=能复制就复制，失败自动重编码；copy=只复制；encode=重编码
        audio_channels: 每条音轨要保留的声道，例如 {0: [0], 1: [0, 1]}；
                        None / 空列表表示原样保留全部声道
        audio_names: 音轨序号 -> 输出名称；None 表示沿用源文件名称
        subtitle_names: 字幕序号 -> 输出名称；None 表示沿用源文件名称
    """
    info = info or probe_media(src)
    dst_path = Path(dst)
    target_ext = target_ext.lower()
    if not target_ext.startswith("."):
        target_ext = "." + target_ext
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = _temp_output(dst_path)
    if temp_path.exists():
        _safe_unlink(temp_path)

    notes: List[str] = []

    def attempt(copy_streams: bool) -> None:
        args, local_notes = _video_args(
            info, target_ext, audio_ordinals, subtitle_ordinals, copy_streams,
            extra_audio=extra_audio,
            extra_subtitles=extra_subtitles,
            audio_channels=audio_channels,
            audio_names=audio_names,
            subtitle_names=subtitle_names,
        )
        if not notes:
            notes.extend(local_notes)
        args.append(str(temp_path))
        _run_ffmpeg(args, info.duration_ms, progress, cancel_token)

    def attempt_fast_mp4(copy_audio: bool) -> None:
        notes.extend(_remux_mp4_fast(
            info, target_ext, audio_ordinals, subtitle_ordinals,
            dst_path, progress, cancel_token, extra_audio=extra_audio,
            copy_audio=copy_audio, extra_subtitles=extra_subtitles,
            audio_channels=audio_channels,
            audio_names=audio_names,
            subtitle_names=subtitle_names,
        ))

    def can_fast_mp4() -> bool:
        return (
            target_ext in _MP4_FAMILY
            and bool(info.video_streams)
            and info.video_streams[0].codec in _MP4_VIDEO_COPY
        )

    try:
        if mode == "encode":
            attempt(False)
        elif target_ext in _MP4_FAMILY:
            # MP4 家族优先走「TS 中转 + 两段复制」，视频不重编码。
            if not info.video_streams:
                attempt(False)
            elif not can_fast_mp4():
                codec = info.video_streams[0].codec or "未知"
                notes.append(
                    f"视频编码 {codec} 不能直接放进 {target_ext.upper()}，已重新编码"
                )
                attempt(False)
            else:
                try:
                    attempt_fast_mp4(copy_audio=(mode == "copy"))
                except CancelledError:
                    raise
                except Exception as e:
                    logger.warning("MP4 快速封装失败，改用重新编码：%s", e)
                    notes.append("快速封装失败，已自动改为重新编码")
                    attempt(False)
        elif mode == "copy":
            if target_ext in _COPY_FRIENDLY:
                try:
                    attempt(True)
                except CancelledError:
                    raise
                except Exception as e:
                    logger.warning("复制流失败，改用重新编码：%s", e)
                    notes.append("源编码与目标容器不兼容，已自动改为重新编码")
                    attempt(False)
            else:
                notes.append("该目标格式无法安全地直接复制，已自动重新编码")
                attempt(False)
        else:  # auto
            if target_ext in _COPY_FRIENDLY:
                try:
                    attempt(True)
                except CancelledError:
                    raise
                except Exception as e:
                    logger.warning("复制流失败，改用重新编码：%s", e)
                    notes.append("源编码与目标容器不兼容，已自动改为重新编码")
                    attempt(False)
            else:
                attempt(False)

        final_path = _finalize_output(temp_path, dst_path)
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"转码完成但没有生成输出文件：{final_path}")
        _touch_now(final_path)
        return final_path, notes
    finally:
        # 无论成功失败都清理临时文件，绝不留 .vctmp 在目录里
        _safe_unlink(temp_path)


# ---------------------------------------------------------------- 音频转码


def transcode_audio(
    src: str,
    dst: str,
    target_ext: str,
    audio_ordinal: int = 0,
    bitrate: str = "192k",
    mode: str = "auto",  # auto / copy / encode
    info: Optional[MediaInfo] = None,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
    audio_channels: Optional[dict] = None,
) -> Path:
    info = info or probe_media(src)
    target_ext = target_ext.lower()
    if not target_ext.startswith("."):
        target_ext = "." + target_ext

    streams = info.audio_streams
    if not streams:
        raise RuntimeError("这个文件里没有音频轨")
    if not (0 <= audio_ordinal < len(streams)):
        audio_ordinal = 0

    stream = streams[audio_ordinal]
    picked = _channel_selection(
        stream, (audio_channels or {}).get(audio_ordinal)
    )

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = _temp_output(dst_path)

    def build(copy_streams: bool) -> List[str]:
        if picked:
            # 选声道必须走滤镜，不能直接复制流；统一重新编码。
            label = "vcac_audio_out"
            args = [
                "-i", info.path,
                "-filter_complex",
                _channel_filter(f"0:a:{audio_ordinal}", picked, label),
                "-map", f"[{label}]",
                "-vn", "-map_metadata", "0",
            ]
            codec, lossy = _AUDIO_ENCODE_ARGS.get(
                target_ext, ("aac", True)
            )
            args += ["-c:a", codec]
            if lossy and bitrate:
                args += ["-b:a", bitrate]
            args.append(str(temp_path))
            return args
        args = [
            "-i", info.path,
            "-map", f"0:a:{audio_ordinal}",
            "-vn", "-map_metadata", "0",
        ]
        if copy_streams:
            args += ["-c:a", "copy"]
        else:
            codec, lossy = _AUDIO_ENCODE_ARGS.get(target_ext, ("aac", True))
            args += ["-c:a", codec]
            if lossy and bitrate:
                args += ["-b:a", bitrate]
        args.append(str(temp_path))
        return args

    try:
        if picked:
            # 声道映射需要滤镜，直接重编码
            _run_ffmpeg(build(False), info.duration_ms, progress, cancel_token)
        elif mode == "copy":
            _run_ffmpeg(build(True), info.duration_ms, progress, cancel_token)
        elif mode == "encode":
            _run_ffmpeg(build(False), info.duration_ms, progress, cancel_token)
        else:
            try:
                _run_ffmpeg(build(True), info.duration_ms, progress, cancel_token)
            except CancelledError:
                raise
            except Exception as e:
                logger.warning("音频复制失败，改用重新编码：%s", e)
                _run_ffmpeg(build(False), info.duration_ms, progress, cancel_token)

        final_path = _finalize_output(temp_path, dst_path)
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"音频转码完成但没有生成输出文件：{final_path}")
        _touch_now(final_path)
        return final_path
    finally:
        _safe_unlink(temp_path)


def audio_copy_extension(codec: str) -> str:
    return _AUDIO_COPY_EXT.get((codec or "").lower(), ".mka")


# ---------------------------------------------------------------- 提取音轨


def extract_audio_tracks(
    src: str,
    out_dir: str,
    ordinals: List[int],
    target_ext: str = "copy",  # copy / .mp3 / .wav ...
    bitrate: str = "192k",
    info: Optional[MediaInfo] = None,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
    audio_channels: Optional[dict] = None,
) -> tuple[List[Path], List[str]]:
    """把一个文件的若干音频轨分别导出成独立文件。"""
    info = info or probe_media(src)
    streams = info.audio_streams
    if not streams:
        raise RuntimeError("这个文件里没有音频轨")

    out_directory = Path(out_dir or Path(src).parent)
    out_directory.mkdir(parents=True, exist_ok=True)
    stem = _sanitize(Path(src).stem)

    saved: List[Path] = []
    errors: List[str] = []
    total = max(len(ordinals), 1)

    for index, ordinal in enumerate(ordinals):
        if not (0 <= ordinal < len(streams)):
            continue
        stream = streams[ordinal]
        label = f"音轨{ordinal + 1}-{stream.language_label}"
        if stream.title:
            label += f"-{_sanitize(stream.title)}"

        picked = _channel_selection(
            stream, (audio_channels or {}).get(ordinal)
        )
        if target_ext == "copy":
            ext = audio_copy_extension(stream.codec)
            mode = "copy"
            if picked and ext not in _AUDIO_ENCODE_ARGS:
                # 源封装不支持重编码（如 DTS / TrueHD），选声道后改用 AAC。
                ext = ".m4a"
        else:
            ext = target_ext if target_ext.startswith(".") else f".{target_ext}"
            mode = "encode"

        dst = unique_path(out_directory / f"{stem}-{label}{ext}")

        def sub_progress(pct: int, msg: str, idx=index):
            if progress:
                overall = int((idx + pct / 100) / total * 100)
                progress(overall, f"{label}：{msg}")

        try:
            saved.append(transcode_audio(
                src, str(dst), ext, audio_ordinal=ordinal,
                bitrate=bitrate, mode=mode, info=info,
                progress=sub_progress, cancel_token=cancel_token,
                audio_channels=audio_channels,
            ))
        except CancelledError:
            raise
        except Exception as e:
            logger.warning("提取音轨失败 %s: %s", label, e)
            errors.append(f"{label}：{e}")

    return saved, errors


# ---------------------------------------------------------------- 视频压制


def compress_video(
    src: str,
    dst: str,
    encoder: str = "h264",  # h264 / h265
    crf: int = 23,
    preset: str = "medium",
    max_height: int = 0,  # 0 = 保持原分辨率
    audio_mode: str = "128k",  # copy / 96k / 128k / 192k
    keep_all_audio: bool = False,
    keep_subtitles: bool = True,
    target_ext: str = ".mp4",
    info: Optional[MediaInfo] = None,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> tuple[Path, List[str]]:
    """把视频重新压缩得更小（CRF 模式，画质损失可控）。

    类似小丸工具箱的常用做法：
    - H.264 / H.265 二选一，CRF 越小画质越好、体积越大
    - 可选降分辨率、保留全部音轨、保留字幕
    - 视频必然重编码（这正是"压制"的目的），音频默认转 AAC
    """
    info = info or probe_media(src)
    if not info.video_streams:
        raise RuntimeError("这个文件里没有视频轨")

    target_ext = target_ext.lower()
    if not target_ext.startswith("."):
        target_ext = "." + target_ext
    target_ext = target_ext if target_ext in _MP4_FAMILY | {".mkv"} else ".mp4"

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = _temp_output(dst_path)
    if temp_path.suffix.lower() != target_ext:
        temp_path = temp_path.with_suffix(target_ext)

    notes: List[str] = []
    video = info.video_streams[0]
    crf = max(0, min(51, int(crf)))

    if encoder == "h265":
        video_args = [
            "-c:v", "libx265", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-x265-params", "log-level=error",
        ]
        if target_ext in _MP4_FAMILY:
            video_args += ["-tag:v", "hvc1"]
    else:
        video_args = [
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p",
        ]

    scale_args: List[str] = []
    if max_height and video.height and video.height > max_height:
        scale_args = ["-vf", f"scale=-2:{max_height}"]
        notes.append(f"分辨率 {video.width}x{video.height} → 高度 {max_height}")

    args: List[str] = ["-i", info.path, "-map", "0:v:0"]

    audio_streams = info.audio_streams
    chosen_audio: List[MediaStream] = []
    if not audio_streams:
        args += ["-an"]
        audio_args: List[str] = []
    else:
        if keep_all_audio:
            args += ["-map", "0:a?"]
            chosen_audio = audio_streams
        else:
            args += ["-map", "0:a:0"]
            chosen_audio = audio_streams[:1]

        if target_ext in _MP4_FAMILY:
            copy_audio = audio_mode == "copy" and all(
                s.codec in _MP4_AUDIO_COPY for s in chosen_audio
            )
        else:
            # MKV 能装下绝大多数音频编码，直接复制即可
            copy_audio = audio_mode == "copy"
        if audio_mode == "copy" and not copy_audio:
            notes.append("原音轨编码不适合目标容器，已转为 AAC 192k")
        if copy_audio and target_ext in _MP4_FAMILY | {".mkv"}:
            audio_args = ["-c:a", "copy"]
        else:
            bitrate = audio_mode if audio_mode.endswith("k") else "192k"
            if audio_mode == "copy":
                bitrate = "192k"
            audio_args = ["-c:a", "aac", "-b:a", bitrate]

    sub_args: List[str] = []
    chosen_subtitles: List[int] = []
    if keep_subtitles:
        if target_ext in _MP4_FAMILY:
            text_subs = []
            for stream in info.subtitle_streams:
                if stream.is_image_based:
                    notes.append(
                        f"{stream.display_name()}：MP4 不支持图形字幕，已跳过"
                    )
                    continue
                if stream.codec in _TEXT_SUB_CODECS:
                    text_subs.append(stream)
            for stream in text_subs:
                args += ["-map", f"0:s:{stream.ordinal}"]
                chosen_subtitles.append(stream.ordinal)
            if text_subs:
                sub_args = ["-c:s", "mov_text"]
                notes.append("字幕已转为 MP4 文本字幕（ASS 样式会简化）")
        elif target_ext == ".mkv" and info.subtitle_streams:
            args += ["-map", "0:s?"]
            chosen_subtitles = [
                stream.ordinal for stream in info.subtitle_streams
            ]
            sub_args = ["-c:s", "copy"]

    args += video_args + scale_args + audio_args + sub_args
    if chosen_audio:
        args += _audio_metadata_args(
            info, [stream.ordinal for stream in chosen_audio], input_index=0
        )
    if chosen_subtitles:
        args += _subtitle_metadata_args(
            info, chosen_subtitles, input_index=0
        )
    args += [
        "-map_metadata", "0", "-map_chapters", "0",
        "-metadata", f"creation_time={_now_iso()}",
    ]
    if target_ext in _MP4_FAMILY:
        args += ["-movflags", "+faststart"]
    args += [str(temp_path)]

    try:
        _run_ffmpeg(args, info.duration_ms, progress, cancel_token)
        final_path = _finalize_output(temp_path, dst_path)
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"压制完成但没有生成输出文件：{final_path}")
        _touch_now(final_path)
        return final_path, notes
    finally:
        _safe_unlink(temp_path)


# ---------------------------------------------------------------- 体积预估


def _fallback_video_bitrate(info: MediaInfo) -> int:
    duration_s = max(info.duration_ms / 1000, 1)
    if info.video_streams and info.video_streams[0].bit_rate:
        return info.video_streams[0].bit_rate
    if info.format_bit_rate:
        return int(info.format_bit_rate * 0.9)
    if info.size:
        return int(info.size * 8 / duration_s * 0.9)
    return 0


def estimate_video_size(
    info: MediaInfo,
    audio_ordinals: Optional[List[int]] = None,
    mode: str = "auto",  # auto / copy / encode
    encoder: str = "h264",
    crf: int = 23,
    max_height: int = 0,
    keep_all_audio: bool = True,
    audio_bitrate: int = 192000,
    audio_copy: bool = False,
    hard_subtitle: bool = False,
) -> int:
    """粗略预估输出体积（字节）。用于界面提示，不保证精确。"""
    duration_s = max(info.duration_ms / 1000, 1)
    video_bps = _fallback_video_bitrate(info)
    video = info.video_streams[0] if info.video_streams else None

    encode = mode == "encode" or hard_subtitle
    if not encode and video is not None:
        encode = video.codec not in _MP4_VIDEO_COPY

    if encode:
        factor = 2 ** ((23 - crf) / 6.0)
        if encoder == "h265":
            factor *= 0.6
        if max_height and video and video.height > max_height:
            factor *= (max_height / video.height) ** 2
        video_bps = int(video_bps * factor)

    if audio_ordinals is None:
        audio_streams = list(info.audio_streams)
    else:
        audio_streams = [
            s for i, s in enumerate(info.audio_streams) if i in audio_ordinals
        ]
    if not keep_all_audio and audio_streams:
        audio_streams = audio_streams[:1]

    if audio_copy:
        audio_bps = sum(s.bit_rate or 128000 for s in audio_streams)
    else:
        audio_bps = audio_bitrate * len(audio_streams)

    total_bps = max(video_bps, 0) + audio_bps + 32000  # 容器开销
    return int(total_bps * duration_s / 8 * 1.03)


def estimate_compressed_size(
    info: MediaInfo,
    encoder: str = "h264",
    crf: int = 23,
    max_height: int = 0,
    keep_all_audio: bool = False,
    audio_bitrate: int = 128000,
    audio_copy: bool = False,
) -> int:
    return estimate_video_size(
        info,
        audio_ordinals=None,
        mode="encode",
        encoder=encoder,
        crf=crf,
        max_height=max_height,
        keep_all_audio=keep_all_audio,
        audio_bitrate=audio_bitrate,
        audio_copy=audio_copy,
    )


# ---------------------------------------------------------------- 硬字幕


def extract_subtitle_track(
    src: str,
    dst: str,
    ordinal: int = 0,
    cancel_token: Optional[CancelToken] = None,
) -> Path:
    """把内嵌字幕轨导出成 SRT，供烧录硬字幕使用。"""
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-i", src,
        "-map", f"0:s:{max(0, int(ordinal))}",
        "-c:s", "srt",
        "-y", str(dst_path),
    ]
    _run_ffmpeg(args, 0, None, cancel_token)
    return dst_path


def _ass_color(value: str, default: str = "#FFFFFF") -> str:
    """#RRGGBB / #AARRGGBB -> ASS &HAABBGGRR。"""
    text = (value or default).strip().lstrip("#")
    if len(text) == 8:
        aa, rr, gg, bb = text[0:2], text[2:4], text[4:6], text[6:8]
    elif len(text) == 6:
        aa, rr, gg, bb = "00", text[0:2], text[2:4], text[4:6]
    else:
        aa, rr, gg, bb = "00", "FF", "FF", "FF"
    return f"&H{aa}{bb}{gg}{rr}".upper()


def _rounded_ass_style(style: dict, margin_bottom: int = 30) -> str:
    """把圆角背景样式近似成 ASS 背景框样式。

    ASS 本身不支持真正的圆角，但字体、字号、颜色、背景色、
    底部距离都与「字幕样式」页保持一致。
    """
    font = style.get("font_name") or "Microsoft YaHei"
    size = int(style.get("font_size") or 52)
    text = _ass_color(style.get("text_color") or "#FFFFFF")
    background = _ass_color(style.get("bg_color") or "#80000000")
    margin_v = int(style.get("margin_bottom") or margin_bottom)
    # BorderStyle=3：使用背景框；Outline/Shadow 设为 0
    return (
        f"Style: Default,{font},{size},{text},&H000000FF,{background},{background},"
        f"-1,0,0,0,100,100,0,0,3,0,0,2,10,10,{margin_v},1"
    )


def burn_subtitles_to_video(
    src: str,
    subtitle_file: str,
    dst: str,
    ass_style: str = "",
    rounded_style: Optional[dict] = None,
    render_mode: str = "ASS_STYLE",
    layout: str = "ONLY_ORIGINAL",
    audio_ordinals: Optional[List[int]] = None,
    extra_audio: Optional[List[str]] = None,
    audio_channels: Optional[dict] = None,
    audio_names: Optional[dict] = None,
    crf: int = 23,
    preset: str = "medium",
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> tuple[Path, List[str]]:
    """把字幕烧录进视频（视频必须重新编码）。"""
    audio_names = audio_names or {}
    from videocaptioner.core.asr.asr_data import ASRData
    from videocaptioner.core.entities import SubtitleLayoutEnum

    info = probe_media(src)
    if not info.video_streams:
        raise RuntimeError("文件里没有视频轨")
    if not Path(subtitle_file).is_file():
        raise FileNotFoundError(f"字幕文件不存在：{subtitle_file}")

    try:
        layout_enum = SubtitleLayoutEnum(layout)
    except Exception:
        layout_enum = SubtitleLayoutEnum.ONLY_ORIGINAL

    asr_data = ASRData.from_subtitle_file(subtitle_file)
    video_durations = [
        s.duration_ms for s in info.video_streams if s.duration_ms > 0
    ]
    limit_ms = max(video_durations) if video_durations else info.duration_ms
    if limit_ms:
        asr_data.clamp_to_duration(limit_ms)

    if render_mode == "ROUNDED_BG" and rounded_style:
        style_str = _rounded_ass_style(rounded_style)
    else:
        style_str = ass_style or ""
        if not style_str:
            # 不用预设样式：普通白字 + 细描边，没有背景框
            from videocaptioner.core.subtitle.ass_renderer import (
                PLAIN_STYLE_720,
                _scale_ass_style,
            )

            video_height = info.video_streams[0].height or 720
            style_str = _scale_ass_style(
                PLAIN_STYLE_720, video_height / 720
            )

    video_width = info.video_streams[0].width or 1280
    video_height = info.video_streams[0].height or 720

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_ass = _temp_with_suffix(dst_path, ".ass")
    temp_out = _temp_output(dst_path)
    try:
        asr_data.to_ass(
            style_str=style_str or None,
            layout=layout_enum,
            save_path=str(temp_ass),
            video_width=video_width,
            video_height=video_height,
        )

        audio_channels = audio_channels or {}
        if audio_ordinals is None:
            audio_list = list(range(len(info.audio_streams)))
        else:
            audio_list = [
                ordinal for ordinal in audio_ordinals
                if 0 <= ordinal < len(info.audio_streams)
            ]

        inputs = ["-i", src]
        for path in (extra_audio or []):
            inputs += ["-i", path]

        filter_path = str(temp_ass).replace("\\", "/").replace(":", "\\:")
        filter_path = filter_path.replace("'", "\\'")
        filter_parts = [f"[0:v:0]subtitles='{filter_path}'[vcv]"]
        audio_maps: List[str] = []
        channel_notes: List[str] = []
        for out_index, ordinal in enumerate(audio_list):
            stream = info.audio_streams[ordinal]
            picked = _channel_selection(stream, audio_channels.get(ordinal))
            if picked:
                label = f"vcac{out_index}"
                filter_parts.append(
                    _channel_filter(f"0:a:{ordinal}", picked, label)
                )
                audio_maps.append(f"[{label}]")
                channel_notes.append(_channel_note(stream, picked))
            else:
                audio_maps.append(f"0:a:{ordinal}")

        args = inputs + ["-filter_complex", ";".join(filter_parts)]
        args += ["-map", "[vcv]"]
        for target in audio_maps:
            args += ["-map", target]
        for i, _ in enumerate(extra_audio or [], start=1):
            args += ["-map", f"{i}:a:0?"]

        args += _audio_metadata_args(
            info, audio_list,
            input_index=0,
            extra_audio=extra_audio,
            extra_input_base=1,
        )
        for out_index, ordinal in enumerate(audio_list):
            name = (audio_names.get(ordinal) or "").strip()
            if name:
                args += [f"-metadata:s:a:{out_index}", f"title={name}"]
        args += [
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-map_metadata", "0",
            "-metadata", f"creation_time={_now_iso()}",
        ]
        if dst_path.suffix.lower() in _MP4_FAMILY:
            args += ["-movflags", "+faststart"]
        args += [str(temp_out)]
        _run_ffmpeg(args, info.duration_ms, progress, cancel_token)
        final_path = _finalize_output(temp_out, dst_path)
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"硬字幕烧录完成但没有生成输出文件：{final_path}")
        _touch_now(final_path)
        notes = ["已烧录硬字幕（视频已重新编码）"] + channel_notes
        return final_path, notes
    finally:
        _safe_unlink(temp_ass)
        _safe_unlink(temp_out)


# ---------------------------------------------------------------- 图片转码


def convert_image(
    src: str,
    dst: str,
    target_ext: str,
    quality: int = 90,
    cancel_token: Optional[CancelToken] = None,
) -> Path:
    """图片格式转换（支持 WebP）。"""
    from PIL import Image, ImageOps

    if cancel_token is not None:
        cancel_token.check()

    target_ext = target_ext.lower()
    if not target_ext.startswith("."):
        target_ext = "." + target_ext

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = _temp_output(dst_path)
    if temp_path.suffix.lower() != target_ext:
        temp_path = temp_path.with_suffix(target_ext)

    try:
        with Image.open(src) as img:
            animated = bool(getattr(img, "is_animated", False)) and getattr(
                img, "n_frames", 1
            ) > 1
            if not animated:
                img = ImageOps.exif_transpose(img)

            if target_ext in {".jpg", ".jpeg", ".bmp"} and img.mode in ("RGBA", "LA", "P"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                rgba = img.convert("RGBA")
                background.paste(rgba, mask=rgba.getchannel("A"))
                img = background
            elif target_ext in {".jpg", ".jpeg", ".bmp"} and img.mode != "RGB":
                img = img.convert("RGB")

            save_kwargs = {}
            if target_ext in {".jpg", ".jpeg"}:
                save_kwargs = {"quality": max(1, min(100, quality)), "optimize": True,
                               "progressive": True}
            elif target_ext == ".webp":
                save_kwargs = {"quality": max(1, min(100, quality)), "method": 6}
            elif target_ext == ".png":
                save_kwargs = {"optimize": True}
            elif target_ext == ".tiff":
                save_kwargs = {"compression": "tiff_lzw"}
            elif target_ext == ".ico":
                save_kwargs = {"sizes": [(256, 256)]}

            if animated and target_ext in {".gif", ".webp"}:
                frames = []
                for i in range(getattr(img, "n_frames", 1)):
                    img.seek(i)
                    frame = img.convert("RGBA")
                    if target_ext == ".gif":
                        frame = frame.convert("P", palette=Image.ADAPTIVE)
                    frames.append(frame)
                frames[0].save(
                    temp_path, save_all=True, append_images=frames[1:],
                    duration=img.info.get("duration", 100), loop=0,
                    **save_kwargs,
                )
            else:
                if target_ext == ".webp" and img.mode not in ("RGB", "RGBA"):
                    img = img.convert("RGBA")
                img.save(temp_path, **save_kwargs)

        final_path = _finalize_output(temp_path, dst_path)
        if not final_path.is_file() or final_path.stat().st_size <= 0:
            raise RuntimeError(f"图片转码完成但没有生成输出文件：{final_path}")
        _touch_now(final_path)
        return final_path
    finally:
        _safe_unlink(temp_path)

