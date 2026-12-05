"""字幕格式转换：SRT / WebVTT / LRC / ASS 互转。

参考 toolbox365 的字幕转换逻辑：
- 自动识别 UTF-8 / GBK / Big5 / UTF-16 等历史编码；
- 支持整体时间偏移；
- 可选清理 ASS / HTML 样式标签；
- 批量转换，全部在本机完成。
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.transcoder import unique_path

logger = setup_logger("subtitle_convert")

SUBTITLE_EXTS = {".srt", ".vtt", ".lrc", ".ass", ".ssa"}

SUBTITLE_TARGETS = [
    ("SRT（通用字幕）", ".srt"),
    ("WebVTT（网页字幕）", ".vtt"),
    ("LRC（歌词）", ".lrc"),
    ("ASS（带样式）", ".ass"),
]

SUBTITLE_ENCODINGS = [
    ("自动检测", "auto"),
    ("UTF-8", "utf-8"),
    ("GB18030 / GBK", "gb18030"),
    ("Big5", "big5"),
    ("Shift_JIS", "shift_jis"),
    ("EUC-KR", "euc_kr"),
    ("Windows-1252", "cp1252"),
    ("UTF-16", "utf-16"),
]


@dataclass
class SubtitleCue:
    start_ms: int
    end_ms: int
    text: str


@dataclass
class SubtitleConvertResult:
    path: Path
    source_encoding: str
    target_format: str
    cues: int
    duration_ms: int


def _score_text(text: str) -> int:
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    kana = sum(1 for ch in text if "぀" <= ch <= "ヿ")
    hangul = sum(1 for ch in text if "가" <= ch <= "힯")
    replacements = text.count("�")
    return cjk * 3 + kana * 2 + hangul * 2 - replacements * 10


def decode_subtitle(data: bytes, encoding: str = "auto") -> Tuple[str, str]:
    """解码字幕文件，返回 (文本, 实际编码)。"""
    if encoding and encoding != "auto":
        try:
            return data.decode(encoding), encoding
        except (LookupError, UnicodeDecodeError):
            pass

    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"

    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    best_text = ""
    best_encoding = "cp1252"
    best_score = -10**9
    for enc in ("gb18030", "big5", "shift_jis", "euc_kr", "cp1252"):
        try:
            text = data.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
        score = _score_text(text)
        if score > best_score:
            best_score = score
            best_text = text
            best_encoding = enc
    return best_text, best_encoding


def _parse_time(value: str) -> int:
    value = value.strip().replace(",", ".")
    match = re.match(
        r"(?:(\d+):)?(\d{1,2}):(\d{1,2})(?:\.(\d{1,3}))?", value
    )
    if not match:
        raise ValueError(f"无法解析时间：{value}")
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    frac = match.group(4) or "0"
    millis = int(frac.ljust(3, "0")[:3])
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def _parse_srt(text: str) -> List[SubtitleCue]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cues: List[SubtitleCue] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        time_index = next(
            (i for i, line in enumerate(lines) if "-->" in line), None
        )
        if time_index is None:
            continue
        left, right = lines[time_index].split("-->", 1)
        end_token = right.strip().split()[0] if right.strip() else ""
        body = "\n".join(lines[time_index + 1:]).strip()
        if not body:
            continue
        try:
            cues.append(
                SubtitleCue(_parse_time(left), _parse_time(end_token), body)
            )
        except ValueError:
            continue
    return cues


def _parse_vtt(text: str) -> List[SubtitleCue]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cues: List[SubtitleCue] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        if not lines:
            continue
        first = lines[0].strip().upper()
        if first.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        time_index = next(
            (i for i, line in enumerate(lines) if "-->" in line), None
        )
        if time_index is None:
            continue
        left, right = lines[time_index].split("-->", 1)
        end_token = right.strip().split()[0] if right.strip() else ""
        body = "\n".join(lines[time_index + 1:]).strip()
        if not body:
            continue
        try:
            cues.append(
                SubtitleCue(_parse_time(left), _parse_time(end_token), body)
            )
        except ValueError:
            continue
    return cues


def _parse_ass(text: str) -> List[SubtitleCue]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    events = re.search(r"\[Events\](.*)", text, re.IGNORECASE | re.DOTALL)
    if not events:
        return []
    lines = events.group(1).splitlines()
    fields: List[str] = []
    for line in lines:
        if line.lower().startswith("format:"):
            fields = [part.strip().lower() for part in line.split(":", 1)[1].split(",")]
            break
    if not fields:
        fields = ["layer", "start", "end", "style", "name",
                  "marginl", "marginr", "marginv", "effect", "text"]
    try:
        start_idx = fields.index("start")
        end_idx = fields.index("end")
        text_idx = fields.index("text")
    except ValueError:
        return []

    cues: List[SubtitleCue] = []
    for line in lines:
        if not line.lower().startswith("dialogue:"):
            continue
        parts = line.split(",", len(fields) - 1)
        if len(parts) <= max(start_idx, end_idx, text_idx):
            continue
        body = parts[text_idx].strip()
        body = body.replace("\\N", "\n").replace("\\n", "\n")
        if not body:
            continue
        try:
            cues.append(
                SubtitleCue(
                    _parse_time(parts[start_idx]),
                    _parse_time(parts[end_idx]),
                    body,
                )
            )
        except ValueError:
            continue
    return cues


def _parse_lrc(text: str) -> List[SubtitleCue]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw: List[SubtitleCue] = []
    for line in text.splitlines():
        tags = re.findall(
            r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]", line
        )
        if not tags:
            continue
        body = re.sub(r"\[[^\]]*\]", "", line).strip()
        if not body:
            continue
        for minutes, seconds, frac in tags:
            frac = frac or "0"
            millis = int(frac.ljust(3, "0")[:3])
            start = (int(minutes) * 60 + int(seconds)) * 1000 + millis
            raw.append(SubtitleCue(start, start + 3000, body))
    raw.sort(key=lambda cue: cue.start_ms)
    for index, cue in enumerate(raw):
        if index + 1 < len(raw):
            next_start = raw[index + 1].start_ms
            if next_start > cue.start_ms:
                cue.end_ms = next_start
        if cue.end_ms <= cue.start_ms:
            cue.end_ms = cue.start_ms + 1000
    return raw


def parse_subtitle(
    path: str, encoding: str = "auto"
) -> Tuple[List[SubtitleCue], str, str]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    text, used_encoding = decode_subtitle(p.read_bytes(), encoding)
    suffix = p.suffix.lower()
    if suffix == ".srt":
        cues = _parse_srt(text)
    elif suffix == ".vtt":
        cues = _parse_vtt(text)
    elif suffix in (".ass", ".ssa"):
        cues = _parse_ass(text)
    elif suffix == ".lrc":
        cues = _parse_lrc(text)
    else:
        raise ValueError(f"不支持的字幕格式：{suffix}")
    if not cues:
        raise RuntimeError("没有解析到字幕内容，请检查文件格式或编码")
    return cues, used_encoding, suffix.lstrip(".")


def _clean_text(text: str) -> str:
    text = re.sub(r"\{\\[^}]*\}", "", text)
    text = re.sub(
        r"</?(?:i|b|u|font|c|v|ruby|rt|span)[^>]*>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip()


def _apply_offset(cues: List[SubtitleCue], offset_ms: int) -> List[SubtitleCue]:
    result: List[SubtitleCue] = []
    for cue in cues:
        start = max(0, cue.start_ms + offset_ms)
        end = cue.end_ms + offset_ms
        if end <= 0:
            continue
        if end <= start:
            end = start + 500
        result.append(SubtitleCue(start, end, cue.text))
    return result


def _fmt_srt(ms: int) -> str:
    hours, rem = divmod(max(0, ms), 3600000)
    minutes, rem = divmod(rem, 60000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _fmt_vtt(ms: int) -> str:
    return _fmt_srt(ms).replace(",", ".")


def _fmt_ass(ms: int) -> str:
    hours, rem = divmod(max(0, ms), 3600000)
    minutes, rem = divmod(rem, 60000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}.{millis // 10:02d}"


def _fmt_lrc(ms: int) -> str:
    total_minutes, rem = divmod(max(0, ms), 60000)
    seconds, millis = divmod(rem, 1000)
    return f"[{total_minutes:02d}:{seconds:02d}.{millis // 10:02d}]"


def _write_srt(cues: List[SubtitleCue]) -> str:
    blocks = []
    for index, cue in enumerate(cues, 1):
        blocks.append(
            f"{index}\n{_fmt_srt(cue.start_ms)} --> {_fmt_srt(cue.end_ms)}\n"
            f"{cue.text}\n"
        )
    return "\n".join(blocks)


def _write_vtt(cues: List[SubtitleCue]) -> str:
    blocks = ["WEBVTT\n"]
    for cue in cues:
        blocks.append(
            f"{_fmt_vtt(cue.start_ms)} --> {_fmt_vtt(cue.end_ms)}\n"
            f"{cue.text}\n"
        )
    return "\n".join(blocks)


def _write_lrc(cues: List[SubtitleCue]) -> str:
    lines = []
    for cue in cues:
        text = cue.text.replace("\n", " / ").strip()
        if text:
            lines.append(f"{_fmt_lrc(cue.start_ms)}{text}")
    return "\n".join(lines) + "\n"


def _write_ass(cues: List[SubtitleCue]) -> str:
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1920\n"
        "PlayResY: 1080\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,"
        "&H00000000,-1,0,0,0,100,100,0,0,1,2,0,2,10,10,20,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text\n"
    )
    lines = []
    for cue in cues:
        text = cue.text.replace("\n", "\\N")
        lines.append(
            f"Dialogue: 0,{_fmt_ass(cue.start_ms)},{_fmt_ass(cue.end_ms)},"
            f"Default,,0,0,0,,{text}\n"
        )
    return header + "".join(lines)


def convert_subtitle(
    src: str,
    dst: str,
    target_ext: str,
    offset_ms: int = 0,
    clean_styles: bool = True,
    encoding: str = "auto",
) -> SubtitleConvertResult:
    cues, used_encoding, _ = parse_subtitle(src, encoding)
    cues = _apply_offset(cues, int(offset_ms))
    if not cues:
        raise RuntimeError("时间偏移后没有剩余字幕")
    if clean_styles:
        for cue in cues:
            cue.text = _clean_text(cue.text)
    cues = [cue for cue in cues if cue.text]
    if not cues:
        raise RuntimeError("清理样式后没有剩余字幕")

    target_ext = target_ext.lower()
    if not target_ext.startswith("."):
        target_ext = "." + target_ext
    if target_ext == ".srt":
        content = _write_srt(cues)
    elif target_ext == ".vtt":
        content = _write_vtt(cues)
    elif target_ext == ".lrc":
        content = _write_lrc(cues)
    elif target_ext in (".ass", ".ssa"):
        content = _write_ass(cues)
    else:
        raise ValueError(f"不支持的输出格式：{target_ext}")

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dst_path.with_name(dst_path.name + ".vctmp")
    try:
        temp_path.write_text(content, encoding="utf-8")
        temp_path.replace(dst_path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass

    duration = max(cue.end_ms for cue in cues) - min(cue.start_ms for cue in cues)
    logger.info(
        "字幕转换 %s → %s（%s，%d 条）",
        Path(src).name, dst_path.name, used_encoding, len(cues),
    )
    return SubtitleConvertResult(
        path=dst_path,
        source_encoding=used_encoding,
        target_format=target_ext.lstrip("."),
        cues=len(cues),
        duration_ms=max(0, duration),
    )


def suggested_output(src: str, target_ext: str, out_dir: str = "") -> Path:
    stem = Path(src).stem
    directory = Path(out_dir) if out_dir else Path(src).parent
    if not target_ext.startswith("."):
        target_ext = "." + target_ext
    return unique_path(directory / f"{stem}{target_ext}")
