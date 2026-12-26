"""去气口（静音剪辑）：分析音频能量、找静音区间、剪成新视频或导出切点。

算法思路参考 Premiere「Silence Remover」类插件：
- 按固定采样窗口（默认 50ms）计算所选声道的 RMS 音量；
- 低于噪声阈值（百分比 × 满幅）且持续时间达到最短静音的窗口段记为静音区间；
- 静音区间首尾可按前后偏移收缩，最后一段若距结尾不足 1 秒则忽略；
- 切视频时把静音区间去掉，只保留有声段并重新拼接。
"""

import json
import math
import os
import re
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("silence_cutter")

# 分析用的单声道采样率：16kHz 足够区分人声/静音，且解码和计算都快
ANALYSIS_SAMPLE_RATE = 16000


@dataclass
class SilenceAnalysis:
    """一次音频能量分析的结果。"""

    path: str
    duration_ms: int
    sampling_ms: int
    sample_rate: int = ANALYSIS_SAMPLE_RATE
    audio_track_index: int = 0
    channel_index: int = 0
    rms: List[float] = field(default_factory=list)
    peak: float = 0.0
    peaks: List[float] = field(default_factory=list)
    peak_bucket_ms: int = 10

    @property
    def window_count(self) -> int:
        return len(self.rms)


@dataclass
class AudioStreamBrief:
    ordinal: int
    channels: int
    label: str


# ---------------------------------------------------------------------------
# 音频能量分析
# ---------------------------------------------------------------------------


def _ffmpeg() -> str:
    from videocaptioner.core.utils.transcoder import _ffmpeg as tc_ffmpeg

    return tc_ffmpeg()


def _rms_bytes(chunk: bytes) -> float:
    """计算一小段 16bit 小端 PCM 的 RMS（0~1）。"""
    if not chunk:
        return 0.0
    try:
        import audioop  # type: ignore

        return audioop.rms(chunk, 2) / 32768.0
    except Exception:
        pass
    # 没有 audioop 时的纯 Python 兜底
    import array
    import sys

    samples = array.array("h")
    samples.frombytes(chunk)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    return math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768.0


def _peak_bytes(chunk: bytes) -> float:
    """计算一小段 16bit 小端 PCM 的峰值（0~1）。"""
    if not chunk:
        return 0.0
    try:
        import audioop  # type: ignore

        return min(1.0, audioop.max(chunk, 2) / 32768.0)
    except Exception:
        pass
    import array
    import sys

    samples = array.array("h")
    samples.frombytes(chunk)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    return min(1.0, max(abs(x) for x in samples) / 32768.0)


def analyze_audio_rms(
    media_path: str,
    sampling_ms: int = 50,
    audio_track_index: int = 0,
    channel_index: int = 0,
    duration_ms: int = 0,
    channel_count: int = 0,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> SilenceAnalysis:
    """解码所选音轨/声道的音频并按窗口计算 RMS。"""
    sampling_ms = max(10, int(sampling_ms))
    path = str(media_path)
    if not Path(path).is_file():
        raise FileNotFoundError(f"文件不存在：{path}")

    channels = max(1, int(channel_count or 1))
    channel_index = max(0, min(int(channel_index or 0), channels - 1))
    audio_track_index = max(0, int(audio_track_index or 0))

    rate = ANALYSIS_SAMPLE_RATE
    window_samples = max(1, int(round(rate * sampling_ms / 1000)))
    window_bytes = window_samples * 2
    peak_bucket_ms = 10
    peak_bucket_bytes = max(
        2, int(round(rate * peak_bucket_ms / 1000)) * 2
    )

    cmd = [
        _ffmpeg(), "-hide_banner", "-v", "error", "-nostdin",
        "-i", path,
        "-vn", "-sn", "-dn",
        "-map", f"0:a:{audio_track_index}",
    ]
    if channels > 1:
        cmd += ["-af", f"pan=mono|c0=c{channel_index}"]
    cmd += [
        "-ac", "1", "-ar", str(rate),
        "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    logger.debug("silence analyze ffmpeg: %s", " ".join(cmd))

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    err_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=err_file,
        creationflags=creationflags,
    )

    total_bytes = int(max(0, duration_ms) / 1000 * rate * 2)
    rms_values: List[float] = []
    peak_values: List[float] = []
    peak = 0.0
    buffer = bytearray()
    peak_buffer = bytearray()
    processed = 0
    last_pct = -1
    started = time.monotonic()
    try:
        while True:
            if cancel_token is not None and cancel_token.cancelled:
                proc.kill()
                proc.wait(timeout=10)
                raise CancelledError("任务已取消")
            chunk = proc.stdout.read(262144) if proc.stdout else b""
            if not chunk:
                break
            buffer.extend(chunk)
            peak_buffer.extend(chunk)
            peak_offset = 0
            peak_len = len(peak_buffer)
            while peak_len - peak_offset >= peak_bucket_bytes:
                peak_window = bytes(
                    peak_buffer[
                        peak_offset:peak_offset + peak_bucket_bytes
                    ]
                )
                pv = _peak_bytes(peak_window)
                peak_values.append(pv)
                if pv > peak:
                    peak = pv
                peak_offset += peak_bucket_bytes
            if peak_offset:
                del peak_buffer[:peak_offset]
            offset = 0
            buffer_len = len(buffer)
            while buffer_len - offset >= window_bytes:
                window = bytes(buffer[offset:offset + window_bytes])
                value = _rms_bytes(window)
                rms_values.append(value)
                if value > peak:
                    peak = value
                offset += window_bytes
            if offset:
                del buffer[:offset]
            processed += len(chunk)
            if progress and total_bytes > 0:
                pct = min(99, int(processed / total_bytes * 100))
                if pct != last_pct:
                    last_pct = pct
                    progress(pct, "正在分析音频能量…")
        if buffer:
            # 最后不足一个窗口的尾巴也算一个窗口
            value = _rms_bytes(bytes(buffer))
            rms_values.append(value)
            peak = max(peak, value)
        if peak_buffer:
            pv = _peak_bytes(bytes(peak_buffer))
            peak_values.append(pv)
            peak = max(peak, pv)
        returncode = proc.wait()
        if returncode != 0:
            err_file.seek(0)
            detail = err_file.read().decode("utf-8", "replace").strip()
            raise RuntimeError(detail[:300] or f"音频分析失败（ffmpeg 返回码 {returncode}）")
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            err_file.close()
        except Exception:
            pass

    if not rms_values:
        raise RuntimeError("没有读到音频数据，请确认所选音轨存在")
    actual_duration = int(max(0, duration_ms) or len(rms_values) * sampling_ms)
    if progress:
        progress(100, "分析完成")
    logger.debug(
        "silence analyze done: %d windows, %.1fs, peak=%.3f",
        len(rms_values), time.monotonic() - started, peak,
    )
    return SilenceAnalysis(
        path=path,
        duration_ms=actual_duration,
        sampling_ms=sampling_ms,
        sample_rate=rate,
        audio_track_index=audio_track_index,
        channel_index=channel_index,
        rms=rms_values,
        peak=peak,
        peaks=peak_values,
        peak_bucket_ms=peak_bucket_ms,
    )


# ---------------------------------------------------------------------------
# 静音检测（对齐原插件参数与语义）
# ---------------------------------------------------------------------------


def _pair_gaps(flat: Sequence[int]) -> List[Tuple[int, int]]:
    return [
        (int(flat[i]), int(flat[i + 1]))
        for i in range(0, len(flat) - 1, 2)
    ]


def detect_silence_gaps(
    analysis: SilenceAnalysis,
    noise_percent: float = 1.0,
    min_silence_ms: int = 1000,
    offset_in_ms: int = 0,
    offset_out_ms: int = 0,
    drop_tail_sec: float = 1.0,
) -> List[Tuple[int, int]]:
    """按能量阈值找静音区间，返回 [(start_ms, end_ms), ...]。"""
    sampling = max(1, int(analysis.sampling_ms))
    rms = analysis.rms
    if not rms:
        return []
    duration = max(int(analysis.duration_ms or 0), len(rms) * sampling)
    threshold = max(0.0, min(1.0, float(noise_percent) / 100.0))

    gaps: List[Tuple[int, int]] = []
    n = len(rms)
    i = 0
    while i < n:
        if rms[i] < threshold:
            g = i
            while g < n and rms[g] < threshold:
                g += 1
            if min(g * sampling, duration) - i * sampling >= min_silence_ms:
                start = (i + offset_in_ms / sampling) * sampling
                end = (g - offset_out_ms / sampling) * sampling
                start = max(0.0, min(float(duration), start))
                end = max(0.0, min(float(duration), end))
                if end > start + 1:
                    start_i, end_i = int(round(start)), int(round(end))
                    if gaps and start_i <= gaps[-1][1]:
                        # 与上一段静音重叠：合并成一段，避免重复裁剪
                        start_i = max(gaps[-1][0], min(start_i, gaps[-1][1]))
                        gaps[-1] = (gaps[-1][0], max(gaps[-1][1], end_i))
                    else:
                        gaps.append((start_i, end_i))
                i = min(n, g + 5)
                continue
            i = g
            continue
        i += 1

    # 结尾不足 drop_tail_sec 秒的静音段直接忽略
    if gaps and drop_tail_sec > 0:
        if duration - gaps[-1][1] < int(drop_tail_sec * 1000):
            gaps.pop()
    return gaps


def effective_silence_gaps(analysis: SilenceAnalysis, params: dict, preserved=()):
    """在原时间轴上排除用户保留的停顿，供波形和后台剪辑共用。"""
    gaps = detect_silence_gaps(
        analysis,
        noise_percent=float(params.get("noise_percent", 1.0)),
        min_silence_ms=int(params.get("min_silence_ms", 1000)),
        offset_in_ms=int(params.get("offset_in_ms", 0)),
        offset_out_ms=int(params.get("offset_out_ms", 0)),
    )
    excluded = set(preserved)
    return [gap for gap in gaps if gap not in excluded]


def review_points(gaps: Sequence[Tuple[int, int]], keeps: Sequence[Tuple[int, int]]) -> List[int]:
    """按源区间顺序映射到成片时间轴；首尾裁剪和过滤掉的极短片段也不能错位。"""
    points = []
    elapsed = index = 0
    for start, _ in gaps:
        while index < len(keeps) and keeps[index][1] <= start:
            left, right = keeps[index]
            elapsed += right - left
            index += 1
        points.append(elapsed)
    return points


def keep_segments(
    duration_ms: int, gaps: Sequence[Tuple[int, int]], min_len_ms: int = 20
) -> List[Tuple[int, int]]:
    """把静音区间取补集，得到要保留的有声段。"""
    duration = max(0, int(duration_ms))
    keeps: List[Tuple[int, int]] = []
    cursor = 0
    for start, end in sorted(gaps):
        start = max(0, min(duration, int(start)))
        end = max(0, min(duration, int(end)))
        if start > cursor:
            keeps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        keeps.append((cursor, duration))
    return [(a, b) for a, b in keeps if b - a >= min_len_ms]


# ---------------------------------------------------------------------------
# 剪成新视频
# ---------------------------------------------------------------------------


def cut_video_by_segments(
    src: str,
    dst: str,
    keeps: Sequence[Tuple[int, int]],
    info=None,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> Path:
    """用 ffmpeg 按保留段重编码并拼接视频，返回最终路径。"""
    from videocaptioner.core.utils.transcoder import (
        _finalize_output,
        _run_ffmpeg,
        _safe_unlink,
        _temp_with_suffix,
        probe_media,
    )

    segments = [
        (int(a), int(b)) for a, b in keeps if int(b) > int(a) + 5
    ]
    if not segments:
        raise RuntimeError("没有可保留的有声片段，无法剪辑")

    info = info or probe_media(src)
    if not info.video_streams:
        raise RuntimeError("这个文件里没有视频轨，无法剪成新视频")
    audio_streams = info.audio_streams

    duration_ms = max(int(info.duration_ms or 0), int(segments[-1][1]))
    # 边界不能超过实际媒体时长，否则 trim/atrim 会报错或尾帧异常
    if duration_ms:
        segments = [
            (a, min(b, duration_ms)) for a, b in segments if a < duration_ms
        ]
        segments = [(a, b) for a, b in segments if b > a + 5]
    if not segments:
        raise RuntimeError("没有可保留的有声片段，无法剪辑")

    count = len(segments)
    filter_lines: List[str] = []
    v_labels: List[str] = []
    for idx, (start, end) in enumerate(segments):
        s_sec, e_sec = start / 1000.0, end / 1000.0
        filter_lines.append(
            f"[0:v:0]trim=start={s_sec:.6f}:end={e_sec:.6f},"
            f"setpts=PTS-STARTPTS[v{idx}]"
        )
        v_labels.append(f"[v{idx}]")
    filter_lines.append(
        f"{''.join(v_labels)}concat=n={count}:v=1:a=0[vout]"
    )

    a_labels_all: List[List[str]] = []
    for a_idx, stream in enumerate(audio_streams):
        labels: List[str] = []
        for idx, (start, end) in enumerate(segments):
            s_sec, e_sec = start / 1000.0, end / 1000.0
            filter_lines.append(
                f"[0:a:{stream.ordinal}]atrim=start={s_sec:.6f}:end={e_sec:.6f},"
                f"asetpts=PTS-STARTPTS[a{a_idx}_{idx}]"
            )
            labels.append(f"[a{a_idx}_{idx}]")
        filter_lines.append(
            f"{''.join(labels)}concat=n={count}:v=0:a=1[aout{a_idx}]"
        )
        a_labels_all.append(labels)

    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    temp_out = _temp_with_suffix(dst_path, ".mp4")
    script_fd, script_path = tempfile.mkstemp(
        prefix="vc_silence_", suffix=".txt"
    )
    os.close(script_fd)
    try:
        Path(script_path).write_text(";\n".join(filter_lines), encoding="utf-8")
        args = [
            "-i", str(src),
            "-filter_complex_script", script_path,
            "-map", "[vout]",
        ]
        for a_idx in range(len(audio_streams)):
            args += ["-map", f"[aout{a_idx}]"]
        args += [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            "-map_metadata", "0",
        ]
        for a_idx, stream in enumerate(audio_streams):
            if stream.language:
                args += [
                    f"-metadata:s:a:{a_idx}", f"language={stream.language}"
                ]
        args.append(str(temp_out))

        out_duration_ms = sum(b - a for a, b in segments)
        _run_ffmpeg(args, out_duration_ms, progress, cancel_token)
        if not temp_out.is_file() or temp_out.stat().st_size <= 0:
            raise RuntimeError("ffmpeg 没有生成有效的输出文件")
        return _finalize_output(temp_out, dst_path)
    except Exception:
        _safe_unlink(temp_out)
        raise
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 音频去气口：按保留段重编码拼接音频
# ---------------------------------------------------------------------------

AUDIO_CUT_ENCODE_ARGS: Dict[str, List[str]] = {
    ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
    ".m4a": ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"],
    ".aac": ["-c:a", "aac", "-b:a", "192k"],
    ".wav": ["-c:a", "pcm_s16le"],
    ".flac": ["-c:a", "flac"],
    ".ogg": ["-c:a", "libvorbis", "-q:a", "5"],
    ".opus": ["-c:a", "libopus", "-b:a", "128k"],
    ".wma": ["-c:a", "wmav2", "-b:a", "192k"],
    ".ac3": ["-c:a", "ac3", "-b:a", "192k"],
    ".aiff": ["-c:a", "pcm_s16be"],
    ".mka": ["-c:a", "flac"],
}


def cut_audio_output_ext(src: str) -> str:
    """去气口输出音频扩展名：尽量沿用原格式，无编码器的格式回退 m4a。"""
    ext = Path(src).suffix.lower()
    return ext if ext in AUDIO_CUT_ENCODE_ARGS else ".m4a"


def build_cut_analysis(
    analysis: SilenceAnalysis, keeps: Sequence[Tuple[int, int]]
) -> SilenceAnalysis:
    """根据保留段拼接原分析结果，生成切分后音频的波形预览数据。"""
    duration = 0
    peaks: List[float] = []
    rms: List[float] = []
    src_peaks = list(analysis.peaks or [])
    src_rms = list(analysis.rms or [])
    bucket = max(1, int(analysis.peak_bucket_ms or 10))
    sampling = max(1, int(analysis.sampling_ms or 50))

    def slice_values(values, unit_ms, start_ms, end_ms):
        if not values:
            return []
        i0 = max(0, int(round(start_ms / unit_ms)))
        i1 = max(i0 + 1, int(round(end_ms / unit_ms)))
        if i0 >= len(values):
            return []
        i1 = min(len(values), i1)
        return list(values[i0:i1])

    for start, end in keeps:
        start, end = int(start), int(end)
        if end <= start:
            continue
        duration += end - start
        if src_peaks:
            peaks.extend(slice_values(src_peaks, bucket, start, end))
        if src_rms:
            rms.extend(slice_values(src_rms, sampling, start, end))
    if not peaks and rms:
        peaks = list(rms)
        bucket = sampling
    return SilenceAnalysis(
        path=analysis.path,
        duration_ms=duration,
        sampling_ms=sampling,
        sample_rate=analysis.sample_rate,
        audio_track_index=analysis.audio_track_index,
        channel_index=analysis.channel_index,
        rms=rms,
        peak=max(peaks) if peaks else float(analysis.peak or 0.0),
        peaks=peaks,
        peak_bucket_ms=bucket,
    )


def cut_audio_by_segments(
    src: str,
    dst: str,
    keeps: Sequence[Tuple[int, int]],
    info=None,
    audio_ordinal: int = 0,
    progress: Optional[Callable[[int, str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> Path:
    """按保留段重编码并拼接音频，输出为 dst 指定的音频格式。"""
    from videocaptioner.core.utils.transcoder import (
        _finalize_output,
        _run_ffmpeg,
        _safe_unlink,
        _temp_with_suffix,
        probe_media,
    )

    segments = [(int(a), int(b)) for a, b in keeps if int(b) > int(a) + 5]
    if not segments:
        raise RuntimeError("没有可保留的有声片段，无法切分")

    info = info or probe_media(src)
    audio_streams = info.audio_streams
    if not audio_streams:
        raise RuntimeError("这个文件里没有音频轨")
    valid_ordinals = {int(s.ordinal) for s in audio_streams}
    ordinal = int(audio_ordinal)
    if ordinal not in valid_ordinals:
        ordinal = int(audio_streams[0].ordinal)

    duration_ms = max(int(info.duration_ms or 0), int(segments[-1][1]))
    if duration_ms:
        segments = [
            (a, min(b, duration_ms)) for a, b in segments if a < duration_ms
        ]
        segments = [(a, b) for a, b in segments if b > a + 5]
    if not segments:
        raise RuntimeError("没有可保留的有声片段，无法切分")

    dst_path = Path(dst)
    ext = dst_path.suffix.lower()
    if ext not in AUDIO_CUT_ENCODE_ARGS:
        raise ValueError(f"不支持的音频输出格式：{ext}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    filter_lines: List[str] = []
    labels: List[str] = []
    for idx, (start, end) in enumerate(segments):
        s_sec, e_sec = start / 1000.0, end / 1000.0
        filter_lines.append(
            f"[0:a:{ordinal}]atrim=start={s_sec:.6f}:end={e_sec:.6f},"
            f"asetpts=PTS-STARTPTS[a{idx}]"
        )
        labels.append(f"[a{idx}]")
    filter_lines.append(
        f"{''.join(labels)}concat=n={len(segments)}:v=0:a=1[aout]"
    )

    temp_out = _temp_with_suffix(dst_path, ext)
    script_fd, script_path = tempfile.mkstemp(
        prefix="vc_silence_audio_", suffix=".txt"
    )
    os.close(script_fd)
    try:
        Path(script_path).write_text(
            ";\n".join(filter_lines), encoding="utf-8"
        )
        args = [
            "-i", str(src),
            "-filter_complex_script", script_path,
            "-map", "[aout]",
            "-vn", "-sn", "-dn",
            *AUDIO_CUT_ENCODE_ARGS[ext],
            "-map_metadata", "0",
            str(temp_out),
        ]
        out_duration_ms = sum(b - a for a, b in segments)
        _run_ffmpeg(args, out_duration_ms, progress, cancel_token)
        if not temp_out.is_file() or temp_out.stat().st_size <= 0:
            raise RuntimeError("ffmpeg 没有生成有效的输出音频")
        return _finalize_output(temp_out, dst_path)
    except Exception:
        _safe_unlink(temp_out)
        raise
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 字幕时间轴重映射
# ---------------------------------------------------------------------------


def remap_subtitles_file(
    src_sub: str, dst_sub: str, keeps: Sequence[Tuple[int, int]]
) -> Path:
    """按保留段把字幕时间轴压缩到切分后的新时间线上。

    支持 SRT / VTT / ASS / SSA；ASS/SSA 保留原有样式与其余事件字段。
    """
    from videocaptioner.core.subtitle.subtitle_convert import (
        SubtitleCue,
        _fmt_ass,
        _parse_time,
        _write_ass,
        _write_srt,
        _write_vtt,
        decode_subtitle,
        parse_subtitle,
    )

    src_path = Path(src_sub)
    if not src_path.is_file():
        raise FileNotFoundError(f"字幕文件不存在：{src_sub}")
    suffix = src_path.suffix.lower()

    mapped: List[Tuple[int, int, int]] = []
    offset = 0
    for start, end in keeps:
        mapped.append((int(start), int(end), offset))
        offset += max(0, int(end) - int(start))

    def map_range(start_ms: int, end_ms: int):
        new_start = None
        new_end = None
        for k_start, k_end, new_offset in mapped:
            if end_ms <= k_start or start_ms >= k_end:
                continue
            a = max(start_ms, k_start)
            b = min(end_ms, k_end)
            if b <= a:
                continue
            mapped_a = new_offset + (a - k_start)
            mapped_b = new_offset + (b - k_start)
            if new_start is None:
                new_start = mapped_a
            new_end = mapped_b
        if new_start is None or new_end is None:
            return None
        if new_end <= new_start:
            new_end = new_start + 1
        return int(new_start), int(new_end)

    out = Path(dst_sub)
    out.parent.mkdir(parents=True, exist_ok=True)

    if suffix in (".ass", ".ssa"):
        raw = src_path.read_bytes()
        text, _ = decode_subtitle(raw, "auto")
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        events = re.search(r"\[Events\]", normalized, re.IGNORECASE)
        if events:
            prefix = normalized[:events.end()]
            rest = normalized[events.end():]
            fields: List[str] = []
            out_lines: List[str] = []
            for line in rest.split("\n"):
                stripped = line.strip()
                if stripped.lower().startswith("format:") and not fields:
                    fields = [
                        part.strip().lower()
                        for part in stripped.split(":", 1)[1].split(",")
                    ]
                    out_lines.append(line)
                    continue
                if stripped.lower().startswith("dialogue:"):
                    if not fields:
                        fields = [
                            "layer", "start", "end", "style", "name",
                            "marginl", "marginr", "marginv", "effect", "text",
                        ]
                    try:
                        parts = line.split(",", len(fields) - 1)
                        si = fields.index("start")
                        ei = fields.index("end")
                        start_ms = _parse_time(parts[si])
                        end_ms = _parse_time(parts[ei])
                    except (ValueError, IndexError):
                        out_lines.append(line)
                        continue
                    rng = map_range(start_ms, end_ms)
                    if rng is None:
                        continue
                    parts[si] = _fmt_ass(rng[0])
                    parts[ei] = _fmt_ass(rng[1])
                    out_lines.append(",".join(parts))
                else:
                    out_lines.append(line)
            content = prefix + "\n".join(out_lines)
            temp = out.with_name(out.name + ".vctmp")
            try:
                temp.write_text(content, encoding="utf-8")
                temp.replace(out)
            finally:
                temp.unlink(missing_ok=True)
            return out

    cues, _, _ = parse_subtitle(str(src_path), "auto")
    new_cues: List[SubtitleCue] = []
    for cue in cues:
        rng = map_range(cue.start_ms, cue.end_ms)
        if rng is None:
            continue
        new_cues.append(SubtitleCue(rng[0], rng[1], cue.text))
    if suffix == ".vtt":
        content = _write_vtt(new_cues)
    elif suffix in (".ass", ".ssa"):
        content = _write_ass(new_cues)
    else:
        content = _write_srt(new_cues)
    temp = out.with_name(out.name + ".vctmp")
    try:
        temp.write_text(content, encoding="utf-8")
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)
    return out


# ---------------------------------------------------------------------------
# 切点导出：JSON / TXT / EDL / FCP7 XML
# ---------------------------------------------------------------------------


def _frames(ms: int, fps: float) -> int:
    return max(0, int(round(ms / 1000.0 * fps)))


def _timecode(ms: int, fps: float) -> str:
    fps = fps if fps and fps > 0 else 25.0
    nominal = max(1, int(round(fps)))
    total = _frames(ms, fps)
    frames = total % nominal
    secs = total // nominal
    s = secs % 60
    m = (secs // 60) % 60
    h = secs // 3600
    return f"{h:02d}:{m:02d}:{s:02d}:{frames:02d}"


def _clock(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"
    return f"{m:02d}:{s:02d}.{milli:03d}"


def export_cut_points(
    src: str,
    out_dir: str,
    stem: str,
    duration_ms: int,
    gaps: Sequence[Tuple[int, int]],
    keeps: Sequence[Tuple[int, int]],
    params: Dict,
    info=None,
    fmt: str = "json",
) -> List[Path]:
    """导出切点文件。

    fmt:
    - "json": 写 .json + 人类可读 .txt
    - "edl": CMX3600 EDL
    - "xml": FCP7 XML（xmeml，Premiere / DaVinci Resolve 可导入）
    """
    from videocaptioner.core.utils.video_utils import get_video_fps

    folder = Path(out_dir or Path(src).parent)
    folder.mkdir(parents=True, exist_ok=True)
    stem = stem or Path(src).stem
    fps = get_video_fps(src, 25.0) if info is None or info.video_streams else 25.0
    width = info.video_streams[0].width if info and info.video_streams else 0
    height = info.video_streams[0].height if info and info.video_streams else 0
    saved: List[Path] = []

    if fmt == "json":
        payload = {
            "source": str(Path(src).resolve()),
            "name": Path(src).name,
            "duration_ms": int(duration_ms),
            "fps": fps,
            "params": dict(params),
            "gaps": [
                {"start_ms": s, "end_ms": e, "start": _clock(s), "end": _clock(e),
                 "duration_ms": e - s}
                for s, e in gaps
            ],
            "keeps": [
                {"start_ms": s, "end_ms": e, "start": _clock(s), "end": _clock(e),
                 "duration_ms": e - s}
                for s, e in keeps
            ],
            "output_duration_ms": int(sum(e - s for s, e in keeps)),
        }
        json_path = folder / f"{stem}_切点.json"
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        saved.append(json_path)

        lines = [
            f"源文件：{Path(src).name}",
            f"原时长：{_clock(duration_ms)}（{duration_ms} ms）  帧率：{fps:g}",
            f"参数：{json.dumps(params, ensure_ascii=False)}",
            "",
            f"静音区间（{len(gaps)} 段，共 {sum(e - s for s, e in gaps)} ms）：",
        ]
        for idx, (s, e) in enumerate(gaps, 1):
            lines.append(
                f"  {idx:03d}. {_clock(s)} → {_clock(e)}  ({s} → {e} ms, {e - s} ms)"
            )
        lines += [
            "",
            f"保留段（{len(keeps)} 段，共 {sum(e - s for s, e in keeps)} ms）：",
        ]
        for idx, (s, e) in enumerate(keeps, 1):
            lines.append(
                f"  {idx:03d}. {_clock(s)} → {_clock(e)}  ({s} → {e} ms, {e - s} ms)"
            )
        txt_path = folder / f"{stem}_切点.txt"
        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved.append(txt_path)
        return saved

    if fmt == "edl":
        title = stem.replace("\n", " ").strip() or "sequence"
        lines = [
            f"TITLE: {title}",
            "FCM: NON-DROP FRAME",
            "",
        ]
        event = 1
        rec_cursor = 0
        for start, end in keeps:
            rec_end = rec_cursor + (end - start)
            tc_in = _timecode(start, fps)
            tc_out = _timecode(end, fps)
            tc_rec_in = _timecode(rec_cursor, fps)
            tc_rec_out = _timecode(rec_end, fps)
            lines.append(
                f"{event:03d}  AX       V     C        "
                f"{tc_in} {tc_out} {tc_rec_in} {tc_rec_out}"
            )
            lines.append(f"* FROM CLIP NAME: {Path(src).name}")
            event += 1
            lines.append(
                f"{event:03d}  AX       A     C        "
                f"{tc_in} {tc_out} {tc_rec_in} {tc_rec_out}"
            )
            lines.append(f"* FROM CLIP NAME: {Path(src).name}")
            event += 1
            rec_cursor = rec_end
        edl_path = folder / f"{stem}_切点.edl"
        edl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved.append(edl_path)
        return saved

    if fmt == "xml":
        xml_path = folder / f"{stem}_切点.xml"
        xml_path.write_text(
            _build_fcp7_xml(src, stem, duration_ms, keeps, fps, width, height, info),
            encoding="utf-8",
        )
        saved.append(xml_path)
        return saved

    raise ValueError(f"未知的切点导出格式：{fmt}")


def _build_fcp7_xml(
    src: str,
    stem: str,
    duration_ms: int,
    keeps: Sequence[Tuple[int, int]],
    fps: float,
    width: int,
    height: int,
    info=None,
) -> str:
    """生成简化的 Final Cut Pro 7 XML（xmeml v4），PR / Resolve 可导入。"""
    nominal = max(1, int(round(fps or 25.0)))
    ntsc = abs((fps or 25.0) - nominal * 1000.0 / 1001.0) < 0.02
    ntsc_text = "TRUE" if ntsc else "FALSE"
    file_name = Path(src).name
    abs_path = Path(src).resolve().as_posix()
    if os.name == "nt":
        file_url = "file://localhost/" + quote(abs_path, safe="/:")
    else:
        file_url = "file://localhost" + quote(abs_path, safe="/:")
    total_frames = max(1, _frames(duration_ms, fps))
    if not width or not height:
        width, height = 1920, 1080
    channels = 2
    if info is not None and info.audio_streams:
        channels = max(1, min(2, info.audio_streams[0].channels or 2))

    def sub(parent, tag, text=None, **attrib):
        node = ET.SubElement(parent, tag, attrib)
        if text is not None:
            node.text = str(text)
        return node

    def add_rate(parent):
        rate = sub(parent, "rate")
        sub(rate, "timebase", nominal)
        sub(rate, "ntsc", ntsc_text)

    root = ET.Element("xmeml", {"version": "4"})
    seq = sub(root, "sequence", id="sequence-1")
    sub(seq, "uuid", f"vc-silence-{abs(hash((src, tuple(keeps)))) % 10**12}")
    sub(seq, "duration", total_frames)
    add_rate(seq)
    sub(seq, "name", stem)
    media = sub(seq, "media")

    video = sub(media, "video")
    vfmt = sub(video, "format")
    vsc = sub(vfmt, "samplecharacteristics")
    add_rate(vsc)
    sub(vsc, "width", width)
    sub(vsc, "height", height)
    sub(vsc, "anamorphic", "FALSE")
    sub(vsc, "pixelaspectratio", "square")
    sub(vsc, "fielddominance", "none")
    vtrack = sub(video, "track")
    sub(vtrack, "enabled", "TRUE")
    sub(vtrack, "locked", "FALSE")

    audio = sub(media, "audio")
    sub(audio, "numOutputChannels", channels)
    afmt = sub(audio, "format")
    asc = sub(afmt, "samplecharacteristics")
    sub(asc, "depth", 16)
    sub(asc, "samplerate", 48000)
    atracks = [sub(audio, "track") for _ in range(channels)]
    for track in atracks:
        sub(track, "enabled", "TRUE")
        sub(track, "locked", "FALSE")

    def add_file(clipitem, first: bool):
        if not first:
            sub(clipitem, "file", id="file-1")
            return
        file_el = sub(clipitem, "file", id="file-1")
        sub(file_el, "name", file_name)
        sub(file_el, "pathurl", file_url)
        add_rate(file_el)
        sub(file_el, "duration", total_frames)
        tc = sub(file_el, "timecode")
        add_rate(tc)
        sub(tc, "string", "00:00:00:00")
        sub(tc, "frame", 0)
        sub(tc, "displayformat", "NDF")
        fmedia = sub(file_el, "media")
        fvideo = sub(fmedia, "video")
        sub(fvideo, "duration", total_frames)
        fvsc = sub(fvideo, "samplecharacteristics")
        add_rate(fvsc)
        sub(fvsc, "width", width)
        sub(fvsc, "height", height)
        sub(fvsc, "anamorphic", "FALSE")
        sub(fvsc, "pixelaspectratio", "square")
        faudio = sub(fmedia, "audio")
        fasc = sub(faudio, "samplecharacteristics")
        sub(fasc, "depth", 16)
        sub(fasc, "samplerate", 48000)
        sub(faudio, "channelcount", channels)

    rec_frame = 0
    first_clip = True
    for idx, (start, end) in enumerate(keeps, 1):
        src_in = _frames(start, fps)
        src_out = max(src_in + 1, _frames(end, fps))
        seg_frames = max(1, src_out - src_in)
        rec_start = rec_frame
        rec_end = rec_frame + seg_frames

        vclip = sub(vtrack, "clipitem", id=f"clipitem-v-{idx}")
        sub(vclip, "masterclipid", "masterclip-1")
        sub(vclip, "name", file_name)
        sub(vclip, "enabled", "TRUE")
        sub(vclip, "duration", total_frames)
        add_rate(vclip)
        sub(vclip, "start", rec_start)
        sub(vclip, "end", rec_end)
        sub(vclip, "in", src_in)
        sub(vclip, "out", src_out)
        add_file(vclip, first_clip)
        first_clip = False
        st = sub(vclip, "sourcetrack")
        sub(st, "mediatype", "video")
        sub(st, "trackindex", 1)

        for ch_idx, track in enumerate(atracks, 1):
            aclip = sub(track, "clipitem", id=f"clipitem-a{ch_idx}-{idx}")
            sub(aclip, "masterclipid", "masterclip-1")
            sub(aclip, "name", file_name)
            sub(aclip, "enabled", "TRUE")
            sub(aclip, "duration", total_frames)
            add_rate(aclip)
            sub(aclip, "start", rec_start)
            sub(aclip, "end", rec_end)
            sub(aclip, "in", src_in)
            sub(aclip, "out", src_out)
            sub(aclip, "file", id="file-1")
            ast = sub(aclip, "sourcetrack")
            sub(ast, "mediatype", "audio")
            sub(ast, "trackindex", 1)
            sub(aclip, "channelindex", ch_idx)
        rec_frame = rec_end

    try:
        ET.indent(root, space="  ")
    except Exception:
        pass
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + body + "\n"
