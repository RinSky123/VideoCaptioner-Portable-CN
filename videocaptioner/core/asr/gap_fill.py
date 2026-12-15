"""漏段补齐：把转录时被整段跳过的语音区间单独重转，再合回时间轴。

faster-whisper 在长音频里遇到背景音乐、混响或密集对话时，会把整段判成
非语音而跳过，表现为字幕中间出现大段空白。同一段音频单独切出来识别却
能正常出字，所以这里把空白区间逐段切出来重转，再按偏移映射回原时间轴。
"""

import os
import re
import subprocess
import tempfile
from typing import Callable, List, Optional, Tuple

from videocaptioner.core.subtitle.subtitle_extractor import ffmpeg_path
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger

from .asr_data import ASRData, ASRDataSeg

logger = setup_logger("gap_fill")

# 小于这个时长的空档不补，避免为换气、音效反复跑识别
MIN_GAP_MS = 2000
# 空档前后多切一点，让模型有上下文
PAD_MS = 3000
# 空档里至少要有这么多“非静音”才算有人说话
MIN_SPEECH_MS = 800
# 一次最多补多少个空档，防止异常文件把流程拖死
MAX_WINDOWS = 40
# 补漏部分最多占用多少音频时长，超过就只补前面的
MAX_WINDOWS_MS = 20 * 60 * 1000


def _ffmpeg() -> str:
    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("找不到 ffmpeg，无法补齐漏识别片段")
    return exe


def _creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _plan_gaps(
    segments: List[ASRDataSeg], total_ms: int
) -> List[Tuple[int, int]]:
    """找出无字幕的空档（毫秒）。"""
    gaps: List[Tuple[int, int]] = []
    cursor = 0
    for seg in segments:
        start = int(seg.start_time)
        if start - cursor >= MIN_GAP_MS:
            gaps.append((cursor, start))
        cursor = max(cursor, int(seg.end_time))
    if total_ms - cursor >= MIN_GAP_MS:
        gaps.append((cursor, total_ms))
    return gaps


def _speech_in_gap(
    gap: Tuple[int, int], silences: List[Tuple[int, int]]
) -> int:
    """空档里扣掉静音后剩下的人声时长（毫秒）。"""
    start, end = gap
    speech = 0
    cursor = start
    for s_start, s_end in silences:
        if s_end <= cursor:
            continue
        if s_start >= end:
            break
        speech += max(0, min(end, s_start) - cursor)
        cursor = max(cursor, min(end, s_end))
    speech += max(0, end - cursor)
    return speech


def _pick_windows(
    gaps: List[Tuple[int, int]], total_ms: int
) -> List[Tuple[int, int]]:
    windows: List[Tuple[int, int]] = []
    budget = 0
    for gs, ge in gaps:
        a = max(0, gs - PAD_MS)
        b = min(total_ms, ge + PAD_MS)
        if budget + (b - a) > MAX_WINDOWS_MS:
            break
        budget += b - a
        windows.append((a, b))
        if len(windows) >= MAX_WINDOWS:
            break
    return windows


def _extract(path: str, start_ms: int, end_ms: int, out: str) -> None:
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start_ms / 1000:.3f}", "-t", f"{(end_ms - start_ms) / 1000:.3f}",
        "-i", path, "-vn", "-ac", "1", "-ar", "16000", out,
    ]
    subprocess.run(cmd, check=True, creationflags=_creation_flags(),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=120)


def _make_silence(path: str, ms: int) -> None:
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
        "-t", f"{ms / 1000:.3f}", path,
    ]
    subprocess.run(cmd, check=True, creationflags=_creation_flags(),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=60)


def _concat(parts: List[str], out: str, temp_dir: str) -> None:
    list_path = os.path.join(temp_dir, "gap_concat.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for part in parts:
            f.write("file '%s'\n" % part.replace("\\", "/").replace("'", "'\\''"))
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", list_path, out,
    ]
    subprocess.run(cmd, check=True, creationflags=_creation_flags(),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=300)


def _norm(text: str) -> str:
    return re.sub(r"[^\w]", "", (text or "").lower())


def _is_duplicate(text: str, others: List[ASRDataSeg], start_ms: int) -> bool:
    key = _norm(text)
    if not key:
        return True
    for other in others:
        if abs(other.start_time - start_ms) > 2000:
            continue
        other_key = _norm(other.text)
        if not other_key:
            continue
        if key == other_key:
            return True
        if key in other_key or other_key in key:
            short, long_ = sorted((key, other_key), key=len)
            if len(short) / max(1, len(long_)) >= 0.8:
                return True
    return False


def fill_gaps(
    asr_data: ASRData,
    audio_path: str,
    transcribe_clip: Callable[[str, str], List[ASRDataSeg]],
    cancel_token: Optional[CancelToken] = None,
    callback: Optional[Callable[[int, str], None]] = None,
) -> ASRData:
    """补回被整段跳过的识别结果。

    transcribe_clip(clip_path, out_dir) 负责把一段音频转成含时间戳的
    ASRDataSeg 列表（时间相对片段起点）。每个空档单独转一次，
    不让模型一次看太长的音频，避免重复循环拖慢甚至卡死。
    """
    if not asr_data.segments or not audio_path or not os.path.exists(audio_path):
        return asr_data

    segments = list(asr_data.segments)
    total_ms = max(int(seg.end_time) for seg in segments)
    gaps = _plan_gaps(segments, total_ms)
    if not gaps:
        return asr_data

    try:
        # 延迟导入，避免 silence_refine -> asr_data -> asr.__init__ 的循环导入
        from videocaptioner.core.utils.silence_refine import _get_silences

        silences = _get_silences(audio_path, 300, -30, cancel_token, 0)
    except CancelledError:
        raise
    except Exception as exc:
        logger.warning("补漏前静音分析失败，直接补全部空档：%s", exc)
        silences = []

    speech_gaps = [
        gap for gap in gaps
        if _speech_in_gap(gap, silences) >= MIN_SPEECH_MS
    ]
    if not speech_gaps:
        return asr_data
    if len(speech_gaps) < len(gaps):
        logger.info("补漏：%d 个空档，其中 %d 个有人声", len(gaps), len(speech_gaps))

    windows = _pick_windows(speech_gaps, total_ms)
    if not windows:
        return asr_data
    logger.info(
        "补漏：%d 个空档合并成 %d 段，共 %.1f 秒",
        len(speech_gaps), len(windows),
        sum(b - a for a, b in windows) / 1000,
    )

    if callback:
        callback(96, "开始补漏")

    def _accept(
        raw: List[ASRDataSeg], window_start: int, window_end: int
    ) -> List[ASRDataSeg]:
        """把片段识别结果映射回原时间轴，只保留落在空档里的部分。"""
        picked: List[ASRDataSeg] = []
        for seg in raw:
            center = window_start + (seg.start_time + seg.end_time) / 2
            gap = next((g for g in speech_gaps if g[0] <= center <= g[1]), None)
            if gap is None:
                continue
            start = max(window_start + int(seg.start_time), gap[0])
            end = min(window_start + int(seg.end_time), gap[1])
            if end - start < 100:
                continue
            text = (seg.text or "").strip()
            if not text or _is_duplicate(text, segments, start):
                continue
            picked.append(ASRDataSeg(text, start, end))
        return picked

    recovered: List[ASRDataSeg] = []
    separator_ms = 1000
    with tempfile.TemporaryDirectory() as temp_dir:
        # 先把所有空档拼成一条音频。前一段的语音能给模型提供上下文，
        # 否则带背景音乐的空档很容易被整段判成非语音。
        parts: List[str] = []
        meta: List[Tuple[int, int, int]] = []  # (拼接起点, 原起点, 原终点)
        cursor = 0
        built = True
        for index, (a, b) in enumerate(windows):
            if cancel_token is not None and cancel_token.cancelled:
                raise CancelledError("任务已取消")
            clip = os.path.join(temp_dir, f"gap_{index}.wav")
            try:
                _extract(audio_path, a, b, clip)
            except Exception as exc:
                logger.warning("补漏切音频失败：%s", exc)
                built = False
                break
            parts.append(clip)
            meta.append((cursor, a, b))
            cursor += (b - a) + separator_ms
            try:
                silence = os.path.join(temp_dir, f"sep_{index}.wav")
                _make_silence(silence, separator_ms)
                parts.append(silence)
            except Exception:
                pass

        joined_raw: List[ASRDataSeg] = []
        if built and parts:
            try:
                joined = os.path.join(temp_dir, "gaps.wav")
                _concat(parts, joined, temp_dir)
                out_dir = os.path.join(temp_dir, "joined_out")
                os.makedirs(out_dir, exist_ok=True)
                joined_raw = transcribe_clip(joined, out_dir)
            except CancelledError:
                raise
            except Exception as exc:
                logger.warning("补漏拼接识别失败，改用逐段识别：%s", exc)
                joined_raw = []

        if joined_raw:
            for offset, a, b in meta:
                chunk = [
                    seg for seg in joined_raw
                    if offset <= seg.start_time < offset + (b - a) + separator_ms
                ]
                for seg in chunk:
                    relative = ASRDataSeg(
                        seg.text,
                        seg.start_time - offset,
                        seg.end_time - offset,
                    )
                    recovered.extend(_accept([relative], a, b))
        else:
            # 拼接方式不可用（超时/失败）时，逐段识别兜底
            for index, (a, b) in enumerate(windows):
                if cancel_token is not None and cancel_token.cancelled:
                    raise CancelledError("任务已取消")
                clip = os.path.join(temp_dir, f"gap_{index}.wav")
                out_dir = os.path.join(temp_dir, f"out_{index}")
                os.makedirs(out_dir, exist_ok=True)
                if not os.path.exists(clip):
                    try:
                        _extract(audio_path, a, b, clip)
                    except Exception:
                        continue
                try:
                    raw = transcribe_clip(clip, out_dir)
                except CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("补漏第 %d 段识别失败：%s", index + 1, exc)
                    continue
                recovered.extend(_accept(raw, a, b))

    if not recovered:
        logger.info("补漏：没有找回可用的字幕")
        return asr_data

    merged = sorted(segments + recovered, key=lambda s: s.start_time)
    result: List[ASRDataSeg] = []
    previous_end = 0
    for seg in merged:
        start = max(int(seg.start_time), previous_end)
        end = int(seg.end_time)
        if end - start < 80:
            continue
        result.append(ASRDataSeg(seg.text, start, end, seg.translated_text))
        previous_end = end

    logger.info("补漏：找回 %d 条字幕，总计 %d 条", len(recovered), len(result))
    if callback:
        callback(98, "开始补漏")
    return ASRData(result)
