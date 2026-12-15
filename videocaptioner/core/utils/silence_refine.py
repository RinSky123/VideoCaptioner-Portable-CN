"""用音频里的真实停顿修正字幕时间轴。

有些 ASR（尤其是长音频、B 接口）会返回很大的句子级片段：一条字幕的
start/end 跨过好几秒静音，但文本其实是好几句。只按文本估算时间的话，
字幕会横跨静音，和音频对不上。

这个模块用 ffmpeg 的 silencedetect 找出真实静音，再把跨越静音的长片段
按「语音区间」拆成多条字幕：
- 有句末标点：优先按句子分配；
- 没有标点：按语音区间时长按词分配。

它不依赖词级时间戳，因此对 B 接口 / 剪映 / 长音频都有效。
"""

import math
import os
import re
import subprocess
from array import array
from typing import List, Optional, Tuple

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg, _WORD_SPLIT_PATTERN
from videocaptioner.core.subtitle.subtitle_extractor import ffmpeg_path
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.text_utils import is_mainly_cjk

logger = setup_logger("silence_refine")

# 同一轮任务里，早期时间轴修正和最后的边界吸附会分析同一段音频，
# 缓存结果，避免重复跑几分钟的 ffmpeg 扫描。
_SILENCE_CACHE: dict = {}

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):([0-9.]+)")
_SENTENCE_END_RE = re.compile(r"(?<=[。！？!?…])")

# 太短的语音碎片不单独成条（可能是换气、口水音）
MIN_SPEECH_MS = 120
# 一条字幕最多拆成多少段，防止异常检测把文件炸成几千条
MAX_RANGES = 80


def _ffmpeg() -> str:
    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("找不到 ffmpeg，无法分析音频停顿")
    return exe


def _run_silencedetect(
    media_path: str,
    min_silence_ms: int,
    noise_db: int,
    cancel_token: Optional[CancelToken],
    audio_track_index: int = 0,
) -> Tuple[List[Tuple[int, int]], int]:
    """返回 (静音区间列表, 媒体总时长ms)。"""
    d_sec = max(0.15, min_silence_ms / 1000.0)
    cmd = [
        _ffmpeg(), "-hide_banner", "-nostats",
        "-i", media_path,
        "-vn", "-map", f"0:a:{max(0, int(audio_track_index))}?",
        "-af", f"silencedetect=noise={noise_db}dB:d={d_sec:.2f}",
        "-f", "null", "-",
    ]
    logger.debug("silencedetect: %s", " ".join(cmd))

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        creationflags=creationflags,
    )

    starts: List[float] = []
    ends: List[float] = []
    duration_ms = 0
    try:
        for raw in proc.stderr or []:
            if cancel_token is not None and cancel_token.cancelled:
                proc.kill()
                proc.wait(timeout=10)
                raise CancelledError("任务已取消")

            line = raw.strip()
            if not line:
                continue
            match = _DURATION_RE.search(line)
            if match and not duration_ms:
                h, m, s = match.groups()
                duration_ms = int((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)

            match = _SILENCE_START_RE.search(line)
            if match:
                starts.append(float(match.group(1)))
                continue
            match = _SILENCE_END_RE.search(line)
            if match:
                ends.append(float(match.group(1)))
    finally:
        try:
            proc.stderr and proc.stderr.close()
        except Exception:
            pass

    returncode = proc.wait()
    if returncode != 0:
        # 没有音轨 / 无法解码时不阻断主流程，交给调用方降级
        raise RuntimeError(f"silencedetect 返回码 {returncode}")

    silences: List[Tuple[int, int]] = []
    for index, start in enumerate(starts):
        if index < len(ends):
            end = ends[index]
        elif duration_ms:
            end = duration_ms / 1000.0
        else:
            continue
        # 对齐到 10ms，避免 1.999s 这种帧边界噪声
        start_ms = max(0, int(round(start * 100)) * 10)
        end_ms = max(start_ms, int(round(end * 100)) * 10)
        if end_ms - start_ms >= min_silence_ms:
            silences.append((start_ms, end_ms))

    # 合并重叠/相接的静音区间
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(silences):
        if merged and start <= merged[-1][1] + 50:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    logger.info(
        "静音分析 %s：%d 段静音，总时长 %.1fs",
        os.path.basename(media_path), len(merged), duration_ms / 1000.0,
    )
    return merged, duration_ms


def _speech_ranges(
    start_ms: int, end_ms: int, silences: List[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """把 [start, end] 扣掉静音后剩下的语音区间。"""
    ranges: List[Tuple[int, int]] = []
    cursor = start_ms
    for silence_start, silence_end in silences:
        if silence_end <= cursor:
            continue
        if silence_start >= end_ms:
            break
        cut_start = max(start_ms, silence_start)
        cut_end = min(end_ms, silence_end)
        if cut_start > cursor:
            ranges.append((cursor, cut_start))
        cursor = max(cursor, cut_end)
    if cursor < end_ms:
        ranges.append((cursor, end_ms))

    return [
        (s, e) for s, e in ranges if e - s >= MIN_SPEECH_MS
    ][:MAX_RANGES]


def _tokenize(text: str) -> List[str]:
    """按词/字切分，标点和空格跟在前一个 token 后面。"""
    matches = list(re.finditer(_WORD_SPLIT_PATTERN, text))
    if not matches:
        return [text] if text.strip() else []
    tokens = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        # 保留词后面的空格/标点，拼接时才能还原英文空格
        token = text[match.start():end]
        if token.strip():
            tokens.append(token)
    return tokens


def _sentences(text: str) -> List[str]:
    parts = [p.strip() for p in _SENTENCE_END_RE.split(text) if p.strip()]
    return parts if len(parts) > 1 else []


def _allocate_counts(total_items: int, weights: List[int]) -> List[int]:
    """把 total_items 按 weights 比例分配到各组，保证每组至少 1 个。"""
    n = len(weights)
    if n == 0:
        return []
    if total_items <= 0:
        return [0] * n
    if total_items < n:
        return [1] * total_items + [0] * (n - total_items)

    total_weight = sum(max(w, 1) for w in weights)
    counts = []
    remaining = total_items
    for i, weight in enumerate(weights):
        if i == n - 1:
            count = remaining
        else:
            count = int(round(total_items * max(weight, 1) / total_weight))
            # 给后面每组至少留 1 个
            count = max(1, min(count, remaining - (n - i - 1)))
            remaining -= count
        counts.append(count)
    return counts


def _split_text_for_ranges(text: str, ranges: List[Tuple[int, int]]) -> List[str]:
    """把一段文本切成 len(ranges) 份。"""
    n = len(ranges)
    if n <= 1:
        return [text.strip()] if text.strip() else []

    sentences = _sentences(text)
    if len(sentences) == n:
        return sentences

    if len(sentences) > n:
        durations = [e - s for s, e in ranges]
        counts = _allocate_counts(len(sentences), durations)
        pieces = []
        cursor = 0
        for count in counts:
            group = sentences[cursor:cursor + count]
            cursor += count
            sep = "" if is_mainly_cjk(text) else " "
            pieces.append(sep.join(group).strip())
        return pieces

    tokens = _tokenize(text)
    if not tokens:
        return [""] * n
    durations = [e - s for s, e in ranges]
    counts = _allocate_counts(len(tokens), durations)
    pieces = []
    cursor = 0
    for count in counts:
        pieces.append("".join(tokens[cursor:cursor + count]).strip())
        cursor += count
    return pieces


def _detect_silences_by_energy(
    media_path: str,
    min_silence_ms: int,
    cancel_token: Optional[CancelToken],
    audio_track_index: int,
) -> List[Tuple[int, int]]:
    """自适应能量检测，作为 silencedetect 的兜底。

    电视剧/电影常带背景音乐，绝对 -30dB 可能永远达不到。这里把音频
    解码成 8kHz 单声道，按 50ms 计算 RMS，取 20% 分位当噪声底、
    90% 分位当人声电平，在两者之间找一个自适应阈值。
    """
    cmd = [
        _ffmpeg(), "-hide_banner", "-nostats", "-v", "error",
        "-i", media_path,
        "-vn", "-map", f"0:a:{max(0, int(audio_track_index))}?",
        "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    window_samples = 400  # 50ms @ 8kHz
    window_bytes = window_samples * 2
    levels: List[float] = []
    buf = b""

    try:
        while True:
            chunk = proc.stdout.read(65536) if proc.stdout else b""
            if not chunk:
                break
            if cancel_token is not None and cancel_token.cancelled:
                proc.kill()
                proc.wait(timeout=10)
                raise CancelledError("任务已取消")
            buf += chunk
            while len(buf) >= window_bytes:
                raw, buf = buf[:window_bytes], buf[window_bytes:]
                samples = array("h")
                samples.frombytes(raw)
                if not samples:
                    continue
                mean_square = sum(s * s for s in samples) / len(samples)
                levels.append(20 * math.log10(math.sqrt(mean_square) / 32768 + 1e-9))
    finally:
        try:
            proc.stdout and proc.stdout.close()
        except Exception:
            pass
    proc.wait()

    if len(levels) < 10:
        return []

    ordered = sorted(levels)
    noise_floor = ordered[int(len(ordered) * 0.20)]
    speech_level = ordered[int(len(ordered) * 0.90)]
    if speech_level - noise_floor < 8:
        return []
    threshold = noise_floor + (speech_level - noise_floor) * 0.35
    silent = [level < threshold for level in levels]

    min_windows = max(1, int(math.ceil(min_silence_ms / 50)))
    silences: List[Tuple[int, int]] = []
    start = None
    for i, is_silent in enumerate(silent):
        if is_silent and start is None:
            start = i
        elif not is_silent and start is not None:
            if i - start >= min_windows:
                silences.append((start * 50, i * 50))
            start = None
    if start is not None and len(silent) - start >= min_windows:
        silences.append((start * 50, len(silent) * 50))

    if silences:
        logger.info(
            "能量检测：噪声底 %.1fdB / 人声 %.1fdB / 阈值 %.1fdB，找到 %d 段",
            noise_floor, speech_level, threshold, len(silences),
        )
    return silences


def _detect_silences(
    media_path: str,
    min_silence_ms: int,
    noise_db: int,
    cancel_token: Optional[CancelToken],
    audio_track_index: int,
) -> List[Tuple[int, int]]:
    """从严格到宽松尝试几个阈值，取能找到停顿最多的结果。

    有背景音乐的片子，-30dB 可能只碰巧找到 1 段很长的“静音”，
    直接返回会把整段对白都当成一个时间块。这里比较多个阈值，
    再用能量检测兜底，避免字幕时间轴整体漂移。
    """
    candidates: List[Tuple[str, List[Tuple[int, int]]]] = []
    attempts = []
    for db in (noise_db, -30, -25, -20):
        if db not in attempts:
            attempts.append(db)
    for db in attempts:
        silences, _ = _run_silencedetect(
            media_path, max(int(min_silence_ms), 200), db, cancel_token,
            audio_track_index=audio_track_index,
        )
        if silences:
            candidates.append((f"{db}dB", silences))
    energy = _detect_silences_by_energy(
        media_path, min_silence_ms, cancel_token, audio_track_index
    )
    if energy:
        candidates.append(("energy", energy))
    if not candidates:
        return []
    # 段数优先；段数相同再比较总静音时长
    best = max(
        candidates,
        key=lambda item: (len(item[1]), sum(e - s for s, e in item[1])),
    )
    logger.info("静音分析使用 %s，找到 %d 段", best[0], len(best[1]))
    return best[1]


def _get_silences(
    media_path: str,
    min_silence_ms: int,
    noise_db: int,
    cancel_token: Optional[CancelToken],
    audio_track_index: int,
) -> List[Tuple[int, int]]:
    try:
        stat = os.stat(media_path)
        key = (
            os.path.abspath(media_path), stat.st_mtime_ns, stat.st_size,
            int(min_silence_ms), int(noise_db), int(audio_track_index),
        )
    except OSError:
        key = None

    if key is not None and key in _SILENCE_CACHE:
        return _SILENCE_CACHE[key]

    silences = _detect_silences(
        media_path, min_silence_ms, noise_db, cancel_token, audio_track_index
    )
    if key is not None:
        if len(_SILENCE_CACHE) >= 4:
            _SILENCE_CACHE.pop(next(iter(_SILENCE_CACHE)))
        _SILENCE_CACHE[key] = silences
    return silences


def _snap_start(value: int, silences: List[Tuple[int, int]], pad: int) -> int:
    """把落在静音里或静音边缘的起点吸附到真实说话开始。"""
    for start, end in silences:
        if start <= value <= end:
            return end
        if end < value <= end + pad:
            return end
    return value


def _snap_end(value: int, silences: List[Tuple[int, int]], pad: int) -> int:
    """把落在静音里或静音边缘的终点吸附到真实说话结束。"""
    for start, end in silences:
        if start <= value <= end:
            return start
        if start - pad <= value < start:
            return start
    return value


def snap_timestamps_to_speech(
    asr_data: ASRData,
    media_path: str,
    min_silence_ms: int = 500,
    noise_db: int = -30,
    cancel_token: Optional[CancelToken] = None,
    audio_track_index: int = 0,
    pad_ms: int = 250,
) -> ASRData:
    """依据检测到的静音裁边，不移动整句到别的对白。

    静音内的边界最多收紧两秒，且必须保留原区间内的非静音部分。
    非静音中的小幅扩展只用于句级字幕，并受相邻字幕边界约束。
    非静音并不一定是人声；没有静音依据时保留原时间。
    """
    if not asr_data.segments or not media_path:
        return asr_data
    word_like = asr_data.is_word_timestamp()

    try:
        silences = _get_silences(
            media_path, min_silence_ms, noise_db, cancel_token, audio_track_index
        )
    except CancelledError:
        raise
    except Exception:
        try:
            silences = _get_silences(
                media_path, min_silence_ms, noise_db, cancel_token, 0
            )
        except CancelledError:
            raise
        except Exception as e:
            logger.warning("字幕边界吸附失败，保留原时间轴：%s", e)
            return asr_data

    if not silences:
        return asr_data

    silences = sorted(silences)
    segments = sorted(asr_data.segments, key=lambda seg: seg.start_time)
    bounds = [(seg.start_time, seg.end_time) for seg in segments]
    changed = 0
    for index, seg in enumerate(segments):
        if cancel_token is not None:
            cancel_token.check()
        old_start, old_end = bounds[index]
        if old_end <= old_start:
            continue
        # 整条落在静音里时，没有足够证据判断它属于前句还是后句。
        if not _speech_ranges(old_start, old_end, silences):
            continue
        start = _snap_start(old_start, silences, max(0, pad_ms))
        end = _snap_end(old_end, silences, max(0, pad_ms))
        if abs(start - old_start) > 2000:
            start = old_start
        if abs(end - old_end) > 2000:
            end = old_end
        # 单词短句可以裁掉静音，但不能扩展其精细词级时间戳。
        if word_like or old_end - old_start < 500:
            start = max(start, old_start)
            end = min(end, old_end)
        if start < old_start and index and start < bounds[index - 1][1]:
            start = old_start
        if end > old_end and index + 1 < len(bounds) and end > bounds[index + 1][0]:
            end = old_end
        if end - start < min(MIN_SPEECH_MS, old_end - old_start):
            continue
        if start != old_start or end != old_end:
            seg.start_time, seg.end_time = start, end
            changed += 1

    if changed:
        logger.info("字幕静音裁边：%d 条修正边界，未补齐停顿", changed)
    return asr_data


def refine_timestamps_with_silence(
    asr_data: ASRData,
    media_path: str,
    min_silence_ms: int = 500,
    noise_db: int = -30,
    cancel_token: Optional[CancelToken] = None,
    audio_track_index: int = 0,
) -> ASRData:
    """用真实静音修正时间轴；出错时返回原数据（不阻断主流程）。"""
    if not asr_data.segments or not media_path:
        return asr_data
    # 词级数据通常已经很准；但如果里面有超过 3 秒的“词”，
    # 说明时间戳可能是估算出来的，仍然需要修正。
    if asr_data.is_word_timestamp() and all(
        seg.end_time - seg.start_time < 3000 for seg in asr_data.segments
    ):
        return asr_data

    try:
        silences = _get_silences(
            media_path, min_silence_ms, noise_db, cancel_token, audio_track_index
        )
    except CancelledError:
        raise
    except Exception as e:
        # 选中的音轨可能不存在（例如单独处理字幕时没有视频），回退到第 1 条
        if audio_track_index:
            try:
                silences = _get_silences(
                    media_path, min_silence_ms, noise_db, cancel_token, 0
                )
            except Exception as e2:
                logger.warning("静音分析失败，保留原时间轴：%s", e2)
                return asr_data
        else:
            logger.warning("静音分析失败，保留原时间轴：%s", e)
            return asr_data

    if not silences:
        return asr_data

    refined: List[ASRDataSeg] = []
    changed = 0
    for seg in asr_data.segments:
        ranges = _speech_ranges(seg.start_time, seg.end_time, silences)
        if len(ranges) <= 1:
            if len(ranges) == 1:
                start, end = ranges[0]
                if start != seg.start_time or end != seg.end_time:
                    refined.append(ASRDataSeg(seg.text, start, end))
                    changed += 1
                else:
                    refined.append(seg)
            else:
                refined.append(seg)
            continue

        pieces = _split_text_for_ranges(seg.text, ranges)
        made = 0
        for piece, (start, end) in zip(pieces, ranges):
            if piece.strip():
                refined.append(ASRDataSeg(piece.strip(), start, end))
                made += 1
        if made:
            changed += 1
        else:
            refined.append(seg)

    logger.info(
        "停顿修正：%d 条原始字幕 -> %d 条，拆分/裁剪 %d 条",
        len(asr_data.segments), len(refined), changed,
    )
    return ASRData(refined)


# ---------------------------------------------------------------------------
# 精准检查字幕：用已解码的波形峰值校正偏移时间轴
# ---------------------------------------------------------------------------


def speech_ranges_from_peaks(
    peaks: List[float],
    bucket_ms: int,
    duration_ms: int = 0,
    min_silence_ms: int = 300,
    min_speech_ms: int = MIN_SPEECH_MS,
) -> List[Tuple[int, int]]:
    """从波形峰值检测真实语音区间（静音区间取反）。

    与 ``_detect_silences_by_energy`` 同一套自适应阈值：取 20% 分位当
    噪声底、90% 分位当人声电平，中间 35% 处当阈值；连续背景音乐/噪声
    会抬高噪声底，对比不足时返回空列表，调用方据此不做任何修改。
    """
    if not peaks or bucket_ms <= 0 or len(peaks) < 10:
        return []
    levels = [
        20.0 * math.log10(max(0.0, float(peak)) + 1e-6) for peak in peaks
    ]
    ordered = sorted(levels)
    noise_floor = ordered[int(len(ordered) * 0.20)]
    speech_level = ordered[int(len(ordered) * 0.90)]
    if speech_level - noise_floor < 8:
        return []
    threshold = noise_floor + (speech_level - noise_floor) * 0.35
    silent = [level < threshold for level in levels]

    # 太短的非静音（碰撞、口水音）并回静音，避免把一句话切碎
    min_speech_windows = max(1, int(math.ceil(min_speech_ms / bucket_ms)))
    index = 0
    total = len(silent)
    while index < total:
        if silent[index]:
            index += 1
            continue
        start = index
        while index < total and not silent[index]:
            index += 1
        if index - start < min_speech_windows:
            for pos in range(start, index):
                silent[pos] = True

    min_silence_windows = max(1, int(math.ceil(min_silence_ms / bucket_ms)))
    silences: List[Tuple[int, int]] = []
    index = 0
    while index < total:
        if not silent[index]:
            index += 1
            continue
        start = index
        while index < total and silent[index]:
            index += 1
        if index - start >= min_silence_windows:
            silences.append((start * bucket_ms, index * bucket_ms))

    total_ms = total * int(bucket_ms)
    if duration_ms and duration_ms > 0:
        total_ms = min(total_ms, int(duration_ms))

    speech: List[Tuple[int, int]] = []
    cursor = 0
    for silence_start, silence_end in silences:
        if silence_start > cursor:
            speech.append((cursor, min(silence_start, total_ms)))
        cursor = max(cursor, silence_end)
        if cursor >= total_ms:
            break
    if cursor < total_ms:
        speech.append((cursor, total_ms))
    return [
        (start, end)
        for start, end in speech
        if end - start >= min(MIN_SPEECH_MS, min_speech_ms)
    ]


def _range_containing(
    position: int, ranges: List[Tuple[int, int]]
) -> Optional[Tuple[int, int]]:
    for start, end in ranges:
        if start <= position <= end:
            return start, end
    return None


def _find_nearest_speech_range(
    start: int,
    end: int,
    ranges: List[Tuple[int, int]],
    max_shift_ms: int,
) -> Optional[Tuple[int, int]]:
    """给整段落在静音里的字幕找附近最匹配的语音段。"""
    duration = end - start
    best: Optional[Tuple[int, int]] = None
    best_score: Optional[float] = None
    for range_start, range_end in ranges:
        if range_end <= start:
            gap = start - range_end
        elif range_start >= end:
            gap = range_start - end
        else:
            gap = 0
        if gap > max_shift_ms:
            continue
        range_duration = range_end - range_start
        # 时长差太多的语音段不匹配，避免把短句塞进一整段连续对白
        if range_duration < max(MIN_SPEECH_MS, int(duration * 0.35)):
            continue
        if range_duration > duration * 2.5 + 800:
            continue
        score = gap + abs(range_duration - duration) * 0.5
        if best_score is None or score < best_score:
            best_score = score
            best = (range_start, range_end)
    return best


def _fit_segment_to_range(
    duration: int, target: Tuple[int, int]
) -> Tuple[int, int]:
    range_start, range_end = target
    range_duration = range_end - range_start
    if range_duration > duration * 1.35:
        return range_start, range_start + duration
    return range_start, range_end


def align_segments_to_speech(
    segments: List[ASRDataSeg],
    speech_ranges: List[Tuple[int, int]],
    max_shift_ms: int = 3000,
) -> int:
    """把往前/往后跑偏的字幕校正回语音位置。

    只做有把握的修改：
    1. 整条基本落在静音里的字幕，移动到附近时长最接近的语音段；
    2. 起点/终点落在静音里的字幕，把边界吸附到说话的起止点；
    3. 吸附后明显变短时，在同一条语音段内按原时长补回另一端。

    其余字幕保持不动；修改过的字幕会限制在相邻字幕之间不重叠。
    返回被修改的条数。
    """
    if not segments:
        return 0
    ranges = sorted(
        (int(start), int(end))
        for start, end in speech_ranges
        if int(end) - int(start) >= MIN_SPEECH_MS
    )
    if not ranges:
        return 0
    max_shift_ms = max(200, int(max_shift_ms))
    originals = [
        (int(seg.start_time), int(seg.end_time)) for seg in segments
    ]
    changed = [False] * len(segments)

    for idx, seg in enumerate(segments):
        start, end = originals[idx]
        if end <= start:
            continue
        duration = end - start
        overlap_ms = 0
        for range_start, range_end in ranges:
            if range_end <= start:
                continue
            if range_start >= end:
                break
            overlap = min(end, range_end) - max(start, range_start)
            if overlap > 0:
                overlap_ms += overlap

        # 1) 整条基本在静音里：移动到附近最匹配的语音段
        if overlap_ms < max(120, int(duration * 0.25)):
            target = _find_nearest_speech_range(
                start, end, ranges, max_shift_ms
            )
            if target is None:
                continue
            new_start, new_end = _fit_segment_to_range(duration, target)
            if abs(new_start - start) <= 30 and abs(new_end - end) <= 30:
                continue
            if new_end - new_start < min(MIN_SPEECH_MS, duration):
                continue
            seg.start_time, seg.end_time = new_start, new_end
            changed[idx] = True
            continue

        new_start, new_end = start, end
        snapped_start = False
        snapped_end = False
        min_piece = min(MIN_SPEECH_MS, max(60, duration // 4))

        # 起点在静音里：吸附到后面那段语音的起点
        if _range_containing(start, ranges) is None:
            for range_start, range_end in ranges:
                if range_end <= start:
                    continue
                if (
                    start < range_start
                    and range_start - start <= max_shift_ms
                    and range_start < end - min_piece
                ):
                    new_start = range_start
                    snapped_start = True
                break

        # 终点在静音里：吸附到前面那段语音的终点
        if _range_containing(end, ranges) is None:
            last_end = None
            for range_start, range_end in ranges:
                if range_start >= end:
                    break
                last_end = range_end
            if (
                last_end is not None
                and end - last_end <= max_shift_ms
                and last_end > new_start + min_piece
            ):
                new_end = last_end
                snapped_end = True

        if not snapped_start and not snapped_end:
            continue

        # 吸附后明显变短：在同一条语音段内按原时长补回另一端
        if new_end - new_start < int(duration * 0.65):
            if snapped_start:
                target = _range_containing(new_start, ranges)
                if target is not None and target[0] == new_start:
                    new_end = max(new_end, min(target[1], new_start + duration))
            if snapped_end:
                target = _range_containing(new_end, ranges)
                if target is not None and target[1] == new_end:
                    new_start = min(
                        new_start, max(target[0], new_end - duration)
                    )

        if new_end - new_start < min(MIN_SPEECH_MS, duration):
            continue
        if new_start == start and new_end == end:
            continue
        seg.start_time, seg.end_time = new_start, new_end
        changed[idx] = True

    # 修改过的字幕不要和相邻字幕重叠；夹完太短就还原
    resolved = 0
    for idx, seg in enumerate(segments):
        if not changed[idx]:
            continue
        original_start, original_end = originals[idx]
        new_start, new_end = seg.start_time, seg.end_time
        if idx > 0 and new_start < segments[idx - 1].end_time:
            new_start = segments[idx - 1].end_time
        if idx + 1 < len(segments) and new_end > segments[idx + 1].start_time:
            new_end = segments[idx + 1].start_time
        min_length = max(
            60, min(MIN_SPEECH_MS, (original_end - original_start) // 2)
        )
        if new_end - new_start < min_length:
            seg.start_time, seg.end_time = original_start, original_end
            continue
        seg.start_time, seg.end_time = new_start, new_end
        resolved += 1

    if resolved:
        logger.info("自动校正时间轴：修正 %d 条偏移字幕", resolved)
    return resolved
