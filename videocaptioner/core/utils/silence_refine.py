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
