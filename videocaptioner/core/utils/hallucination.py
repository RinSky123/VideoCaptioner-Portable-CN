"""字幕幻觉检测：只报告疑似行，不修改任何字幕。"""

import difflib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .logger import setup_logger

logger = setup_logger("hallucination")


@dataclass(frozen=True)
class HallucinationHit:
    """一条疑似幻觉字幕及其对应前文。"""

    row: int
    matched_row: int
    similarity: float
    silent: bool


def _normalize(text: str) -> str:
    return re.sub(r"[\W_]+", "", (text or "").lower())


def _similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def _in_silence(start: int, end: int, silences: Sequence[Tuple[int, int]]) -> bool:
    center = (start + end) // 2
    duration = max(1, end - start)
    for a, b in silences:
        if a <= center <= b:
            return True
        overlap = max(0, min(end, b) - max(start, a))
        if overlap >= duration * 0.6:
            return True
    return False


def detect_trailing_hallucinations(
    segments: Sequence,
    *,
    audio_path: Optional[str] = None,
    silence_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    min_gap_ms: int = 1000,
    min_count: int = 1,
    similarity: float = 0.65,
    single_similarity: float = 0.82,
    min_silence_ms: int = 500,
    noise_db: int = -30,
    allow_text_only: bool = True,
) -> Dict[int, HallucinationHit]:
    """检测片尾疑似 Whisper 幻觉字幕，返回 ``{原始行号: 命中信息}``。

    判断依据与自动清理时期相同：最后一个长停顿之后的字幕，每一句都能在
    更早的字幕里找到相似内容；能拿到音频时还要求这些字幕落在检测到的
    片尾静音区间内。本函数不排序、不删除、不改写字幕对象。
    """
    if len(segments) < 2:
        return {}

    silences: List[Tuple[int, int]] = []
    audio_verified = False
    if silence_ranges is not None:
        silences = sorted(
            (int(start), int(end)) for start, end in silence_ranges if end > start
        )
        if not silences:
            return {}
        audio_verified = True
    elif audio_path:
        try:
            from .silence_refine import _get_silences

            silences = sorted(
                (int(start), int(end))
                for start, end in _get_silences(
                    audio_path, min_silence_ms, noise_db, None, 0
                )
                if end > start
            )
            if not silences:
                return {}
            audio_verified = True
        except Exception as exc:  # noqa: BLE001
            if not allow_text_only:
                logger.warning("幻觉字幕检测跳过：静音分析失败：%s", exc)
                return {}
    elif not allow_text_only:
        return {}

    order = sorted(
        range(len(segments)),
        key=lambda row: (
            int(getattr(segments[row], "start_time", 0)),
            int(getattr(segments[row], "end_time", 0)),
            row,
        ),
    )
    split_at = -1
    for pos in range(len(order) - 1, 0, -1):
        previous = segments[order[pos - 1]]
        current = segments[order[pos]]
        gap = int(current.start_time) - int(previous.end_time)
        if gap >= min_gap_ms:
            split_at = pos
            break
    if split_at < 0:
        return {}

    tail_rows = order[split_at:]
    if len(tail_rows) < max(1, min_count):
        return {}

    texts = {
        row: _normalize(getattr(segments[row], "text", ""))
        for row in order
    }
    tail_texts = [texts[row] for row in tail_rows]
    if any(not text for text in tail_texts):
        return {}
    if len(tail_rows) == 1 and len(tail_texts[0]) < 3:
        return {}

    threshold = single_similarity if len(tail_rows) == 1 else similarity
    if not audio_verified:
        # 没有音频静音参考时收紧阈值，只标记非常明显的重复。
        threshold = max(threshold, 0.92 if len(tail_rows) == 1 else 0.78)

    earlier_rows = order[:split_at]
    hits: Dict[int, HallucinationHit] = {}
    for row, text in zip(tail_rows, tail_texts):
        best_row = -1
        best_ratio = 0.0
        for old_row in earlier_rows:
            ratio = _similarity(text, texts[old_row])
            if ratio > best_ratio:
                best_ratio = ratio
                best_row = old_row
                if ratio >= 1.0:
                    break
        if best_row < 0 or best_ratio < threshold:
            return {}
        segment = segments[row]
        start = int(segment.start_time)
        end = int(segment.end_time)
        if audio_verified and not _in_silence(start, end, silences):
            return {}
        hits[row] = HallucinationHit(
            row=row,
            matched_row=best_row,
            similarity=best_ratio,
            silent=audio_verified,
        )

    if hits:
        logger.info(
            "检测到 %d 条疑似片尾幻觉字幕：%s",
            len(hits),
            sorted(hits),
        )
    return hits
