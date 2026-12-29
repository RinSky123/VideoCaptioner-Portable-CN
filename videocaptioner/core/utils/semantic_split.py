"""根据语义把过长的字幕拆成多条字幕。

使用随程序附带的小型断行模型 subtitle-linebreak-bilingual
(https://huggingface.co/suko/subtitle-linebreak-bilingual, Apache-2.0)：
- 42MB ONNX，纯 CPU 推理，支持中文和英文（含中英混排）；
- 模型预测每个候选断点是否适合断行，再在「每条字幕不超过最大词数」
  的硬约束下用动态规划选出最自然的断点；
- 其他语言或模型不可用时退回本地规则断句。
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from videocaptioner.config import RESOURCE_PATH
from videocaptioner.core.asr.asr_data import ASRDataSeg
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.sentence_refine import _split_long_text
from videocaptioner.core.utils.text_utils import count_words

logger = setup_logger("semantic_split")

_MODEL_DIR = Path(RESOURCE_PATH) / "align_models" / "linebreak"
_MAX_SEQ_LEN = 158  # 给 [CLS]/[SEP] 留位置，模型训练上限 160
_GRID = [i / 20.0 for i in range(21)]
_CUT_PENALTY = 3.0
_BATCH_SIZE = 8
MIN_PIECE_WORDS = 3  # 断句后每条至少保留的词数（CJK 按字，标点不计）


@dataclass
class SemanticSplitResult:
    # 行号 -> 拆分后的多段文字（只有实际拆成多段的行才有）
    pieces: Dict[int, List[str]] = field(default_factory=dict)
    model_rows: int = 0
    fallback_rows: int = 0
    message: str = ""


def model_available() -> bool:
    deps = Path(RESOURCE_PATH) / "align_models" / "pydeps"
    return (
        (_MODEL_DIR / "encoder.onnx").is_file()
        and (_MODEL_DIR / "head.onnx").is_file()
        and (_MODEL_DIR / "vocab.txt").is_file()
        and (deps / "numpy").is_dir()
        and (deps / "onnxruntime").is_dir()
    )


def _ensure_deps() -> None:
    deps = str(Path(RESOURCE_PATH) / "align_models" / "pydeps")
    if deps not in sys.path:
        sys.path.insert(0, deps)


# ---------------------------------------------------------------------------
# 分词：与 AutoTokenizer("voidful/albert_chinese_base") 的 BertTokenizer 对齐
# ---------------------------------------------------------------------------


class _WhitespaceTokenizer:
    def __init__(self, vocab_path: Path):
        self.vocab: Dict[str, int] = {}
        with vocab_path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = idx
        self.cls_id = self.vocab.get("[CLS]", 102)
        self.sep_id = self.vocab.get("[SEP]", 103)
        self.unk_id = self.vocab.get("[UNK]", 100)

    @staticmethod
    def _is_whitespace(ch: str) -> bool:
        if ch in (" ", "\t", "\n", "\r"):
            return True
        return unicodedata.category(ch) == "Zs"

    @staticmethod
    def _is_control(ch: str) -> bool:
        if ch in ("\t", "\n", "\r"):
            return False
        return unicodedata.category(ch) in ("Cc", "Cf")

    @staticmethod
    def _is_punctuation(ch: str) -> bool:
        cp = ord(ch)
        if (
            33 <= cp <= 47
            or 58 <= cp <= 64
            or 91 <= cp <= 96
            or 123 <= cp <= 126
        ):
            return True
        return unicodedata.category(ch).startswith("P")

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        cp = ord(ch)
        return (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F
            or 0x2B740 <= cp <= 0x2B81F
            or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF
            or 0x2F800 <= cp <= 0x2FA1F
            or 0x3040 <= cp <= 0x30FF
            or 0xAC00 <= cp <= 0xD7AF
        )

    def _tokenize_basic(self, text: str) -> List[str]:
        cleaned: List[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or self._is_control(ch):
                continue
            if self._is_whitespace(ch):
                cleaned.append(" ")
            else:
                cleaned.append(ch)
        text = "".join(cleaned)
        spaced: List[str] = []
        for ch in text:
            if self._is_cjk(ch):
                spaced.extend((" ", ch, " "))
            else:
                spaced.append(ch)
        text = "".join(spaced)
        # do_lower_case=True，同时去重音（与 BasicTokenizer 默认一致）
        text = unicodedata.normalize("NFD", text)
        text = "".join(
            c for c in text if unicodedata.category(c) != "Mn"
        ).lower()
        tokens: List[str] = []
        for token in text.split():
            current: List[str] = []
            for ch in token:
                if self._is_punctuation(ch):
                    if current:
                        tokens.append("".join(current))
                        current = []
                    tokens.append(ch)
                else:
                    current.append(ch)
            if current:
                tokens.append("".join(current))
        return tokens

    def _wordpiece(self, token: str) -> List[str]:
        if len(token) > 100:
            return ["[UNK]"]
        out: List[str] = []
        start = 0
        while start < len(token):
            end = len(token)
            found = None
            while start < end:
                piece = token[start:end]
                if start > 0:
                    piece = "##" + piece
                if piece in self.vocab:
                    found = piece
                    break
                end -= 1
            if found is None:
                return ["[UNK]"]
            out.append(found)
            start = end
        return out

    def encode_piece(self, text: str) -> List[int]:
        ids: List[int] = []
        for token in self._tokenize_basic(text):
            for piece in self._wordpiece(token):
                ids.append(self.vocab.get(piece, self.unk_id))
        return ids


# ---------------------------------------------------------------------------
# 模型引擎
# ---------------------------------------------------------------------------


class _LineBreakEngine:
    def __init__(self):
        _ensure_deps()
        import numpy as np
        import onnxruntime as ort

        self.np = np
        self.tokenizer = _WhitespaceTokenizer(_MODEL_DIR / "vocab.txt")
        self.encoder = ort.InferenceSession(
            str(_MODEL_DIR / "encoder.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.head = ort.InferenceSession(
            str(_MODEL_DIR / "head.onnx"),
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def is_cjk(ch: str) -> bool:
        cp = ord(ch)
        return (
            0x3040 <= cp <= 0x30FF
            or 0x3400 <= cp <= 0x4DBF
            or 0x4E00 <= cp <= 0x9FFF
            or 0xF900 <= cp <= 0xFAFF
            or 0xAC00 <= cp <= 0xD7AF
        )

    def tokenize_units(self, text: str) -> List[str]:
        units: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if self.is_cjk(ch):
                units.append(ch)
                i += 1
            else:
                j = i
                while j < n and not text[j].isspace() and not self.is_cjk(text[j]):
                    j += 1
                units.append(text[i:j])
                i = j
        return units

    @staticmethod
    def needs_space(prev_unit: str, unit: str) -> bool:
        def tight(text: str) -> bool:
            return not any(c.isascii() and c.isalnum() for c in text)

        return not (tight(prev_unit) and tight(unit))

    def join_units(self, units: List[str]) -> str:
        if not units:
            return ""
        out = units[0]
        for prev, unit in zip(units, units[1:]):
            out += unit if not self.needs_space(prev, unit) else " " + unit
        return out

    @staticmethod
    def is_punctuation_unit(unit: str) -> bool:
        return not any(
            _LineBreakEngine.is_cjk(c) or c.isalnum() for c in unit
        )

    def prepare_item(self, text: str) -> Optional[dict]:
        units = self.tokenize_units(text)
        if len(units) < 2:
            return None
        unit_ids = [self.tokenizer.encode_piece(u) for u in units]
        ids = [self.tokenizer.cls_id]
        last_tokens: List[int] = []
        for pieces in unit_ids:
            if not pieces:
                return None
            if len(ids) + len(pieces) >= _MAX_SEQ_LEN:
                return None
            ids.extend(pieces)
            last_tokens.append(len(ids) - 1)
        ids.append(self.tokenizer.sep_id)
        return {
            "text": text,
            "units": units,
            "ids": ids,
            "last_tokens": last_tokens,
        }

    def _batch_probs(self, items: List[dict]):
        """一次编码一组字幕，并算出每个 gap 在不同剩余预算下的断行概率。"""
        np = self.np
        max_len = max(len(item["ids"]) for item in items)
        input_ids = np.zeros((len(items), max_len), dtype=np.int64)
        attention = np.zeros((len(items), max_len), dtype=np.int64)
        for row, item in enumerate(items):
            seq = item["ids"]
            input_ids[row, : len(seq)] = seq
            attention[row, : len(seq)] = 1
        hidden = self.encoder.run(
            ["last_hidden_state"],
            {"input_ids": input_ids, "attention_mask": attention},
        )[0]

        grids = np.array(_GRID, dtype=np.float32)
        gathers = []
        feats = []
        mapping: List[Tuple[int, int]] = []
        for row, item in enumerate(items):
            n = len(item["units"])
            for gap in range(n - 1):
                vec = hidden[row, item["last_tokens"][gap], :].astype(
                    np.float32
                )
                for gi in range(len(_GRID)):
                    gathers.append(vec)
                    feats.append(grids[gi])
                    mapping.append((row, gap))
        if not gathers:
            return [np.zeros((len(item["units"]), len(_GRID)), dtype=np.float32) for item in items]
        logits = self.head.run(
            ["logit"],
            {
                "gathered_hidden": np.stack(gathers),
                "gap_feature": np.array(feats, dtype=np.float32),
            },
        )[0]
        probs = [
            np.zeros((len(item["units"]), len(_GRID)), dtype=np.float32)
            for item in items
        ]
        logits = np.asarray(logits, dtype=np.float32)
        probs_flat = 1.0 / (1.0 + np.exp(-logits))
        for idx, (row, gap) in enumerate(mapping):
            gi = idx % len(_GRID)
            if gi == 0:
                pass
            # mapping 是按 gap 顺序逐 grid 追加的，直接由当前位置反推 grid 更稳妥
        # 按追加顺序重新填充：每个 (row, gap) 对应连续 len(_GRID) 个 append
        k = 0
        for row, item in enumerate(items):
            n = len(item["units"])
            for gap in range(n - 1):
                probs[row][gap, :] = probs_flat[k: k + len(_GRID)]
                k += len(_GRID)
        return probs

    def _dp_pieces(self, item: dict, probs) -> List[str]:
        units = item["units"]
        n = len(units)
        if n < 2:
            return [item["text"]]
        max_words = int(item["max_words"])
        # 每个 unit 用 count_words 计数（中文一个字、英文一个词；标点 unit 记 0）
        unit_counts = [max(0, count_words(u)) for u in units]
        pref = [0]
        for c in unit_counts:
            pref.append(pref[-1] + c)
        if pref[-1] <= 0:
            return [item["text"]]

        def gap_index(words: int) -> int:
            f = (max_words - words) / max_words
            return max(0, min(len(_GRID) - 1, int(round(f * 20))))

        inf = 1e9
        dp = [inf] * (n + 1)
        prev = [-1] * (n + 1)
        dp[0] = 0.0
        eps = 1e-4
        for i in range(0, n):
            if dp[i] >= inf:
                continue
            no_cut_cost = 0.0
            words = 0
            for j in range(i + 1, n + 1):
                words += unit_counts[j - 1]
                if words > max_words:
                    break
                # 每段至少 3 个词；不够 3 个词时强制不切，也不产生未切惩罚
                if j < n:
                    if words < MIN_PIECE_WORDS:
                        continue
                    gi = gap_index(words)
                    p = float(probs[j - 1, gi])
                    penalty = 0.0
                    next_unit = units[j]
                    if self.is_punctuation_unit(next_unit) and not any(
                        c in next_unit for c in "「『（【《〈(\"'"
                    ):
                        penalty += 2.0
                    if self.is_punctuation_unit(units[j - 1]) and any(
                        c in units[j - 1] for c in "「『（【《〈("
                    ):
                        penalty += 1.0
                    cut_cost = (
                        dp[i]
                        + no_cut_cost
                        - math.log(p + eps)
                        + _CUT_PENALTY
                        + penalty
                    )
                    if cut_cost < dp[j]:
                        dp[j] = cut_cost
                        prev[j] = i
                    # 如果这里不断开，就要付出「模型认为该断却没断」的代价
                    no_cut_cost += -math.log(1.0 - p + eps)
                else:
                    if words < MIN_PIECE_WORDS:
                        continue
                    final_cost = dp[i] + no_cut_cost
                    if final_cost < dp[n]:
                        dp[n] = final_cost
                        prev[n] = i
        if prev[n] < 0:
            return [item["text"]]
        cuts: List[int] = []
        j = n
        while j > 0:
            i = prev[j]
            if i < 0:
                return [item["text"]]
            if i > 0:
                cuts.append(i - 1)
            j = i
        cuts.sort()
        pieces: List[str] = []
        start = 0
        for cut in cuts + [n - 1]:
            pieces.append(self.join_units(units[start: cut + 1]).strip())
            start = cut + 1
        pieces = [p for p in pieces if p]
        if len(pieces) > 1 and any(
            count_words(piece) < MIN_PIECE_WORDS for piece in pieces
        ):
            return [item["text"]]
        return pieces

    def split_batch(self, texts: List[str], max_words: int) -> List[List[str]]:
        """对一批超长字幕做语义拆分（每批一次编码）。"""
        prepared: List[Optional[dict]] = []
        results: List[List[str]] = [[t] for t in texts]
        valid_indexes: List[int] = []
        items: List[dict] = []
        for idx, text in enumerate(texts):
            item = self.prepare_item(text)
            if item is not None:
                item["max_words"] = max_words
                valid_indexes.append(idx)
                items.append(item)
            prepared.append(item)
        if not items:
            return results
        probs_list = self._batch_probs(items)
        for idx, item, probs in zip(valid_indexes, items, probs_list):
            pieces = self._dp_pieces(item, probs)
            if _pieces_valid(pieces, max_words):
                results[idx] = pieces
        return results


_ENGINE: Optional[_LineBreakEngine] = None
_ENGINE_LOCK = threading.Lock()


def _get_engine() -> Optional[_LineBreakEngine]:
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    if not model_available():
        return None
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        try:
            _ENGINE = _LineBreakEngine()
        except Exception as exc:  # noqa: BLE001
            logger.warning("加载断行模型失败：%s", exc)
            _ENGINE = None
    return _ENGINE


# ---------------------------------------------------------------------------
# 文本处理入口
# ---------------------------------------------------------------------------


def _guess_language(text: str) -> str:
    try:
        from langdetect import detect

        code = str(detect((text or "")[:2000] or "en")).lower()
        return code.split("-")[0]
    except Exception:
        pass
    if any("一" <= c <= "鿿" for c in text or ""):
        return "zh"
    return "en"


def _contains_kana_or_hangul(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF or 0xAC00 <= cp <= 0xD7AF:
            return True
    return False


def _model_supports_text(text: str, lang: str) -> bool:
    if _contains_kana_or_hangul(text):
        return False
    if any("一" <= c <= "鿿" or "豈" <= c <= "﫿" for c in text):
        return True
    return (lang or "").lower() == "en"


def _pieces_valid(
    pieces: List[str], max_words: int, *, require_multiple: bool = True
) -> bool:
    if require_multiple and len(pieces) < 2:
        return False
    return all(
        piece.strip()
        and MIN_PIECE_WORDS <= count_words(piece) <= max_words
        for piece in pieces
    )


def _fallback_split(text: str, max_words: int) -> List[str]:
    text = (text or "").strip()
    max_words = max(MIN_PIECE_WORDS, int(max_words or 12))
    total = count_words(text)
    if not text:
        return []
    if total <= max_words or total < MIN_PIECE_WORDS * 2:
        return [text]
    raw = _split_long_text(text, max_words, max_words) or [text]
    pieces = [piece.strip() for piece in raw if piece and piece.strip()]
    if _pieces_valid(pieces, max_words):
        return pieces
    # 规则拆分没有满足「每段至少 3 个词」时，按等权重新尝试；
    # 如果词数根本不够拆成两段 3 个词，就保持原句不拆。
    min_n = max(2, (total + max_words - 1) // max_words)
    max_n = total // MIN_PIECE_WORDS
    for n in range(min_n, max_n + 1):
        parts = split_text_by_weights(text, [1] * n)
        parts = [part.strip() for part in parts if part and part.strip()]
        if len(parts) == n and _pieces_valid(parts, max_words):
            return parts
    return [text]


def split_text_by_semantics(text: str, max_words: int) -> List[str]:
    """把一段可能超长的文本按语义断点拆成多条字幕。

    与 ``split_subtitles_by_semantics`` 共用随程序附带的本地断行小模型；
    模型不可用、语言不支持或推理失败时退回本地规则切分。
    """
    text = (text or "").replace("\r", " ").replace("\n", " ").strip()
    max_words = max(MIN_PIECE_WORDS, int(max_words or 12))
    if not text:
        return []
    if count_words(text) <= max_words:
        return [text]

    engine = _get_engine() if model_available() else None
    if engine is not None:
        lang = _guess_language(text)
        if _model_supports_text(text, lang):
            try:
                if len(engine.tokenize_units(text)) <= _MAX_SEQ_LEN - 2:
                    pieces = engine.split_batch([text], max_words)[0]
                    if _pieces_valid(pieces, max_words):
                        return pieces
            except Exception as exc:  # noqa: BLE001
                logger.warning("断行模型推理失败，改用规则：%s", exc)
    return _fallback_split(text, max_words)


def split_subtitles_by_semantics(
    segments: List[ASRDataSeg],
    max_words: int,
    progress: Optional[Callable[[int, int, str], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> SemanticSplitResult:
    """把词数超过 max_words 的字幕按语义拆成多条。"""
    result = SemanticSplitResult()
    max_words = max(MIN_PIECE_WORDS, int(max_words or 12))
    targets: List[int] = []
    for idx, seg in enumerate(segments):
        text = (seg.text or "").replace("\r", " ").replace("\n", " ").strip()
        if count_words(text) > max_words:
            targets.append(idx)
    if not targets:
        result.message = "没有超过最大词数的字幕"
        return result

    sample = " ".join(
        (segments[i].text or "").strip() for i in targets[:100]
    )
    lang = _guess_language(sample)
    engine = _get_engine() if model_available() else None
    total = len(targets)
    processed = 0
    if progress is not None:
        progress(0, total, "准备语义拆分…")

    # 先分流：模型支持的行与需要规则兜底的行
    model_rows: List[int] = []
    fallback_rows: List[int] = []
    for idx in targets:
        text = (segments[idx].text or "").replace("\r", " ").replace("\n", " ").strip()
        if engine is not None and _model_supports_text(text, lang):
            if len(engine.tokenize_units(text)) <= _MAX_SEQ_LEN - 2:
                model_rows.append(idx)
            else:
                fallback_rows.append(idx)
        else:
            fallback_rows.append(idx)

    for start in range(0, len(model_rows), _BATCH_SIZE):
        if cancel is not None and cancel():
            result.message = "已取消"
            return result
        batch_rows = model_rows[start: start + _BATCH_SIZE]
        batch_texts = [
            (segments[i].text or "").replace("\r", " ").replace("\n", " ").strip()
            for i in batch_rows
        ]
        try:
            split_results = engine.split_batch(batch_texts, max_words)
        except Exception as exc:  # noqa: BLE001
            logger.warning("断行模型推理失败，改用规则：%s", exc)
            split_results = [
                _fallback_split(t, max_words) for t in batch_texts
            ]
        for row, pieces in zip(batch_rows, split_results):
            if _pieces_valid(pieces, max_words):
                result.pieces[row] = pieces
                result.model_rows += 1
        processed += len(batch_rows)
        if progress is not None:
            progress(
                processed,
                total,
                f"正在语义拆分 {processed}/{total} 条…",
            )

    for row in fallback_rows:
        if cancel is not None and cancel():
            result.message = "已取消"
            return result
        text = (segments[row].text or "").replace("\r", " ").replace("\n", " ").strip()
        pieces = _fallback_split(text, max_words)
        if _pieces_valid(pieces, max_words):
            result.pieces[row] = pieces
            result.fallback_rows += 1
        processed += 1
        if progress is not None:
            progress(
                processed,
                total,
                f"正在语义拆分 {processed}/{total} 条…",
            )

    if progress is not None:
        progress(total, total, "拆分完成")
    if not result.pieces:
        result.message = "没有需要拆分的字幕"
    return result


_CUT_PUNCT = "，,。.!?！？；;：:、…"


def _is_no_space_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0x0E00 <= code <= 0x0EFF
        or 0x1000 <= code <= 0x109F
        or 0x1780 <= code <= 0x17FF
        or 0x0900 <= code <= 0x0DFF
    )


def _is_latin_word_char(ch: str) -> bool:
    return ch.isalnum() and not _is_no_space_char(ch)


def _split_by_chars(text: str, weights: List[int]) -> List[str]:
    n = len(weights)
    total = sum(max(0, w) for w in weights)
    if total <= 0:
        weights = [1] * n
        total = n
    cuts: List[int] = []
    acc = 0
    for k in range(n - 1):
        acc += max(0, weights[k])
        target = int(round(len(text) * acc / total))
        target = max(1, min(len(text) - 1, target))
        if cuts:
            target = max(target, cuts[-1] + 1)
        cuts.append(target)
    pieces: List[str] = []
    cursor = 0
    for cut in cuts + [len(text)]:
        pieces.append(text[cursor:cut].strip())
        cursor = cut
    return pieces


def split_text_by_weights(text: str, weights: List[int]) -> List[str]:
    """按权重把文本切成同样段数。

    中文等不用空格的语言按字分配；英文等空格分词语言按单词分配，
    并且不会把英文单词从中间切开；优先切在标点或空格处。
    """
    n = len(weights)
    if n <= 1:
        return [text or ""]
    text = (text or "").strip()
    if not text:
        return [""] * n
    total = sum(max(0, w) for w in weights)
    if total <= 0:
        weights = [1] * n
        total = n

    # 每个边界位置累计“词/字”单位数：CJK 每字 1，拉丁单词 1
    length = len(text)
    units = [0] * (length + 1)
    in_word = False
    for i, ch in enumerate(text):
        if ch.isspace():
            units[i + 1] = units[i]
            in_word = False
        elif _is_no_space_char(ch):
            units[i + 1] = units[i] + 1
            in_word = False
        elif ch.isalnum():
            if in_word:
                units[i + 1] = units[i]
            else:
                units[i + 1] = units[i] + 1
                in_word = True
        elif (
            ch in "-'’"
            and in_word
            and i + 1 < length
            and text[i + 1].isalnum()
        ):
            units[i + 1] = units[i]
        else:
            units[i + 1] = units[i]
            in_word = False
    total_units = units[-1]
    if total_units < n:
        return _split_by_chars(text, weights)

    allowed: List[int] = []
    for pos in range(1, length):
        left, right = text[pos - 1], text[pos]
        # 不切开英文/数字单词
        if _is_latin_word_char(left) and _is_latin_word_char(right):
            continue
        if (
            left in "-'’"
            and pos >= 2
            and _is_latin_word_char(text[pos - 2])
            and _is_latin_word_char(right)
        ):
            continue
        if (
            right in "-'’"
            and pos + 1 < length
            and _is_latin_word_char(left)
            and _is_latin_word_char(text[pos + 1])
        ):
            continue
        allowed.append(pos)
    if len(allowed) < n - 1:
        return _split_by_chars(text, weights)

    cuts: List[int] = []
    acc = 0
    for k in range(n - 1):
        acc += max(0, weights[k])
        target = total_units * acc / total
        remaining_parts = n - 1 - k
        best = None
        best_score = 1e18
        for pos in allowed:
            if cuts and pos <= cuts[-1]:
                continue
            if pos <= 0 or pos >= length:
                continue
            score = abs(units[pos] - target) * 2.0
            left, right = text[pos - 1], text[pos]
            if left in _CUT_PUNCT:
                score -= 10.0
            elif right.isspace() or left.isspace():
                score -= 2.0
            if right in _CUT_PUNCT:
                score += 6.0
            remaining_units = total_units - units[pos]
            if remaining_units < remaining_parts:
                score += 1000.0 * (remaining_parts - remaining_units)
            if score < best_score:
                best_score = score
                best = pos
        if best is None:
            target_pos = int(round(length * acc / total))
            target_pos = max(1, min(length - 1, target_pos))
            if cuts:
                target_pos = max(target_pos, cuts[-1] + 1)
            best = target_pos
        cuts.append(best)

    pieces: List[str] = []
    cursor = 0
    for cut in cuts + [length]:
        pieces.append(text[cursor:cut].strip())
        cursor = cut
    if len(pieces) != n or any(not piece for piece in pieces):
        return _split_by_chars(text, weights)
    return pieces


def split_translation_by_weights(text: str, weights: List[int]) -> List[str]:
    """按原文各段的词数比例，把译文也切成同样段数（不切断英文单词）。"""
    return split_text_by_weights(text, weights)
