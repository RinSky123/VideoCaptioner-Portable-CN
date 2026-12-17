"""用小型强制对齐模型校正字幕时间轴。

使用两个很小的本地模型（随程序附带在 resource/align_models）：

- CavaAlign v1（16MB ONNX，35 种拉丁/西里尔语言，含英/法/德/西/意/俄等）
  https://huggingface.co/cava-reader/cavaalign-v1  （AGPL-3.0）
- TinyAligner（3.7MB ONNX，中文 + 英文）
  https://github.com/krmanik/tiny-aligner  （代码 MIT）

思路：先用静音检测找出「疑似跑偏」的字幕，只对这些字幕截取附近
几秒音频，让模型根据字幕文字做强制对齐，得到每个词的真实起止时间，
再把整条字幕的时间更新为第一个词到最后一个词。模型不可用或置信度
不够时保持原时间，不再做激进的整段移动。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from videocaptioner.config import RESOURCE_PATH
from videocaptioner.core.asr.asr_data import ASRDataSeg
from videocaptioner.core.subtitle.subtitle_extractor import ffmpeg_path
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.silence_refine import (
    align_segments_to_speech,
    speech_ranges_from_peaks,
)

logger = setup_logger("timeline_align")

_MODEL_DIR = Path(RESOURCE_PATH) / "align_models"
_SAMPLE_RATE = 16000
# 候选字幕前后各取多少毫秒音频
_WINDOW_PAD_MS = 2500
# 模型结果和原时间相差至少这么多毫秒才改写
_MIN_CHANGE_MS = 150
# 单条字幕最多允许移动这么多毫秒，避免模型跑飞后把整条时间挪到别处
_MAX_SHIFT_MS = 2200
_LID_MODEL_DIR = _MODEL_DIR / "lid"

_LANG_NAMES = {
    "zh": "中文",
    "yue": "粤语",
    "en": "英语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "ru": "俄语",
    "ja": "日语",
    "ko": "韩语",
    "it": "意大利语",
    "pt": "葡萄牙语",
    "ar": "阿拉伯语",
    "th": "泰语",
    "vi": "越南语",
    "id": "印尼语",
    "nl": "荷兰语",
    "pl": "波兰语",
    "tr": "土耳其语",
    "uk": "乌克兰语",
    "sv": "瑞典语",
    "cs": "捷克语",
    "da": "丹麦语",
    "fi": "芬兰语",
    "el": "希腊语",
    "he": "希伯来语",
    "hi": "印地语",
}

# CavaAlign 支持的 35 种语言代码
_CAVA_LANGUAGES = {
    "af", "be", "bs", "bg", "ca", "hr", "cs", "da", "nl", "en", "et", "fi",
    "fr", "gl", "de", "ha", "hu", "id", "it", "ky", "lv", "lt", "pl", "pt",
    "ro", "ru", "sr", "sk", "sl", "es", "sv", "tr", "uk", "vi", "cy",
}


@dataclass
class ModelAlignResult:
    """模型校正结果。"""

    # index -> (new_start_ms, new_end_ms, engine, confidence)
    changes: Dict[int, Tuple[int, int, str, float]] = field(default_factory=dict)
    candidate_count: int = 0
    processed_count: int = 0
    engine_counts: Dict[str, int] = field(default_factory=dict)
    message: str = ""


def models_available() -> bool:
    """模型文件和运行库是否齐全。"""
    return (
        (_MODEL_DIR / "cavaalign" / "cavaalign.onnx").is_file()
        and (_MODEL_DIR / "cavaalign" / "align_config.json").is_file()
        and (_MODEL_DIR / "tinyaligner" / "model.onnx").is_file()
        and (_MODEL_DIR / "tinyaligner" / "lexicon.json").is_file()
        and (_MODEL_DIR / "pydeps" / "numpy").is_dir()
        and (_MODEL_DIR / "pydeps" / "onnxruntime").is_dir()
    )


def _ensure_model_paths() -> None:
    deps = str(_MODEL_DIR / "pydeps")
    if deps not in sys.path:
        sys.path.insert(0, deps)
    cava_dir = str(_MODEL_DIR / "cavaalign")
    if cava_dir not in sys.path:
        sys.path.append(cava_dir)


# ---------------------------------------------------------------------------
# 语言/文字判断
# ---------------------------------------------------------------------------


def _contains_han(text: str) -> bool:
    for ch in text:
        if "㐀" <= ch <= "鿿" or "豈" <= ch <= "﫿":
            return True
    return False


def _contains_kana_or_hangul(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (
            0x3040 <= code <= 0x30FF  # 平假名/片假名
            or 0xAC00 <= code <= 0xD7AF  # 韩文
            or 0x1100 <= code <= 0x11FF
        ):
            return True
    return False


def _contains_other_script(text: str) -> bool:
    """除拉丁/西里尔/数字/标点之外，是否还有不支持的文字（阿拉伯、泰文等）。"""
    import unicodedata

    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith(("LATIN", "CYRILLIC")):
            continue
        # 汉字由 TinyAligner 处理；其余脚本暂不支持
        if name.startswith(("CJK", "IDEOGRAPHIC")):
            continue
        return True
    return False


def _guess_language(text: str) -> str:
    try:
        from langdetect import detect

        code = str(detect((text or "")[:1200] or "en")).lower()
        if code in _CAVA_LANGUAGES:
            return code
    except Exception:
        pass
    return "en"


def _guess_text_language(text: str) -> str:
    """判断字幕文字语言，返回 ISO 639-1 代码（无法判断时返回空串）。"""
    text = text or ""
    if not text.strip():
        return ""
    if _contains_kana_or_hangul(text):
        return "ja" if any(0x3040 <= ord(c) <= 0x30FF for c in text) else "ko"
    if _contains_han(text):
        return "zh"
    try:
        from langdetect import detect

        code = str(detect(text[:1200])).lower()
        code = code.split("-")[0].split("_")[0]
        if code == "zh":
            return "zh"
        if code:
            return code
    except Exception:
        pass
    return ""


def _languages_compatible(text_lang: str, audio_lang: str) -> bool:
    if not text_lang or not audio_lang:
        return True
    if text_lang == audio_lang:
        return True
    # 粤语和普通话都算中文
    return text_lang in ("zh", "yue") and audio_lang in ("zh", "yue")


def _language_name(code: str) -> str:
    return _LANG_NAMES.get(code, code or "未知语言")


_CYRILLIC_LANGS = {"ru", "uk", "be", "bg", "sr", "ky", "kk", "mk"}
_CJK_LANGS = {"zh", "yue", "ja", "ko"}


def _text_matches_audio_script(text: str, audio_lang: str) -> bool:
    """按文字书写系统粗判是否可能属于该音频语言，避免短句 langdetect 误判。"""
    text = text or ""
    if not text.strip() or not audio_lang:
        return False
    if _contains_kana_or_hangul(text):
        return audio_lang in ("ja", "ko")
    if _contains_han(text):
        return audio_lang in ("zh", "yue")
    if audio_lang in _CJK_LANGS:
        return False
    if audio_lang in _CYRILLIC_LANGS:
        return any("Ѐ" <= ch <= "ӿ" for ch in text)
    if any("Ѐ" <= ch <= "ӿ" for ch in text):
        return False
    return any(ch.isalpha() for ch in text)


# ---------------------------------------------------------------------------
# 音频解码
# ---------------------------------------------------------------------------


def _decode_audio_16k(
    media_path: str,
    start_ms: int,
    end_ms: int,
    cancel=None,
):
    """用 ffmpeg 解码指定区间为 16kHz 单声道 int16 numpy 数组。"""
    _ensure_model_paths()
    import numpy as np

    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("找不到 ffmpeg，无法分析音频")
    start_ms = max(0, int(start_ms))
    duration_ms = max(200, int(end_ms) - start_ms)
    cmd = [
        exe, "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_ms / 1000:.3f}",
        "-t", f"{duration_ms / 1000:.3f}",
        "-i", media_path,
        "-vn", "-ac", "1", "-ar", str(_SAMPLE_RATE),
        "-f", "s16le", "-acodec", "pcm_s16le", "-",
    ]
    creationflags = (
        subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    )
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    chunks = []
    try:
        while True:
            if cancel is not None and cancel():
                proc.kill()
                proc.wait(timeout=10)
                raise RuntimeError("已取消")
            data = proc.stdout.read(1 << 20) if proc.stdout else b""
            if not data:
                break
            chunks.append(data)
    finally:
        try:
            proc.stdout and proc.stdout.close()
        except Exception:
            pass
    proc.wait()
    raw = b"".join(chunks)
    if len(raw) < 2:
        return np.zeros(0, dtype=np.int16)
    # 保证 2 字节对齐
    raw = raw[: len(raw) - (len(raw) % 2)]
    return np.frombuffer(raw, dtype=np.int16)


# ---------------------------------------------------------------------------
# CavaAlign 引擎
# ---------------------------------------------------------------------------


class _CavaEngine:
    CHUNK = 32 * 320  # 20ms * 32 = 640ms? 实际 32 帧 * 320 采样
    WINDOW_CHUNKS = 10
    CONTEXT_CHUNKS = 5

    def __init__(self):
        _ensure_model_paths()
        import numpy as np
        import onnxruntime as ort
        from cavaalign.align import (
            AlignConfig,
            expand_text,
            expansion_to_tokens,
            forced_align,
            linear_band_center,
            spans_to_words,
        )
        from cavaalign.romanize import prepare_text
        from cavaalign.vocab import vocab_for_tokens

        self.np = np
        self.AlignConfig = AlignConfig
        self.expansion_to_tokens = expansion_to_tokens
        self.forced_align = forced_align
        self.linear_band_center = linear_band_center
        self.spans_to_words = spans_to_words
        self.prepare_text = prepare_text
        self.expand_text = expand_text

        base = _MODEL_DIR / "cavaalign"
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(base / "cavaalign.onnx"),
            so,
            providers=["CPUExecutionProvider"],
        )
        with (base / "align_config.json").open(encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.vocab = vocab_for_tokens(self.cfg["vocab_tokens"])
        self.align_cfg = AlignConfig(**self.cfg["align"])
        self.frame_shift = float(self.cfg["frame_shift_sec"])

    def word_count(self, text: str, lang: str) -> int:
        try:
            return len(self.expand_text(text, lang=lang).words)
        except Exception:
            return len((text or "").split())

    def log_probs(self, audio):
        np = self.np
        a = np.asarray(audio, dtype=np.float32)
        out = []
        pos = 0
        chunk = self.CHUNK
        while pos < len(a):
            st = max(0, pos - self.CONTEXT_CHUNKS * chunk)
            x = a[st: pos + self.WINDOW_CHUNKS * chunk + 80]
            if len(x) < 80:
                x = np.pad(x, (0, 80 - len(x)))
            lp, n = self.session.run(
                None,
                {
                    "waveform": x[None],
                    "lengths": np.array([len(x)], dtype=np.int64),
                },
            )
            skip = (pos - st) // 320
            end = min(int(n[0]), skip + self.WINDOW_CHUNKS * 32)
            out.append(lp[0, skip:end])
            pos += self.WINDOW_CHUNKS * chunk
        if not out:
            return np.zeros((0, len(self.cfg["vocab_tokens"])), dtype=np.float32)
        return np.concatenate(out)

    def align(self, audio, text: str, lang: str) -> Optional[dict]:
        try:
            exp = self.prepare_text(text, lang)
            tokens = self.expansion_to_tokens(exp, self.vocab)
            if not tokens:
                return None
            lp = self.log_probs(audio)
            if len(lp) < 4:
                return None
            res = self.forced_align(
                lp,
                tokens,
                self.align_cfg,
                self.linear_band_center(len(lp), len(tokens)),
            )
            words = self.spans_to_words(
                text,
                res.spans,
                self.frame_shift,
                expansion=exp,
                emissions=lp,
            )
            return {
                "words": [
                    (int(wi), float(s * 1000.0), float(e * 1000.0), bool(measured))
                    for wi, s, e, measured in words
                ],
                "measured_ratio": float(res.measured_ratio),
                "spoken_fraction": float(res.spoken_fraction),
                "audio_matched_fraction": float(res.audio_matched_fraction),
                "prefix_ratio": float(res.prefix_ratio),
                "is_probable_mismatch": bool(res.is_probable_mismatch),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("CavaAlign 对齐失败：%s", exc)
            return None


# ---------------------------------------------------------------------------
# TinyAligner 引擎
# ---------------------------------------------------------------------------


class _TinyEngine:
    N_MELS = 40
    WIN_LENGTH = 400
    HOP_LENGTH = 160
    N_FFT = 512
    F_MIN = 80.0
    F_MAX = 7600.0
    OUTPUT_FRAME_S = 0.02

    def __init__(self):
        _ensure_model_paths()
        import numpy as np
        import onnxruntime as ort

        self.np = np
        base = _MODEL_DIR / "tinyaligner"
        self.session = ort.InferenceSession(
            str(base / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        with (base / "lexicon.json").open(encoding="utf-8") as f:
            data = json.load(f)
        self.lexicon: dict = data["lexicon"]
        self.phone2idx: dict = data["phone2idx"]
        self.unk_id = int(self.phone2idx.get("<unk>", 0))
        self.blank_id = int(self.phone2idx.get("<blank>", 0))
        self.sil = "sil" if "sil" in self.phone2idx else None
        self.filters = self._build_filters()
        self.window = (
            0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.WIN_LENGTH) / (self.WIN_LENGTH - 1))
        ).astype(np.float32)

    def _hz_to_mel(self, hz: float) -> float:
        import math

        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _build_filters(self):
        np = self.np
        import math

        n_freqs = self.N_FFT // 2 + 1
        mel_min = self._hz_to_mel(self.F_MIN)
        mel_max = self._hz_to_mel(self.F_MAX)
        points = [
            mel_min + i / (self.N_MELS + 1) * (mel_max - mel_min)
            for i in range(self.N_MELS + 2)
        ]
        hz_points = [self._mel_to_hz(m) for m in points]
        bins = [
            int(math.floor(((self.N_FFT + 1) * hz) / _SAMPLE_RATE))
            for hz in hz_points
        ]
        filters = np.zeros((self.N_MELS, n_freqs), dtype=np.float32)
        for m in range(1, self.N_MELS + 1):
            left, center, right = bins[m - 1], bins[m], bins[m + 1]
            for k in range(left, center):
                if 0 <= k < n_freqs and center > left:
                    filters[m - 1, k] = (k - left) / (center - left)
            for k in range(center, right):
                if 0 <= k < n_freqs and right > center:
                    filters[m - 1, k] = (right - k) / (right - center)
        return filters

    def extract_log_mel(self, signal):
        np = self.np
        padded = np.pad(signal, self.N_FFT // 2, mode="reflect")
        n_frames = max(1, int((len(padded) - self.N_FFT) // self.HOP_LENGTH) + 1)
        out = np.empty((n_frames, self.N_MELS), dtype=np.float32)
        for start in range(0, n_frames, 512):
            stop = min(n_frames, start + 512)
            idx = (
                np.arange(start, stop)[:, None] * self.HOP_LENGTH
                + np.arange(self.WIN_LENGTH)[None, :]
            )
            frames = padded[idx] * self.window[None, :]
            spec = np.fft.rfft(frames, n=self.N_FFT, axis=1)
            power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
            out[start:stop] = np.log(power @ self.filters.T + 1e-6)
        mean = float(out.mean())
        std = float(out.std())
        out = (out - mean) / (std + 1e-5)
        return out.astype(np.float32)

    def _tokenize(self, text: str) -> List[str]:
        tokens: List[str] = []
        pattern = re.compile(r"([A-Za-z0-9'\-]+)|([^A-Za-z0-9'\-]+)")
        for match in pattern.finditer((text or "").strip()):
            piece = match.group(0).strip()
            if not piece:
                continue
            if re.fullmatch(r"[A-Za-z0-9'\-]+", piece):
                tokens.append(piece)
                continue
            if any(ch.isspace() for ch in piece):
                tokens.extend(piece.split())
                continue
            clean = "".join(
                ch
                for ch in piece
                if ch.isalnum() or "㐀" <= ch <= "鿿"
            )
            i = 0
            while i < len(clean):
                found = False
                for length in range(min(5, len(clean) - i), 0, -1):
                    word = clean[i:i + length]
                    if word in self.lexicon:
                        tokens.append(word)
                        i += length
                        found = True
                        break
                if not found:
                    tokens.append(clean[i])
                    i += 1
        return tokens

    def _token_phones(self, token: str) -> List[str]:
        entry = (
            self.lexicon.get(token)
            or self.lexicon.get(token.upper())
            or self.lexicon.get(token.lower())
        )
        if entry:
            return list(entry)
        out: List[str] = []
        for ch in token:
            if ch in self.lexicon:
                out.extend(self.lexicon[ch])
            else:
                out.append("<unk>")
        if not any(ph in self.phone2idx and ph != "<unk>" for ph in out):
            return ["<unk>"]
        return out

    def _ctc_align(self, log_probs, phone_ids: List[int]):
        np = self.np
        frames, _ = log_probs.shape
        states = 2 * len(phone_ids) + 1
        path = np.empty(states, dtype=np.int32)
        path[0] = self.blank_id
        for i, pid in enumerate(phone_ids):
            path[2 * i + 1] = pid
            path[2 * i + 2] = self.blank_id
        neg = -1e12
        alpha = np.full(states, neg, dtype=np.float64)
        alpha[0] = log_probs[0, path[0]]
        if states > 1:
            alpha[1] = log_probs[0, path[1]]
        back = np.zeros((frames, states), dtype=np.int8)
        skip_ok = np.zeros(states, dtype=bool)
        for s in range(2, states):
            skip_ok[s] = path[s] != self.blank_id and path[s] != path[s - 2]
        best_total = float(alpha.max())
        for t in range(1, frames):
            candidates = np.full((3, states), neg)
            candidates[0] = alpha
            candidates[1, 1:] = alpha[:-1]
            candidates[2, 2:] = np.where(skip_ok[2:], alpha[:-2], neg)
            choice = np.argmax(candidates, axis=0)
            best = candidates[choice, np.arange(states)]
            alpha = best + log_probs[t, path]
            back[t] = choice
        end = states - 1 if alpha[states - 1] >= alpha[states - 2] else states - 2
        score = float(alpha[end])
        state_seq = np.empty(frames, dtype=np.int32)
        s = int(end)
        for t in range(frames - 1, -1, -1):
            state_seq[t] = s
            if t > 0:
                s -= int(back[t, s])
        frame_phone = np.where(state_seq % 2 == 1, (state_seq - 1) // 2, -1)
        return frame_phone, score / max(1, frames)

    def align(
        self,
        audio,
        text: str,
        tokens: Optional[List[str]] = None,
    ) -> Optional[dict]:
        np = self.np
        try:
            if tokens is None:
                tokens = self._tokenize(text)
            if not tokens:
                return None
            phone_ids: List[int] = []
            token_counts: List[int] = []
            phones: List[str] = []
            if self.sil is not None:
                phones.append(self.sil)
                phone_ids.append(int(self.phone2idx[self.sil]))
            for token in tokens:
                token_phones = self._token_phones(token)
                token_counts.append(len(token_phones))
                for ph in token_phones:
                    phones.append(ph)
                    phone_ids.append(int(self.phone2idx.get(ph, self.unk_id)))
            if self.sil is not None:
                phones.append(self.sil)
                phone_ids.append(int(self.phone2idx[self.sil]))
            if len(phone_ids) + 1 > 3000:
                return None
            mel = self.extract_log_mel(audio)
            if len(mel) < 4:
                return None
            log_probs = self.session.run(None, {"mel": mel[None]})[0]
            if log_probs.shape[0] < len(phone_ids):
                return None
            frame_phone, mean_lp = self._ctc_align(log_probs, phone_ids)
            n = len(phone_ids)
            starts: List[Optional[int]] = [None] * n
            ends: List[Optional[int]] = [None] * n
            for t, occ in enumerate(frame_phone):
                if occ < 0:
                    continue
                if starts[occ] is None:
                    starts[occ] = t
                ends[occ] = t + 1
            matched_phones = sum(1 for x in starts if x is not None)
            # 未分配到的音素用相邻位置补齐
            last = 0
            for i in range(n):
                if starts[i] is None:
                    nxt = None
                    for j in range(i + 1, n):
                        if starts[j] is not None:
                            nxt = j
                            break
                    st = last
                    en = starts[nxt] if nxt is not None else last
                    starts[i] = st
                    ends[i] = max(st, en)
                last = ends[i] or last
            offset = 1 if self.sil is not None else 0
            words = []
            for token, count in zip(tokens, token_counts):
                a = offset
                b = min(n - 1, offset + count - 1)
                if a >= n:
                    break
                s = float(starts[a] or 0) * self.OUTPUT_FRAME_S * 1000.0
                e = float(ends[b] or (starts[b] or 0) + 1) * self.OUTPUT_FRAME_S * 1000.0
                words.append((token, s, e))
                offset += count
            if not words:
                return None
            known_phones = sum(
                1
                for ph in phones
                if ph != "<unk>" and ph in self.phone2idx
            )
            return {
                "words": words,
                "phone_coverage": matched_phones / max(1, n),
                "known_ratio": known_phones / max(1, len(phones)),
                "mean_lp": mean_lp,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("TinyAligner 对齐失败：%s", exc)
            return None


class _LidEngine:
    """Silero 95 语种音频语言识别（9MB ONNX，仅用于防止语言不匹配时乱对齐）。"""

    def __init__(self):
        _ensure_model_paths()
        import numpy as np
        import onnxruntime as ort

        self.np = np
        base = _LID_MODEL_DIR
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(base / "model_fp16.onnx"),
            so,
            providers=["CPUExecutionProvider"],
        )
        with (base / "labels.json").open(encoding="utf-8") as f:
            labels = json.load(f)
        self.codes = [
            str(item.get("code", "")).lower()
            if isinstance(item, dict)
            else ""
            for item in labels
        ]

    def classify(self, samples: np.ndarray) -> Optional[dict]:
        np = self.np
        try:
            x = np.asarray(samples, dtype=np.float32)
            if len(x) < _SAMPLE_RATE // 2:
                return None
            logits = self.session.run(None, {"input": x[None]})[0][0]
            logits = np.asarray(logits, dtype=np.float64)
            logits = logits - logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()
            scores: Dict[str, float] = {}
            for code, prob in zip(self.codes, probs):
                if code:
                    scores[code] = scores.get(code, 0.0) + float(prob)
            if not scores:
                return None
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            code, conf = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            return {
                "code": code,
                "confidence": float(conf),
                "margin": float(conf - second),
                "scores": scores,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("音频语言识别失败：%s", exc)
            return None


_LID_ENGINE: Optional[_LidEngine] = None
_CAVA_ENGINE: Optional[_CavaEngine] = None
_TINY_ENGINE: Optional[_TinyEngine] = None


def _get_cava() -> _CavaEngine:
    global _CAVA_ENGINE
    if _CAVA_ENGINE is None:
        _CAVA_ENGINE = _CavaEngine()
    return _CAVA_ENGINE


def _get_tiny() -> _TinyEngine:
    global _TINY_ENGINE
    if _TINY_ENGINE is None:
        _TINY_ENGINE = _TinyEngine()
    return _TINY_ENGINE


def _lid_available() -> bool:
    return (
        (_LID_MODEL_DIR / "model_fp16.onnx").is_file()
        and (_LID_MODEL_DIR / "labels.json").is_file()
    )


def _get_lid() -> _LidEngine:
    global _LID_ENGINE
    if _LID_ENGINE is None:
        _LID_ENGINE = _LidEngine()
    return _LID_ENGINE


def _detect_audio_language(
    media_path: str, duration_ms: int, cancel=None
) -> Optional[dict]:
    """抽取几段音频识别主要语种；置信度低或识别失败返回 None。"""
    if not _lid_available():
        return None
    try:
        engine = _get_lid()
    except Exception as exc:  # noqa: BLE001
        logger.warning("加载音频语言识别模型失败：%s", exc)
        return None
    total_ms = int(duration_ms or 0)
    if total_ms <= 0:
        return None
    if total_ms <= 15000:
        starts = [0]
        win_ms = min(8000, total_ms)
    else:
        starts = [
            max(0, int(total_ms * 0.15) - 2500),
            max(0, int(total_ms * 0.50) - 2500),
            max(0, int(total_ms * 0.85) - 2500),
        ]
        win_ms = 5000
    combined: Dict[str, float] = {}
    weight_sum = 0.0
    for start in starts:
        if cancel is not None and cancel():
            raise RuntimeError("已取消")
        end = min(total_ms, start + win_ms)
        if end - start < 1200:
            continue
        try:
            samples = _decode_audio_16k(media_path, start, end, cancel=cancel)
        except Exception as exc:  # noqa: BLE001
            logger.warning("语言识别解码失败：%s", exc)
            continue
        if len(samples) < _SAMPLE_RATE:
            continue
        np = _get_engine_numpy()
        audio = samples.astype(np.float32) / 32768.0
        # 跳过几乎无声的片段
        if float(np.sqrt(np.mean(audio * audio))) < 0.003:
            continue
        info = engine.classify(audio)
        if not info:
            continue
        # 低置信度片段降低权重，避免纯音乐/音效把结果带偏
        weight = max(0.05, float(info["confidence"]))
        if info["confidence"] < 0.35:
            weight = 0.05
        for code, prob in info["scores"].items():
            combined[code] = combined.get(code, 0.0) + prob * weight
        weight_sum += weight
    if not combined or weight_sum <= 0:
        return None
    ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(combined.values()) or 1.0
    code, value = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    conf = value / total
    margin = (value - second) / total
    if conf < 0.5 or margin < 0.2:
        return None
    return {"code": code, "confidence": conf, "margin": margin}


# ---------------------------------------------------------------------------
# 候选筛选与模型校正
# ---------------------------------------------------------------------------


def _find_candidates(
    segments: List[ASRDataSeg], speech_ranges: List[Tuple[int, int]]
) -> List[int]:
    if not speech_ranges:
        return []
    probe = [
        ASRDataSeg(seg.text, int(seg.start_time), int(seg.end_time))
        for seg in segments
    ]
    align_segments_to_speech(probe, speech_ranges)
    candidates = []
    for idx, (old, new) in enumerate(zip(segments, probe)):
        if (
            abs(int(new.start_time) - int(old.start_time)) >= _MIN_CHANGE_MS
            or abs(int(new.end_time) - int(old.end_time)) >= _MIN_CHANGE_MS
        ):
            candidates.append(idx)
    return candidates


def _script_engine(text: str, lang: str = "") -> Optional[str]:
    """返回该段文字应该使用的引擎：cava / tiny / None(不支持)。"""
    text = text or ""
    if not text.strip():
        return None
    if _contains_kana_or_hangul(text):
        return None
    if _contains_han(text):
        return "tiny"
    if _contains_other_script(text):
        return None
    # TinyAligner 支持英文且速度更快
    if (lang or "").lower() == "en":
        return "tiny"
    return "cava"


_CONTEXT_MS = 12000
_CLUSTER_MERGE_GAP_MS = 20000


def _build_clusters(
    candidates: List[int], segments: List[ASRDataSeg]
) -> List[dict]:
    ordered = sorted(
        candidates, key=lambda i: (int(segments[i].start_time), i)
    )
    clusters: List[dict] = []
    for idx in ordered:
        start = int(segments[idx].start_time)
        end = int(segments[idx].end_time)
        if clusters and start <= clusters[-1]["end"] + _CLUSTER_MERGE_GAP_MS:
            clusters[-1]["indices"].append(idx)
            clusters[-1]["end"] = max(clusters[-1]["end"], end)
        else:
            clusters.append({"start": start, "end": end, "indices": [idx]})
    return clusters


def _cluster_segments(
    segments: List[ASRDataSeg],
    cluster: dict,
    kind: str,
    lang: str,
) -> List[int]:
    context_start = max(0, int(cluster["start"]) - _CONTEXT_MS)
    context_end = int(cluster["end"]) + _CONTEXT_MS
    selected: List[int] = []
    for idx, seg in enumerate(segments):
        if int(seg.end_time) < context_start or int(seg.start_time) > context_end:
            continue
        if not (seg.text or "").strip():
            continue
        if _script_engine(seg.text or "", lang) != kind:
            continue
        selected.append(idx)
    return selected


def _accept_proposal(
    old_start: int,
    old_end: int,
    new_start: int,
    new_end: int,
    duration_ms: int,
) -> bool:
    if duration_ms and duration_ms > 0:
        new_end = min(new_end, int(duration_ms))
    new_start = max(0, new_start)
    new_end = max(0, new_end)
    old_dur = max(1, old_end - old_start)
    new_dur = max(0, new_end - new_start)
    if new_dur < 40:
        return False
    # 短字幕的容差调小，否则几十毫秒的偏差会被直接忽略，
    # 看起来就像 0.x 秒的字幕没有校正。
    if old_dur < 1200:
        min_change = max(30, min(120, int(old_dur * 0.1)))
    else:
        min_change = _MIN_CHANGE_MS
    if (
        abs(new_start - old_start) < min_change
        and abs(new_end - old_end) < min_change
    ):
        return False
    if (
        abs(new_start - old_start) > _MAX_SHIFT_MS
        or abs(new_end - old_end) > _MAX_SHIFT_MS
    ):
        return False
    ratio = new_dur / old_dur
    if old_dur < 1200:
        # 转录给短字幕的时间经常被严重压缩（例如只给了 60~100ms，
        # 实际语音有 1~2 秒），也可能把很短的字幕时间拉得很长；
        # 短字幕只要模型给出 40ms~5s 的明确跨度就采用，不再按原倍率拦截。
        if new_dur > 5000:
            return False
    elif ratio > 6.0:
        return False
    return True


def compute_model_alignment(
    segments: List[ASRDataSeg],
    media_path: str,
    peaks: Optional[List[float]] = None,
    bucket_ms: int = 20,
    duration_ms: int = 0,
    progress: Optional[Callable[[int, int, str], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> ModelAlignResult:
    """用本地小模型校正字幕时间轴，返回修正建议。

    按时间把字幕切成若干块，每块带上前后几条字幕作为上下文，
    对整块文字做强制对齐，避免单条字幕强行对齐时尾词飘到别处。
    """
    del peaks, bucket_ms  # 不再依赖音量阈值筛选，模型直接对齐全部字幕
    result = ModelAlignResult()
    if not segments or not media_path or not Path(media_path).is_file():
        result.message = "没有可校正的字幕或音频"
        return result
    if not models_available():
        result.message = "对齐模型文件不完整"
        return result

    if progress is not None:
        progress(0, 0, "正在识别音频语言…")

    # 先识别音频语种，避免把中文译文硬对齐到英语/法语语音后时间轴全乱。
    total_duration_ms = int(duration_ms or 0)
    if total_duration_ms <= 0:
        total_duration_ms = max(
            (int(seg.end_time) for seg in segments), default=0
        )
    audio_lang: Optional[dict] = None
    try:
        audio_lang = _detect_audio_language(
            media_path, total_duration_ms, cancel=cancel
        )
    except Exception as exc:  # noqa: BLE001
        if cancel is not None and cancel():
            result.message = "已取消"
            return result
        logger.warning("识别音频语言失败：%s", exc)
    audio_code = audio_lang["code"] if audio_lang else ""

    # 双语字幕里如果原文和译文顺序颠倒，优先用与音频语言一致的那一列。
    chosen_texts: List[str] = []
    for seg in segments:
        primary = (seg.text or "").strip()
        alt = (getattr(seg, "translated_text", "") or "").strip()
        if alt and not primary:
            primary = alt
        elif audio_code and primary and alt:
            primary_lang = _guess_text_language(primary)
            alt_lang = _guess_text_language(alt)
            primary_ok = _languages_compatible(primary_lang, audio_code) or (
                _text_matches_audio_script(primary, audio_code)
            )
            alt_ok = _languages_compatible(alt_lang, audio_code) or (
                _text_matches_audio_script(alt, audio_code)
            )
            if not primary_ok and alt_ok:
                primary = alt
        chosen_texts.append(primary)

    all_text = " ".join(t for t in chosen_texts[:400] if t)
    lang_weights: Dict[str, int] = {}
    for text in chosen_texts[:400]:
        code = _guess_text_language(text)
        if code:
            lang_weights[code] = lang_weights.get(code, 0) + len(text)
    text_lang = (
        max(lang_weights.items(), key=lambda kv: kv[1])[0]
        if lang_weights
        else _guess_text_language(all_text)
    )
    if audio_code and text_lang and not _languages_compatible(
        text_lang, audio_code
    ):
        result.message = (
            f"检测到字幕语言（{_language_name(text_lang)}）与音频语言"
            f"（{_language_name(audio_code)}）不一致，无法按文字校正时间轴，"
            "字幕未做任何修改。翻译字幕请使用原文语言的字幕校正。"
        )
        result.processed_count = 0
        return result
    lang = _guess_language(all_text)

    # 按字幕文字选择引擎并切块
    plans: List[dict] = []
    total_candidates = 0
    for kind, engine_name, chunk_ms in (
        ("tiny", "TinyAligner", 45000),
        ("cava", "CavaAlign", 60000),
    ):
        indices = [
            i for i, text in enumerate(chosen_texts)
            if text and _script_engine(text, lang) == kind
        ]
        if not indices:
            continue
        # 按字幕文件里的顺序（逻辑上的时间顺序）拼接文字，
        # 不用被跑偏的时间排序，否则相邻两句文字会颠倒。
        ordered = list(indices)
        chunks: List[List[int]] = []
        current: List[int] = []
        chunk_start = 0
        for idx in ordered:
            seg = segments[idx]
            start = int(seg.start_time)
            end = int(seg.end_time)
            if current and end - chunk_start > chunk_ms:
                chunks.append(current)
                current = []
            if not current:
                chunk_start = start
            current.append(idx)
        if current:
            chunks.append(current)
        for core in chunks:
            first_pos = ordered.index(core[0])
            last_pos = ordered.index(core[-1])
            core_start = int(segments[core[0]].start_time)
            core_end = max(int(segments[i].end_time) for i in core)
            before: List[int] = []
            pos = first_pos - 1
            while pos >= 0 and len(before) < 3:
                idx = ordered[pos]
                if core_start - int(segments[idx].end_time) > 10000:
                    break
                before.append(idx)
                pos -= 1
            after: List[int] = []
            pos = last_pos + 1
            while pos < len(ordered) and len(after) < 3:
                idx = ordered[pos]
                if int(segments[idx].start_time) - core_end > 10000:
                    break
                after.append(idx)
                pos += 1
            selected = list(reversed(before)) + core + after
            plans.append(
                {
                    "kind": kind,
                    "engine_name": engine_name,
                    "core": core,
                    "selected": selected,
                }
            )
            total_candidates += len(core)
    result.candidate_count = total_candidates
    if not plans or total_candidates == 0:
        result.message = "没有可校正的字幕"
        return result

    total = total_candidates
    processed = 0
    proposals: Dict[int, Tuple[int, int, str, float]] = {}
    unstable_chunks = 0
    for plan in plans:
        if cancel is not None and cancel():
            result.message = "已取消"
            return result
        kind = plan["kind"]
        engine_name = plan["engine_name"]
        core: List[int] = plan["core"]
        selected: List[int] = plan["selected"]
        if progress is not None:
            progress(
                processed,
                total,
                f"正在用 {engine_name} 对齐"
                f"第 {processed + 1}/{total} 条…",
            )
        # 截取这一段字幕的音频（前后多留 2.5 秒，覆盖跑偏的字幕）
        audio_start = max(
            0,
            min(int(segments[i].start_time) for i in selected)
            - _WINDOW_PAD_MS,
        )
        audio_end = (
            max(int(segments[i].end_time) for i in selected)
            + _WINDOW_PAD_MS
        )
        if duration_ms and duration_ms > 0:
            audio_end = min(audio_end, int(duration_ms))
        if audio_end - audio_start < 400:
            processed += len(core)
            continue
        try:
            samples = _decode_audio_16k(
                media_path, audio_start, audio_end, cancel=cancel
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("解码音频失败：%s", exc)
            processed += len(core)
            continue
        if len(samples) < _SAMPLE_RATE // 4:
            processed += len(core)
            continue
        np = _get_engine_numpy()
        audio = samples.astype(np.float32) / 32768.0
        texts = [
            (chosen_texts[i] or "").strip().replace("\r", " ").replace("\n", " ")
            for i in selected
        ]

        if kind == "tiny":
            if _TINY_ENGINE is None:
                try:
                    _get_tiny()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("加载 TinyAligner 失败：%s", exc)
                    processed += len(core)
                    continue
            engine = _TINY_ENGINE
            counts = [len(engine._tokenize(t)) for t in texts]
            flat_tokens: List[str] = []
            for seg_text in texts:
                flat_tokens.extend(engine._tokenize(seg_text))
            total_words = len(flat_tokens)
            if total_words <= 0:
                processed += len(core)
                continue
            aligned = engine.align(
                audio, " ".join(texts), tokens=flat_tokens
            )
            if aligned is not None and (
                aligned["known_ratio"] < 0.8
                or aligned["phone_coverage"] < 0.85
                or aligned["mean_lp"] < -4.0
            ):
                aligned = None
        else:
            if _CAVA_ENGINE is None:
                try:
                    _get_cava()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("加载 CavaAlign 失败：%s", exc)
                    processed += len(core)
                    continue
            engine = _CAVA_ENGINE
            counts = [engine.word_count(t, lang) for t in texts]
            total_words = sum(counts)
            joined_text = " ".join(t for t in texts if t)
            if total_words <= 0 or not joined_text:
                processed += len(core)
                continue
            aligned = engine.align(audio, joined_text, lang)
            if aligned is not None and (
                aligned["is_probable_mismatch"]
                or aligned["measured_ratio"] < 0.5
                or aligned["spoken_fraction"] < 0.5
            ):
                aligned = None

        if aligned is None:
            processed += len(core)
            continue
        if len(aligned["words"]) != total_words:
            logger.warning(
                "%s 对齐词数不一致：%s != %s",
                engine_name, len(aligned["words"]), total_words,
            )
            processed += len(core)
            continue

        offsets: List[int] = []
        cursor = 0
        for count in counts:
            offsets.append(cursor)
            cursor += count
        pos_by_index = {idx: pos for pos, idx in enumerate(selected)}
        chunk_props: Dict[int, Tuple[int, int, str, float]] = {}
        for idx in core:
            pos = pos_by_index.get(idx)
            if pos is None:
                continue
            offset = offsets[pos]
            count = counts[pos]
            if count <= 0:
                continue
            subset = aligned["words"][offset: offset + count]
            if not subset:
                continue
            if kind == "cava":
                measured = [w for w in subset if w[3]]
                if len(measured) < max(1, int(count * 0.25)):
                    continue
                new_start = int(round(audio_start + measured[0][1]))
                new_end = int(round(audio_start + measured[-1][2]))
                confidence = (
                    aligned["measured_ratio"]
                    + aligned["spoken_fraction"]
                ) / 2.0
            else:
                new_start = int(round(audio_start + subset[0][1]))
                new_end = int(round(audio_start + subset[-1][2]))
                confidence = aligned["phone_coverage"] * aligned["known_ratio"]
            seg = segments[idx]
            old_start, old_end = int(seg.start_time), int(seg.end_time)
            if _accept_proposal(
                old_start, old_end, new_start, new_end, duration_ms
            ):
                chunk_props[idx] = (
                    new_start, new_end, engine_name, confidence
                )

        # 同一块里如果大量字幕出现方向相反的大幅移动，说明这块对齐结果不可靠
        # （通常是字幕语言与音频不符或音频里有大段非语音），整块放弃。
        # 只有少数几条大幅修正时可能是转录本身把短字幕放错了位置，应保留。
        start_shifts = [
            chunk_props[idx][0] - int(segments[idx].start_time)
            for idx in core
            if idx in chunk_props
        ]
        large_shifts = [s for s in start_shifts if abs(s) > 1000]
        unreliable = (
            len(start_shifts) >= 4
            and len(large_shifts) >= 3
            and len(large_shifts) * 2 >= len(start_shifts)
            and any(s > 1000 for s in large_shifts)
            and any(s < -1000 for s in large_shifts)
        )
        if unreliable:
            unstable_chunks += 1
        else:
            proposals.update(chunk_props)
        processed += len(core)
        if progress is not None:
            progress(
                processed, total,
                f"已处理 {processed}/{total} 条…",
            )

    # 把建议应用到副本上并消解与相邻字幕的重叠。
    # 多轮处理：某条被相邻挤得太短回退后，邻居也可能需要重新避让，
    # 避免回退后的原时间又和已调整的邻居叠在一起、看起来像被合并。
    originals = [
        (int(seg.start_time), int(seg.end_time)) for seg in segments
    ]
    times = list(originals)
    for idx, (ns, ne, _engine, _conf) in proposals.items():
        times[idx] = (ns, ne)
    active = set(proposals)
    for _ in range(6):
        changed_any = False
        for i in range(len(times) - 1):
            s1, e1 = times[i]
            s2, e2 = times[i + 1]
            if e1 <= s2:
                continue
            left_active = i in active
            right_active = (i + 1) in active
            if left_active and right_active:
                boundary = (e1 + s2) // 2
                boundary = max(s1 + 30, min(boundary, e2 - 30))
                if boundary <= s1 or boundary >= e2:
                    boundary = s2
                if (s1, boundary) != times[i] or (boundary, e2) != times[i + 1]:
                    times[i] = (s1, boundary)
                    times[i + 1] = (boundary, e2)
                    changed_any = True
            elif left_active:
                if s2 > s1:
                    times[i] = (s1, s2)
                    changed_any = True
            elif right_active:
                if e2 > e1:
                    times[i + 1] = (e1, e2)
                    changed_any = True
        for idx in list(active):
            s, e = times[idx]
            orig_s, orig_e = originals[idx]
            old_dur = max(1, orig_e - orig_s)
            min_len = max(30, min(60, int(old_dur * 0.1)))
            if e - s < min_len or e <= s:
                times[idx] = (orig_s, orig_e)
                active.discard(idx)
                changed_any = True
        if not changed_any:
            break

    changes: Dict[int, Tuple[int, int, str, float]] = {}
    for idx in sorted(active):
        ns, ne = times[idx]
        orig_s, orig_e = originals[idx]
        if ns == orig_s and ne == orig_e:
            continue
        _ns, _ne, engine_name, confidence = proposals[idx]
        changes[idx] = (ns, ne, engine_name, confidence)
        result.engine_counts[engine_name] = (
            result.engine_counts.get(engine_name, 0) + 1
        )

    result.changes = changes
    result.processed_count = processed
    if not changes and unstable_chunks:
        result.message = (
            f"模型对齐结果不稳定，已跳过 {unstable_chunks} 个可疑片段，"
            "未修改字幕时间轴。"
        )
    if progress is not None:
        progress(total, total, "校正完成")
    return result


def _get_engine_numpy():
    _ensure_model_paths()
    import numpy as np

    return np
