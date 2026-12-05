"""自动语言检测：从一段识别文本判断主要语言。"""

from typing import Optional, Tuple

from .asr_data import ASRData


def normalize_language_code(code: str) -> str:
    """把 langdetect 的代码规范化成 Whisper 能接受的形式。"""
    key = (code or "").strip().lower().replace("_", "-")
    if not key:
        return ""
    # zh-cn / zh-tw / pt-br 等地区变体，Whisper 用主语言代码即可
    return key.split("-")[0]


def detect_text_language(
    text: str, min_length: int = 12
) -> Tuple[Optional[str], float]:
    """检测文本的主要语言，返回 (语言代码, 置信度)。"""
    sample = (text or "").strip()
    if len(sample) < min_length:
        return None, 0.0
    try:
        from langdetect import DetectorFactory, detect_langs

        # 固定随机种子，保证同一段文字每次检测结果一致
        DetectorFactory.seed = 0
        results = detect_langs(sample[:8000])
        if not results:
            return None, 0.0
        top = results[0]
        code = normalize_language_code(top.lang)
        return (code or None), float(top.prob)
    except Exception:
        return None, 0.0


def detect_asr_language(
    asr_data: ASRData, min_length: int = 12
) -> Tuple[Optional[str], float]:
    """从识别结果判断整段音频的主要语言。"""
    if not asr_data or not asr_data.segments:
        return None, 0.0
    text = " ".join(
        (seg.text or "").strip()
        for seg in asr_data.segments
        if (seg.text or "").strip()
    )
    return detect_text_language(text, min_length=min_length)
