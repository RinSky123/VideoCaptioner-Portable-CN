"""把字幕整理成"一句一条"。

ASR 和断句器经常出现两种相反的问题：

- 一条字幕里塞了好几句：``Oh, handsome one at that. Hero. Get out.``
- 一句话被停顿拆成两半：``Why didn't you say`` + ``so?``

这里做最后一次确定性整理：
1. 没说完的相邻片段先拼回去（只拼缺少句末标点、间隔不算太远的）；
2. 再按句末标点切成一句一条；
3. 拆分后的时间按文本长度比例分配。
"""

import re
from typing import List, Optional, Tuple

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.utils.text_utils import is_mainly_cjk, is_pure_punctuation

_SENTENCE_END = set(".!?…。！？")
_CJK_SENTENCE_END = set("。！？…")
_CLAUSE_END = set(",;:，；：—-–")
_CLOSERS = set("\"'”’」』）)]】》")

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs",
    "etc", "e.g", "i.e", "a.m", "p.m", "u.s", "u.k", "no",
}


def _period_is_not_sentence_end(text: str, pos: int) -> bool:
    """判断英文句点是不是缩写、首字母缩写或小数点。"""
    if text.startswith("...", max(0, pos - 1)):
        return False
    if pos > 0 and pos + 1 < len(text):
        if text[pos - 1].isdigit() and text[pos + 1].isdigit():
            return True

    match = re.search(r"([A-Za-z][A-Za-z.]*)$", text[:pos])
    if not match:
        return False
    token = match.group(1).rstrip(".")
    if token.lower() in _ABBREVIATIONS:
        return True
    parts = token.split(".")
    return len(parts) > 1 and all(len(part) == 1 for part in parts)


def _sentence_boundaries(text: str) -> List[int]:
    """返回句末标点之后的切分位置（不包含尾随空格）。"""
    boundaries: List[int] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch not in _SENTENCE_END:
            i += 1
            continue

        if ch == "." and text.startswith("...", i):
            j = i + 3
            while j < n and text[j] == ".":
                j += 1
        else:
            j = i + 1
            while j < n and text[j] in _SENTENCE_END:
                j += 1

        # 把右引号、右括号等一起算进这一句
        k = j
        while k < n and text[k] in _CLOSERS:
            k += 1

        # 英文标点后面必须跟空格、结尾或右引号，避免把 3.5 / U.S. 切开
        if ch not in _CJK_SENTENCE_END:
            if k < n and not text[k].isspace() and text[k] not in _CLOSERS:
                i = j
                continue
            if ch == "." and _period_is_not_sentence_end(text, i):
                i = j
                continue

        # 前面必须有实际文字，避免把纯标点当成一句
        if text[:i].strip():
            boundaries.append(k)
        i = k

    return boundaries


def split_sentences(text: str) -> List[str]:
    """按句末标点切句；没有标点时原样返回一条。"""
    text = (text or "").strip()
    if not text:
        return []
    boundaries = _sentence_boundaries(text)
    if not boundaries:
        return [text]

    pieces: List[str] = []
    start = 0
    for boundary in boundaries:
        piece = text[start:boundary].strip()
        if piece:
            pieces.append(piece)
        start = boundary
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces or [text]


_CLAUSE_CHARS = "，,、；;：:—-–"
# 只在从句末尾断开；「は/が/を/に/で/と/も/へ/や/の」这类
# 格助词后面切开会把主语留在上一句末尾，不再作为断点。
_CJK_BREAK_WORDS = (
    "から", "まで", "ので", "けど", "けれど", "たら", "なら",
    "って", "ても", "のに", "て",
)

# 这些词前面适合断开：新一句从那一个词开始。
_CJK_CLAUSE_STARTS = (
    "但是", "可是", "不过", "所以", "因此", "因为", "如果", "要是",
    "虽然", "即使", "然后", "接着", "而且", "并且", "于是", "否则",
    "然而", "结果",
)

# 主语/指示词前断开，避免「…我」「…这」留在上一句末尾。
_CJK_SUBJECT_STARTS = (
    "我们", "你们", "他们", "她们", "它们", "咱们",
    "我", "你", "他", "她", "它", "您", "这", "那",
)


# 英文的从句起点：在这些词前面断开，下一行自成一句
_EN_CLAUSE_WORDS = {
    "because", "but", "and", "so", "which", "that", "who", "whom",
    "whose", "when", "while", "if", "although", "though", "unless",
    "whereas", "since", "before", "after", "until", "once",
}

# 主语/限定词：断在它们后面会把主语甩到上一行末尾
_EN_SUBJECT_STARTS = {
    "i", "we", "you", "he", "she", "it", "they", "this", "that",
    "these", "those", "the", "a", "an", "my", "your", "his", "her",
    "its", "our", "their", "there", "someone", "somebody",
    "everyone", "nobody", "nothing",
}


def _safe_cjk_split(text: str) -> int:
    """给 CJK 长句找一个尽量自然的切分点。

    优先级：标点后 > 连词前 > 主语前 > 从句助词后。
    这样切出来的两行各自是完整的语块，不会只剩一个主语挂在上一行末尾。
    """
    middle = len(text) // 2
    scored: List[tuple] = []  # (切分点, 额外代价)

    def add(pos: int, penalty: int) -> None:
        if 0 < pos < len(text) - 1:
            scored.append((pos, penalty))

    for index, char in enumerate(text):
        if char in _CLAUSE_CHARS:
            add(index + 1, 0)
    for word in _CJK_CLAUSE_STARTS:
        start = 0
        while True:
            index = text.find(word, start)
            if index < 0:
                break
            add(index, 60)
            start = index + 1
    for word in _CJK_SUBJECT_STARTS:
        start = 0
        while True:
            index = text.find(word, start)
            if index < 0:
                break
            add(index, 80)
            start = index + 1
    for word in _CJK_BREAK_WORDS:
        start = 0
        while True:
            index = text.find(word, start)
            if index < 0:
                break
            add(index + len(word), 120)
            start = index + 1

    if scored:
        return min(scored, key=lambda item: abs(item[0] - middle) + item[1])[0]
    return max(1, min(len(text) - 1, middle))


# 两边都够长时，即使整句没超过字数上限，也在逗号处断开。
# 例如“I went to the store yesterday, and then I met my old friend.”
MIN_EN_CLAUSE_WORDS = 6
MIN_CJK_CLAUSE_CHARS = 6
_CLAUSE_DELIMITERS = "，,；;：:——"


def _split_balanced_clause(
    text: str, min_en: int = MIN_EN_CLAUSE_WORDS,
    min_cjk: int = MIN_CJK_CLAUSE_CHARS,
) -> List[str]:
    """把“前半句、后半句”都够长的句子在逗号处强行断开。

    短句、列举（apples, bananas, oranges）不会拆，
    因为其中一边太短，避免把正常句子切碎。
    """
    cjk = is_mainly_cjk(text)
    # (切分点, 后半句起点)：前半句保留逗号，后半句从标点之后开始
    candidates: List[tuple] = []
    if cjk:
        for index, char in enumerate(text):
            if char in _CLAUSE_DELIMITERS and 0 < index < len(text) - 1:
                left = text[:index].strip()
                right = text[index + 1:].strip()
                if (
                    sum(1 for c in left if not c.isspace() and c not in _CLAUSE_DELIMITERS) >= min_cjk
                    and sum(1 for c in right if not c.isspace() and c not in _CLAUSE_DELIMITERS) >= min_cjk
                ):
                    candidates.append((index, index + 1))
    else:
        for match in re.finditer(r"[,;:]\s+|—|–", text):
            index = match.start()
            left = text[:match.end()].strip()
            right = text[match.end():].strip()
            if (
                len(left.split()) >= min_en
                and len(right.split()) >= min_en
            ):
                candidates.append((index, match.end()))

    if not candidates:
        return [text]

    middle = len(text) // 2
    cut, right_start = min(candidates, key=lambda item: abs(item[0] - middle))
    left = text[:right_start].strip()
    right = text[right_start:].strip()
    if not left or not right:
        return [text]
    return [left, right]


def _split_long_text(
    text: str, max_cjk: int, max_english: int
) -> List[str]:
    """超长单句再拆小；英文只在词边界拆，绝不切断单词。"""
    text = text.strip()
    if not text:
        return []

    # 先看是不是“两段都够长”的并列句：即使总长度没超限也断开
    clause_parts = _split_balanced_clause(text)
    if len(clause_parts) > 1:
        result: List[str] = []
        for part in clause_parts:
            result.extend(_split_long_text(part, max_cjk, max_english))
        return result

    if is_mainly_cjk(text):
        if len(text) <= max_cjk:
            return [text]
        pos = _safe_cjk_split(text)
        return (
            _split_long_text(text[:pos].strip(), max_cjk, max_english)
            + _split_long_text(text[pos:].strip(), max_cjk, max_english)
        )

    words = text.split()
    if len(words) <= max_english:
        return [text]

    middle = len(words) // 2
    scored: List[tuple] = []  # (切分点/下一行起点, 额外代价)

    def add(pos: int, penalty: int) -> None:
        if 0 < pos < len(words) - 1:
            scored.append((pos, penalty))

    for index, word in enumerate(words[:-1]):
        if word and word[-1] in _CLAUSE_CHARS:
            add(index + 1, 0)
    for index, word in enumerate(words[1:], start=1):
        lowered = word.strip(".,;:!?\"'()").lower()
        if lowered in _EN_CLAUSE_WORDS:
            add(index, 60)
        elif lowered in _EN_SUBJECT_STARTS:
            add(index, 80)
    # 上一行以 “the / my / I / we…” 这类主语或限定词结尾也很别扭
    for index, word in enumerate(words[:-1]):
        if word.strip(".,;:!?\"'()").lower() in _EN_SUBJECT_STARTS:
            add(index + 1, 140)

    if scored:
        cut = min(scored, key=lambda item: abs(item[0] - middle) + item[1])[0]
    else:
        cut = max(1, min(len(words) - 1, middle))

    return (
        _split_long_text(" ".join(words[:cut]), max_cjk, max_english)
        + _split_long_text(" ".join(words[cut:]), max_cjk, max_english)
    )


# 这些词开头通常意味着新的一句开始，不能并进上一句
_EN_SENTENCE_STARTERS = {
    # 英语
    "i", "we", "you", "he", "she", "it", "they", "this", "that",
    "there", "who", "what", "when", "where", "why", "how",
    "no", "yes", "not",
    # 西班牙语 / 法语 / 德语的主语代词（小写形式）
    "yo", "tu", "él", "ella", "nosotros", "nosotras", "ustedes",
    "ellos", "ellas",
    "je", "il", "elle", "nous", "vous", "ils", "elles",
    "ich", "du", "er", "sie", "es", "wir", "ihr",
}


def _starts_new_sentence(text: str) -> bool:
    """粗略判断这一段是不是新一句的开头。

    有大小写的语言看首字母；首词是主语/疑问词也算。
    以前这里只看“短尾巴”，结果把“我不知道”这种主语直接
    并到了上一句末尾。
    """
    stripped = (text or "").strip().lstrip("\"'“”‘’(")
    if not stripped:
        return False
    if stripped[0].isupper():
        return True
    first = stripped.split()[0].strip(".,;:!?\"'()").lower()
    return first in _EN_SENTENCE_STARTERS


def _ends_with_sentence_punct(text: str) -> bool:
    stripped = (text or "").rstrip()
    while stripped and stripped[-1] in _CLOSERS:
        stripped = stripped[:-1].rstrip()
    if not stripped:
        return False
    if stripped[-1] in _CJK_SENTENCE_END:
        return True
    if stripped.endswith("..."):
        return True
    if stripped[-1] in ".!?":
        if stripped[-1] == "." and _period_is_not_sentence_end(
            stripped, len(stripped) - 1
        ):
            return False
        return True
    return False


def _ends_with_clause_punct(text: str) -> bool:
    stripped = (text or "").rstrip()
    while stripped and stripped[-1] in _CLOSERS:
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in _CLAUSE_END


def _join_text(left: str, right: str) -> str:
    left = (left or "").strip()
    right = (right or "").strip()
    if not left:
        return right
    if not right:
        return left
    if is_mainly_cjk(left) and is_mainly_cjk(right):
        return left + right
    return left + " " + right


def _allocate_times(
    texts: List[str], start: int, end: int
) -> List[Tuple[int, int]]:
    """按文本长度比例分配时间，保证首尾和顺序不变。"""
    if not texts:
        return []
    if len(texts) == 1:
        return [(start, max(start + 1, end))]

    duration = max(end - start, len(texts))
    weights = [max(len(text.strip()), 1) for text in texts]
    total = sum(weights)
    times: List[Tuple[int, int]] = []
    cursor = start
    consumed = 0
    for index, weight in enumerate(weights):
        consumed += weight
        if index == len(weights) - 1:
            piece_end = end
        else:
            piece_end = start + int(duration * consumed / total)
        piece_end = max(cursor + 1, min(piece_end, end))
        times.append((cursor, piece_end))
        cursor = piece_end
    times[-1] = (times[-1][0], max(times[-1][0] + 1, end))
    return times


def _allocate_text(text: str, weights: List[int]) -> List[str]:
    """按权重把一段译文切开；中文按字、英文按词，切下来的拼回去仍是原文。"""
    text = text or ""
    if len(weights) <= 1:
        return [text]
    words = _words(text)
    if len(words) < len(weights):
        # 词太少切不开：整段放第一条，其余为空，由调用方兜底
        return [text] + [""] * (len(weights) - 1)
    joiner = "" if is_mainly_cjk(text) else " "
    total = sum(max(1, w) for w in weights)
    pieces: List[str] = []
    previous = 0
    consumed = 0
    left = len(weights)
    for weight in weights[:-1]:
        consumed += max(1, weight)
        left -= 1
        cursor = int(round(len(words) * consumed / total))
        cursor = max(previous + 1, min(cursor, len(words) - left))
        pieces.append(joiner.join(words[previous:cursor]))
        previous = cursor
    pieces.append(joiner.join(words[previous:]))
    return pieces


def normalize_sentences(
    asr_data: ASRData,
    max_word_count_cjk: int = 25,
    max_word_count_english: int = 18,
    max_unfinished_gap_ms: int = 2000,
    preserve_translation: bool = False,
) -> ASRData:
    """整理字幕：先补回被停顿拆开的半句，再按句末标点一句一条。

    单句仍然过长时才继续拆：CJK 尽量在助词/标点处切，
    英文只在词边界切，绝不会把一个英文单词切成两半。
    """
    if not asr_data.segments or asr_data.is_word_timestamp():
        return asr_data

    # 1. 把"没说完"的相邻片段拼回去
    merged: List[ASRDataSeg] = []
    for seg in asr_data.segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        # 纯标点单独成段时，并到上一句末尾，别生成一条只有"."的字幕
        if is_pure_punctuation(text):
            if merged:
                merged[-1].text = merged[-1].text.rstrip() + text
                merged[-1].end_time = max(merged[-1].end_time, seg.end_time)
            continue
        current = ASRDataSeg(
            text=text,
            start_time=seg.start_time,
            end_time=seg.end_time,
            translated_text=seg.translated_text,
        )
        if not merged:
            merged.append(current)
            continue

        previous = merged[-1]
        # 已经译好的条目（语义球回填）：译文按碎片摊开，同一句的几段
        # 先拼回整句，再按「一句一条」显示；跨了明显停顿（≥0.8 秒）才断开。
        if preserve_translation and previous.translated_text and current.translated_text:
            gap = current.start_time - previous.end_time
            room = (
                max(1, max_word_count_cjk) * 2
                if is_mainly_cjk(previous.text)
                else max(1, max_word_count_english) * 2
            )
            words = (
                len(previous.text) + len(current.text)
                if is_mainly_cjk(previous.text)
                else len(previous.text.split()) + len(current.text.split())
            )
            # 译文之间没有明显停顿、长度也还放得下：拼回同一句，
            # 句末标点只用来判断「一句到底结束了没有」。
            if gap < 800 and words <= room:
                previous.text = _join_text(previous.text, current.text)
                previous.end_time = max(previous.end_time, current.end_time)
                previous.translated_text = _join_text(
                    previous.translated_text, current.translated_text
                )
                continue
            merged.append(current)
            continue
        if preserve_translation and previous.translated_text and current.translated_text:
            # 有停顿：这是两句，原样保留
            merged.append(current)
            continue
        gap = current.start_time - previous.end_time
        if (
            not _ends_with_sentence_punct(previous.text)
            and gap <= max_unfinished_gap_ms
            and (
                _ends_with_clause_punct(previous.text)
                or (
                    current.text[:1].islower()
                    and not _starts_new_sentence(current.text)
                )
            )
        ):
            previous.text = _join_text(previous.text, current.text)
            previous.end_time = max(previous.end_time, current.end_time)
            if current.translated_text and not previous.translated_text:
                previous.translated_text = current.translated_text
            elif current.translated_text and previous.translated_text:
                previous.translated_text = _join_text(
                    previous.translated_text, current.translated_text
                )
        else:
            merged.append(current)

    # 2. 一句一条，时间按长度比例拆开
    result: List[ASRDataSeg] = []
    for seg in merged:
        sentences: List[str] = []
        max_cjk = max(1, int(max_word_count_cjk or 25))
        max_english = max(1, int(max_word_count_english or 18))
        for sentence in split_sentences(seg.text):
            if preserve_translation and seg.translated_text:
                # 已经译好的一句就是屏幕上的一句话，不再按字数硬拆，
                # 否则同一句译文会重复切成几段。只有长到两倍上限才拆。
                if is_mainly_cjk(sentence):
                    over = len(sentence) > max_cjk * 2
                else:
                    over = len(sentence.split()) > max_english * 2
                if not over:
                    sentences.append(sentence)
                    continue
            sentences.extend(
                _split_long_text(
                    sentence,
                    max_cjk=max_cjk,
                    max_english=max_english,
                )
            )
        if len(sentences) <= 1:
            result.append(seg)
            continue
        if seg.translated_text and preserve_translation:
            # 已经译好的条目：译文按同样比例拆开，首尾相接拼回去仍是原译文。
            # _allocate_times 按单元长度取权重，所以这里直接传译文单元。
            translated_units = _words(seg.translated_text) or [seg.translated_text]
            times = _allocate_times(
                translated_units, seg.start_time, seg.end_time
            )
            translated_parts = _allocate_text(
                seg.translated_text, [len(t) for t in sentences]
            )
            if len(times) != len(sentences):
                times = _allocate_times(sentences, seg.start_time, seg.end_time)
            for text, (start, end), part in zip(sentences, times, translated_parts):
                result.append(
                    ASRDataSeg(
                        text=text,
                        start_time=start,
                        end_time=end,
                        translated_text=part,
                    )
                )
            continue
        for text, (start, end) in zip(
            sentences, _allocate_times(sentences, seg.start_time, seg.end_time)
        ):
            result.append(ASRDataSeg(text=text, start_time=start, end_time=end))

    return ASRData(result)


SPHERE_SPLIT_MARK = "<|>"


def rebuild_from_spheres(
    asr_data: ASRData,
    sentence_spans: List[Tuple[int, int]],
    sphere_translations: List[str],
) -> Optional[ASRData]:
    """按 LLM 翻译的语义球，重建「每句一条、时间不乱」的字幕。

    LLM 一次拿到的是拼好的整句（语义球），一次命中就不用整块重试；
    但原时间轴是按 ASR 碎片给的。这里按「字 / 词」把每句译文分摊到
    它覆盖的那几个碎片上，再交给 ``normalize_sentences`` 决定一句一条。
    时间只做按字数加权的插值，不会把一条字幕挪到别处的对白上。

    返回 None 表示条数对不上（调用方退回原来的逐条翻译）。
    """
    if len(sphere_translations) != len(sentence_spans):
        return None
    if not asr_data.segments:
        return asr_data

    segs = asr_data.segments
    result: List[ASRDataSeg] = []
    for (start, end), translation in zip(sentence_spans, sphere_translations):
        start = max(0, start)
        end = min(len(segs), end)
        if end <= start:
            return None
        text = _tidy(_strip_marker(translation))
        if not text:
            return None
        parts = [segs[i].text or "" for i in range(start, end)]
        joined_original = _join_text(parts[0], " ".join(p for p in parts[1:] if p))
        pieces = _align_translation(text, joined_original, segs[start:end])
        if pieces is None:
            return None
        for offset, piece in enumerate(pieces):
            seg = segs[start + offset]
            result.append(
                ASRDataSeg(
                    text=seg.text,
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    translated_text=piece,
                )
            )

    if len(result) != len(segs):
        return None
    # 不在这里合并整句：译文是按碎片摊开的，合并会把一条字幕拉成
    # 横跨几秒；一句一条由后面的常规断句完成。断句后再用
    # collapse_segments_by_translation 把一句译文重新并成一条。
    return ASRData(result)


def collapse_segments_by_translation(
    asr_data: ASRData, max_line_length: Optional[int] = None
) -> ASRData:
    """语义球翻译后相邻碎片各分到半句话，屏幕上其实是一句话，并回一条。

    断句只看句末标点（不看短停顿）：同一句话被 0.5 秒停顿分开时，
    1500ms 以内的窄缝仍然算同一句。合并后的原文超过 max_line_length
    时不合并，避免一条字幕太长。
    """
    max_line_length = int(max_line_length or 0)
    segs = [seg for seg in asr_data.segments if (seg.text or "").strip()]
    if not segs:
        return asr_data
    merged: List[ASRDataSeg] = []
    for seg in segs:
        if merged:
            previous = merged[-1]
            gap = seg.start_time - previous.end_time
            unfinished = not _ends_with_sentence_punct(previous.text)
            prev_trans = (previous.translated_text or "").strip()
            cur_trans = (seg.translated_text or "").strip()
            # 是否过长要看「译文」：中文目标时用原文英文长度去比中文字数上限，
            # 会把一句很短的译文误判为太长而不合并，导致「…叫」和「小明」被拆开。
            if prev_trans and cur_trans:
                joined_trans = _join_text(prev_trans, cur_trans)
                if is_mainly_cjk(joined_trans):
                    trans_len = len(re.sub(r"\s+", "", joined_trans))
                else:
                    trans_len = len(joined_trans.split())
                too_long = bool(max_line_length) and trans_len > max_line_length
                has_translation = True
            else:
                joined_orig = _join_text(previous.text, seg.text)
                too_long = bool(max_line_length) and len(
                    joined_orig
                ) > max_line_length
                has_translation = False
            if unfinished and gap <= 1500 and not too_long:
                previous.text = _join_text(previous.text, seg.text)
                if has_translation:
                    previous.translated_text = _join_text(
                        previous.translated_text, seg.translated_text
                    )
                elif seg.translated_text and not previous.translated_text:
                    previous.translated_text = seg.translated_text
                previous.end_time = max(previous.end_time, seg.end_time)
                continue
        merged.append(seg)
    return ASRData(merged)


def _strip_marker(text: str) -> str:
    return (text or "").replace(SPHERE_SPLIT_MARK, " ")


def _align_translation(text: str, original: str, segs: List[ASRDataSeg]):
    """把一句译文按原碎片字数比例切成若干段，一段对应一个原碎片。"""
    if len(segs) == 1:
        return [text]
    units = [unit for unit in _words(text) if unit]
    if len(units) < len(segs):
        return None
    joiner = "" if is_mainly_cjk(text) else " "
    weights = [max(1, len(seg.text or "")) for seg in segs]
    total = sum(weights)
    pieces: List[str] = []
    previous = 0
    remaining = len(units)
    left_segments = len(segs)
    consumed = 0
    for weight in weights[:-1]:
        consumed += weight
        remaining -= 1
        left_segments -= 1
        cursor = int(round(len(units) * consumed / total))
        cursor = max(previous + 1, min(cursor, len(units) - left_segments))
        pieces.append(joiner.join(units[previous:cursor]).strip())
        previous = cursor
    pieces.append(joiner.join(units[previous:]).strip())
    return pieces if all(pieces) else None




def build_translation_spheres(
    asr_data: ASRData,
    span: int = 4,
    max_chars_cjk: int = 60,
    max_chars_latin: int = 380,
) -> Tuple[ASRData, List[Tuple[int, int]]]:
    """把相邻碎片拼成「语义球」，只用于送 LLM 翻译。

    ASR（尤其带背景音乐时）经常把一句话切成「It's」「not what you」这种
    碎片，逐条翻译既不准又浪费 token。这里把相邻几段先拼起来，LLM 按句
    翻译时能看到完整语义，一次命中就完成，不用反复重试整块。

    返回：
    - 给 LLM 看的 ASRData，原文里用 ``<|>`` 标出每个原碎片，时间沿用首尾；
    - 每个语义球对应的原碎片区间 ``(start, end)``（左闭右开）。
    """
    segs = asr_data.segments
    spheres: List[str] = []
    spans: List[Tuple[int, int]] = []
    index = 0
    total = len(segs)
    while index < total:
        start = index
        texts: List[str] = []
        chars = 0
        while index < total and len(texts) < max(1, int(span)):
            text = (segs[index].text or "").strip()
            if not text:
                index += 1
                continue
            # 前后有 0.8 秒以上停顿的碎片单独成球，不硬拼
            if texts and segs[index].start_time - segs[index - 1].end_time >= 800:
                break
            cjk = is_mainly_cjk(text)
            limit = max_chars_cjk if cjk else max_chars_latin
            if texts and chars + len(text) > limit:
                break
            texts.append(text)
            chars += len(text)
            index += 1
        if not texts:
            index += 1
            continue
        spheres.append(SPHERE_SPLIT_MARK.join(texts))
        spans.append((start, index))
    last = spans[-1][1] if spans else total
    assert last <= total
    data = ASRData(
        [
            ASRDataSeg(
                text=text,
                start_time=segs[s].start_time,
                end_time=segs[e - 1].end_time,
            )
            for text, (s, e) in zip(spheres, spans)
        ]
    )
    return data, spans


def split_sphere_reply(text: str, count: int) -> List[str]:
    """把 LLM 的整句译文按 ``<|>`` 拆回每个原碎片；没给标记就返回空。"""
    text = (text or "").strip()
    if SPHERE_SPLIT_MARK not in text:
        return []
    parts = [part.strip() for part in text.split(SPHERE_SPLIT_MARK)]
    parts = [part for part in parts if part]
    return parts if len(parts) == count else []


def _words(text: str) -> List[str]:
    """中文按字，其它语言按词（标点单独算一个单元，便于对齐）。"""
    text = (text or "").strip()
    if not text:
        return []
    if is_mainly_cjk(text):
        units: List[str] = []
        buffer = ""
        for ch in text:
            if _is_cjk(ch):
                if buffer:
                    units.append(buffer)
                    buffer = ""
                units.append(ch)
            elif ch.isspace():
                continue
            else:
                buffer += ch
        if buffer:
            units.append(buffer)
        return units
    return text.split()


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _tidy(text: str) -> str:
    """去掉半角标点前的多余空格，其它保持模型原文。"""
    text = (text or "").replace(" ,", ",").replace(" .", ".").strip()
    return text.strip()
