import difflib
import json
import math
import os
import platform
import re
from pathlib import Path
from typing import List, Optional, Tuple

from langdetect import LangDetectException, detect

from ..entities import SubtitleLayoutEnum
from ..utils.logger import setup_logger
from ..utils.text_utils import is_mainly_cjk

logger = setup_logger("asr_data")

# 多语言分词模式(支持词级和字符级语言)
_WORD_SPLIT_PATTERN = (
    r"[a-zA-Z\u00c0-\u00ff\u0100-\u017f']+"  # 拉丁字符(含扩展)
    r"|[\u0400-\u04ff]+"  # 西里尔字母(俄文)
    r"|[\u0370-\u03ff]+"  # 希腊字母
    r"|[\u0600-\u06ff]+"  # 阿拉伯文
    r"|[\u0590-\u05ff]+"  # 希伯来文
    r"|\d+"  # 数字
    r"|[\u4e00-\u9fff]"  # 中文
    r"|[\u3040-\u309f]"  # 日文平假名
    r"|[\u30a0-\u30ff]"  # 日文片假名
    r"|[\uac00-\ud7af]"  # 韩文
    r"|[\u0e00-\u0e7f][\u0e30-\u0e3a\u0e47-\u0e4e]*"  # 泰文
    r"|[\u0900-\u097f]"  # 天城文(印地语)
    r"|[\u0980-\u09ff]"  # 孟加拉文
    r"|[\u0e80-\u0eff]"  # 老挝文
    r"|[\u1000-\u109f]"  # 缅甸文
)


def _estimated_duration(text: str) -> int:
    """按文本长度估算一条字幕的自然朗读时长（毫秒）。

    中文约 5 字/秒，其它语言约 2.5 词/秒。仅用于给"跨静音的长尾"设上限，
    不追求精确。
    """
    stripped = (text or "").strip()
    if not stripped:
        return 0

    if is_mainly_cjk(stripped):
        cjk_chars = sum(1 for ch in stripped if "一" <= ch <= "鿿")
        return int(cjk_chars / 5.0 * 1000)

    words = re.findall(_WORD_SPLIT_PATTERN, stripped)
    return int(len(words) / 2.5 * 1000)


def handle_long_path(path: str) -> str:
    r"""Handle Windows long path limitation by adding \\?\ prefix.

    Args:
        path: Original file path

    Returns:
        Path with \\?\ prefix if needed (Windows only)
    """
    if (
        platform.system() == "Windows"
        and len(path) > 260
        and not path.startswith("\\\\?\\")
    ):
        return rf"\\?\{os.path.abspath(path)}"
    return path


class ASRDataSeg:
    def __init__(
        self, text: str, start_time: int, end_time: int, translated_text: str = ""
    ):
        self.text = text
        self.translated_text = translated_text
        self.start_time = start_time
        self.end_time = end_time

    def to_srt_ts(self) -> str:
        """Convert to SRT timestamp format"""
        return f"{self._ms_to_srt_time(self.start_time)} --> {self._ms_to_srt_time(self.end_time)}"

    def to_lrc_ts(self) -> str:
        """Convert to LRC timestamp format"""
        return f"[{self._ms_to_lrc_time(self.start_time)}]"

    def to_ass_ts(self) -> Tuple[str, str]:
        """Convert to ASS timestamp format"""
        return self._ms_to_ass_ts(self.start_time), self._ms_to_ass_ts(self.end_time)

    @staticmethod
    def _ms_to_lrc_time(ms: int) -> str:
        """Convert milliseconds to LRC time format (MM:SS.cc)"""
        seconds = ms / 1000
        minutes, seconds = divmod(seconds, 60)
        return f"{int(minutes):02}:{seconds:.2f}"

    @staticmethod
    def _ms_to_srt_time(ms: int) -> str:
        """Convert milliseconds to SRT time format (HH:MM:SS,mmm)"""
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02},{int(milliseconds):03}"

    @staticmethod
    def _ms_to_ass_ts(ms: int) -> str:
        """Convert milliseconds to ASS timestamp format (H:MM:SS.cc)"""
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        centiseconds = int(milliseconds / 10)
        return f"{int(hours):01}:{int(minutes):02}:{int(seconds):02}.{centiseconds:02}"

    @property
    def transcript(self) -> str:
        """Return segment text"""
        return self.text

    def __str__(self) -> str:
        return f"ASRDataSeg({self.text}, {self.start_time}, {self.end_time})"


class ASRData:
    def __init__(self, segments: List[ASRDataSeg]):
        filtered_segments = [seg for seg in segments if seg.text and seg.text.strip()]
        filtered_segments.sort(key=lambda x: x.start_time)
        self.segments = filtered_segments

    def __iter__(self):
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)

    def has_data(self) -> bool:
        """Check if there are any utterances"""
        return len(self.segments) > 0

    def _is_word_level_segment(self, segment: ASRDataSeg) -> bool:
        """判断单 segments是否为词级

        Args:
            segment: 待判断的字幕片段

        Returns:
            True 如果片段符合词级模式
        """
        text = segment.text.strip()

        # CJK语言: 1-2个字符
        if is_mainly_cjk(text):
            return len(text) <= 2

        # 非CJK语言（如英文）: 单个单词
        words = text.split()
        return len(words) == 1

    def is_word_timestamp(self) -> bool:
        """检查时间戳是否为词级(非句子级)

        词级判定标准:
        - 英文: 单个单词
        - CJK/亚洲语言: 1-2个字符
        - 允许20%误差容忍

        Returns:
            True 如果80%+的片段符合词级模式
        """
        if not self.segments:
            return False

        # 统计符合词级模式的片段数量
        word_level_count = sum(
            1 for seg in self.segments if self._is_word_level_segment(seg)
        )

        WORD_LEVEL_THRESHOLD = 0.8
        word_level_ratio = word_level_count / len(self.segments)

        return word_level_ratio >= WORD_LEVEL_THRESHOLD

    def split_to_word_segments(self) -> "ASRData":
        """将句子级字幕分割为词级字幕,并按音素估算分配时间戳

        时间戳分配基于音素估算(每4个字符约1个音素)

        Returns:
            修改后的ASRData实例
        """
        CHARS_PER_PHONEME = 4
        new_segments = []

        for seg in self.segments:
            text = seg.text
            duration = seg.end_time - seg.start_time

            # 使用统一的多语言分词模式
            matches = list(re.finditer(_WORD_SPLIT_PATTERN, text))

            if not matches:
                continue

            # 标点不能丢：把两个词之间的标点/空格并到前一个词上，
            # 下游才能按「。」「！」这类句子边界断句。
            tokens = []
            for idx, match in enumerate(matches):
                end = (
                    matches[idx + 1].start()
                    if idx + 1 < len(matches)
                    else len(text)
                )
                token = text[match.start() : end].strip()
                if token:
                    tokens.append(token)

            # 计算总音素数
            total_phonemes = sum(
                math.ceil(len(token) / CHARS_PER_PHONEME) for token in tokens
            )
            time_per_phoneme = duration / max(total_phonemes, 1)

            # 为每个词分配时间戳
            current_time = seg.start_time
            for token in tokens:
                word_phonemes = math.ceil(len(token) / CHARS_PER_PHONEME)
                word_duration = int(time_per_phoneme * word_phonemes)

                word_end_time = min(current_time + word_duration, seg.end_time)
                new_segments.append(
                    ASRDataSeg(
                        text=token, start_time=current_time, end_time=word_end_time
                    )
                )
                current_time = word_end_time

        self.segments = new_segments
        return self

    def remove_punctuation(self) -> "ASRData":
        """Remove trailing Chinese punctuation (comma, period) from segments."""
        punctuation = r"[，。]"
        for seg in self.segments:
            seg.text = re.sub(f"{punctuation}+$", "", seg.text.strip())
            seg.translated_text = re.sub(
                f"{punctuation}+$", "", seg.translated_text.strip()
            )
        return self

    def save(
        self,
        save_path: str,
        ass_style: Optional[str] = None,
        layout: SubtitleLayoutEnum = SubtitleLayoutEnum.ORIGINAL_ON_TOP,
    ) -> None:
        """Save ASRData to file in specified format.

        Args:
            save_path: Output file path
            ass_style: ASS style string (optional, uses default if None)
            layout: Subtitle layout mode
        """
        save_path = handle_long_path(save_path)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        if save_path.endswith(".srt"):
            self.to_srt(save_path=save_path, layout=layout)
        elif save_path.endswith(".txt"):
            self.to_txt(save_path=save_path, layout=layout)
        elif save_path.endswith(".json"):
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(self.to_json(), f, ensure_ascii=False, indent=2)
        elif save_path.endswith(".ass"):
            self.to_ass(save_path=save_path, style_str=ass_style, layout=layout)
        else:
            raise ValueError(f"Unsupported file extension: {save_path}")

    def to_txt(
        self,
        save_path=None,
        layout: SubtitleLayoutEnum = SubtitleLayoutEnum.ORIGINAL_ON_TOP,
    ) -> str:
        """Convert to plain text subtitle format (without timestamps)"""
        result = []
        for seg in self.segments:
            original = seg.text
            translated = seg.translated_text

            if layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP:
                text = f"{original}\n{translated}" if translated else original
            elif layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP:
                text = f"{translated}\n{original}" if translated else original
            elif layout == SubtitleLayoutEnum.ONLY_ORIGINAL:
                text = original
            else:  # ONLY_TRANSLATE
                text = translated if translated else original
            result.append(text)
        text = "\n".join(result)
        if save_path:
            save_path = handle_long_path(save_path)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write("\n".join(result))
        return text

    def to_srt(
        self,
        layout: SubtitleLayoutEnum = SubtitleLayoutEnum.ORIGINAL_ON_TOP,
        save_path=None,
    ) -> str:
        """Convert to SRT subtitle format"""
        srt_lines = []
        for n, seg in enumerate(self.segments, 1):
            original = seg.text
            translated = seg.translated_text

            if layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP:
                text = f"{original}\n{translated}" if translated else original
            elif layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP:
                text = f"{translated}\n{original}" if translated else original
            elif layout == SubtitleLayoutEnum.ONLY_ORIGINAL:
                text = original
            else:  # ONLY_TRANSLATE
                text = translated if translated else original

            srt_lines.append(f"{n}\n{seg.to_srt_ts()}\n{text}\n")

        srt_text = "\n".join(srt_lines)
        if save_path:
            save_path = handle_long_path(save_path)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(srt_text)
        return srt_text

    def to_lrc(self, save_path=None) -> str:
        """Convert to LRC subtitle format"""
        raise NotImplementedError("LRC format is not supported")

    def to_json(self) -> dict:
        """Convert to JSON format"""
        result_json = {}
        for i, segment in enumerate(self.segments, 1):
            result_json[str(i)] = {
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "original_subtitle": segment.text,
                "translated_subtitle": segment.translated_text,
            }
        return result_json

    def to_ass(
        self,
        style_str: Optional[str] = None,
        layout: SubtitleLayoutEnum = SubtitleLayoutEnum.ORIGINAL_ON_TOP,
        save_path: Optional[str] = None,
        video_width: int = 1280,
        video_height: int = 720,
    ) -> str:
        """Convert to ASS subtitle format

        Args:
            style_str: ASS style string (optional, uses default if None)
            layout: Subtitle layout mode
            save_path: Save path for ASS file (optional)
            video_width: Video width (default 1280)
            video_height: Video height (default 720)

        Returns:
            ASS format subtitle content
        """
        if not style_str:
            style_str = (
                "[V4+ Styles]\n"
                "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
                "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
                "Alignment,MarginL,MarginR,MarginV,Encoding\n"
                "Style: Default,MicrosoftYaHei-Bold,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,"
                "0,0,1,2,0,2,10,10,15,1\n"
                "Style: Secondary,MicrosoftYaHei-Bold,30,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,"
                "0,0,1,2,0,2,10,10,15,1"
            )

        ass_content = (
            "[Script Info]\n"
            "; Script generated by VideoCaptioner\n"
            "; https://github.com/weifeng2333\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {video_width}\n"
            f"PlayResY: {video_height}\n\n"
            f"{style_str}\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )

        dialogue_template = "Dialogue: 0,{},{},{},,0,0,0,,{}\n"
        for seg in self.segments:
            start_time, end_time = seg.to_ass_ts()
            # ASS uses \N for line breaks within dialogue
            original = seg.text.replace("\n", "\\N") if seg.text else ""
            translated = seg.translated_text.replace("\n", "\\N") if seg.translated_text else ""
            has_translation = bool(translated and translated.strip())

            if layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP:
                if has_translation:
                    # Secondary(原文)先写(渲染在下)，Default(译文)后写(渲染在上)
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Secondary", original
                    )
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", translated
                    )
                else:
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", original
                    )
            elif layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP:
                if has_translation:
                    # Secondary(译文)先写(渲染在下)，Default(原文)后写(渲染在上)
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Secondary", translated
                    )
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", original
                    )
                else:
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", original
                    )
            elif layout == SubtitleLayoutEnum.ONLY_ORIGINAL:
                ass_content += dialogue_template.format(
                    start_time, end_time, "Default", original
                )
            else:  # ONLY_TRANSLATE
                text = translated if has_translation else original
                ass_content += dialogue_template.format(
                    start_time, end_time, "Default", text
                )

        if save_path:
            save_path = handle_long_path(save_path)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(ass_content)
        return ass_content

    def to_vtt(self, save_path=None) -> str:
        """Convert to WebVTT subtitle format

        Args:
            save_path: Optional save path

        Returns:
            WebVTT format subtitle content
        """
        raise NotImplementedError("WebVTT format is not supported")
        # # WebVTT头部
        # vtt_lines = ["WEBVTT\n"]

        # for n, seg in enumerate(self.segments, 1):
        #     # 转换时间戳格式从毫秒到 HH:MM:SS.mmm
        #     start_time = seg._ms_to_srt_time(seg.start_time).replace(",", ".")
        #     end_time = seg._ms_to_srt_time(seg.end_time).replace(",", ".")

        #     # 添加序号（可选）和时间戳
        #     vtt_lines.append(f"{n}\n{start_time} --> {end_time}\n{seg.transcript}\n")

        # vtt_text = "\n".join(vtt_lines)

        # if save_path:
        #     with open(save_path, "w", encoding="utf-8") as f:
        #         f.write(vtt_text)

        # return vtt_text

    def merge_segments(
        self, start_index: int, end_index: int, merged_text: Optional[str] = None
    ):
        """Merge segments from start_index to end_index (inclusive)."""
        if (
            start_index < 0
            or end_index >= len(self.segments)
            or start_index > end_index
        ):
            raise IndexError("Invalid segment index")
        merged_start_time = self.segments[start_index].start_time
        merged_end_time = self.segments[end_index].end_time
        if merged_text is None:
            merged_text = "".join(
                seg.text for seg in self.segments[start_index : end_index + 1]
            )
        merged_translated = " ".join(
            seg.translated_text for seg in self.segments[start_index : end_index + 1]
            if seg.translated_text
        )
        merged_seg = ASRDataSeg(merged_text, merged_start_time, merged_end_time,
                                translated_text=merged_translated)
        self.segments[start_index : end_index + 1] = [merged_seg]

    def merge_with_next_segment(self, index: int) -> None:
        """Merge segment at index with next segment."""
        if index < 0 or index >= len(self.segments) - 1:
            raise IndexError("Index out of range or no next segment to merge")
        current_seg = self.segments[index]
        next_seg = self.segments[index + 1]
        merged_text = f"{current_seg.text} {next_seg.text}"
        merged_translated = ""
        if current_seg.translated_text or next_seg.translated_text:
            merged_translated = f"{current_seg.translated_text} {next_seg.translated_text}".strip()
        merged_seg = ASRDataSeg(merged_text, current_seg.start_time, next_seg.end_time,
                                translated_text=merged_translated)
        self.segments[index] = merged_seg
        del self.segments[index + 1]

    def enforce_timing(self, max_display_ms: Optional[int] = None) -> "ASRData":
        """让每条字幕严格落在自己的语音区间内。

        处理三种会导致"字幕从上一句开始"的情况：

        1. 重叠：segment 的起点早于上一条的终点 —— 说明它把上一句的尾巴
           也包了进来，这里裁掉重叠部分，起点对齐到上一条结束之后。
        2. 起点为空：起点 >= 终点，或时长为 0 —— 给一个最小可见时长。
        3. 过长：一条字幕跨越了后面的静音 —— 按文本长度估算合理时长后截断，
           避免字幕在整个静音期间一直挂着。

        Args:
            max_display_ms: 单条字幕最大显示时长；None 表示只做重叠裁剪，
                不按文本长度截断（保留原始识别时长）。

        Returns:
            Self for method chaining
        """
        if not self.segments:
            return self

        self.segments.sort(key=lambda s: s.start_time)

        MIN_DURATION_MS = 300
        prev_end = None

        for index, seg in enumerate(self.segments):
            # 1. 裁掉与上一条的重叠。
            #    只有裁完还剩正时长才移动起点；以前不看终点直接推起点，
            #    遇到 ASR 输出的一串零时长词（start == end）就会连锁：
            #    每条都被推到上一条末尾再 +300ms，几百条累计后
            #    2 分半的视频能拖出 20 秒的“幽灵字幕”。
            if prev_end is not None and seg.start_time < prev_end < seg.end_time:
                seg.start_time = prev_end

            # 2. 保证有效时长：只补自己的终点，绝不移动后面字幕的起点。
            if seg.end_time <= seg.start_time:
                proposed = seg.start_time + MIN_DURATION_MS
                if index + 1 < len(self.segments):
                    next_start = self.segments[index + 1].start_time
                    if seg.start_time < next_start < proposed:
                        proposed = next_start
                seg.end_time = max(proposed, seg.start_time + 1)

            # 3. 按文本长度估算上限，去掉跨越静音的长尾巴
            if max_display_ms is not None:
                limit = min(max_display_ms, _estimated_duration(seg.text) + 400)
                if seg.end_time - seg.start_time > limit:
                    seg.end_time = seg.start_time + max(limit, MIN_DURATION_MS)

            prev_end = seg.end_time

        return self

    def clamp_to_duration(self, duration_ms: int) -> "ASRData":
        """把字幕裁到媒体时长以内。

        Whisper 偶尔会给片尾的静音/音乐分配超出实际时长的时间戳，
        或者多个零时长词把末尾推后。烧录进视频时这些字幕根本不会出现，
        但字幕文件会显示成“视频 2:29、字幕 2:48”。

        Args:
            duration_ms: 媒体实际时长（毫秒），<=0 时不处理

        Returns:
            Self for method chaining
        """
        if not self.segments or duration_ms <= 0:
            return self

        self.segments.sort(key=lambda s: s.start_time)
        kept = []
        dropped = 0
        for seg in self.segments:
            if seg.start_time >= duration_ms:
                dropped += 1
                continue
            if seg.end_time > duration_ms:
                seg.end_time = duration_ms
            if seg.end_time <= seg.start_time:
                seg.end_time = min(duration_ms, seg.start_time + 200)
            if seg.end_time <= seg.start_time:
                dropped += 1
                continue
            kept.append(seg)

        if dropped:
            logger.info(
                "字幕时长裁边：视频 %.1fs，丢弃 %d 条片尾字幕",
                duration_ms / 1000.0,
                dropped,
            )
            self.segments = kept
        return self

    def optimize_timing(self, threshold_ms: int = 1000) -> "ASRData":
        """Optimize subtitle display timing by adjusting adjacent segment boundaries.

        If gap between adjacent segments is below threshold, adjust the boundary
        to 3/4 point between them (reduces flicker).

        Args:
            threshold_ms: Time gap threshold in milliseconds (default 1000ms)

        Returns:
            Self for method chaining
        """
        if self.is_word_timestamp() or not self.segments:
            return self

        for i in range(len(self.segments) - 1):
            current_seg = self.segments[i]
            next_seg = self.segments[i + 1]
            time_gap = next_seg.start_time - current_seg.end_time

            if time_gap < threshold_ms:
                mid_time = (
                    current_seg.end_time + next_seg.start_time
                ) // 2 + time_gap // 4
                current_seg.end_time = mid_time
                next_seg.start_time = mid_time

        return self

    def fill_short_gaps(
        self, max_gap_ms: int = 2000, keep_gap_ms: int = 40
    ) -> "ASRData":
        """把相邻字幕之间的短空白补上，避免字幕闪一下就消失。

        词级时间戳本身是逐词的，不能补；只在句子级字幕上使用。
        超过 ``max_gap_ms`` 的长停顿保留空白，避免一条字幕挂在整个静音段上。
        """
        if self.is_word_timestamp() or len(self.segments) < 2:
            return self

        self.segments.sort(key=lambda s: s.start_time)
        for current, following in zip(self.segments, self.segments[1:]):
            gap = following.start_time - current.end_time
            if 0 < gap <= max_gap_ms:
                new_end = following.start_time - max(0, keep_gap_ms)
                if new_end > current.start_time:
                    current.end_time = max(current.end_time, new_end)
        return self

    def drop_trailing_repeats(
        self,
        min_gap_ms: int = 1000,
        min_count: int = 1,
        similarity: float = 0.65,
        single_similarity: float = 0.82,
        audio_path: Optional[str] = None,
        silence_ranges: Optional[List[Tuple[int, int]]] = None,
        min_silence_ms: int = 500,
        noise_db: int = -30,
    ) -> "ASRData":
        """去掉结尾静音里重复前文的幻觉字幕。

        Whisper 在片尾没有对白时，偶尔会把前面一句或几句再“说”一遍，
        时间戳落在最后的静音里。为避免误删正常的重复台词，删除前要求：

        1. 最后一段字幕前面有一个 >= min_gap_ms 的停顿；
        2. 末尾这一段每一句都能在更早的字幕里找到相似内容；
        3. 重复字幕必须实际落在检测到的片尾静音区间内（有音频时才会执行）；
        4. 单句重复要求更高的相似度和至少 3 个字符，避免短台词误判。
        """
        if self.is_word_timestamp() or len(self.segments) < 2:
            return self

        if silence_ranges is None:
            if not audio_path:
                return self
            try:
                from ..utils.silence_refine import _get_silences

                silence_ranges = _get_silences(
                    audio_path, min_silence_ms, noise_db, None, 0
                )
            except Exception as exc:
                logger.warning("片尾重复检查跳过：静音分析失败：%s", exc)
                return self
        silences = sorted(
            (int(start), int(end)) for start, end in silence_ranges if end > start
        )
        if not silences:
            return self

        self.segments.sort(key=lambda s: s.start_time)

        def norm(text: str) -> str:
            return re.sub(r"[\W_]+", "", (text or "").lower())

        texts = [norm(seg.text) for seg in self.segments]
        n = len(texts)

        def similar(left: str, right: str, threshold: float) -> bool:
            if not left or not right:
                return False
            if left == right:
                return True
            return difflib.SequenceMatcher(None, left, right).ratio() >= threshold

        def in_silence(seg: ASRDataSeg) -> bool:
            """字幕主体落在静音里才算幻觉；只和静音轻微交叠的不删。"""
            start, end = int(seg.start_time), int(seg.end_time)
            center = (start + end) // 2
            duration = max(1, end - start)
            for a, b in silences:
                if a <= center <= b:
                    return True
                overlap = max(0, min(end, b) - max(start, a))
                if overlap >= duration * 0.6:
                    return True
            return False

        # 取最后一个长停顿之后的片尾作为候选，避免把正常出现过的重复段落
        # 从更早的位置误删。候选里的每一句都要能在它之前找到对应内容。
        split_at = -1
        for s in range(n - 1, 0, -1):
            gap = self.segments[s].start_time - self.segments[s - 1].end_time
            if gap >= min_gap_ms:
                split_at = s
                break
        if split_at < 0:
            return self

        tail = texts[split_at:]
        if len(tail) < max(1, min_count):
            return self
        if len(tail) == 1 and len(tail[0]) < 3:
            return self
        earlier = texts[:split_at]
        threshold = single_similarity if len(tail) == 1 else similarity
        if not all(
            any(similar(text, old, threshold) for old in earlier)
            for text in tail
        ):
            return self
        if not all(in_silence(seg) for seg in self.segments[split_at:]):
            return self

        removed = len(self.segments) - split_at
        logger.info(
            "片尾重复字幕：删除末尾 %d 条（%.1f 秒）",
            removed,
            (self.segments[split_at].start_time - self.segments[split_at - 1].end_time) / 1000.0,
        )
        self.segments = self.segments[:split_at]
        return self

    def __str__(self):
        return self.to_txt()

    @staticmethod
    def from_subtitle_file(file_path: str) -> "ASRData":
        """Load ASRData from subtitle file.

        Args:
            file_path: Subtitle file path (supports .srt, .vtt, .ass, .json)

        Returns:
            Parsed ASRData instance

        Raises:
            FileNotFoundError: File does not exist
            ValueError: Unsupported file format
        """
        file_path_obj = Path(file_path)
        if not file_path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path_obj}")

        try:
            content = file_path_obj.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path_obj.read_text(encoding="gbk")

        suffix = file_path_obj.suffix.lower()

        if suffix == ".srt":
            return ASRData.from_srt(content)
        elif suffix == ".vtt":
            if "<c>" in content:
                return ASRData.from_youtube_vtt(content)
            return ASRData.from_vtt(content)
        elif suffix == ".ass":
            return ASRData.from_ass(content)
        elif suffix == ".json":
            return ASRData.from_json(json.loads(content))
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    @staticmethod
    def from_json(json_data: dict) -> "ASRData":
        """Create ASRData from JSON data"""
        segments = []
        for i in sorted(json_data.keys(), key=int):
            segment_data = json_data[i]
            segment = ASRDataSeg(
                text=segment_data["original_subtitle"],
                translated_text=segment_data["translated_subtitle"],
                start_time=segment_data["start_time"],
                end_time=segment_data["end_time"],
            )
            segments.append(segment)
        return ASRData(segments)

    @staticmethod
    def from_srt(srt_str: str) -> "ASRData":
        """Create ASRData from SRT format string.

        Uses language detection to distinguish between bilingual subtitles
        (original + translation) and multiline single-language subtitles.

        Args:
            srt_str: SRT format subtitle string

        Returns:
            Parsed ASRData instance
        """
        segments = []
        srt_time_pattern = re.compile(
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})\s-->\s(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})"
        )
        blocks = re.split(r"\n\s*\n", srt_str.strip())

        # Detect bilingual mode: all 4-line + 70% different languages
        def is_different_lang(block: str) -> bool:
            lines = block.splitlines()
            if len(lines) != 4:
                return False
            try:
                return detect(lines[2]) != detect(lines[3])
            except LangDetectException:
                return False

        all_four_lines = all(len(b.splitlines()) == 4 for b in blocks)
        is_bilingual = (
            all_four_lines and sum(map(is_different_lang, blocks[:50])) / min(len(blocks), 50) >= 0.7
        )

        # Process all blocks based on detected mode
        for block in blocks:
            lines = block.splitlines()
            if len(lines) < 3:
                continue

            match = srt_time_pattern.match(lines[1])
            if not match:
                continue

            time_parts = list(map(int, match.groups()))
            start_time = sum(
                [
                    time_parts[0] * 3600000,
                    time_parts[1] * 60000,
                    time_parts[2] * 1000,
                    time_parts[3],
                ]
            )
            end_time = sum(
                [
                    time_parts[4] * 3600000,
                    time_parts[5] * 60000,
                    time_parts[6] * 1000,
                    time_parts[7],
                ]
            )

            text_lines = lines[2:]
            if is_bilingual and len(text_lines) >= 2:
                # First line = original, second line = translation
                segments.append(ASRDataSeg(text_lines[0], start_time, end_time, text_lines[1]))
            elif len(text_lines) == 1:
                segments.append(ASRDataSeg(text_lines[0], start_time, end_time))
            else:
                # Multi-line subtitle: preserve line breaks with \n
                segments.append(ASRDataSeg("\n".join(text_lines), start_time, end_time))

        return ASRData(segments)

    @staticmethod
    def from_vtt(vtt_str: str) -> "ASRData":
        """Create ASRData from VTT format string.

        Args:
            vtt_str: VTT format subtitle string

        Returns:
            ASRData instance
        """
        segments = []
        # Split by blank lines, skip the WEBVTT header block
        blocks = vtt_str.strip().split("\n\n")
        # Find first block after header (skip WEBVTT line and any NOTE/STYLE blocks)
        content = []
        header_done = False
        for block in blocks:
            stripped = block.strip()
            if not header_done:
                if stripped.startswith("WEBVTT") or stripped.startswith("NOTE") or stripped.startswith("STYLE"):
                    continue
                header_done = True
            if stripped:
                content.append(stripped)

        # Support both HH:MM:SS.mmm and MM:SS.mmm (VTT allows omitting hours)
        timestamp_pattern = re.compile(
            r"(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})"
        )

        for block in content:
            lines = block.split("\n")
            if not lines:
                continue

            # Find the timestamp line (could be first line or second if cue ID present)
            timestamp_line = None
            text_start = 0
            for i, line in enumerate(lines):
                if "-->" in line:
                    timestamp_line = line
                    text_start = i + 1
                    break

            if not timestamp_line:
                continue
            match = timestamp_pattern.match(timestamp_line.strip())
            if not match:
                continue

            groups = match.groups()
            time_parts = [int(g) if g is not None else 0 for g in groups]
            start_time = (
                time_parts[0] * 3600000 + time_parts[1] * 60000 +
                time_parts[2] * 1000 + time_parts[3]
            )
            end_time = (
                time_parts[4] * 3600000 + time_parts[5] * 60000 +
                time_parts[6] * 1000 + time_parts[7]
            )

            text_line = "\n".join(lines[text_start:])
            # Remove VTT inline tags: timestamps, <c>, <b>, <i>, <u>, <ruby>, etc.
            cleaned_text = re.sub(r"<\d{2}:\d{2}:\d{2}\.\d{3}>", "", text_line)
            cleaned_text = re.sub(r"</?[a-zA-Z][^>]*>", "", cleaned_text)
            cleaned_text = cleaned_text.strip()

            if cleaned_text and cleaned_text != " ":
                segments.append(ASRDataSeg(cleaned_text, start_time, end_time))

        return ASRData(segments)

    @staticmethod
    def from_youtube_vtt(vtt_str: str) -> "ASRData":
        """Create ASRData from YouTube VTT format with word-level timestamps.

        Args:
            vtt_str: YouTube VTT format subtitle string (contains <c> tags)

        Returns:
            Parsed ASRData with word-level segments
        """

        def parse_timestamp(ts: str) -> int:
            """Convert timestamp string to milliseconds"""
            h, m, s = ts.split(":")
            return int(float(h) * 3600000 + float(m) * 60000 + float(s) * 1000)

        def split_timestamped_text(text: str) -> List[ASRDataSeg]:
            """Extract word segments from timestamped text"""
            pattern = re.compile(r"<(\d{2}:\d{2}:\d{2}\.\d{3})>([^<]*)")
            matches = list(pattern.finditer(text))
            word_segments = []

            for i in range(len(matches) - 1):
                current_match = matches[i]
                next_match = matches[i + 1]

                start_time = parse_timestamp(current_match.group(1))
                end_time = parse_timestamp(next_match.group(1))
                word = current_match.group(2).strip()

                if word:
                    word_segments.append(ASRDataSeg(word, start_time, end_time))

            return word_segments

        segments = []
        blocks = re.split(r"\n\n+", vtt_str.strip())

        timestamp_pattern = re.compile(
            r"(\d{2}):(\d{2}):(\d{2}\.\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}\.\d{3})"
        )
        for block in blocks:
            lines = block.strip().split("\n")
            if not lines:
                continue

            match = timestamp_pattern.match(lines[0])
            if not match:
                continue

            text = "\n".join(lines)

            timestamp_row = re.search(r"\n(.*?<c>.*?</c>.*)", block)
            if timestamp_row:
                text = re.sub(r"<c>|</c>", "", timestamp_row.group(1))
                block_start_time_string = (
                    f"{match.group(1)}:{match.group(2)}:{match.group(3)}"
                )
                block_end_time_string = (
                    f"{match.group(4)}:{match.group(5)}:{match.group(6)}"
                )
                text = f"<{block_start_time_string}>{text}<{block_end_time_string}>"

                word_segments = split_timestamped_text(text)
                segments.extend(word_segments)

        return ASRData(segments)

    @staticmethod
    def from_ass(ass_str: str) -> "ASRData":
        """Create ASRData from ASS format string.

        Args:
            ass_str: ASS format subtitle string

        Returns:
            ASRData instance
        """
        segments = []
        ass_time_pattern = re.compile(
            r"Dialogue: \d+,(\d+:\d{2}:\d{2}\.\d{2}),(\d+:\d{2}:\d{2}\.\d{2}),(.*?),.*?,\d+,\d+,\d+,.*?,(.*?)$"
        )

        def parse_ass_time(time_str: str) -> int:
            """Convert ASS timestamp to milliseconds"""
            hours, minutes, seconds = time_str.split(":")
            seconds, centiseconds = seconds.split(".")
            return (
                int(hours) * 3600000
                + int(minutes) * 60000
                + int(seconds) * 1000
                + int(centiseconds) * 10
            )

        # 检查是否有翻译: 同时存在Default和Secondary样式
        has_default = "Dialogue:" in ass_str and ",Default," in ass_str
        has_secondary = ",Secondary," in ass_str
        has_translation = has_default and has_secondary
        temp_segments = {}

        for line in ass_str.splitlines():
            if line.startswith("Dialogue:"):
                match = ass_time_pattern.match(line)
                if match:
                    start_time = parse_ass_time(match.group(1))
                    end_time = parse_ass_time(match.group(2))
                    style = match.group(3).strip()
                    text = match.group(4)

                    text = re.sub(r"\{[^}]*\}", "", text)
                    text = text.replace("\\N", "\n")
                    text = text.strip()

                    if not text:
                        continue

                    if has_translation:
                        time_key = f"{start_time}-{end_time}"
                        if time_key in temp_segments:
                            # Default style = original text, Secondary = translated
                            if style == "Default":
                                temp_segments[time_key].text = text
                            else:
                                temp_segments[time_key].translated_text = text
                            segments.append(temp_segments[time_key])
                            del temp_segments[time_key]
                        else:
                            segment = ASRDataSeg(
                                text="", start_time=start_time, end_time=end_time
                            )
                            if style == "Default":
                                segment.text = text
                            else:
                                segment.translated_text = text
                            temp_segments[time_key] = segment
                    else:
                        segments.append(ASRDataSeg(text, start_time, end_time))

        for segment in temp_segments.values():
            segments.append(segment)

        return ASRData(segments)
