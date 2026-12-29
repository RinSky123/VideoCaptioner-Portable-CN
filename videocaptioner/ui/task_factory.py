import datetime
import json
from pathlib import Path
from typing import Optional

from videocaptioner.config import MODEL_PATH, SUBTITLE_STYLE_PATH
from videocaptioner.core.entities import (
    LANGUAGES,
    FullProcessTask,
    LLMServiceEnum,
    TranscribeLanguageEnum,
    SubtitleConfig,
    SubtitleRenderModeEnum,
    SubtitleSplitEngineEnum,
    SubtitleTask,
    SynthesisConfig,
    SynthesisTask,
    TranscribeConfig,
    TranscribeTask,
    TranscriptAndSubtitleTask,
    TranslatorServiceEnum,
)
from videocaptioner.ui.common.config import cfg


# 转录语言（中文名）-> 语言代码；用于字幕文件的语言标注
_SOURCE_LANGUAGE_CODES = {
    "中文": "zh-cn",
    "英语": "en",
    "日本語": "ja",
    "日语": "ja",
    "韩语": "ko",
    "粤语": "zh-yue",
    "法语": "fr",
    "德语": "de",
    "西班牙语": "es",
    "俄语": "ru",
    "葡萄牙语": "pt",
    "土耳其语": "tr",
    "波兰语": "pl",
    "加泰罗尼亚语": "ca",
    "荷兰语": "nl",
    "阿拉伯语": "ar",
}


def _source_language_code() -> str:
    """把"转录语言"设置转成语言代码；自动检测返回空串。"""
    label = cfg.transcribe_language.value.value
    if label == TranscribeLanguageEnum.AUTO.value:
        return ""
    return _SOURCE_LANGUAGE_CODES.get(label, "")


class TaskFactory:
    """任务工厂类，用于创建各种类型的任务"""

    @staticmethod
    def get_ass_style(style_name: str) -> str:
        """获取 ASS 字幕样式内容 (via style_manager, JSON-first with .txt fallback)"""
        from videocaptioner.core.subtitle.style_manager import load_style

        style = load_style(style_name)
        if style is not None:
            return style.to_ass_string()
        return ""

    @staticmethod
    def get_rounded_style() -> dict:
        """获取圆角背景样式配置。

        优先读「字幕样式」页当前选中的样式文件。
        只读 cfg 会出现"预览是 A、合成出来是 B"的问题：
        加载样式时只刷新了界面控件，cfg 里可能还是旧值。
        """
        keys = (
            "font_name",
            "font_size",
            "bg_color",
            "text_color",
            "corner_radius",
            "padding_h",
            "padding_v",
            "margin_bottom",
            "line_spacing",
            "letter_spacing",
        )
        try:
            name = (cfg.subtitle_style_name.value or "default").strip()
            path = Path(SUBTITLE_STYLE_PATH) / f"rounded-{name}.json"
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("mode") in (None, "rounded"):
                    style = {
                        key: data[key] for key in keys if key in data
                    }
                    if style:
                        return style
        except Exception:
            pass

        return {
            "font_name": cfg.rounded_bg_font_name.value,
            "font_size": cfg.rounded_bg_font_size.value,
            "bg_color": cfg.rounded_bg_color.value,
            "text_color": cfg.rounded_bg_text_color.value,
            "corner_radius": cfg.rounded_bg_corner_radius.value,
            "padding_h": cfg.rounded_bg_padding_h.value,
            "padding_v": cfg.rounded_bg_padding_v.value,
            "margin_bottom": cfg.rounded_bg_margin_bottom.value,
            "line_spacing": cfg.rounded_bg_line_spacing.value,
            "letter_spacing": cfg.rounded_bg_letter_spacing.value,
        }

    @staticmethod
    def create_transcribe_task(
        file_path: str,
        need_next_task: bool = False,
        task_id: Optional[str] = None,
    ) -> TranscribeTask:
        """创建转录任务"""
        # 获取文件名
        file_name = Path(file_path).stem

        # 构建输出路径
        if need_next_task:
            # 总是请求词级时间戳：断句需要真实的停顿位置。
            # 否则日文等语言的整段话里，两个人说话之间的停顿
            # 在句子级时间戳里根本看不到，怎么调阈值都分不开。
            need_word_time_stamp = True
            output_path = str(
                Path(cfg.work_dir.value)
                / file_name
                / "subtitle"
                / f"【原始字幕】{file_name}-{cfg.transcribe_model.value.value}-{cfg.transcribe_language.value.value}.srt"
            )
        else:
            need_word_time_stamp = False
            output_path = str(Path(file_path).parent / f"{file_name}.srt")

        config = TranscribeConfig(
            transcribe_model=cfg.transcribe_model.value,
            transcribe_language=LANGUAGES[cfg.transcribe_language.value.value],
            need_word_time_stamp=need_word_time_stamp,
            output_format=cfg.transcribe_output_format.value,
            # Whisper Cpp 配置
            whisper_model=cfg.whisper_model.value,
            # Whisper API 配置
            whisper_api_key=cfg.whisper_api_key.value,
            whisper_api_base=cfg.whisper_api_base.value,
            whisper_api_model=cfg.whisper_api_model.value,
            whisper_api_prompt=cfg.whisper_api_prompt.value,
            # Faster Whisper 配置
            faster_whisper_program=cfg.faster_whisper_program.value,
            faster_whisper_model=cfg.faster_whisper_model.value,
            faster_whisper_model_dir=str(MODEL_PATH),
            faster_whisper_device=cfg.faster_whisper_device.value,
            faster_whisper_vad_filter=cfg.faster_whisper_vad_filter.value,
            faster_whisper_vad_threshold=cfg.faster_whisper_vad_threshold.value,
            faster_whisper_vad_method=cfg.faster_whisper_vad_method.value,
            faster_whisper_ff_mdx_kim2=cfg.faster_whisper_ff_mdx_kim2.value,
            faster_whisper_one_word=cfg.faster_whisper_one_word.value,
            faster_whisper_prompt=cfg.faster_whisper_prompt.value,
            faster_whisper_auto_fill=cfg.faster_whisper_auto_fill.value,
            # 换人停顿阈值：超过就断句，避免两个人说的话并成一句
            faster_whisper_max_gap_ms=cfg.speaker_gap_ms.value,
            # 单行字幕最大长度：中日韩按字，其它语言按单词
            max_line_length=cfg.max_line_length.value,
        )

        task = TranscribeTask(
            queued_at=datetime.datetime.now(),
            file_path=file_path,
            output_path=output_path,
            transcribe_config=config,
            need_next_task=need_next_task,
        )
        if task_id:
            task.task_id = task_id
        return task

    @staticmethod
    def create_subtitle_task(
        file_path: str,
        video_path: Optional[str] = None,
        need_next_task: bool = False,
        task_id: Optional[str] = None,
        selected_audio_track_index: int = 0,
        source_word_timestamps: bool = False,
    ) -> SubtitleTask:
        """创建字幕任务"""
        output_name = (
            Path(file_path).stem.replace("【原始字幕】", "").replace("【下载字幕】", "")
        )

        # 统一输出 SRT。
        # - 从视频开始的任务：与视频同名，不加任何前后缀
        # - 单独处理字幕文件：保持原字幕名（翻译时由保存逻辑追加语言后缀）
        if video_path:
            base_name = Path(video_path).stem
            output_dir = Path(video_path).parent
        else:
            base_name = output_name
            output_dir = Path(file_path).parent
        output_path = str(output_dir / f"{base_name}.srt")

        # 根据当前选择的LLM服务获取对应的配置
        current_service = cfg.llm_service.value

        # 公益模型：没有 API Key，翻译交给免费接口（必应/谷歌）。
        # 同时关闭需要 LLM 的环节，避免没有密钥时直接报错。
        public_free_mode = current_service == LLMServiceEnum.PUBLIC_FREE
        if public_free_mode:
            base_url = ""
            api_key = ""
            llm_model = ""
        elif current_service == LLMServiceEnum.OPENAI:
            base_url = cfg.openai_api_base.value
            api_key = cfg.openai_api_key.value
            llm_model = cfg.openai_model.value
        elif current_service == LLMServiceEnum.SILICON_CLOUD:
            base_url = cfg.silicon_cloud_api_base.value
            api_key = cfg.silicon_cloud_api_key.value
            llm_model = cfg.silicon_cloud_model.value
        elif current_service == LLMServiceEnum.DEEPSEEK:
            base_url = cfg.deepseek_api_base.value
            api_key = cfg.deepseek_api_key.value
            llm_model = cfg.deepseek_model.value
        elif current_service == LLMServiceEnum.OLLAMA:
            base_url = cfg.ollama_api_base.value
            api_key = cfg.ollama_api_key.value
            llm_model = cfg.ollama_model.value
        elif current_service == LLMServiceEnum.LM_STUDIO:
            base_url = cfg.lm_studio_api_base.value
            api_key = cfg.lm_studio_api_key.value
            llm_model = cfg.lm_studio_model.value
        elif current_service == LLMServiceEnum.GEMINI:
            base_url = cfg.gemini_api_base.value
            api_key = cfg.gemini_api_key.value
            llm_model = cfg.gemini_model.value
        elif current_service == LLMServiceEnum.CHATGLM:
            base_url = cfg.chatglm_api_base.value
            api_key = cfg.chatglm_api_key.value
            llm_model = cfg.chatglm_model.value
        else:
            base_url = ""
            api_key = ""
            llm_model = ""

        # 公益模型下不发任何 LLM 请求：翻译走免费接口，关闭需要大模型的步骤
        split_engine = cfg.split_engine.value
        if public_free_mode:
            translator_service = cfg.translator_service.value
            if translator_service not in (
                TranslatorServiceEnum.BING,
                TranslatorServiceEnum.GOOGLE,
            ):
                translator_service = TranslatorServiceEnum.GOOGLE
            # 公益模型没有可用的 LLM，断句自动使用随程序附带的本地语义小模型
            split_engine = SubtitleSplitEngineEnum.LOCAL
            need_optimize = False
            need_reflect = False
        else:
            translator_service = cfg.translator_service.value
            need_optimize = cfg.need_optimize.value
            need_reflect = cfg.need_reflect_translate.value

        config = SubtitleConfig(
            # 翻译配置
            base_url=base_url,
            api_key=api_key,
            llm_model=llm_model,
            deeplx_endpoint=cfg.deeplx_endpoint.value,
            # 翻译服务
            translator_service=translator_service,
            # 字幕处理
            need_reflect=need_reflect,
            need_translate=cfg.need_translate.value,
            need_optimize=need_optimize,
            thread_num=cfg.thread_num.value,
            batch_size=cfg.batch_size.value,
            # 字幕布局、样式
            subtitle_layout=cfg.subtitle_layout.value,  # Now returns SubtitleLayoutEnum
            subtitle_style=TaskFactory.get_ass_style(cfg.subtitle_style_name.value),
            # 字幕分割：统一使用「单行最大长度」。
            # 中日韩按字、其它语言按单词，所以两个上限取同一个值。
            max_word_count_cjk=cfg.max_line_length.value,
            max_word_count_english=cfg.max_line_length.value,
            need_split=cfg.need_split.value,
            split_type=cfg.split_type.value,
            split_engine=split_engine,
            speaker_gap_ms=cfg.speaker_gap_ms.value,
            remove_punctuation=cfg.remove_punctuation.value,
            # 字幕翻译
            target_language=cfg.target_language.value,
            # 字幕提示
            custom_prompt_text=cfg.custom_prompt_text.value,
            # 源语言（用于字幕文件的语言标注）；自动检测时留空
            source_language=_source_language_code(),
            # 公益模型：只走免费翻译与规则断句
            offline_mode=public_free_mode,
        )

        task = SubtitleTask(
            queued_at=datetime.datetime.now(),
            subtitle_path=file_path,
            video_path=video_path,
            selected_audio_track_index=selected_audio_track_index,
            output_path=output_path,
            subtitle_config=config,
            need_next_task=need_next_task,
            source_word_timestamps=source_word_timestamps,
        )
        if task_id:
            task.task_id = task_id
        return task

    @staticmethod
    def create_synthesis_task(
        video_path: str,
        subtitle_path: str,
        need_next_task: bool = False,
        task_id: Optional[str] = None,
    ) -> SynthesisTask:
        """创建视频合成任务"""
        output_path = str(
            Path(video_path).parent / f"【卡卡】{Path(video_path).stem}.mp4"
        )

        # 只有启用样式时才传入样式配置。
        # 未启用样式时必须同时退回普通 ASS 渲染：否则 render_mode 还是
        # 上次选的「圆角背景」，渲染器拿不到样式就会用默认深灰底。
        use_style = cfg.use_subtitle_style.value
        render_mode = (
            cfg.subtitle_render_mode.value
            if use_style
            else SubtitleRenderModeEnum.ASS_STYLE
        )
        config = SynthesisConfig(
            need_video=cfg.need_video.value,
            soft_subtitle=cfg.soft_subtitle.value,
            render_mode=render_mode,
            video_quality=cfg.video_quality.value,
            subtitle_layout=cfg.subtitle_layout.value,
            ass_style=TaskFactory.get_ass_style(cfg.subtitle_style_name.value) if use_style else "",
            rounded_style=TaskFactory.get_rounded_style() if use_style else None,
        )

        task = SynthesisTask(
            queued_at=datetime.datetime.now(),
            video_path=video_path,
            subtitle_path=subtitle_path,
            output_path=output_path,
            synthesis_config=config,
            need_next_task=need_next_task,
        )
        if task_id:
            task.task_id = task_id
        return task

    @staticmethod
    def create_transcript_and_subtitle_task(
        file_path: str,
        output_path: Optional[str] = None,
        transcribe_config: Optional[TranscribeConfig] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
    ) -> TranscriptAndSubtitleTask:
        """创建转录和字幕任务"""
        if output_path is None:
            output_path = str(
                Path(file_path).parent / f"{Path(file_path).stem}_processed.srt"
            )

        return TranscriptAndSubtitleTask(
            queued_at=datetime.datetime.now(),
            file_path=file_path,
            output_path=output_path,
        )

    @staticmethod
    def create_full_process_task(
        file_path: str,
        output_path: Optional[str] = None,
        transcribe_config: Optional[TranscribeConfig] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
        synthesis_config: Optional[SynthesisConfig] = None,
    ) -> FullProcessTask:
        """创建完整处理任务（转录+字幕+合成）"""
        if output_path is None:
            output_path = str(
                Path(file_path).parent
                / f"{Path(file_path).stem}_final{Path(file_path).suffix}"
            )

        return FullProcessTask(
            queued_at=datetime.datetime.now(),
            file_path=file_path,
            output_path=output_path,
        )
