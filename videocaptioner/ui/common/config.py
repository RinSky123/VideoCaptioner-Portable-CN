# coding:utf-8
import json
from enum import Enum

from PyQt5.QtCore import QLocale
from PyQt5.QtGui import QColor
from qfluentwidgets import (
    BoolValidator,
    ConfigItem,
    ConfigSerializer,
    EnumSerializer,
    FolderValidator,
    OptionsConfigItem,
    OptionsValidator,
    QConfig,
    RangeConfigItem,
    RangeValidator,
    Theme,
    qconfig,
)

from videocaptioner.config import SETTINGS_PATH, WORK_PATH
from videocaptioner.core.entities import (
    FasterWhisperModelEnum,
    LLMServiceEnum,
    SubtitleLayoutEnum,
    SubtitleRenderModeEnum,
    SubtitleSplitEngineEnum,
    SubtitleSplitTypeEnum,
    TranscribeLanguageEnum,
    TranscribeModelEnum,
    TranscribeOutputFormatEnum,
    TranslatorServiceEnum,
    VadMethodEnum,
    VideoQualityEnum,
    WhisperModelEnum,
)
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.platform_utils import get_available_transcribe_models


class Language(Enum):
    """软件语言"""

    CHINESE_SIMPLIFIED = QLocale(QLocale.Chinese, QLocale.China)
    CHINESE_TRADITIONAL = QLocale(QLocale.Chinese, QLocale.HongKong)
    ENGLISH = QLocale(QLocale.English)
    AUTO = QLocale()


class LanguageSerializer(ConfigSerializer):
    """Language serializer"""

    def serialize(self, language):
        return language.value.name() if language != Language.AUTO else "Auto"

    def deserialize(self, value: str):
        return Language(QLocale(value)) if value != "Auto" else Language.AUTO


class PlatformAwareTranscribeModelValidator(OptionsValidator):
    """平台相关的转录模型验证器，在 macOS 上自动过滤掉 FasterWhisper"""

    def __init__(self):
        # 不调用父类的 __init__，因为我们要自定义 options
        self._options = get_available_transcribe_models()

    @property
    def options(self):
        return self._options

    def validate(self, value):
        return value in self._options

    def correct(self, value):
        return value if self.validate(value) else self._options[0]


class Config(QConfig):
    """应用配置"""

    # LLM配置
    llm_service = OptionsConfigItem(
        "LLM",
        "LLMService",
        LLMServiceEnum.PUBLIC_FREE,
        OptionsValidator(LLMServiceEnum),
        EnumSerializer(LLMServiceEnum),
    )

    llm_public_migrated = ConfigItem(
        "LLM", "PublicFreeMigratedV1", False, BoolValidator()
    )
    openai_model = ConfigItem("LLM", "OpenAI_Model", "gpt-4o-mini")
    openai_api_key = ConfigItem("LLM", "OpenAI_API_Key", "")
    openai_api_base = ConfigItem("LLM", "OpenAI_API_Base", "https://api.openai.com/v1")

    silicon_cloud_model = ConfigItem("LLM", "SiliconCloud_Model", "gpt-4o-mini")
    silicon_cloud_api_key = ConfigItem("LLM", "SiliconCloud_API_Key", "")
    silicon_cloud_api_base = ConfigItem(
        "LLM", "SiliconCloud_API_Base", "https://api.siliconflow.cn/v1"
    )

    deepseek_model = ConfigItem("LLM", "DeepSeek_Model", "deepseek-chat")
    deepseek_api_key = ConfigItem("LLM", "DeepSeek_API_Key", "")
    deepseek_api_base = ConfigItem(
        "LLM", "DeepSeek_API_Base", "https://api.deepseek.com/v1"
    )

    ollama_model = ConfigItem("LLM", "Ollama_Model", "llama2")
    ollama_api_key = ConfigItem("LLM", "Ollama_API_Key", "ollama")
    ollama_api_base = ConfigItem("LLM", "Ollama_API_Base", "http://localhost:11434/v1")

    lm_studio_model = ConfigItem("LLM", "LmStudio_Model", "qwen2.5:7b")
    lm_studio_api_key = ConfigItem("LLM", "LmStudio_API_Key", "lmstudio")
    lm_studio_api_base = ConfigItem(
        "LLM", "LmStudio_API_Base", "http://localhost:1234/v1"
    )

    gemini_model = ConfigItem("LLM", "Gemini_Model", "gemini-pro")
    gemini_api_key = ConfigItem("LLM", "Gemini_API_Key", "")
    gemini_api_base = ConfigItem(
        "LLM",
        "Gemini_API_Base",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    chatglm_model = ConfigItem("LLM", "ChatGLM_Model", "glm-4")
    chatglm_api_key = ConfigItem("LLM", "ChatGLM_API_Key", "")
    chatglm_api_base = ConfigItem(
        "LLM", "ChatGLM_API_Base", "https://open.bigmodel.cn/api/paas/v4"
    )

    # ------------------- 翻译配置 -------------------
    translator_service = OptionsConfigItem(
        "Translate",
        "TranslatorServiceEnum",
        TranslatorServiceEnum.GOOGLE,
        OptionsValidator(TranslatorServiceEnum),
        EnumSerializer(TranslatorServiceEnum),
    )
    need_reflect_translate = ConfigItem(
        "Translate", "NeedReflectTranslate", False, BoolValidator()
    )
    deeplx_endpoint = ConfigItem("Translate", "DeeplxEndpoint", "")
    batch_size = RangeConfigItem("Translate", "BatchSize", 10, RangeValidator(5, 50))
    thread_num = RangeConfigItem("Translate", "ThreadNum", 10, RangeValidator(1, 50))

    # ------------------- 转录配置 -------------------
    transcribe_model = OptionsConfigItem(
        "Transcribe",
        "TranscribeModel",
        TranscribeModelEnum.BIJIAN,
        PlatformAwareTranscribeModelValidator(),
        EnumSerializer(TranscribeModelEnum),
    )
    transcribe_output_format = OptionsConfigItem(
        "Transcribe",
        "OutputFormat",
        TranscribeOutputFormatEnum.SRT,
        OptionsValidator(TranscribeOutputFormatEnum),
        EnumSerializer(TranscribeOutputFormatEnum),
    )
    transcribe_language = OptionsConfigItem(
        "Transcribe",
        "TranscribeLanguage",
        TranscribeLanguageEnum.AUTO,
        OptionsValidator(TranscribeLanguageEnum),
        EnumSerializer(TranscribeLanguageEnum),
    )

    # ------------------- Whisper Cpp 配置 -------------------
    whisper_model = OptionsConfigItem(
        "Whisper",
        "WhisperModel",
        WhisperModelEnum.TINY,
        OptionsValidator(WhisperModelEnum),
        EnumSerializer(WhisperModelEnum),
    )

    # ------------------- Faster Whisper 配置 -------------------
    faster_whisper_program = ConfigItem(
        "FasterWhisper",
        "Program",
        "faster-whisper-xxl.exe",
    )
    faster_whisper_model = OptionsConfigItem(
        "FasterWhisper",
        "Model",
        FasterWhisperModelEnum.TINY,
        OptionsValidator(FasterWhisperModelEnum),
        EnumSerializer(FasterWhisperModelEnum),
    )
    faster_whisper_model_dir = ConfigItem("FasterWhisper", "ModelDir", "")
    faster_whisper_device = OptionsConfigItem(
        "FasterWhisper", "Device", "cuda", OptionsValidator(["cuda", "cpu"])
    )
    # VAD 参数
    faster_whisper_vad_filter = ConfigItem(
        "FasterWhisper", "VadFilter", True, BoolValidator()
    )
    faster_whisper_vad_threshold = RangeConfigItem(
        "FasterWhisper", "VadThreshold", 0.2, RangeValidator(0, 1)
    )
    # 一次性迁移标记：旧默认 0.4/0.5/0.15 → 0.2
    faster_whisper_vad_migrated = ConfigItem(
        "FasterWhisper", "VadThresholdMigratedV3", False, BoolValidator()
    )
    faster_whisper_vad_method = OptionsConfigItem(
        "FasterWhisper",
        "VadMethod",
        VadMethodEnum.SILERO_V4,
        OptionsValidator(VadMethodEnum),
        EnumSerializer(VadMethodEnum),
    )
    # 人声提取
    faster_whisper_ff_mdx_kim2 = ConfigItem(
        "FasterWhisper", "FfMdxKim2", False, BoolValidator()
    )
    # 文本处理参数
    faster_whisper_one_word = ConfigItem(
        "FasterWhisper", "OneWord", True, BoolValidator()
    )
    # 提示词
    faster_whisper_prompt = ConfigItem("FasterWhisper", "Prompt", "")
    # 漏段补齐：大段没人声的空白会单独重转一次
    faster_whisper_auto_fill = ConfigItem(
        "FasterWhisper", "AutoFill", True, BoolValidator()
    )

    # ------------------- Whisper API 配置 -------------------
    whisper_api_base = ConfigItem("WhisperAPI", "WhisperApiBase", "")
    whisper_api_key = ConfigItem("WhisperAPI", "WhisperApiKey", "")
    whisper_api_model = OptionsConfigItem("WhisperAPI", "WhisperApiModel", "")
    whisper_api_prompt = ConfigItem("WhisperAPI", "WhisperApiPrompt", "")

    # ------------------- 字幕配置 -------------------
    need_optimize = ConfigItem("Subtitle", "NeedOptimize", False, BoolValidator())
    need_translate = ConfigItem("Subtitle", "NeedTranslate", False, BoolValidator())
    need_split = ConfigItem("Subtitle", "NeedSplit", False, BoolValidator())
    target_language = OptionsConfigItem(
        "Subtitle",
        "TargetLanguage",
        TargetLanguage.SIMPLIFIED_CHINESE,
        OptionsValidator(TargetLanguage),
        EnumSerializer(TargetLanguage),
    )
    max_word_count_cjk = ConfigItem(
        "Subtitle", "MaxWordCountCJK", 28, RangeValidator(8, 100)
    )
    max_word_count_english = ConfigItem(
        "Subtitle", "MaxWordCountEnglish", 20, RangeValidator(8, 100)
    )
    # 单行字幕最大长度：中日韩按字，其他语言按单词。
    # 统一接管原来的中文最大字数 / 英文最大单词数两个设置。
    max_line_length = ConfigItem(
        "Subtitle", "MaxLineLength", 25, RangeValidator(5, 80)
    )
    # 精准检查字幕的默认视图：0 三栏 / 1 文稿 / 2 列表 / 3 双栏校对
    inspector_view_mode = ConfigItem(
        "Subtitle", "InspectorViewMode", 3, RangeValidator(0, 3)
    )
    # 底部波形播放头是否固定在正中间（默认固定，改完自动记忆）
    inspector_fixed_playhead = ConfigItem(
        "Subtitle", "InspectorFixedPlayhead", True, BoolValidator()
    )
    # 时间轴拖动时是否实时预览画面/声音（关闭后拖动更流畅，松手再定位）
    inspector_drag_preview = ConfigItem(
        "Subtitle", "InspectorDragPreview", True, BoolValidator()
    )
    # 精准检查字幕：按语义拆分时每条字幕的最大词数
    inspector_semantic_split_max_words = ConfigItem(
        "Subtitle",
        "InspectorSemanticSplitMaxWords",
        12,
        RangeValidator(4, 60),
    )
    # 精准检查字幕：音频停顿超过这个秒数而字幕仍连着时也断开（默认 0.8 秒）
    inspector_semantic_split_gap_sec = ConfigItem(
        "Subtitle",
        "InspectorSemanticSplitGapSec",
        0.8,
        RangeValidator(0.2, 5.0),
    )
    # 视频渲染：gpu = libmpv OpenGL（默认）；sw = 软件渲染回退
    video_render_mode = OptionsConfigItem(
        "Video",
        "RenderMode",
        "gpu",
        OptionsValidator(["gpu", "sw"]),
    )
    # 多轨字幕校对：0 双语（原文+译文）/ 1 参考轨（主轨+第二份字幕，只读）
    inspector_multitrack = ConfigItem(
        "Subtitle", "InspectorMultitrack", False, BoolValidator()
    )
    inspector_multitrack_mode = ConfigItem(
        "Subtitle", "InspectorMultitrackMode", 0, RangeValidator(0, 1)
    )
    # 检查页快速翻译的记忆选项
    inspector_translator = ConfigItem(
        "Subtitle", "InspectorTranslator", "bing"
    )
    inspector_target_language = ConfigItem(
        "Subtitle", "InspectorTargetLanguage", "简体中文"
    )
    # 分割类型：句子分段（一句一条）/ 语义分段
    split_type = OptionsConfigItem(
        "Subtitle",
        "SplitType",
        SubtitleSplitTypeEnum.SENTENCE,
        OptionsValidator(SubtitleSplitTypeEnum),
        EnumSerializer(SubtitleSplitTypeEnum),
    )
    # 断句引擎：本地语义小模型默认可用，不需要配置大模型
    split_engine = OptionsConfigItem(
        "Subtitle",
        "SplitEngine",
        SubtitleSplitEngineEnum.LOCAL,
        OptionsValidator(SubtitleSplitEngineEnum),
        EnumSerializer(SubtitleSplitEngineEnum),
    )
    # 是否去掉字幕末尾的标点
    remove_punctuation = ConfigItem(
        "Subtitle", "RemovePunctuation", True, BoolValidator()
    )
    # 说话停顿达到这个时长就另起一条字幕（毫秒）
    speaker_gap_ms = ConfigItem(
        "Subtitle", "SpeakerGapMs", 500, RangeValidator(200, 5000)
    )
    # 一次性迁移标记：把旧默认值 1 秒改成 0.5 秒
    speaker_gap_migrated = ConfigItem(
        "Subtitle", "SpeakerGapMigratedV2", False, BoolValidator()
    )
    custom_prompt_text = ConfigItem("Subtitle", "CustomPromptText", "")

    # ------------------- 字幕合成配置 -------------------
    soft_subtitle = ConfigItem("Video", "SoftSubtitle", False, BoolValidator())
    need_video = ConfigItem("Video", "NeedVideo", True, BoolValidator())
    video_quality = OptionsConfigItem(
        "Video",
        "VideoQuality",
        VideoQualityEnum.MEDIUM,
        OptionsValidator(VideoQualityEnum),
        EnumSerializer(VideoQualityEnum),
    )
    use_subtitle_style = ConfigItem("Video", "UseSubtitleStyle", False, BoolValidator())

    # ------------------- 字幕样式配置 -------------------
    subtitle_style_name = ConfigItem("SubtitleStyle", "StyleName", "default")
    subtitle_layout = OptionsConfigItem(
        "SubtitleStyle",
        "Layout",
        SubtitleLayoutEnum.ONLY_TRANSLATE,
        OptionsValidator(SubtitleLayoutEnum),
        EnumSerializer(SubtitleLayoutEnum),
    )
    # 一次性迁移标记：把旧默认「译文在上」改成「仅译文」
    subtitle_layout_migrated = ConfigItem(
        "SubtitleStyle", "LayoutMigratedV2", False, BoolValidator()
    )
    subtitle_preview_image = ConfigItem("SubtitleStyle", "PreviewImage", "")

    # 字幕渲染模式
    subtitle_render_mode = OptionsConfigItem(
        "SubtitleStyle",
        "RenderMode",
        SubtitleRenderModeEnum.ROUNDED_BG,
        OptionsValidator(SubtitleRenderModeEnum),
        EnumSerializer(SubtitleRenderModeEnum),
    )

    # 圆角背景模式配置
    rounded_bg_font_name = ConfigItem("RoundedBgStyle", "FontName", "Noto Sans SC")
    rounded_bg_font_size = RangeConfigItem(
        "RoundedBgStyle", "FontSize", 52, RangeValidator(16, 120)
    )
    # 背景色：深灰半透明 (R=25, G=25, B=25, A=200)
    rounded_bg_color = ConfigItem("RoundedBgStyle", "BgColor", "#191919C8")
    rounded_bg_text_color = ConfigItem("RoundedBgStyle", "TextColor", "#FFFFFF")
    rounded_bg_corner_radius = RangeConfigItem(
        "RoundedBgStyle", "CornerRadius", 12, RangeValidator(0, 50)
    )
    rounded_bg_padding_h = RangeConfigItem(
        "RoundedBgStyle", "PaddingH", 28, RangeValidator(4, 100)
    )
    rounded_bg_padding_v = RangeConfigItem(
        "RoundedBgStyle", "PaddingV", 14, RangeValidator(4, 50)
    )
    rounded_bg_margin_bottom = RangeConfigItem(
        "RoundedBgStyle", "MarginBottom", 60, RangeValidator(20, 300)
    )
    rounded_bg_line_spacing = RangeConfigItem(
        "RoundedBgStyle", "LineSpacing", 10, RangeValidator(0, 50)
    )
    rounded_bg_letter_spacing = RangeConfigItem(
        "RoundedBgStyle", "LetterSpacing", 0, RangeValidator(0, 20)
    )

    # ------------------- 保存配置 -------------------
    work_dir = ConfigItem("Save", "Work_Dir", WORK_PATH, FolderValidator())

    # ------------------- 软件页面配置 -------------------
    micaEnabled = ConfigItem("MainWindow", "MicaEnabled", False, BoolValidator())
    dpiScale = OptionsConfigItem(
        "MainWindow",
        "DpiScale",
        "Auto",
        OptionsValidator([1, 1.25, 1.5, 1.75, 2, "Auto"]),
        restart=True,
    )
    language = OptionsConfigItem(
        "MainWindow",
        "Language",
        Language.AUTO,
        OptionsValidator(Language),
        LanguageSerializer(),
        restart=True,
    )

    # ------------------- 更新配置 -------------------
    checkUpdateAtStartUp = ConfigItem(
        "Update", "CheckUpdateAtStartUp", True, BoolValidator()
    )

    # ------------------- 缓存配置 -------------------
    cache_enabled = ConfigItem("Cache", "CacheEnabled", True, BoolValidator())


cfg = Config()
cfg.themeMode.value = Theme.DARK
cfg.themeColor.value = QColor("#ff28f08b")


def _sanitize_removed_qwen_settings() -> None:
    """千问已移除：清掉旧配置，避免旧枚举值让启动失败。"""
    try:
        if not SETTINGS_PATH.exists():
            return
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8-sig"))
        changed = False
        transcribe = data.get("Transcribe")
        if isinstance(transcribe, dict) and transcribe.get("TranscribeModel") == "Qwen3-ASR ✨":
            transcribe["TranscribeModel"] = "FasterWhisper ✨"
            changed = True
        if "QwenASR" in data:
            data.pop("QwenASR", None)
            changed = True
        if changed:
            SETTINGS_PATH.write_text(
                json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8"
            )
    except Exception:
        pass


_sanitize_removed_qwen_settings()
qconfig.load(SETTINGS_PATH, cfg)


def _migrate_pause_split_threshold() -> None:
    """把旧的停顿阈值迁移成本版的 0.5 秒。

    历史默认值：400ms（早期测试版）→ 1000ms → 500ms。
    只在第一次运行 1.4.2.1 时迁移一次，之后用户在字幕设置里
    自己改的值不会再被覆盖。
    """
    try:
        if cfg.speaker_gap_migrated.value:
            return
        if cfg.speaker_gap_ms.value in (400, 1000):
            cfg.speaker_gap_ms.value = 500
        cfg.speaker_gap_migrated.value = True
        qconfig.save()
    except Exception:
        pass


def _migrate_subtitle_layout() -> None:
    """旧默认是「译文在上」，用户要求改成「仅译文」。

    只迁移旧默认值；用户如果选的是「原文在上 / 仅原文」，保持不动。
    """
    try:
        if cfg.subtitle_layout_migrated.value:
            return
        if cfg.subtitle_layout.value == SubtitleLayoutEnum.TRANSLATE_ON_TOP:
            cfg.subtitle_layout.value = SubtitleLayoutEnum.ONLY_TRANSLATE
        cfg.subtitle_layout_migrated.value = True
        qconfig.save()
    except Exception:
        pass


def _migrate_vad_threshold() -> None:
    """VAD 阈值旧默认 0.4/0.5/0.15 统一改成 0.2。"""
    try:
        if cfg.faster_whisper_vad_migrated.value:
            return
        value = cfg.faster_whisper_vad_threshold.value
        if any(abs(value - old) < 1e-6 for old in (0.4, 0.5, 0.15)):
            cfg.faster_whisper_vad_threshold.value = 0.2
        cfg.faster_whisper_vad_migrated.value = True
        qconfig.save()
    except Exception:
        pass


def _migrate_llm_service_to_public() -> None:
    """旧版默认是 OpenAI；没有配置 Key 时切到公益模型，开箱即用。"""
    try:
        if cfg.llm_public_migrated.value:
            return
        if (
            cfg.llm_service.value == LLMServiceEnum.OPENAI
            and not str(cfg.openai_api_key.value or "").strip()
        ):
            cfg.llm_service.value = LLMServiceEnum.PUBLIC_FREE
        cfg.llm_public_migrated.value = True
        qconfig.save()
    except Exception:
        pass


_migrate_pause_split_threshold()
_migrate_subtitle_layout()
_migrate_vad_threshold()
_migrate_llm_service_to_public()
