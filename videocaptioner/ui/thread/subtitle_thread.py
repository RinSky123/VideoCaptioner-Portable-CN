import os
from pathlib import Path
from typing import List

from PyQt5.QtCore import QThread, pyqtSignal

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import (
    SubtitleConfig,
    SubtitleLayoutEnum,
    SubtitleProcessData,
    SubtitleSplitEngineEnum,
    SubtitleTask,
    TranslatorServiceEnum,
)
from videocaptioner.core.llm.check_llm import check_llm_connection
from videocaptioner.core.llm.context import (
    clear_task_context,
    generate_task_id,
    set_task_context,
    update_stage,
)
from videocaptioner.core.optimize.optimize import SubtitleOptimizer
from videocaptioner.core.split.split import SubtitleSplitter
from videocaptioner.core.translate.factory import TranslatorFactory
from videocaptioner.core.translate.types import TargetLanguage, TranslatorType
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.sentence_refine import (
    _ends_with_sentence_punct,
    normalize_sentences,
)
from videocaptioner.core.utils.text_utils import is_space_separated_language

# 译文是中日韩文字时，合并上限按“字”算，其余语言按“词”算
_CJK_TARGET_LANGUAGES = {
    TargetLanguage.SIMPLIFIED_CHINESE,
    TargetLanguage.TRADITIONAL_CHINESE,
    TargetLanguage.JAPANESE,
    TargetLanguage.KOREAN,
    TargetLanguage.CANTONESE,
}

SERVICE_TO_TYPE = {
    TranslatorServiceEnum.OPENAI: TranslatorType.OPENAI,
    TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
    TranslatorServiceEnum.BING: TranslatorType.BING,
    TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
}

logger = setup_logger("subtitle_optimization_thread")


def create_translator_from_config(
    config: SubtitleConfig,
    custom_prompt: str = "",
    callback=None,
):
    """根据 SubtitleConfig 创建翻译器"""
    translator_service = config.translator_service
    if translator_service not in SERVICE_TO_TYPE:
        raise ValueError(f"不支持的翻译服务: {translator_service}")

    if translator_service == TranslatorServiceEnum.DEEPLX:
        endpoint = (config.deeplx_endpoint or "").strip()
        if endpoint:
            os.environ["DEEPLX_ENDPOINT"] = endpoint
        else:
            # 不能写成空字符串：os.getenv 会返回 ""，默认端点就失效了
            os.environ.pop("DEEPLX_ENDPOINT", None)

    return TranslatorFactory.create_translator(
        translator_type=SERVICE_TO_TYPE[translator_service],
        thread_num=config.thread_num,
        batch_num=config.batch_size,
        target_language=config.target_language,
        model=config.llm_model or "",
        custom_prompt=custom_prompt,
        is_reflect=config.need_reflect,
        update_callback=callback,
    )


class SubtitleThread(QThread):
    finished = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    update = pyqtSignal(dict)
    update_all = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, task: SubtitleTask):
        super().__init__()
        self.task: SubtitleTask = task
        self.subtitle_length = 0
        self.finished_subtitle_length = 0
        self.custom_prompt_text = ""
        self.optimizer = None
        self.translator = None
        self.cancel_token = CancelToken()

    def set_custom_prompt_text(self, text: str):
        self.custom_prompt_text = text

    def _safe_step(self, name: str, func):
        """执行翻译后的整理步骤；失败只记日志，不把整次任务打成失败。

        翻译本身已经成功，后面的去标点、合并、静音吸附属于锦上添花，
        任何一步出错都不该让用户丢掉已经译好的字幕。
        """
        try:
            return func()
        except CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s失败，保留当前结果：%s", name, exc)
            return None

    def _setup_llm_config(self) -> SubtitleConfig:
        """验证 LLM 配置并设置环境变量，返回 SubtitleConfig"""
        config = self.task.subtitle_config
        if not config:
            raise Exception(self.tr("LLM API 未配置, 请检查LLM配置"))
        if config.base_url and config.api_key and config.llm_model:
            success, message = check_llm_connection(
                config.base_url,
                config.api_key,
                config.llm_model,
            )
            if not success:
                raise Exception(f"{self.tr('LLM API 测试失败: ')}{message or ''}")
            os.environ["OPENAI_BASE_URL"] = config.base_url
            os.environ["OPENAI_API_KEY"] = config.api_key
            return config
        else:
            raise Exception(self.tr("LLM API 未配置, 请检查LLM配置"))

    def run(self):
        # 设置任务上下文
        task_file = (
            Path(self.task.video_path) if self.task.video_path else Path(self.task.subtitle_path)
        )
        set_task_context(
            task_id=self.task.task_id,
            file_name=task_file.name,
            stage="subtitle",
        )

        try:
            logger.info(f"\n{self.task.subtitle_config.print_config()}")

            # 字幕文件路径检查、对断句字幕路径进行定义
            subtitle_path = self.task.subtitle_path
            assert subtitle_path is not None, self.tr("字幕文件路径为空")

            subtitle_config = self.task.subtitle_config
            assert subtitle_config is not None, self.tr("字幕配置为空")

            asr_data = ASRData.from_subtitle_file(subtitle_path)
            self.cancel_token.check()

            # 时间轴已在转录阶段处理完毕，这里不再做音频停顿分析/时间轴修正。
            # 单独翻译和一键任务共用同一套字幕处理流程与字幕面板设置。

            # 是否要做断句：只由「字幕分割」开关决定。
            # 开关关闭时完全跳过分割、规范化和去标点，按转录原句逐条翻译。
            should_split = self._should_split(subtitle_config, asr_data)
            if (
                not should_split
                and bool(getattr(self.task, "source_word_timestamps", False))
                and asr_data.is_word_timestamp()
            ):
                # 一键流程的原始字幕是词级时间戳；字幕优化面板关闭分割时，
                # 只按原转录的句末标点还原句子，不使用单行长度/停顿/去标点设置。
                asr_data = self._restore_transcription_sentences(asr_data)
                self.update_all.emit(asr_data.to_json())

            # 1. 拆成词级时间戳（没有词级信息时按字符估算）
            if should_split and not asr_data.is_word_timestamp():
                asr_data.split_to_word_segments()
                self.update_all.emit(asr_data.to_json())

            # 验证 LLM 配置
            if self.need_llm(subtitle_config, asr_data):
                self.progress.emit(2, self.tr("开始验证 LLM 配置..."))
                subtitle_config = self._setup_llm_config()

            # 2. 重新断句
            if should_split:
                update_stage("split")
                self.progress.emit(5, self.tr("字幕断句..."))
                logger.info("正在字幕断句...")
                split_engine = (
                    SubtitleSplitEngineEnum.LOCAL
                    if subtitle_config.offline_mode
                    else subtitle_config.split_engine
                )
                splitter = SubtitleSplitter(
                    thread_num=subtitle_config.thread_num,
                    model=subtitle_config.llm_model,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                    rules_only=False,
                    split_type=subtitle_config.split_type,
                    speaker_gap_ms=subtitle_config.speaker_gap_ms,
                    split_engine=split_engine,
                )
                asr_data = splitter.split_subtitle(asr_data)
                self.update_all.emit(asr_data.to_json())

            # 最后再整理一次：把被停顿拆开的半句拼回去，
            # 并把一条里塞了多句的情况按句末标点切开。
            # 关闭「字幕分割」时这一步跳过，保持原样。
            normalized = self._maybe_normalize(subtitle_config, asr_data)
            if normalized is not asr_data:
                asr_data = normalized
                self.update_all.emit(asr_data.to_json())
            self.cancel_token.check()

            # 3. 优化字幕
            context_info = f'The subtitles below are from a file named "{task_file}". Use this context to improve accuracy if needed.\n'
            custom_prompt = context_info + (subtitle_config.custom_prompt_text or "") + "\n"
            self.subtitle_length = len(asr_data.segments)

            if subtitle_config.need_optimize:
                update_stage("optimize")
                self.progress.emit(0, self.tr("优化字幕..."))
                logger.info("正在优化字幕...")
                self.finished_subtitle_length = 0
                if not subtitle_config.llm_model:
                    raise Exception(self.tr("LLM 模型未配置"))
                optimizer = SubtitleOptimizer(
                    thread_num=subtitle_config.thread_num,
                    batch_num=subtitle_config.batch_size,
                    model=subtitle_config.llm_model,
                    custom_prompt=custom_prompt or "",
                    update_callback=self.callback,
                )
                self.optimizer = optimizer
                asr_data = optimizer.optimize_subtitle(asr_data)
                # 优化模型可能把几句又合在一起，这里再整理一次。
                # 必须先按标点整理，再决定是否去掉末尾标点。
                normalized = self._maybe_normalize(subtitle_config, asr_data)
                if normalized is not asr_data:
                    asr_data = normalized
                # 还要翻译时保留标点，翻译阶段需要靠句末标点判断句子边界；
                # 翻译完成后再统一去标点。
                if (
                    subtitle_config.need_split
                    and subtitle_config.remove_punctuation
                    and not subtitle_config.need_translate
                ):
                    asr_data.remove_punctuation()
                self.update_all.emit(asr_data.to_json())
            self.cancel_token.check()

            # 4. 翻译字幕
            if subtitle_config.need_translate:
                update_stage("translate")
                self.progress.emit(0, self.tr("翻译字幕..."))
                logger.info("正在翻译字幕...")
                self.finished_subtitle_length = 0
                self._spheres_rebuilt = False

                if not subtitle_config.target_language:
                    raise Exception(self.tr("目标语言未配置"))

                translator = create_translator_from_config(
                    subtitle_config, custom_prompt, self.callback
                )
                self.translator = translator

                # 翻译器内部已经负责语义球（按原碎片标记拆分，逐条对齐回原字幕）；
                # 这里如果再用 build_translation_spheres 包一层，原文里的 <|>
                # 标记会被普通翻译提示词忽略，随后按字符比例硬切译文，导致
                # 译文跨句错位/半句被拆出去。一次交给 translator 即可。
                translated = translator.translate_subtitle(asr_data)
                asr_data = translated

                # 移除末尾标点符号（仅开启字幕分割时生效）
                if subtitle_config.need_split and subtitle_config.remove_punctuation:
                    self._safe_step("去除末尾标点", asr_data.remove_punctuation)
                self.update_all.emit(asr_data.to_json())

            self.cancel_token.check()

            # 时间轴处理属于转录阶段，这里只负责字幕断句/优化/翻译与保存，
            # 不再二次吸附静音、裁剪或整理时间轴。
            self.update_all.emit(asr_data.to_json())

            # 5. 保存字幕（统一 SRT，文件名带语言标注）
            saved_paths = self._save_labelled_subtitles(asr_data, subtitle_config)
            if saved_paths:
                # 用主要输出的路径对外汇报，后续流程与"打开文件夹"依赖它
                self.task.output_path = str(saved_paths[0])
            logger.info(
                "字幕已保存：%s", ", ".join(str(p) for p in saved_paths)
            )

            self.progress.emit(100, self.tr("优化完成"))
            logger.info("优化完成")
            self.finished.emit(self.task.video_path, self.task.output_path)

        except CancelledError:
            logger.info("字幕任务已取消")
            self.progress.emit(100, self.tr("已取消"))
        except Exception as e:
            logger.exception(f"字幕处理失败: {str(e)}")
            # 带上异常类型，方便用户反馈时直接看出是网络、解析还是逻辑错误
            detail = str(e) or type(e).__name__
            self.error.emit(f"{type(e).__name__}: {detail}")
            self.progress.emit(100, self.tr("字幕处理失败"))
        finally:
            clear_task_context()

    def _save_labelled_subtitles(
        self, asr_data: ASRData, subtitle_config: SubtitleConfig
    ) -> list:
        """保存字幕，统一为 SRT。

        命名规则（用户可见）：

        1. 从视频开始的一键任务 / 批量全流程：
           只输出一份，名字和视频完全一致，不加任何前后缀：

               视频名.srt

        2. 单独优化/翻译一个字幕文件：
           - 没有翻译：``字幕名.srt``（只去掉内部标记）
           - 有翻译：``字幕名-中文.srt``、``字幕名-英语.srt``
             名字前面保持不变，只在后面加语言后缀。

        Returns:
            已保存的文件路径列表，第一个是视频合成要用的那份
        """
        from pathlib import Path

        from videocaptioner.core.utils.subtitle_naming import (
            build_subtitle_name,
            detect_language_name,
            language_key,
            language_name_from_code,
            unique_path,
        )

        subtitle_path = Path(self.task.subtitle_path)
        # 只有「从视频开始并继续后续流程」才算一键任务，输出与视频同名。
        # 单独翻译字幕时，即使同目录找到了视频用来对齐静音，
        # 也不能当成一键任务，否则会覆盖原字幕。
        from_video = bool(getattr(self.task, "need_next_task", False))
        if from_video:
            user_dir = Path(self.task.video_path).parent
            video_stem = Path(self.task.video_path).stem
        else:
            user_dir = subtitle_path.parent
            video_stem = subtitle_path.stem
        # 内部工作文件可能带【原始字幕】之类的前缀，去掉避免叠加
        for tag in ("【原始字幕】", "【下载字幕】", "【字幕】"):
            video_stem = video_stem.replace(tag, "")
        video_stem = video_stem.strip() or "字幕"
        user_dir.mkdir(parents=True, exist_ok=True)

        has_translation = any(
            (seg.translated_text or "").strip() for seg in asr_data.segments
        )
        layout = subtitle_config.subtitle_layout or SubtitleLayoutEnum.ONLY_TRANSLATE

        # ---- 1. 一键任务 / 批量全流程：只产出一份，名称与视频完全一致 ----
        if from_video:
            use_layout = layout
            if layout == SubtitleLayoutEnum.ONLY_TRANSLATE and not has_translation:
                use_layout = SubtitleLayoutEnum.ONLY_ORIGINAL
            path = user_dir / f"{video_stem}.srt"
            asr_data.to_srt(save_path=str(path), layout=use_layout)
            logger.info("字幕保存到：%s", path)
            return [path]

        # ---- 2. 单独处理字幕文件 ----
        original_lang = ""
        specified = getattr(subtitle_config, "source_language", "") or ""
        if specified and specified.lower() != "auto":
            original_lang = language_name_from_code(specified)
        if not original_lang:
            sample = "\n".join(seg.text for seg in asr_data.segments[:50])
            original_lang = detect_language_name(sample)
        if not original_lang:
            original_lang = "原文"

        translated_lang = ""
        target = getattr(subtitle_config, "target_language", None)
        if target is not None:
            translated_lang = getattr(target, "value", str(target)) or ""
        if not translated_lang:
            translated_lang = "译文"

        def _save_one(name_lang: str, second_lang: str, save_layout) -> Path:
            # prefix="" → 直接是 "字幕名" 或 "字幕名-中文"
            name = build_subtitle_name(
                video_stem, name_lang, second_lang, prefix=""
            )
            path = user_dir / f"{name}.srt"
            # 单独翻译绝不能覆盖用户拿来的原字幕；万一同名，另存一份
            if has_translation and path.resolve() == subtitle_path.resolve():
                path = unique_path(user_dir, name, ".srt")
            asr_data.to_srt(save_path=str(path), layout=save_layout)
            logger.info("字幕保存到：%s", path)
            return path

        # 没有翻译：只输出一份原文，名称保持不变
        if not has_translation:
            return [_save_one("", "", SubtitleLayoutEnum.ONLY_ORIGINAL)]

        # 单独翻译：严格按用户选的布局只输出一份，不再额外生成
        # 原文文件、译文文件。选了「译文在上 / 原文在上」就只给一份双语。
        if layout in (
            SubtitleLayoutEnum.ORIGINAL_ON_TOP,
            SubtitleLayoutEnum.TRANSLATE_ON_TOP,
        ):
            short_names = {
                "zh": "中", "zh-tw": "繁中", "yue": "粤", "en": "英",
                "ja": "日", "ko": "韩", "fr": "法", "de": "德",
                "es": "西", "ru": "俄", "pt": "葡", "it": "意",
                "th": "泰", "vi": "越",
            }

            def _short(name: str) -> str:
                return short_names.get(language_key(name), (name or "译")[:2])

            if language_key(translated_lang) == language_key(original_lang):
                bilingual = "双语"
            else:
                bilingual = f"{_short(original_lang)}{_short(translated_lang)}双语"
            return [_save_one(bilingual, "", layout)]

        if layout == SubtitleLayoutEnum.ONLY_ORIGINAL:
            return [_save_one(original_lang, "", SubtitleLayoutEnum.ONLY_ORIGINAL)]

        # 默认「仅译文」
        return [_save_one(translated_lang, "", SubtitleLayoutEnum.ONLY_TRANSLATE)]

    @staticmethod
    def _restore_transcription_sentences(asr_data: ASRData) -> ASRData:
        """把转录词级字幕按句末标点还原成句子，不使用任何分割设置。"""
        if not asr_data.segments:
            return asr_data
        merged: List[ASRDataSeg] = []
        current: List[ASRDataSeg] = []

        def flush():
            nonlocal current
            if not current:
                return
            text = ""
            for seg in current:
                part = seg.text or ""
                if not part.strip():
                    continue
                if (
                    text
                    and not text[-1].isspace()
                    and not part[0].isspace()
                    and (
                        is_space_separated_language(text)
                        or is_space_separated_language(part)
                    )
                ):
                    text += " "
                text += part
            text = text.strip()
            if text:
                merged.append(
                    ASRDataSeg(
                        text,
                        current[0].start_time,
                        current[-1].end_time,
                    )
                )
            current = []

        for seg in asr_data.segments:
            if not (seg.text or "").strip():
                continue
            current.append(seg)
            if _ends_with_sentence_punct(seg.text):
                flush()
        flush()
        return ASRData(merged) if merged else asr_data

    @staticmethod
    def _should_split(subtitle_config: SubtitleConfig, asr_data: ASRData) -> bool:
        """判断是否需要断句：只看用户是否打开了「字幕分割」。"""
        return bool(subtitle_config.need_split)

    @staticmethod
    def _maybe_normalize(
        subtitle_config: SubtitleConfig, asr_data: ASRData
    ) -> ASRData:
        """按需整理成一句一条；关闭断句时原样返回。"""
        if not subtitle_config.need_split:
            return asr_data
        return normalize_sentences(
            asr_data,
            max_word_count_cjk=subtitle_config.max_word_count_cjk,
            max_word_count_english=subtitle_config.max_word_count_english,
        )

    def need_llm(self, subtitle_config: SubtitleConfig, asr_data: ASRData):
        # 公益模型没有 API Key，断句使用本地语义小模型
        if subtitle_config.offline_mode:
            return False

        return (
            subtitle_config.need_optimize
            or (
                subtitle_config.need_split
                and subtitle_config.split_engine == SubtitleSplitEngineEnum.LLM
            )
            or (
                subtitle_config.need_translate
                and subtitle_config.translator_service
                not in [
                    TranslatorServiceEnum.DEEPLX,
                    TranslatorServiceEnum.BING,
                    TranslatorServiceEnum.GOOGLE,
                ]
            )
        )

    def callback(self, result: List[SubtitleProcessData]):
        self.finished_subtitle_length += len(result)
        # 简单计算当前进度（0-100%）
        progress = min(int((self.finished_subtitle_length / max(self.subtitle_length, 1)) * 100), 100)
        self.progress.emit(progress, self.tr("{0}% 处理字幕").format(progress))
        # 转换为字典格式供UI使用
        result_dict = {
            str(data.index): data.translated_text or data.optimized_text or data.original_text
            for data in result
        }
        self.update.emit(result_dict)

    def stop(self):
        """请求停止所有处理（不阻塞调用方）。

        不再调用 QThread.terminate()：它会在线程持有 GIL 时强杀线程，
        导致整个进程卡死——这正是批量任务点"取消"后界面死掉的原因。
        """
        self.cancel_token.cancel()
        # 让正在跑的优化器 / 翻译器停止领取新批次
        for attr in ("optimizer", "translator"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.stop()
                except Exception as e:
                    logger.error(f"停止 {attr} 时出错：{str(e)}")


class RetranslateThread(QThread):
    """重新翻译选中行的轻量线程"""

    finished = pyqtSignal(dict)  # {key: translated_text}
    progress = pyqtSignal(int, str)  # (百分比, 状态描述)
    error = pyqtSignal(str)

    def __init__(self, selected_data: dict, subtitle_config: SubtitleConfig, file_name: str = ""):
        """
        selected_data: model._data 中选中的条目，键为行号字符串
        subtitle_config: 当前任务配置
        file_name: 用于日志上下文的文件名
        """
        super().__init__()
        self.selected_data = selected_data
        self.subtitle_config = subtitle_config
        self.file_name = file_name
        self.total = len(selected_data)
        self.done = 0

    def _callback(self, result: List[SubtitleProcessData]):
        self.done += len(result)
        pct = min(int(self.done / self.total * 100), 100)
        self.progress.emit(pct, self.tr("{0}% 翻译中").format(pct))

    def run(self):
        set_task_context(
            task_id=generate_task_id(),
            file_name=self.file_name,
            stage="translate",
        )
        try:
            config = self.subtitle_config
            if not config.target_language:
                raise Exception("目标语言未配置")

            # 设置 LLM 环境变量（LLM 翻译需要）
            if config.translator_service == TranslatorServiceEnum.OPENAI:
                if not (config.base_url and config.api_key and config.llm_model):
                    raise Exception("LLM API 未配置，请检查 LLM 配置")
                os.environ["OPENAI_BASE_URL"] = config.base_url
                os.environ["OPENAI_API_KEY"] = config.api_key

            # 构建仅含选中行的 ASRData
            asr_data = ASRData.from_json(self.selected_data)

            # 创建翻译器并翻译
            translator = create_translator_from_config(config, callback=self._callback)
            asr_data = translator.translate_subtitle(asr_data)

            # 构建 {原始行号: translated_text} 映射
            keys = list(self.selected_data.keys())
            result = {
                keys[i]: seg.translated_text
                for i, seg in enumerate(asr_data.segments)
            }
            self.finished.emit(result)

        except Exception as e:
            logger.exception(f"重新翻译失败: {e}")
            self.error.emit(str(e))
        finally:
            clear_task_context()
