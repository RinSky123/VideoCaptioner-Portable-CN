import os
from pathlib import Path
from typing import List

from PyQt5.QtCore import QThread, pyqtSignal

from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.entities import (
    SubtitleConfig,
    SubtitleLayoutEnum,
    SubtitleProcessData,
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
    build_translation_spheres,
    collapse_segments_by_translation,
    normalize_sentences,
    rebuild_from_spheres,
)
from videocaptioner.core.utils.silence_refine import (
    refine_timestamps_with_silence,
    snap_timestamps_to_speech,
)
from videocaptioner.core.utils.text_utils import count_words, is_mainly_cjk
from videocaptioner.core.utils.video_utils import get_media_duration_ms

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
            # 旧字幕文件也可能带着片尾静音里重复前文的幻觉
            asr_data.drop_trailing_repeats()
            self.cancel_token.check()

            # 用视频里的真实停顿修正时间轴。
            # 有些长音频 ASR 会返回一条跨越多处静音的大片段，文本其实是
            # 好几句；只按字数估算会横跨静音，字幕和声音对不上。
            if self.task.video_path and not asr_data.is_word_timestamp():
                # 修正前先按标点切成完整句子，避免一条长句被静音/字数
                # 拆成跨句的碎片，导致文字和时间对不上。
                asr_data = normalize_sentences(
                    asr_data,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                )
                self.progress.emit(1, self.tr("分析音频停顿…"))
                try:
                    refined = refine_timestamps_with_silence(
                        asr_data,
                        self.task.video_path,
                        min_silence_ms=subtitle_config.speaker_gap_ms,
                        cancel_token=self.cancel_token,
                        audio_track_index=getattr(
                            self.task, "selected_audio_track_index", 0
                        ),
                    )
                    if refined is not asr_data:
                        asr_data = refined
                        self.update_all.emit(asr_data.to_json())
                except CancelledError:
                    raise
                except Exception as e:
                    logger.warning("时间轴修正失败，继续使用原时间轴：%s", e)

            # 是否要做断句：
            # - 用户开了「字幕分割」→ 做（走大模型）
            # - 字幕本身是词级时间戳 → 必须合并成句
            # - 单条字幕明显超出字数上限 → 也要断开。
            #   日文/韩文等没有空格的语言，ASR 经常返回十几秒的整段话，
            #   不强制断句就会几句并成一条。
            should_split = self._should_split(subtitle_config, asr_data)

            # 1. 拆成词级时间戳（没有词级信息时按字符估算）
            if should_split and not asr_data.is_word_timestamp():
                asr_data.split_to_word_segments()
                self.update_all.emit(asr_data.to_json())

            # 验证 LLM 配置
            if self.need_llm(subtitle_config, asr_data):
                self.progress.emit(2, self.tr("开始验证 LLM 配置..."))
                subtitle_config = self._setup_llm_config()

            # 2. 重新断句
            if should_split and asr_data.is_word_timestamp():
                update_stage("split")
                self.progress.emit(5, self.tr("字幕断句..."))
                logger.info("正在字幕断句...")
                splitter = SubtitleSplitter(
                    thread_num=subtitle_config.thread_num,
                    model=subtitle_config.llm_model,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                    # 没开「字幕分割」时不调用大模型，只用本地规则断句
                    rules_only=(
                        subtitle_config.offline_mode
                        or not subtitle_config.need_split
                    ),
                    split_type=subtitle_config.split_type,
                    speaker_gap_ms=subtitle_config.speaker_gap_ms,
                )
                asr_data = splitter.split_subtitle(asr_data)
                self.update_all.emit(asr_data.to_json())

            # 最后再整理一次：把被停顿拆开的半句拼回去，
            # 并把一条里塞了多句的情况按句末标点切开。
            # 即使没开「字幕分割」，这一步也照做，保证一句一条。
            if not asr_data.is_word_timestamp():
                normalized = normalize_sentences(
                    asr_data,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                )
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
                if not asr_data.is_word_timestamp():
                    normalized = normalize_sentences(
                        asr_data,
                        max_word_count_cjk=subtitle_config.max_word_count_cjk,
                        max_word_count_english=subtitle_config.max_word_count_english,
                    )
                    if normalized is not asr_data:
                        asr_data = normalized
                if subtitle_config.remove_punctuation:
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

                from videocaptioner.core.translate.llm_translator import (
                    LLMTranslator,
                )

                translated = None
                if getattr(translator, "is_reflect", False):
                    translated = translator.translate_subtitle(asr_data)
                elif type(translator) is LLMTranslator and not asr_data.is_word_timestamp():
                    # 先把相邻碎片拼成语义球再翻译：整句一次送达，命中率高、
                    # 少走整块重试；翻译完再按原碎片顺序对齐回去，时间轴不变。
                    # '<|>' 只是内部标记，写回前会清掉
                    spheres, spans = build_translation_spheres(asr_data)
                    spheres_res = translator.translate_subtitle(spheres)
                    texts = [s.translated_text or "" for s in spheres_res.segments]
                    translated = rebuild_from_spheres(asr_data, spans, texts)
                if translated is None:
                    translated = translator.translate_subtitle(asr_data)
                # 后半段的静音吸附/断句不变，照常执行
                self._spheres_rebuilt = (
                    len(translated.segments) == len(asr_data.segments)
                    and any(s.translated_text for s in translated.segments)
                )
                asr_data = translated

                # 移除末尾标点符号（可在字幕设置里关掉）
                if subtitle_config.remove_punctuation:
                    self._safe_step("去除末尾标点", asr_data.remove_punctuation)
                # 语义球翻译：同一句译文被字数规则拆开的几段并回一条
                if self._spheres_rebuilt:
                    # 合并后别超过翻译字幕的字数上限，太长就保持拆分
                    line_limit = (
                        subtitle_config.max_word_count_cjk
                        if subtitle_config.target_language
                        in _CJK_TARGET_LANGUAGES
                        else subtitle_config.max_word_count_english
                    )
                    collapsed = self._safe_step(
                        "合并同句",
                        lambda: collapse_segments_by_translation(
                            asr_data, line_limit
                        ),
                    )
                    if (
                        collapsed is not None
                        and len(collapsed.segments) != len(asr_data.segments)
                    ):
                        asr_data = collapsed
                self.update_all.emit(asr_data.to_json())

            self.cancel_token.check()

            # 4.5 根据静音校正边界，再裁重叠、修正零时长。
            # 一键 FasterWhisper 已经使用词级时间戳：严格信任词级边界，
            # 不再用静音检测二次移动，避免背景音乐被误判后推前/拖后。
            strict_word_timing = bool(
                getattr(self.task, "source_word_timestamps", False)
            )
            if strict_word_timing:
                logger.info("词级时间戳模式：跳过静音边界吸附，保留模型原始时间")
            if self.task.video_path and not strict_word_timing:
                snapped = self._safe_step(
                    "静音吸附",
                    lambda: snap_timestamps_to_speech(
                        asr_data,
                        self.task.video_path,
                        min_silence_ms=min(300, subtitle_config.speaker_gap_ms),
                        cancel_token=self.cancel_token,
                        audio_track_index=getattr(
                            self.task, "selected_audio_track_index", 0
                        ),
                        pad_ms=250,
                    ),
                )
                if snapped is not None:
                    asr_data = snapped
            self._safe_step("时间轴修正", asr_data.enforce_timing)
            # 字幕不能比视频长：片尾静音/重复台词常把最后一句推到屏外
            if self.task.video_path:
                duration_ms = get_media_duration_ms(self.task.video_path)
                if duration_ms:
                    self._safe_step(
                        "片长裁剪",
                        lambda: asr_data.clamp_to_duration(duration_ms),
                    )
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
    def _should_split(subtitle_config: SubtitleConfig, asr_data: ASRData) -> bool:
        """判断是否需要断句。

        除了用户主动开启「字幕分割」外，下面两种情况也必须断：
        - 数据本身是词级时间戳（不合并就没法看）；
        - 某条字幕已经超过单条字数上限（日文/韩文 ASR 常见）。
        """
        if subtitle_config.need_split or asr_data.is_word_timestamp():
            return True

        texts = [seg.text for seg in asr_data.segments]
        if not texts:
            return False

        sample = "".join(texts)
        max_count = (
            subtitle_config.max_word_count_cjk
            if is_mainly_cjk(sample)
            else subtitle_config.max_word_count_english
        )
        return any(count_words(text) > max_count for text in texts)

    def need_llm(self, subtitle_config: SubtitleConfig, asr_data: ASRData):
        # 公益模型没有 API Key，字词级断句改用规则实现
        if subtitle_config.offline_mode:
            return False

        return (
            subtitle_config.need_optimize
            or (subtitle_config.need_split and asr_data.is_word_timestamp())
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
