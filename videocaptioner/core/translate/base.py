"""翻译器基类"""

import atexit
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, List, Optional

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.cache import generate_cache_key, get_translate_cache
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("subtitle_translator")


class BaseTranslator(ABC):
    """翻译器基类"""

    # 单块翻译失败后的重试次数（网络抖动、限流、超时都能自愈）
    CHUNK_RETRY_ATTEMPTS = 4
    # 重试退避基数：1s → 2s → 4s → 8s
    CHUNK_RETRY_BASE_DELAY = 1.0
    # 失败条目超过这个比例才让整个任务失败；零散漏译保留原文继续
    FATAL_FAIL_RATE = 0.9
    # 整批失败时附带的排查提示；免费翻译器覆盖成网络/接口提示
    FAILURE_HINT = "Check your API key and network connection."

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        update_callback: Optional[Callable],
    ):
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.target_language = target_language
        self.is_running = True
        self.update_callback = update_callback
        self.executor = None
        self._cache = get_translate_cache()
        # 本次任务里已译好的原文 → 译文，用来交叉补齐漏译
        self._done_by_text = {}
        self._done_lock = threading.Lock()

        self._init_thread_pool()

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    def translate_subtitle(self, subtitle_data: ASRData) -> ASRData:
        """翻译字幕文件"""
        try:
            asr_data = subtitle_data

            # 将ASRData转换为SubtitleProcessData列表
            translate_data_list = [
                SubtitleProcessData(index=i, original_text=seg.text)
                for i, seg in enumerate(asr_data.segments, 1)
            ]

            # 分批处理字幕
            chunks = self._split_chunks(translate_data_list)

            # 多线程翻译
            translated_list = self._parallel_translate(chunks)

            # 设置Subtitle segment的翻译文本
            new_segments = self._set_segments_translated_text(
                asr_data.segments, translated_list
            )

            return ASRData(new_segments)
        except Exception as e:
            logger.error(f"Translation failed: {str(e)}")
            message = str(e) or type(e).__name__
            if not message.startswith("Translation failed"):
                message = f"Translation failed: {message}"
            raise RuntimeError(message)

    def _split_chunks(
        self, translate_data_list: List[SubtitleProcessData]
    ) -> List[List[SubtitleProcessData]]:
        """将字幕分割成块"""
        return [
            translate_data_list[i : i + self.batch_num]
            for i in range(0, len(translate_data_list), self.batch_num)
        ]

    def _parallel_translate(
        self, chunks: List[List[SubtitleProcessData]]
    ) -> List[SubtitleProcessData]:
        """并行翻译All块"""
        future_to_chunk = {}
        translated_list = []
        failed_count = 0
        failed_chunks = []
        total_segments = sum(len(c) for c in chunks)

        for chunk in chunks:
            future = self.executor.submit(self._safe_translate_chunk, chunk)
            future_to_chunk[future] = chunk

        for future in as_completed(future_to_chunk):
            if not self.is_running:
                break
            try:
                result = future.result()
                translated_list.extend(result)
            except Exception as e:
                logger.error(f"Translation chunk failed: {e}")
                failed_chunks.append(future_to_chunk[future])

        # 并发阶段失败的块再串行补一轮：限流/超时往往是并发太高，
        # 降成串行后大多能救回来，避免留下原文没翻译。
        for chunk in failed_chunks:
            if not self.is_running:
                break
            try:
                time.sleep(self.CHUNK_RETRY_BASE_DELAY)
                result = self._safe_translate_chunk(chunk)
                translated_list.extend(result)
            except Exception as e:
                logger.error(f"Translation chunk retry failed: {e}")
                failed_count += len(chunk)
                translated_list.extend(chunk)

        # 只有几乎全挂才算任务失败；零散漏译保留原文继续，
        # 否则一次网络抖动就会让整段字幕白翻。
        if failed_count > 0 and total_segments > 0:
            fail_rate = failed_count / total_segments
            if failed_count == total_segments or fail_rate >= self.FATAL_FAIL_RATE:
                raise RuntimeError(
                    f"Translation failed: {failed_count}/{total_segments} segments failed "
                    f"({fail_rate:.0%}). {self.FAILURE_HINT}"
                )
            logger.warning(
                "Translation partially failed: %d/%d segments (%.0f%%)",
                failed_count, total_segments, fail_rate * 100,
            )

        return translated_list

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成缓存键"""
        class_name = self.__class__.__name__
        chunk_key = generate_cache_key(chunk)
        lang = self.target_language.value
        return f"{class_name}:{chunk_key}:{lang}"

    def _fill_from_sibling(self, chunk: List[SubtitleProcessData]) -> int:
        """找出本块里因「原文回退」被判失败的条目。

        如果别的块里有完全相同的原文、而且那里已经译好了，就直接拿来用。
        """
        wanted = {
            (data.original_text or "").strip(): data
            for data in chunk
            if (data.original_text or "").strip()
            and not (data.translated_text or "").strip()
        }
        if not wanted:
            return 0
        filled = 0
        with self._done_lock:
            siblings = dict(self._done_by_text)
        for text, data in wanted.items():
            translated = siblings.get(text)
            if translated:
                data.translated_text = translated
                data.cacheable = True
                filled += 1
        return filled

    def _safe_translate_chunk(
        self, chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """安全的翻译块"""
        try:
            cache_key = self._get_cache_key(chunk)
            try:
                cached_result = self._cache.get(cache_key, default=None)
            except Exception:
                # Graceful degradation: corrupted cache (e.g. old pickle from app→videocaptioner rename)
                cached_result = None
                self._cache.delete(cache_key)
            # 旧版本会把失败（译文为空/原文回退）的结果也写入缓存，这里视为未命中
            if cached_result is not None:
                if all(
                    (getattr(d, "translated_text", "") or "").strip()
                    and getattr(d, "cacheable", True)
                    for d in cached_result
                ):
                    return cached_result
                logger.warning("Ignoring cached translation with empty/unreliable results")
                self._cache.delete(cache_key)

            # 网络抖动、限流、超时都会让整块翻译失败，直接放弃会让
            # 一次抖动打挂一半批次、整个任务报失败。这里先退避重试，
            # 仍然失败才交给上层按失败率判断。
            last_exc: Optional[Exception] = None
            result = None
            for attempt in range(self.CHUNK_RETRY_ATTEMPTS):
                try:
                    result = self._translate_chunk(chunk)
                    last_exc = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt + 1 >= self.CHUNK_RETRY_ATTEMPTS:
                        break
                    delay = self.CHUNK_RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "翻译块失败，%.1f 秒后重试（第 %d/%d 次）：%s",
                        delay, attempt + 1, self.CHUNK_RETRY_ATTEMPTS, exc,
                    )
                    time.sleep(delay)
            if last_exc is not None:
                raise last_exc

            # 译空的条目用另一块「已译好」的原文交叉补齐：两块的词语
            # 互不相同，模型无法把原文原样填回去，补上的就是真译文，
            # 而且不需要再发一次整块请求（思考类模型重发最烧钱）。
            filled = self._fill_from_sibling(result)
            if filled:
                logger.info("交叉补齐 %d 条漏译，省掉一次重发", filled)

            with self._done_lock:
                for data in result:
                    text = (data.original_text or "").strip()
                    translated = (data.translated_text or "").strip()
                    if text and translated and text != translated:
                        self._done_by_text.setdefault(text, str(data.translated_text))

            if self.update_callback:
                self.update_callback(result)

            # 只缓存完整结果：部分失败（译文为空）时不能落盘，
            # 否则一次网络抖动会让这段字幕在 7 天内一直翻译不出来。
            if all(
                (data.translated_text or "").strip()
                and getattr(data, "cacheable", True)
                for data in result
            ):
                self._cache.set(cache_key, result, expire=86400 * 7)
            else:
                logger.warning(
                    "Skipped caching incomplete translation result "
                    f"({sum(1 for d in result if not (d.translated_text or '').strip())}"
                    f"/{len(result)} empty)"
                )
            return result

        except Exception as e:
            logger.exception(f"Translation failed: {str(e)}")
            raise

    @staticmethod
    def _set_segments_translated_text(
        original_segments: List[ASRDataSeg], translated_list: List[SubtitleProcessData]
    ) -> List[ASRDataSeg]:
        """设置Subtitle segment的翻译文本"""
        # 创建索引到翻译文本的映射
        translation_map = {data.index: data.translated_text for data in translated_list}

        for i, seg in enumerate(original_segments, 1):
            if i not in translation_map:
                logger.error(f"Subtitle segment {i} has no translation")
                continue
            seg.translated_text = translation_map[i]

        return original_segments

    @abstractmethod
    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块"""
        pass

    def stop(self):
        """停止翻译器"""
        if not self.is_running:
            return

        self.is_running = False
        if hasattr(self, "executor") and self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"Error closing thread pool: {str(e)}")
            finally:
                self.executor = None
