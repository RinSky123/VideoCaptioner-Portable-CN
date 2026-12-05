"""LLM 翻译器（使用 OpenAI）"""

import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import json_repair
import openai

from videocaptioner.core.llm import call_llm
from videocaptioner.core.prompts import get_prompt
from videocaptioner.core.translate.base import BaseTranslator, SubtitleProcessData, logger
from videocaptioner.core.translate.types import TargetLanguage
from videocaptioner.core.utils.cache import generate_cache_key
from videocaptioner.core.utils.sentence_refine import (
    SPHERE_SPLIT_MARK,
    split_sphere_reply,
)


class LLMTranslator(BaseTranslator):
    """LLM 翻译器（OpenAI兼容API）"""

    MAX_STEPS = 3

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        model: str,
        custom_prompt: str,
        is_reflect: bool,
        update_callback: Optional[Callable],
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            update_callback=update_callback,
        )

        self.model = model
        self.custom_prompt = custom_prompt
        self.is_reflect = is_reflect
        # 反思翻译本来就要求逐条，不开语义球，避免双重改写
        self._spheres_enabled = True

    # 语义球一次最多送多少条原文碎片
    SPHERE_SIZE = 4

    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块。

        默认先把相邻碎片拼成语义球、整句翻译一次（命中率高、省重试），
        再按原碎片顺序把译文拆回去；失败了才退回逐条翻译。
        """
        logger.debug(
            f"[+]正在翻译字幕: {subtitle_chunk[0].index} - {subtitle_chunk[-1].index}"
        )
        if (
            self._spheres_enabled
            and not self.is_reflect
            and len(subtitle_chunk) > 1
        ):
            merged = self._translate_spheres(subtitle_chunk)
            if merged is not None:
                return merged
        return self._translate_plain(subtitle_chunk)

    def _translate_spheres(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> Optional[List[SubtitleProcessData]]:
        """把整块拼成语义球翻译一次，再拆回原来的顺序。

        任何一步不成立就返回 None，调用方走原来的逐条路径。
        """
        try:
            texts = [str(data.original_text or "") for data in subtitle_chunk]
            spheres: List[List[int]] = []
            groups: List[str] = []
            index = 0
            while index < len(texts):
                group = texts[index:index + self.SPHERE_SIZE]
                if len(group) > 1 and any(
                    not g.strip() or SPHERE_SPLIT_MARK in g for g in group
                ):
                    return None
                groups.append(SPHERE_SPLIT_MARK.join(g.strip() for g in group))
                spheres.append(list(range(index, min(len(texts), index + self.SPHERE_SIZE))))
                index += self.SPHERE_SIZE
            if not any(len(s) > 1 for s in spheres):
                return None

            prompt = get_prompt(
                "translate/standard",
                target_language=self.target_language,
                custom_prompt=self.custom_prompt,
            )
            prompt += (
                f"\n\n<segments>\nSome subtitles contain the marker {SPHERE_SPLIT_MARK} "
                "between fragments of the same sentence. Translate each item; keep the "
                f"same number of {SPHERE_SPLIT_MARK} markers, one translation per fragment.\n</segments>"
            )
            result = self._agent_loop(prompt, {str(i): g for i, g in enumerate(groups)})
            if not isinstance(result, dict):
                return None
            translated = []
            for group_index, members in enumerate(spheres):
                text = str(result.get(str(group_index), "") or "")
                pieces = split_sphere_reply(text, len(members))
                if len(members) == 1:
                    translated.append(text.strip())
                elif pieces:
                    translated.extend(pieces)
                else:
                    return None
            if len(translated) != len(subtitle_chunk) or not all(translated):
                return None
            for data, text in zip(subtitle_chunk, translated):
                data.translated_text = text
                data.cacheable = text != (data.original_text or "").strip()
                if not data.cacheable:
                    return None
            return subtitle_chunk
        except Exception as exc:
            logger.warning("语义球翻译失败，改回逐条翻译：%s", exc)
            return None

    def _translate_plain(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """逐条翻译字幕块"""

        # 转换为字典格式用于API调用
        subtitle_dict = {str(data.index): data.original_text for data in subtitle_chunk}

        # 获取提示词
        if self.is_reflect:
            prompt = get_prompt(
                "translate/reflect",
                target_language=self.target_language,
                custom_prompt=self.custom_prompt,
            )
        else:
            prompt = get_prompt(
                "translate/standard",
                target_language=self.target_language,
                custom_prompt=self.custom_prompt,
            )

        try:
            # 使用agent loop进行翻译，自动验证和修正
            result_dict = self._agent_loop(prompt, subtitle_dict)

            # 处理反思翻译模式的结果
            if self.is_reflect and isinstance(result_dict, dict):
                processed_result = {
                    k: f"{v.get('native_translation', v) if isinstance(v, dict) else v}"
                    for k, v in result_dict.items()
                }
            else:
                processed_result = {k: f"{v}" for k, v in result_dict.items()}

            # 将结果填充回SubtitleProcessData；缺失/空译文或原文回退
            # 只标记为不可缓存，绝不再把原文当译文写进缓存。
            for data in subtitle_chunk:
                key = str(data.index)
                text = str(processed_result.get(key, "") or "").strip()
                if not text:
                    data.translated_text = ""
                    data.cacheable = False
                    continue
                data.translated_text = text
                if text == (data.original_text or "").strip():
                    data.cacheable = False
            return subtitle_chunk
        except openai.RateLimitError as e:
            logger.error(f"OpenAI Rate Limit Error: {str(e)}")
            raise
        except openai.AuthenticationError as e:
            logger.error(f"OpenAI Authentication Error: {str(e)}")
            raise
        except openai.NotFoundError as e:
            logger.error(f"OpenAI NotFound Error: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"LLM translation error: {e}")
            raise
            return self._translate_chunk_single(subtitle_chunk)

    def _agent_loop(
        self, system_prompt: str, subtitle_dict: Dict[str, str]
    ) -> Dict[str, str]:
        """Agent loop翻译字幕块"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(subtitle_dict, ensure_ascii=False)},
        ]
        last_response_dict = None
        last_error = "未得到有效响应"
        # 已经确认正确的条目只问一次：后续请求只带上没译好/被判错的几条，
        # 思考类模型（deepseek-reasoner 等）不用把整块重新想一遍。
        # 只有全部正确才提交这条状态，哨兵只用于判断"是否全部正确"。
        committed: Dict[str, str] = {}
        # llm 反馈循环
        for _ in range(self.MAX_STEPS):
            remaining = {
                key: text
                for key, text in subtitle_dict.items()
                if key not in committed
            }
            if not remaining:
                return dict(committed)
            prompt = messages[0]["content"]
            if committed:
                prompt += (
                    "\n\n<already_translated>\n"
                    + json.dumps(committed, ensure_ascii=False)
                    + "\n</already_translated>\n"
                    f"Only translate the {len(remaining)} new entries in the user message."
                )
            request_messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(remaining, ensure_ascii=False)},
            ]
            response = call_llm(messages=request_messages, model=self.model)
            response_dict = json_repair.loads(
                response.choices[0].message.content.strip()
            )
            last_response_dict = response_dict
            merged = dict(committed)
            if isinstance(response_dict, dict):
                merged.update(response_dict)
            else:
                merged = response_dict
            is_valid, error_message = self._validate_llm_response(
                merged, subtitle_dict
            )
            if is_valid:
                return merged
            last_error = error_message
            # 没变的部分（含已提交的 + 本次新的好条目）视为已确认
            if isinstance(merged, dict):
                committed = merged
            last_feedback = merged if isinstance(merged, dict) else last_response_dict
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(last_feedback, ensure_ascii=False),
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"Error: {error_message}\n\nFix the errors above and output ONLY a valid JSON dictionary (keys: {', '.join(remaining)})",
                }
            )

        if isinstance(last_response_dict, dict):
            # 允许部分可用结果，但缺失/原文项已在下面标记为不可缓存
            return last_response_dict
        raise RuntimeError(f"LLM 翻译校验失败：{last_error}")

    def _validate_llm_response(
        self, response_dict: Any, subtitle_dict: Dict[str, str]
    ) -> Tuple[bool, str]:
        """验证LLM翻译结果（支持普通和反思模式）

        Returns: (is_valid, error_feedback)
        """
        if not isinstance(response_dict, dict):
            return (
                False,
                f"Output must be a dict, got {type(response_dict).__name__}. Use format: {{'0': 'text', '1': 'text'}}",
            )

        expected_keys = set(subtitle_dict.keys())
        actual_keys = set(response_dict.keys())

        def sort_keys(keys):
            return sorted(keys, key=lambda x: int(x) if x.isdigit() else x)

        # 检查键是否匹配
        if expected_keys != actual_keys:
            missing = expected_keys - actual_keys
            extra = actual_keys - expected_keys
            error_parts = []

            if missing:
                error_parts.append(
                    f"Missing keys {sort_keys(missing)} - you must translate these items"
                )
            if extra:
                error_parts.append(
                    f"Extra keys {sort_keys(extra)} - these keys are not in input, remove them"
                )

            return (False, "; ".join(error_parts))

        # 如果是反思模式，检查嵌套结构
        if self.is_reflect:
            for key, value in response_dict.items():
                if not isinstance(value, dict):
                    return (
                        False,
                        f"Key '{key}': value must be a dict with 'native_translation' field. Got {type(value).__name__}.",
                    )

                if "native_translation" not in value:
                    available_keys = list(value.keys())
                    return (
                        False,
                        f"Key '{key}': missing 'native_translation' field. Found keys: {available_keys}. Must include 'native_translation'.",
                    )

        # 译文不能为空，也不能整段原样返回原文
        empty_keys = []
        same_count = 0
        for key, original in subtitle_dict.items():
            value = response_dict[key]
            text = (
                value.get("native_translation")
                if isinstance(value, dict)
                else value
            )
            if not isinstance(text, str) or not text.strip():
                empty_keys.append(key)
            elif text.strip() == (original or "").strip():
                same_count += 1
        if empty_keys:
            return (
                False,
                f"Empty translations for keys {sort_keys(empty_keys)} - translate every item",
            )
        if subtitle_dict and same_count == len(subtitle_dict):
            return (
                False,
                "All translations are identical to the source text - actually translate them",
            )

        return True, ""

    def _translate_chunk_single(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """单条翻译模式"""
        single_prompt = get_prompt(
            "translate/single", target_language=self.target_language
        )

        for data in subtitle_chunk:
            try:
                response = call_llm(
                    messages=[
                        {"role": "system", "content": single_prompt},
                        {"role": "user", "content": data.original_text},
                    ],
                    model=self.model,
                    temperature=0.7,
                )
                translated_text = response.choices[0].message.content.strip()
                data.translated_text = translated_text
            except Exception as e:
                logger.error(f"Single item translation failed {data.index}: {str(e)}")

        return subtitle_chunk

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成缓存键"""
        class_name = self.__class__.__name__
        chunk_key = generate_cache_key(chunk)
        lang = self.target_language.value
        model = self.model
        prompt_hash = hashlib.sha256(
            (self.custom_prompt or "").encode("utf-8")
        ).hexdigest()[:12]
        base_url = os.getenv("OPENAI_BASE_URL", "") or ""
        base_hash = hashlib.sha256(base_url.encode("utf-8")).hexdigest()[:12]
        return (
            f"{class_name}:{chunk_key}:{lang}:{model}:"
            f"{int(bool(self.is_reflect))}:{prompt_hash}:{base_hash}"
        )
