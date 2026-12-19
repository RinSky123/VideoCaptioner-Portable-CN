"""LLM 翻译器（使用 OpenAI）"""

import hashlib
import json
import os
import re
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
    _ends_with_sentence_punct,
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

    # ------------------------------------------------------------ 分块
    @staticmethod
    def _is_natural_boundary(left: str, right: str) -> bool:
        """两条字幕之间是否适合作为并发分块的边界。"""
        left = (left or "").strip()
        right = (right or "").strip()
        if not left or not right:
            return True
        if _ends_with_sentence_punct(left):
            return True
        # 前一条没有句末标点，但后一条以大写开头（有大小写语言）也视为新句；
        # 小写开头的 you / i 等是半句延续，不能在这里切开。
        head = right.lstrip("\"'“”‘’(")
        return bool(head) and head[0].isupper()

    def _split_chunks(
        self, translate_data_list: List[SubtitleProcessData]
    ) -> List[List[SubtitleProcessData]]:
        """按批次切分，但尽量把同一句的碎片留在同一块里。

        一键任务的字幕来自 ASR 碎片，固定按 batch_num 截断很容易把
        一句话从中间分到两个并发批次里，两边各自翻译就会把半句拆开。
        """
        batch = max(1, int(self.batch_num or 1))
        total = len(translate_data_list)
        if total <= batch:
            return [translate_data_list] if total else []
        texts = [str(d.original_text or "") for d in translate_data_list]
        chunks: List[List[SubtitleProcessData]] = []
        start = 0
        while start < total:
            end = min(start + batch, total)
            if end < total:
                radius = max(1, batch // 2)
                lo = max(start + 1, end - radius)
                hi = min(total - 1, end + radius)
                best = None
                for k in range(lo, hi + 1):
                    if self._is_natural_boundary(texts[k - 1], texts[k]):
                        if best is None or abs(k - end) < abs(best - end):
                            best = k
                if best is not None:
                    end = best
            chunks.append(translate_data_list[start:end])
            start = end
        return chunks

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

    def _build_sphere_groups(self, texts: List[str]) -> List[List[int]]:
        """按句子边界把相邻碎片分组，避免把两句话拼进同一个球。"""
        groups: List[List[int]] = []
        index = 0
        total = len(texts)
        while index < total:
            members = [index]
            index += 1
            while index < total and len(members) < self.SPHERE_SIZE:
                previous = texts[members[-1]].strip()
                if _ends_with_sentence_punct(previous):
                    break
                members.append(index)
                index += 1
            groups.append(members)
        return groups

    def _translate_spheres(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> Optional[List[SubtitleProcessData]]:
        """把同一句的碎片拼成语义球翻译，再按原碎片拆回去。

        模型偶尔会漏掉/多出分隔标记：只重试失败的那几个球，
        并且用更稳定的 JSON 数组格式再问一次，绝不让一个球失败就
        把整块退回逐条翻译（那会把一句话拆成半句分别翻译）。
        """
        try:
            texts = [str(data.original_text or "") for data in subtitle_chunk]
            if any(not text.strip() or SPHERE_SPLIT_MARK in text for text in texts):
                return None
            groups = self._build_sphere_groups(texts)
            if not any(len(group) > 1 for group in groups):
                # 每条都是完整句子，逐条翻译不会拆句
                return None

            group_strings = [
                SPHERE_SPLIT_MARK.join(texts[i].strip() for i in group)
                for group in groups
            ]
            prompt = get_prompt(
                "translate/standard",
                target_language=self.target_language,
                custom_prompt=self.custom_prompt,
            )
            prompt += (
                f"\n\n<segments>\nSome subtitles contain the marker {SPHERE_SPLIT_MARK} "
                "between fragments of the same sentence. Translate each item as one "
                "coherent sentence; keep the "
                f"same number of {SPHERE_SPLIT_MARK} markers, one translation per fragment.\n</segments>"
            )
            result = self._agent_loop(
                prompt, {str(i): g for i, g in enumerate(group_strings)}
            )
            if not isinstance(result, dict):
                result = {}

            translated: List[Optional[str]] = [None] * len(texts)
            failed_groups: List[int] = []
            for group_index, members in enumerate(groups):
                raw = str(result.get(str(group_index), "") or "")
                if len(members) == 1:
                    piece = raw.strip()
                    if piece:
                        translated[members[0]] = piece
                    else:
                        failed_groups.append(group_index)
                    continue
                pieces = split_sphere_reply(raw, len(members))
                if pieces and all(piece.strip() for piece in pieces):
                    for member, piece in zip(members, pieces):
                        translated[member] = piece.strip()
                else:
                    failed_groups.append(group_index)

            if failed_groups:
                retried = self._translate_sphere_groups_structured(
                    texts, groups, failed_groups
                )
                for group_index, pieces in retried.items():
                    for member, piece in zip(groups[group_index], pieces):
                        translated[member] = piece.strip()
                failed_groups = [
                    group_index
                    for group_index in failed_groups
                    if group_index not in retried
                ]
            if failed_groups or any(not text for text in translated):
                return None

            # 只有整块都和原文完全一样才算模型没翻译；
            # 个别碎片译文等于原文（如 OK / 人名 / 数字）是正常的，不能连坐整块。
            if all(
                (translated[i] or "").strip() == texts[i].strip()
                for i in range(len(texts))
            ):
                return None
            for data, text in zip(subtitle_chunk, translated):
                assert text is not None
                data.translated_text = text
                data.cacheable = text.strip() != (data.original_text or "").strip()
            return subtitle_chunk
        except Exception as exc:
            logger.warning("语义球翻译失败，改回逐条翻译：%s", exc)
            return None

    def _translate_sphere_groups_structured(
        self,
        texts: List[str],
        groups: List[List[int]],
        failed_groups: List[int],
    ) -> Dict[int, List[str]]:
        """用 JSON 数组格式重试失败的语义球（比内联标记更稳）。"""
        base_prompt = get_prompt(
            "translate/standard",
            target_language=self.target_language,
            custom_prompt=self.custom_prompt,
        )
        system_prompt = base_prompt + (
            "\n\n<segments>\nThe user message is a JSON object. Each value is an "
            "array of consecutive subtitle fragments that together form one "
            "sentence. Translate each array as ONE coherent sentence, then "
            "distribute the translation back across the same number of fragments "
            "in the same order. Return a JSON object with the same keys; each "
            "value must be an array of strings with exactly the same length as "
            "the input array, and no element may be empty.\n</segments>"
        )
        committed: Dict[int, List[str]] = {}
        remaining = list(failed_groups)
        last_error = "未得到有效响应"
        for _ in range(self.MAX_STEPS):
            if not remaining:
                break
            payload = {
                str(group_index): [
                    texts[i].strip() for i in groups[group_index]
                ]
                for group_index in remaining
            }
            prompt = system_prompt
            if committed:
                prompt += (
                    "\n\n<already_translated>\n"
                    + json.dumps(
                        {str(k): v for k, v in committed.items()},
                        ensure_ascii=False,
                    )
                    + "\n</already_translated>\n"
                    "Only translate the remaining entries in the user message."
                )
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            if last_error != "未得到有效响应":
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Previous output was invalid: {last_error}\n"
                            "Fix it and output ONLY a valid JSON object with "
                            "arrays of the same length as the input."
                        ),
                    }
                )
            response = call_llm(messages=messages, model=self.model)
            content = (response.choices[0].message.content or "").strip()
            try:
                parsed = json_repair.loads(content)
            except Exception:
                parsed = None
            errors: List[str] = []
            if isinstance(parsed, dict):
                for group_index in list(remaining):
                    key = str(group_index)
                    value = parsed.get(key)
                    expected_len = len(groups[group_index])
                    if not isinstance(value, list):
                        errors.append(f"Key '{key}' must be an array")
                        continue
                    if len(value) != expected_len:
                        errors.append(
                            f"Key '{key}' needs {expected_len} items, got {len(value)}"
                        )
                        continue
                    cleaned = [
                        str(item).strip() if isinstance(item, str) else ""
                        for item in value
                    ]
                    if any(not item for item in cleaned):
                        errors.append(f"Key '{key}' contains empty items")
                        continue
                    committed[group_index] = cleaned
                    remaining.remove(group_index)
            else:
                errors.append("Output must be a JSON object")
            if not remaining:
                break
            last_error = "; ".join(errors) or "Some entries are missing"
        return committed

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
                    k: str(
                        v.get("native_translation", "")
                        if isinstance(v, dict)
                        else v
                    )
                    for k, v in result_dict.items()
                }
            elif isinstance(result_dict, dict):
                processed_result = {k: str(v) for k, v in result_dict.items()}
            else:
                processed_result = {}

            single_prompt = get_prompt(
                "translate/single", target_language=self.target_language
            )
            # 缺失/空译文不能直接留给上层回退原文：逐条补译。
            # 个别条目模型原样返回原文（常见于 OK / 人名 / 数字）也再问一次，
            # 仍一样就接受，不再因为一条连累整块。
            for data in subtitle_chunk:
                key = str(data.index)
                original = (data.original_text or "").strip()
                text = str(processed_result.get(key, "") or "").strip()
                if not text:
                    text = self._translate_single_text(
                        single_prompt, data.original_text
                    )
                    if text:
                        processed_result[key] = text
                if not text:
                    raise RuntimeError(
                        f"翻译结果缺失（第 {data.index} 条），请稍后重试"
                    )
                if (
                    text == original
                    and original
                    and not re.fullmatch(r"[\d\s\W_]+", original)
                ):
                    alt = self._translate_single_text(
                        single_prompt, data.original_text
                    )
                    if alt and alt.strip() != original:
                        text = alt.strip()
                        processed_result[key] = text
                data.translated_text = text
                data.cacheable = text != original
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

    @staticmethod
    def _entry_text(value: Any) -> str:
        if isinstance(value, dict):
            value = value.get("native_translation")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return ""

    def _translate_single_text(self, prompt: str, text: str) -> str:
        """用单条提示词补译，失败返回空串。"""
        try:
            response = call_llm(
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ],
                model=self.model,
                temperature=0.2,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("单条补译失败：%s", exc)
            return ""

    def _agent_loop(
        self, system_prompt: str, subtitle_dict: Dict[str, str]
    ) -> Dict[str, str]:
        """Agent loop翻译字幕块"""
        last_response_dict = None
        last_merged: Optional[Dict[str, Any]] = None
        last_error = "未得到有效响应"
        # 已经确认正确的条目只问一次：后续请求只带上没译好/被判错的几条，
        # 思考类模型（deepseek-reasoner 等）不用把整块重新想一遍。
        committed: Dict[str, Any] = {}
        # llm 反馈循环
        for _ in range(self.MAX_STEPS):
            remaining = {
                key: text
                for key, text in subtitle_dict.items()
                if key not in committed
            }
            if not remaining:
                return dict(committed)
            prompt = system_prompt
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
            content = (response.choices[0].message.content or "").strip()
            try:
                response_dict = json_repair.loads(content)
            except Exception:
                response_dict = None
            last_response_dict = response_dict
            merged: Dict[str, Any] = dict(committed)
            if isinstance(response_dict, dict):
                for key, value in response_dict.items():
                    if key in subtitle_dict and self._entry_text(value):
                        merged[key] = value
            is_valid, error_message = self._validate_llm_response(
                merged, subtitle_dict
            )
            if is_valid:
                return merged
            last_error = error_message
            last_merged = merged if isinstance(merged, dict) else None
            # 只把「非空且确实和原文不同」的条目视为已确认；
            # 空译文、缺失项、原样返回原文的条目下一轮必须重问。
            for key, original in subtitle_dict.items():
                if key in committed:
                    continue
                if key in merged:
                    text = self._entry_text(merged[key])
                    if text and text != (original or "").strip():
                        committed[key] = merged[key]

        if isinstance(last_merged, dict):
            # 返回已确认的 + 最后一轮拿到的结果；缺失/空/原文项由调用方补译
            return last_merged
        if isinstance(last_response_dict, dict):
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
