"""Google 翻译器（免 API Key）

原来的两种接法都已失效：
- https://translate.google.com/m            → 现在返回 429
- https://translate.googleapis.com/...      → 现在返回 429

改用 Chrome 词典扩展所用的 `clients5.google.com/translate_a/t` 接口，
它返回简洁的 JSON，单次可用换行分隔多段文本。

注意：谷歌的域名在部分网络环境（尤其是国内直连）下是直接连不上的，
表现为连接超时而不是接口报错。这种情况下会自动切换到必应翻译，
用户在界面上选「谷歌」仍然能得到译文。
"""

import html
import os
import re
import socket
import time
from typing import Callable, List, Optional

import requests

from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.translate.base import BaseTranslator, logger
from videocaptioner.core.translate.types import TargetLanguage, get_language_code
from videocaptioner.core.utils.cache import generate_cache_key

_CLIENTS5_URL = "https://clients5.google.com/translate_a/t"
_LEGACY_URL = "https://translate.google.com/m"

_UA_CHROME = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_UA_LEGACY = (
    "Mozilla/4.0 (compatible;MSIE 6.0;Windows NT 5.1;SV1;.NET CLR 1.1.4322;"
    ".NET CLR 2.0.50727;.NET CLR 3.0.04506.30)"
)

# 该接口单次可用换行分隔多段文本
_MAX_BATCH = 10


class GoogleTranslator(BaseTranslator):
    """谷歌翻译（免 API Key）"""

    FAILURE_HINT = (
        "免费翻译接口请求失败，请检查网络连接，或在设置里切换其他免费翻译服务。"
    )

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        timeout: int,
        update_callback: Optional[Callable],
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            update_callback=update_callback,
        )
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": _UA_CHROME})
        # 谷歌整体不可达时（国内直连常见），后续批次直接走必应，
        # 不再每批都等一次连接超时。
        self._google_unavailable = False
        self._probe_done = False
        self._bing = None
        # 允许回退到必应；必应再回退谷歌时设为 False，避免互相调用
        self._allow_bing_fallback = True

    @staticmethod
    def _google_reachable(timeout: float = 2.5) -> bool:
        """快速判断谷歌是否连得上。

        不能直接用 requests 试：谷歌域名在国内会被解析出多个 IP，
        connect timeout 是按每个 IP 计的，一次请求可能要等 40 秒。
        这里自己限制总时长，最多等 2.5 秒。
        """
        # 用户配了代理就交给 requests 判断，别误伤能访问的情况
        if any(
            os.environ.get(k)
            for k in (
                "HTTPS_PROXY",
                "https_proxy",
                "HTTP_PROXY",
                "http_proxy",
                "ALL_PROXY",
                "all_proxy",
            )
        ):
            return True

        # Windows 系统代理（注册表）也要算：requests 会自动走它
        try:
            from urllib.request import getproxies_registry

            proxies = getproxies_registry()
            if any(proxies.get(k) for k in ("http", "https", "all")):
                return True
        except Exception:
            pass

        try:
            infos = socket.getaddrinfo(
                "clients5.google.com", 443, type=socket.SOCK_STREAM
            )
        except OSError:
            return False

        # 先试 IPv4：不少环境 IPv6 路由不通，先试 IPv6 会把超时时间耗光，
        # 后面能连通的 IPv4 根本没机会尝试。
        infos.sort(
            key=lambda info: 0 if info[0] == socket.AF_INET else 1
        )
        deadline = time.monotonic() + timeout
        for family, socktype, proto, _, addr in infos:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                with socket.socket(family, socktype, proto) as sock:
                    sock.settimeout(remaining)
                    sock.connect(addr)
                    return True
            except OSError:
                continue
        return False

    # ------------------------------------------------------------------ 翻译
    def _request_clients5(self, texts: List[str], target_lang: str) -> List[str]:
        """通过 clients5 接口批量翻译

        该接口支持重复传 q，每段文本对应一条结果；用换行拼接只会
        得到一整段译文，因此这里必须用重复参数。
        """
        params = [("client", "dict-chrome-ex"), ("sl", "auto"), ("tl", target_lang)]
        params += [("q", text) for text in texts]

        response = self.session.get(
            _CLIENTS5_URL, params=params, timeout=self.timeout
        )
        response.raise_for_status()

        try:
            body = response.json()
        except ValueError:
            raise RuntimeError(f"谷歌返回了非 JSON 内容：{response.text[:200]}")

        # 每段文本返回一项：[["译文1", "源语言"], ["译文2", "源语言"], ...]
        if isinstance(body, list) and body and isinstance(body[0], list):
            flat = [item[0] for item in body if item]
        elif isinstance(body, list):
            flat = [item for item in body if isinstance(item, str)]
        else:
            raise RuntimeError(f"谷歌返回格式无法识别：{str(body)[:200]}")

        return flat

    def _request_legacy(self, text: str, target_lang: str) -> str:
        """旧的页面抓取方式，作为备用"""
        response = requests.get(
            _LEGACY_URL,
            params={"tl": target_lang, "sl": "auto", "q": text},
            headers={"User-Agent": _UA_LEGACY},
            timeout=self.timeout,
        )
        response.raise_for_status()

        match = re.findall(
            r'(?s)class="(?:t0|result-container)">(.*?)<', response.text
        )
        if not match:
            raise RuntimeError("无法从谷歌返回页面提取译文")
        return html.unescape(match[0])

    def _fallback_to_bing(
        self, batch: List[SubtitleProcessData]
    ) -> None:
        """谷歌不可达时，用必应补上这批译文。"""
        if not getattr(self, "_allow_bing_fallback", True):
            raise RuntimeError("谷歌翻译接口请求失败")
        pending = [
            d for d in batch if not (d.translated_text or "").strip()
        ]
        if not pending:
            return

        try:
            if self._bing is None:
                from videocaptioner.core.translate.bing_translator import (
                    BingTranslator,
                )

                self._bing = BingTranslator(
                    thread_num=1,
                    batch_num=len(pending),
                    target_language=self.target_language,
                    update_callback=self.update_callback,
                )
                self._bing._allow_google_fallback = False
                logger.warning("谷歌翻译不可达，已自动切换到必应翻译")
            self._bing._translate_chunk(pending)
            if not all(
                (d.translated_text or "").strip() for d in pending
            ):
                raise RuntimeError("必应翻译未返回译文")
        except Exception as e:
            logger.error(f"必应回退也失败：{e}")
            raise

    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块"""
        target_lang = get_language_code(self.target_language, "google")

        pending = [d for d in subtitle_chunk if d.original_text.strip()]
        if not pending:
            return subtitle_chunk

        # 第一次翻译前先探测一次，避免每个批次都等几十秒的连接超时
        if not self._probe_done:
            self._probe_done = True
            if not self._google_reachable():
                self._google_unavailable = True
                logger.warning("谷歌翻译不可达，本次任务改用必应翻译")

        for start in range(0, len(pending), _MAX_BATCH):
            batch = pending[start : start + _MAX_BATCH]
            texts = [html.unescape(d.original_text[:2000]) for d in batch]

            # 已经确认谷歌不可达：直接走必应，不再浪费超时时间
            if self._google_unavailable:
                self._fallback_to_bing(batch)
                continue

            connection_failed = False
            try:
                translated = self._request_clients5(texts, target_lang)
                if len(translated) == len(batch):
                    for data, text in zip(batch, translated):
                        data.translated_text = text
                    continue
                logger.warning(
                    f"Google clients5 returned {len(translated)} results "
                    f"for {len(batch)} inputs, falling back"
                )
            except (requests.ConnectionError, requests.Timeout) as e:
                # 整个谷歌域都连不上（国内直连就是这个表现）
                logger.warning(f"Google unreachable, switching to Bing: {e}")
                self._google_unavailable = True
                connection_failed = True
            except Exception as e:
                logger.warning(f"Google clients5 failed, trying legacy: {e}")

            if connection_failed:
                self._fallback_to_bing(batch)
                continue

            # 回退：逐条走旧接口
            for data, text in zip(batch, texts):
                try:
                    data.translated_text = self._request_legacy(text, target_lang)
                except Exception as e:
                    logger.error(f"Google translation failed {data.index}: {e}")

            # 旧接口也失败（或只成功了一部分）→ 用必应补齐
            if not all((d.translated_text or "").strip() for d in batch):
                self._fallback_to_bing(batch)

        return subtitle_chunk

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成缓存键"""
        class_name = self.__class__.__name__
        chunk_key = generate_cache_key(chunk)
        lang = self.target_language.value
        return f"{class_name}:{chunk_key}:{lang}"
