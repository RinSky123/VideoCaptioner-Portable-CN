"""YouTube / TikTok 违禁词识别。

平台政策会随时调整，词库本身是“常见风险词库”（英文 + 德/法/日/西 + 少量中文），
不是平台的官方清单，也不代表一定会被判定违规；只作为发布前的排查提醒。

词库文件：app/resource/platform_words/banned_words.json
可以用 VIDECAPTIONER_PLATFORM_WORDS 环境变量指向自定义词库（本版不提供图形编辑入口）。
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PLATFORM_FAMILY_LABELS: Dict[str, str] = {
    "youtube": "YouTube",
    "tiktok": "TikTok",
}

CATEGORY_LABELS: Dict[str, str] = {
    "adult": "成人/裸露",
    "violence": "暴力/血腥",
    "weapons": "武器/爆炸物",
    "drugs": "毒品/违禁药物",
    "self_harm": "自残/自杀",
    "hate": "仇恨/辱骂",
    "harassment": "骚扰/霸凌",
    "threat": "威胁/恐吓",
    "gambling": "赌博",
    "extremism": "极端主义/恐怖主义",
    "profanity": "粗俗/脏话",
    "not_gaming": "非游戏内容（TikTok 游戏频道）",
    "controversial": "争议话题/风险内容",
    "medical": "医疗/健康风险",
}


@dataclass
class PlatformWordHit:
    """一处违禁词命中。"""

    row: int
    rule_id: str
    matched: str
    categories: Tuple[str, ...]
    families: Tuple[str, ...]
    severity: str
    snippet: str

    @property
    def category(self) -> str:
        return "|".join(self.categories)

    @property
    def categories_text(self) -> str:
        return " / ".join(
            CATEGORY_LABELS.get(c, c) for c in self.categories if c
        )

    @property
    def families_text(self) -> str:
        return " / ".join(
            PLATFORM_FAMILY_LABELS.get(f, f.title())
            for f in self.families
            if f in PLATFORM_FAMILY_LABELS
        )


def _split_categories(value) -> Tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        parts = str(value or "").replace(",", "|").replace("/", "|").split("|")
    return tuple(p.strip() for p in parts if p and p.strip())


_RULE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _bundled_db_path() -> Path:
    """随程序分发的词库文件位置。"""
    return (
        Path(__file__).resolve().parents[3]
        / "resource"
        / "platform_words"
        / "banned_words.json"
    )


def _db_path() -> Path:
    override = os.environ.get("VIDECAPTIONER_PLATFORM_WORDS", "").strip()
    if override:
        return Path(override)
    return _bundled_db_path()


def _strip_cjk_spaces(pattern: str) -> str:
    """中文词之间允许有空格（「色 情」同样算命中）。"""
    if re.search(r"[一-鿿]", pattern):
        return "\\s*".join(re.escape(ch) for ch in pattern if not ch.isspace())
    return re.escape(pattern)


def _compile_pattern(pattern: str) -> "re.Pattern":
    # 英文等按词边界匹配；CJK 按字序列匹配并允许夹空格
    if re.search(r"[一-鿿]", pattern):
        body = _strip_cjk_spaces(pattern)
        return re.compile(body, re.IGNORECASE)
    return re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(pattern)}s?(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def load_word_db() -> List[dict]:
    """读取词库，返回规则列表；文件缺失或损坏时返回空列表。"""
    path = _db_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rules = data.get("rules") if isinstance(data, dict) else None
    if not isinstance(rules, list):
        return []
    cleaned: List[dict] = []
    seen = set()
    for raw in rules:
        if not isinstance(raw, dict):
            continue
        rule_id = str(raw.get("id") or "").strip()
        terms = raw.get("terms") or []
        if not rule_id or not isinstance(terms, list):
            continue
        if rule_id in seen:
            rule_id = f"{rule_id}_{len(cleaned)}"
        seen.add(rule_id)
        terms = [str(t).strip() for t in terms if str(t).strip()]
        if not terms:
            continue
        families = [
            str(f).strip().lower()
            for f in (raw.get("families") or ["youtube", "tiktok"])
            if str(f).strip().lower() in PLATFORM_FAMILY_LABELS
        ]
        if not families:
            continue
        cleaned.append(
            {
                "id": rule_id,
                "terms": terms,
                "categories": _split_categories(
                    raw.get("categories") or raw.get("category") or ""
                ),
                "families": families,
                "severity": str(raw.get("severity") or "medium"),
            }
        )
    return cleaned


def _snippet(text: str, start: int, end: int, radius: int = 28) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(text) else ""
    return f"{prefix}{text[left:right]}{suffix}"


class PlatformWordsScanner:
    """预编译词库，快速扫描一份字幕。"""

    def __init__(
        self,
        families: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
    ):
        self.families = set(families or PLATFORM_FAMILY_LABELS.keys())
        self.categories = set(categories or [])
        self.patterns = []
        for rule in load_word_db():
            if not self.families.intersection(rule["families"]):
                continue
            if self.categories and not self.categories.intersection(
                rule["categories"]
            ):
                continue
            compiled = []
            for term in rule["terms"]:
                try:
                    compiled.append((_compile_pattern(term), term))
                except re.error:
                    continue
            if compiled:
                self.patterns.append((rule, compiled))

    @property
    def available(self) -> bool:
        return bool(self.patterns)

    def scan_row(self, row: int, text: str) -> List[PlatformWordHit]:
        hits: List[PlatformWordHit] = []
        if not text:
            return hits
        seen = set()
        for rule, compiled in self.patterns:
            for pattern, _term in compiled:
                match = pattern.search(text)
                if match is None:
                    continue
                key = (rule["id"], match.group(0).lower())
                if key in seen:
                    continue
                seen.add(key)
                hits.append(
                    PlatformWordHit(
                        row=row,
                        rule_id=rule["id"],
                        matched=match.group(0),
                        categories=rule["categories"],
                        families=tuple(rule["families"]),
                        severity=rule["severity"],
                        snippet=_snippet(text, match.start(), match.end()),
                    )
                )
        hits.sort(key=lambda hit: hit.matched.lower())
        return hits

    def scan_rows(self, texts: List[str]) -> List[PlatformWordHit]:
        hits: List[PlatformWordHit] = []
        for index, text in enumerate(texts):
            hits.extend(self.scan_row(index, text or ""))
        return hits

    def scan(self, texts: List[str]) -> List[PlatformWordHit]:
        return self.scan_rows(texts)


def find_platform_words(
    texts: List[str],
    families: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
) -> List[PlatformWordHit]:
    """一次性扫描多条字幕，返回全部命中。"""
    scanner = PlatformWordsScanner(families=families, categories=categories)
    return scanner.scan_rows(texts)
