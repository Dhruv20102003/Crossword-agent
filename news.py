"""Fetch, clean, deduplicate, classify, and cache daily news from the Guardian Open Platform."""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import requests

import config


class NewsError(RuntimeError):
    """Base error for news fetching failures."""


class InsufficientNewsError(NewsError):
    """Raised when a date does not have enough usable articles."""


HttpGetFn = Callable[..., Any]


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style"}:
            self._skip_depth += 1
        elif t in {"p", "br", "div", "li", "h1", "h2", "h3", "h4"}:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in {"p", "div", "li", "h1", "h2", "h3", "h4"}:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def strip_html(raw: str | None) -> str:
    """Strip HTML tags/entities and normalize whitespace."""
    if not raw:
        return ""
    parser = _HTMLStripper()
    parser.feed(raw)
    parser.close()
    text = html.unescape(parser.get_text())
    text = re.sub(r"\s+", " ", text).strip()
    return text


def trim_article_text(text: str, max_chars: int = config.MAX_ARTICLE_CHARS) -> str:
    """Trim long text cleanly near a sentence or word boundary."""
    if len(text) <= max_chars:
        return text
    snippet = text[:max_chars]
    # Prefer cutting at a sentence boundary if one appears in the last 30%
    floor = int(max_chars * 0.7)
    for sep in (". ", "! ", "? "):
        idx = snippet.rfind(sep, floor)
        if idx != -1:
            return snippet[: idx + 1].strip()
    space_idx = snippet.rfind(" ", floor)
    if space_idx != -1:
        return snippet[:space_idx].strip()
    return snippet.strip()


def _canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    url: str
    published_date: str
    section_id: str
    topic: str
    body_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Article:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            url=str(data["url"]),
            published_date=str(data["published_date"]),
            section_id=str(data["section_id"]),
            topic=str(data["topic"]),
            body_text=str(data["body_text"]),
        )


@dataclass
class DailyNews:
    news_date: str
    articles: list[Article]

    def headlines(self) -> list[dict[str, str]]:
        return [{"id": a.id, "title": a.title, "topic": a.topic} for a in self.articles]

    def full_articles_for_topic(self, topic: str) -> list[Article]:
        return [a for a in self.articles if a.topic == topic]

    def by_id(self) -> dict[str, Article]:
        return {a.id: a for a in self.articles}

    def topic_counts(self) -> dict[str, int]:
        counts = {t: 0 for t in config.PRIMARY_TOPICS}
        for a in self.articles:
            counts[a.topic] = counts.get(a.topic, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "news_date": self.news_date,
            "articles": [a.to_dict() for a in self.articles],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DailyNews:
        return cls(
            news_date=str(data["news_date"]),
            articles=[Article.from_dict(item) for item in data["articles"]],
        )


def _fetch_topic_results(
    *,
    news_date: str,
    topic: str,
    section_query: str,
    page_size: int,
    api_key: str,
    http_get: HttpGetFn,
    timeout: int,
) -> list[dict[str, Any]]:
    params = {
        "from-date": news_date,
        "to-date": news_date,
        "section": section_query,
        "type": "article",
        "show-fields": "headline,bodyText",
        "page-size": page_size,
        "order-by": "relevance",
        "api-key": api_key,
    }
    try:
        resp = http_get(config.GUARDIAN_API_BASE, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise NewsError(
            f"Network error fetching Guardian {topic} news for {news_date} ({type(exc).__name__})."
        ) from exc

    status = int(resp.status_code)
    if status != 200:
        safe_body = str(getattr(resp, "text", "") or "").replace(api_key, "[REDACTED]")[:300].strip()
        raise NewsError(f"Guardian API HTTP {status} for {topic} on {news_date}: {safe_body}")

    payload = resp.json()
    results = payload.get("response", {}).get("results", [])
    if not isinstance(results, list):
        raise NewsError(f"Unexpected Guardian response structure for {topic} on {news_date}.")
    return results


# Sensitive topic filter: exclude stories about abuse, violent crime, suicide, or tragic deaths.
_SENSITIVE_HEADLINE_RE = re.compile(
    r"\b("
    r"sexual abuse|child abuse|child sexual|domestic abuse|physical abuse|emotional abuse|"
    r"molest(?:ed|ation|ing)?|grooming|paedophil\w*|pedophil\w*|"
    r"murder(?:ed|er|s)?|manslaughter|homicide|kill(?:ed|ing|er)|"
    r"stabb?(?:ed|ing|ings)|gunman|gunned down|mass shooting|fatal shooting|shot dead|"
    r"rape[ds]?|rapist|sexual assault|kidnap(?:ped|ping)?|abduct(?:ed|ion)?|"
    r"terror(?:ist)? attack|massacre|serial killer|"
    r"suicide|suicidal|self-harm|took (?:his|her|their) own life|take (?:his|her|their) own life|"
    r"tragic death|died tragically|found dead|deadly crash|fatal crash|killed in (?:a |an )?(?:crash|attack|blast)"
    r")\b",
    re.IGNORECASE,
)

_SENSITIVE_BODY_RE = re.compile(
    r"\b("
    r"child sexual abuse|historic sexual abuse|sexual abuse of|domestic abuse|"
    r"convicted of murder|charged with murder|jailed for (?:murder|manslaughter|rape|sexual abuse)|"
    r"died by suicide|attempted suicide|took (?:his|her|their) own life|"
    r"fatal (?:stabbing|shooting|crash)|mass shooting|terrorist attack"
    r")\b",
    re.IGNORECASE,
)


def is_sensitive_story(title: str, body_text: str = "") -> bool:
    """Return True if a story is about abuse, violent crime, suicide, or tragic deaths."""
    if title and _SENSITIVE_HEADLINE_RE.search(title):
        return True
    if body_text and _SENSITIVE_BODY_RE.search(body_text):
        return True
    return False


def _filter_sensitive_articles(daily: DailyNews) -> DailyNews:
    kept = [a for a in daily.articles if not is_sensitive_story(a.title, a.body_text)]
    return DailyNews(news_date=daily.news_date, articles=kept)


def fetch_news_for_date(
    date_str: str,
    *,
    articles_per_topic: int = config.ARTICLES_PER_TOPIC,
    min_per_topic: int = config.MIN_ARTICLES_PER_TOPIC,
    min_total: int = config.MIN_TOTAL_ARTICLES,
    max_article_chars: int = config.MAX_ARTICLE_CHARS,
    min_article_chars: int = config.MIN_ARTICLE_CHARS,
    api_key: str | None = None,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    http_get: HttpGetFn | None = None,
    today: date | None = None,
) -> DailyNews:
    """Fetch, clean, deduplicate, and cache one day's Guardian news across the 3 topics."""
    news_date = config.validate_news_date(date_str, today=today)
    target_cache_dir = Path(cache_dir) if cache_dir is not None else config.NEWS_CACHE_DIR
    cache_path = target_cache_dir / f"{news_date}.json"

    if use_cache and cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        cached = DailyNews.from_dict(data)
        return _filter_sensitive_articles(cached)

    resolved_key = api_key.strip() if api_key is not None else config.get_guardian_api_key()
    if not resolved_key:
        raise RuntimeError("GUARDIAN_API_KEY is empty.")
    getter = http_get or requests.get
    page_size = max(articles_per_topic * 3, 30)

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    kept_by_topic: dict[str, list[dict[str, str]]] = {t: [] for t in config.PRIMARY_TOPICS}

    for requested_topic in config.PRIMARY_TOPICS:
        section_query = config.TOPIC_QUERIES[requested_topic]
        raw_results = _fetch_topic_results(
            news_date=news_date,
            topic=requested_topic,
            section_query=section_query,
            page_size=page_size,
            api_key=resolved_key,
            http_get=getter,
            timeout=config.GUARDIAN_TIMEOUT_SECONDS,
        )

        for item in raw_results:
            if len(kept_by_topic[requested_topic]) >= articles_per_topic:
                break

            pub_raw = str(item.get("webPublicationDate") or "").strip()
            pub_date = pub_raw[:10]
            if pub_date != news_date:
                continue

            section_id = str(item.get("sectionId") or "").strip()
            assigned_topic = config.classify_topic(section_id)
            if assigned_topic != requested_topic:
                continue

            url = str(item.get("webUrl") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue

            fields = item.get("fields") or {}
            title = strip_html(fields.get("headline") or item.get("webTitle") or "")
            body_text = strip_html(fields.get("bodyText") or "")
            if not title or len(body_text) < min_article_chars:
                continue
            if is_sensitive_story(title, body_text):
                continue

            c_url = _canonical_url(url)
            n_title = _normalize_title(title)
            if c_url in seen_urls or n_title in seen_titles:
                continue

            seen_urls.add(c_url)
            seen_titles.add(n_title)
            kept_by_topic[requested_topic].append(
                {
                    "title": title,
                    "url": url,
                    "published_date": news_date,
                    "section_id": section_id,
                    "topic": assigned_topic,
                    "body_text": trim_article_text(body_text, max_chars=max_article_chars),
                }
            )

    articles: list[Article] = []
    idx = 1
    for topic in config.PRIMARY_TOPICS:
        for entry in kept_by_topic[topic]:
            articles.append(
                Article(
                    id=f"A{idx:02d}",
                    title=entry["title"],
                    url=entry["url"],
                    published_date=entry["published_date"],
                    section_id=entry["section_id"],
                    topic=entry["topic"],
                    body_text=entry["body_text"],
                )
            )
            idx += 1

    counts = {t: len(kept_by_topic[t]) for t in config.PRIMARY_TOPICS}
    short_topics = {t: c for t, c in counts.items() if c < min_per_topic}
    if len(articles) < min_total or short_topics:
        raise InsufficientNewsError(
            f"Too little usable news on {news_date}: total={len(articles)} (min {min_total}), "
            f"counts={counts} (min {min_per_topic} per topic)."
        )

    daily = DailyNews(news_date=news_date, articles=articles)
    if use_cache:
        _atomic_write_json(cache_path, daily.to_dict())
    return daily
