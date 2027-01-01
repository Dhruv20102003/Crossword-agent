"""Unit tests for Step 1: config.py, llm.py, and news.py (no live API calls)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import config
import llm
import news


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, text: str = "", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.headers = headers or {}

    def json(self) -> Any:
        return self._payload


# --- config.py tests ---

def test_validate_news_date_valid_and_errors():
    ref = date(2026, 12, 31)
    assert config.validate_news_date("2026-12-22", today=ref) == "2026-12-22"
    assert config.validate_news_date("2026-12-31", today=ref) == "2026-12-31"

    with pytest.raises(ValueError, match="future"):
        config.validate_news_date("2027-01-01", today=ref)

    with pytest.raises(ValueError, match="Invalid date"):
        config.validate_news_date("22-12-2026", today=ref)

    with pytest.raises(ValueError, match="Invalid date"):
        config.validate_news_date("2026-13-01", today=ref)


def test_classify_topic_from_section():
    assert config.classify_topic("cricket") == "sports"
    assert config.classify_topic("football") == "sports"
    assert config.classify_topic("sport") == "sports"
    assert config.classify_topic("film") == "entertainment"
    assert config.classify_topic("music") == "entertainment"
    assert config.classify_topic("politics") == "current_affairs"
    assert config.classify_topic("business") == "current_affairs"
    assert config.classify_topic("technology") == "current_affairs"
    assert config.classify_topic("fashion") == "other"
    assert config.classify_topic(None) == "other"


def test_persona_specs_match_rules():
    by_name = {p.name: p for p in config.PERSONAS}
    assert by_name["sports_fan"].full_text_topic == "sports"
    assert by_name["sports_fan"].give_up_after == 3
    assert by_name["entertainment_fan"].full_text_topic == "entertainment"
    assert by_name["entertainment_fan"].give_up_after == 4
    assert by_name["current_affairs_fan"].full_text_topic == "current_affairs"
    assert by_name["current_affairs_fan"].give_up_after == 6


def test_missing_api_keys_raise_without_leaking(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GUARDIAN_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config.get_gemini_api_key()
    with pytest.raises(RuntimeError, match="GUARDIAN_API_KEY"):
        config.get_guardian_api_key()


# --- llm.py tests ---

SIMPLE_SCHEMA = {
    "type": "object",
    "required": ["answer", "confidence"],
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


def _gemini_ok(obj: Any) -> FakeResponse:
    return FakeResponse(
        200,
        {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}}]},
    )


def test_llm_cache_key_and_call_counter(tmp_path: Path):
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: int) -> FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json})
        return _gemini_ok({"answer": "TEST", "confidence": 0.9})

    client = llm.LLMClient(
        api_key="secret-key-123",
        cache_dir=tmp_path / "llm_cache",
        min_delay_seconds=0.0,
        http_post=fake_post,
        sleep_fn=lambda _: None,
    )

    r1 = client.generate_json(model="gemini-3.5-flash-lite", prompt="p1", schema=SIMPLE_SCHEMA, temperature=0.0, repeat=0)
    r2 = client.generate_json(model="gemini-3.5-flash-lite", prompt="p1", schema=SIMPLE_SCHEMA, temperature=0.0, repeat=0)
    # Different repeat misses cache
    r3 = client.generate_json(model="gemini-3.5-flash-lite", prompt="p1", schema=SIMPLE_SCHEMA, temperature=0.0, repeat=1)
    # Different temperature misses cache
    r4 = client.generate_json(model="gemini-3.5-flash-lite", prompt="p1", schema=SIMPLE_SCHEMA, temperature=0.5, repeat=0)
    # Different model misses cache
    r5 = client.generate_json(model="gemini-3.8-flash", prompt="p1", schema=SIMPLE_SCHEMA, temperature=0.0, repeat=0)

    assert r1 == r2 == r3 == r4 == r5 == {"answer": "TEST", "confidence": 0.9}
    assert len(calls) == 4
    # API key passed via header, never in URL query string
    assert "secret-key-123" not in calls[0]["url"]
    assert calls[0]["headers"]["x-goog-api-key"] == "secret-key-123"

    stats = client.get_stats()
    assert stats["total_requests"] == 5
    assert stats["cache_hits"] == 1
    assert stats["live_calls"] == 4
    assert stats["calls_by_model"] == {"gemini-3.5-flash-lite": 3, "gemini-3.8-flash": 1}


def test_llm_backoff_on_429_and_5xx(tmp_path: Path):
    responses = [
        FakeResponse(429, text="rate limited", headers={"Retry-After": "1"}),
        FakeResponse(503, text="service unavailable"),
        _gemini_ok({"answer": "OK", "confidence": 1.0}),
    ]
    sleeps: list[float] = []

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: int) -> FakeResponse:
        return responses.pop(0)

    client = llm.LLMClient(
        api_key="dummy",
        cache_dir=tmp_path / "llm_cache",
        min_delay_seconds=0.0,
        max_retries=3,
        backoff_base=2.0,
        http_post=fake_post,
        sleep_fn=sleeps.append,
        jitter=False,
    )

    out = client.generate_json(model="m", prompt="p", schema=SIMPLE_SCHEMA)
    assert out == {"answer": "OK", "confidence": 1.0}
    assert sleeps == [1.0, 4.0]
    assert client.get_stats()["retries"] == 2
    assert client.get_stats()["live_calls"] == 3


def test_llm_exhausted_429_raises_rate_limit(tmp_path: Path):
    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: int) -> FakeResponse:
        return FakeResponse(429, text="quota exceeded for dummy-secret")

    client = llm.LLMClient(
        api_key="dummy-secret",
        cache_dir=tmp_path / "llm_cache",
        min_delay_seconds=0.0,
        max_retries=2,
        backoff_base=1.0,
        http_post=fake_post,
        sleep_fn=lambda _: None,
        jitter=False,
    )
    with pytest.raises(llm.LLMRateLimitError) as exc_info:
        client.generate_json(model="m", prompt="p", schema=SIMPLE_SCHEMA)
    assert "dummy-secret" not in str(exc_info.value)


def test_llm_daily_429_stops_immediately_without_retry(tmp_path: Path):
    calls = [0]
    sleeps: list[float] = []
    daily_body = json.dumps({
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "45s",
                },
            ],
        }
    })

    def fake_post(*a: Any, **kw: Any) -> FakeResponse:
        calls[0] += 1
        return FakeResponse(429, text=daily_body)

    client = llm.LLMClient(
        api_key="dummy",
        cache_dir=tmp_path / "llm_cache",
        min_delay_seconds=0.0,
        max_retries=3,
        http_post=fake_post,
        sleep_fn=sleeps.append,
        jitter=False,
    )
    with pytest.raises(llm.LLMRateLimitError, match="Daily quota exceeded"):
        client.generate_json(model="m", prompt="p", schema=SIMPLE_SCHEMA)
    assert calls[0] == 1
    assert sleeps == []
    assert client.get_stats()["retries"] == 0


def test_llm_per_minute_429_retries_after_retry_info_delay(tmp_path: Path):
    sleeps: list[float] = []
    rpm_body = json.dumps({
        "error": {
            "code": 429,
            "message": "Quota exceeded for per-minute requests.",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "12.5s",
                },
            ],
        }
    })
    responses = [
        FakeResponse(429, text=rpm_body),
        _gemini_ok({"answer": "RECOVERED", "confidence": 0.9}),
    ]

    def fake_post(*a: Any, **kw: Any) -> FakeResponse:
        return responses.pop(0)

    client = llm.LLMClient(
        api_key="dummy",
        cache_dir=tmp_path / "llm_cache",
        min_delay_seconds=0.0,
        max_retries=3,
        http_post=fake_post,
        sleep_fn=sleeps.append,
        jitter=False,
    )
    out = client.generate_json(model="m", prompt="p", schema=SIMPLE_SCHEMA)
    assert out == {"answer": "RECOVERED", "confidence": 0.9}
    assert sleeps == [12.5]
    assert client.get_stats()["retries"] == 1


def test_llm_min_delay_enforced(tmp_path: Path):
    now = [100.0]
    sleeps: list[float] = []

    def fake_time() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: int) -> FakeResponse:
        now[0] += 0.5
        return _gemini_ok({"answer": "A", "confidence": 0.5})

    client = llm.LLMClient(
        api_key="dummy",
        cache_dir=tmp_path / "llm_cache",
        min_delay_seconds=4.0,
        http_post=fake_post,
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )
    client.generate_json(model="m", prompt="p1", schema=SIMPLE_SCHEMA)
    client.generate_json(model="m", prompt="p2", schema=SIMPLE_SCHEMA)
    assert sleeps == [4.0]


def test_llm_schema_validation_dict_and_pydantic(tmp_path: Path):
    class GuessModel(BaseModel):
        word: str
        guess: str

    bad_post = lambda *a, **kw: _gemini_ok({"answer": "ONLY_ANSWER"})
    client = llm.LLMClient(api_key="dummy", cache_dir=tmp_path / "c1", min_delay_seconds=0.0, http_post=bad_post)
    with pytest.raises(llm.LLMValidationError, match="missing required key 'confidence'"):
        client.generate_json(model="m", prompt="p", schema=SIMPLE_SCHEMA)

    ok_post = lambda *a, **kw: _gemini_ok({"word": "1A", "guess": "APPLE"})
    client2 = llm.LLMClient(api_key="dummy", cache_dir=tmp_path / "c2", min_delay_seconds=0.0, http_post=ok_post)
    assert client2.generate_json(model="m", prompt="p", schema=GuessModel) == {"word": "1A", "guess": "APPLE"}

    bad_pyd = lambda *a, **kw: _gemini_ok({"word": "1A"})
    client3 = llm.LLMClient(api_key="dummy", cache_dir=tmp_path / "c3", min_delay_seconds=0.0, http_post=bad_pyd)
    with pytest.raises(llm.LLMValidationError, match="Pydantic"):
        client3.generate_json(model="m", prompt="p", schema=GuessModel)


def test_llm_non_retryable_400_redacts_key(tmp_path: Path):
    def fake_post(*a: Any, **kw: Any) -> FakeResponse:
        return FakeResponse(400, text="Bad request near super-secret-key")

    client = llm.LLMClient(api_key="super-secret-key", cache_dir=tmp_path / "c", min_delay_seconds=0.0, http_post=fake_post)
    with pytest.raises(llm.LLMError) as exc_info:
        client.generate_json(model="m", prompt="p", schema=SIMPLE_SCHEMA)
    assert "super-secret-key" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


# --- news.py tests ---

def _make_article_item(
    idx: int,
    section: str,
    pub_date: str = "2026-12-22T10:00:00Z",
    title: str | None = None,
    url: str | None = None,
    body: str | None = None,
) -> dict[str, Any]:
    long_body = body or (
        f"<p>Story {idx} report in {section}. "
        + "Detailed reporting with verified facts and quotes from officials. " * 6
        + "</p>"
    )
    return {
        "sectionId": section,
        "webPublicationDate": pub_date,
        "webUrl": url or f"https://www.theguardian.com/{section}/2026/dec/22/story-{idx}",
        "webTitle": title or f"Headline number {idx} in {section}",
        "fields": {"headline": title or f"<b>Headline</b> number {idx} in {section}", "bodyText": long_body},
    }


def test_news_strip_html_and_trim():
    raw = "<script>alert(1)</script><p>Hello &amp; <b>world</b>.</p><p>Second paragraph.</p>"
    assert news.strip_html(raw) == "Hello & world. Second paragraph."

    text = "First sentence here. " * 30
    trimmed = news.trim_article_text(text, max_chars=120)
    assert len(trimmed) <= 120
    assert trimmed.endswith(".")


def test_news_fetch_filters_dedups_classifies_and_caches(tmp_path: Path):
    calls: list[dict[str, Any]] = []

    def fake_get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
        calls.append({"url": url, "params": params})
        sec = params["section"]
        if "cricket" in sec:
            results = [
                _make_article_item(1, "cricket"),
                _make_article_item(1, "cricket"),  # duplicate URL/title
                _make_article_item(2, "football"),
                _make_article_item(3, "sport", pub_date="2026-12-21T23:55:00Z"),  # wrong date
                _make_article_item(4, "film"),  # wrong topic section
                _make_article_item(5, "cricket", body="Too short"),  # stub
                _make_article_item(6, "football"),
            ]
        elif "film" in sec:
            results = [
                _make_article_item(10, "film"),
                _make_article_item(11, "music"),
                _make_article_item(12, "tv-and-radio"),
            ]
        else:
            results = [
                _make_article_item(20, "politics"),
                _make_article_item(21, "business"),
                _make_article_item(22, "technology"),
            ]
        return FakeResponse(200, {"response": {"results": results}})

    daily = news.fetch_news_for_date(
        "2026-12-22",
        articles_per_topic=10,
        min_per_topic=3,
        min_total=9,
        api_key="guardian-secret",
        cache_dir=tmp_path / "news_cache",
        http_get=fake_get,
        today=date(2026, 12, 31),
    )

    assert len(calls) == 3
    assert len(daily.articles) == 9
    assert daily.topic_counts() == {"sports": 3, "entertainment": 3, "current_affairs": 3}
    assert all(a.published_date == "2026-12-22" for a in daily.articles)
    assert all("<" not in a.title and "<" not in a.body_text for a in daily.articles)
    assert [a.id for a in daily.articles] == [f"A{i:02d}" for i in range(1, 10)]

    # API key never saved to disk cache
    cache_text = (tmp_path / "news_cache" / "2026-12-22.json").read_text(encoding="utf-8")
    assert "guardian-secret" not in cache_text

    # Second fetch hits disk cache
    daily2 = news.fetch_news_for_date(
        "2026-12-22",
        api_key="guardian-secret",
        cache_dir=tmp_path / "news_cache",
        http_get=fake_get,
        today=date(2026, 12, 31),
    )
    assert len(calls) == 3
    assert daily2.to_dict() == daily.to_dict()


def test_news_rejects_future_date_and_insufficient_news(tmp_path: Path):
    with pytest.raises(ValueError, match="future"):
        news.fetch_news_for_date(
            "2027-01-01",
            api_key="k",
            cache_dir=tmp_path / "news_cache",
            today=date(2026, 12, 31),
        )

    def empty_get(*a: Any, **kw: Any) -> FakeResponse:
        return FakeResponse(200, {"response": {"results": []}})

    with pytest.raises(news.InsufficientNewsError, match="Too little usable news"):
        news.fetch_news_for_date(
            "2026-12-22",
            api_key="k",
            cache_dir=tmp_path / "news_cache",
            http_get=empty_get,
            today=date(2026, 12, 31),
        )


def test_news_excludes_sensitive_stories():
    assert news.is_sensitive_story("Investigation into child sexual abuse continues", "") is True
    assert news.is_sensitive_story("Police arrest suspect after fatal stabbing", "") is True
    assert news.is_sensitive_story("Family speaks out after tragic death", "") is True
    assert news.is_sensitive_story("Warning issued", "The report covers a teenager who died by suicide.") is True
    # Normal sports/entertainment metaphors should NOT be blocked
    assert news.is_sensitive_story("Arsenal sign deadly striker in shock deal", "") is False
    assert news.is_sensitive_story("Dead heat in dramatic Olympic sprint final", "") is False
