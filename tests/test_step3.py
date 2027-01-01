"""Unit tests for Step 3: creator.py (no live API calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import creator
import grid as grid_mod
import llm
import news


def _make_daily_news() -> news.DailyNews:
    articles = [
        news.Article("A01", "Arsenal sign new striker", "https://g.com/1", "2026-12-22", "football", "sports", "Arsenal completed the signing of a prolific striker from Spain on Tuesday."),
        news.Article("A02", "England lose early wicket", "https://g.com/2", "2026-12-22", "cricket", "sports", "England lost an early wicket on the opening morning at the oval stadium."),
        news.Article("A03", "Derby match ends level", "https://g.com/3", "2026-12-22", "football", "sports", "The fierce city derby ended in a tense draw before a packed crowd."),
        news.Article("A04", "New sci-fi trailer drops", "https://g.com/4", "2026-12-22", "film", "entertainment", "Fans praised the stunning trailer for the summer cinema sequel release."),
        news.Article("A05", "Pop star previews album", "https://g.com/5", "2026-12-22", "music", "entertainment", "The chart-topping singer teased her fifth album ahead of a concert tour."),
        news.Article("A06", "Period drama wins praise", "https://g.com/6", "2026-12-22", "tv-and-radio", "entertainment", "Critics hailed the acclaimed actor in the new Sunday night drama series."),
        news.Article("A07", "Senate debates new bill", "https://g.com/7", "2026-12-22", "politics", "current_affairs", "Lawmakers in the senate clashed over tariff rules and trade reform."),
        news.Article("A08", "Tech firms unveil chipset", "https://g.com/8", "2026-12-22", "technology", "current_affairs", "Engineers unveiled a low-power chipset aimed at faster market adoption."),
        news.Article("A09", "Leaders meet at summit", "https://g.com/9", "2026-12-22", "world", "current_affairs", "Finance ministers arrived at the global summit to discuss budget cuts."),
        news.Article("A10", "Captain hails team spirit", "https://g.com/10", "2026-12-22", "cricket", "sports", "The visiting captain praised his bowling unit after a disciplined session."),
    ]
    return news.DailyNews(news_date="2026-12-22", articles=articles)


def _good_candidates() -> list[dict[str, Any]]:
    return [
        # Valid candidates across 9 distinct stories + H/B mix
        {"answer": "ARSENAL", "clue": "Club that signed a Spanish forward", "article_id": "A01", "topic": "sports", "supporting_sentence": "Arsenal completed the signing of a prolific striker from Spain on Tuesday."},
        # Second word from same story A01 (must be dropped by same-story dedupe)
        {"answer": "STRIKER", "clue": "Attacking position bought from Spain", "article_id": "A01", "topic": "sports", "supporting_sentence": "Arsenal completed the signing of a prolific striker from Spain on Tuesday."},
        {"answer": "WICKET", "clue": "England lost one early at the oval", "article_id": "A02", "topic": "sports", "supporting_sentence": "England lost an early wicket on the opening morning at the oval stadium."},
        {"answer": "DERBY", "clue": "Fierce local fixture ending level", "article_id": "A03", "topic": "sports", "supporting_sentence": "The fierce city derby ended in a tense draw before a packed crowd."},
        {"answer": "TRAILER", "clue": "Preview clip praised by sci-fi fans", "article_id": "A04", "topic": "entertainment", "supporting_sentence": "Fans praised the stunning trailer for the summer cinema sequel release."},
        {"answer": "CONCERT", "clue": "Live music tour ahead of fifth record", "article_id": "A05", "topic": "entertainment", "supporting_sentence": "The chart-topping singer teased her fifth album ahead of a concert tour."},
        {"answer": "ACTOR", "clue": "Performer hailed in Sunday series", "article_id": "A06", "topic": "entertainment", "supporting_sentence": "Critics hailed the acclaimed actor in the new Sunday night drama series."},
        {"answer": "SENATE", "clue": "Upper chamber debating trade rules", "article_id": "A07", "topic": "current_affairs", "supporting_sentence": "Lawmakers in the senate clashed over tariff rules and trade reform."},
        {"answer": "CHIPSET", "clue": "Low-power silicon component unveiled", "article_id": "A08", "topic": "current_affairs", "supporting_sentence": "Engineers unveiled a low-power chipset aimed at faster market adoption."},
        {"answer": "SUMMIT", "clue": "Global meeting of finance ministers", "article_id": "A09", "topic": "current_affairs", "supporting_sentence": "Finance ministers arrived at the global summit to discuss budget cuts."},
        # Invalid candidates (must be rejected in code)
        {"answer": "STRIKER", "clue": "A striker bought from Spain", "article_id": "A01", "topic": "sports", "supporting_sentence": "Arsenal completed the signing of a prolific striker from Spain on Tuesday."},  # clue contains answer
        {"answer": "UNICORN", "clue": "Mythical horse in cricket", "article_id": "A02", "topic": "sports", "supporting_sentence": "England lost an early wicket on the opening morning at the oval stadium."},  # answer not in article
        {"answer": "MARKET", "clue": "Trading venue", "article_id": "A08", "topic": "current_affairs", "supporting_sentence": "This fabricated sentence is nowhere in the article text."},  # sentence not in article
        {"answer": "BAD-1", "clue": "Invalid format", "article_id": "A03", "topic": "sports", "supporting_sentence": "The fierce city derby ended in a tense draw before a packed crowd."},  # invalid format
        {"answer": "GHOST", "clue": "Unknown article ref", "article_id": "A99", "topic": "other", "supporting_sentence": "Some sentence that exists nowhere."},  # unknown article
    ]


class FakeLLMClient:
    """Deterministic fake LLM client for testing creator.py without API calls."""

    def __init__(self, gen_batches: list[list[dict[str, Any]]], quality_overrides: dict[str, dict[str, Any]] | None = None):
        self.gen_batches = list(gen_batches)
        self.quality_overrides = quality_overrides or {}
        self.calls: list[dict[str, Any]] = []

    def generate_json(self, *, model: str, prompt: str, schema: dict[str, Any], temperature: float = 0.0, repeat: int = 0, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"model": model, "prompt": prompt, "schema": schema, "temperature": temperature, "repeat": repeat, "tag": kwargs.get("log_tag")})
        if "candidates" in schema.get("properties", {}):
            batch = self.gen_batches.pop(0) if self.gen_batches else []
            return {"candidates": batch}
        # Quality check call: parse answer=XXX from each prompt line
        reviews: list[dict[str, Any]] = []
        for line in prompt.splitlines():
            if line.startswith("[") and "] answer=" in line:
                idx = int(line[1 : line.index("]")])
                ans = line.split("answer=")[1].split(" ")[0].strip()
                base = {
                    "index": idx,
                    "factual": True,
                    "unambiguous": True,
                    "enjoyable": True,
                    "dull_answer": False,
                    "vague_clue": False,
                    "obscure_person": False,
                    "obscure_name": False,
                    "confusable_clue_word": False,
                    "quality_score": 4,
                    "reason": "Solid news clue.",
                }
                if ans in self.quality_overrides:
                    base.update(self.quality_overrides[ans])
                reviews.append(base)
        return {"reviews": reviews}


def test_clue_contains_answer_and_hb_labeling():
    assert creator.clue_contains_answer("New striker signs for club", "STRIKER") is True
    assert creator.clue_contains_answer("Strikers celebrate victory", "STRIKER") is True
    assert creator.clue_contains_answer("Forward signs for club", "STRIKER") is False
    # Exact match with check_puzzle.py: letters-only substring check (catches hidden/cross-word leaks)
    assert creator.clue_contains_answer("Big party starts tonight", "ART") is True
    assert creator.clue_contains_answer("A generation ago", "AGE") is True
    assert creator.clue_contains_answer("Fine art gallery opens", "ART") is True
    assert creator.clue_contains_answer("Gallery exhibit opens", "ART") is False

    dn = _make_daily_news()
    by_id = dn.by_id()
    assert creator.label_hb("TRAILER", by_id["A04"]) == "H"  # in A04's own headline
    assert creator.label_hb("CONCERT", by_id["A05"]) == "B"  # only in A05 body
    assert creator.label_hb("STADIUM", by_id["A02"]) == "B"  # only in A02 body
    # Word appearing in ANOTHER article's headline (A01) must still be 'B' for A02!
    other_art = news.Article(
        "A99", "Unrelated match report", "https://g.com/99", "2026-12-22",
        "football", "sports", "Arsenal played well.",
    )
    assert creator.label_hb("ARSENAL", by_id["A01"]) == "H"
    assert creator.label_hb("ARSENAL", other_art) == "B"


def test_verify_candidate_rejects_bad_and_overrides_topic():
    dn = _make_daily_news()
    by_id = dn.by_id()

    # LLM lies about topic="entertainment" for sports article A01 -> code forces "sports"
    cand, reason = creator.verify_candidate_in_code(
        {
            "answer": "ARSENAL",
            "clue": "North London football club signing",
            "article_id": "A01",
            "topic": "entertainment",
            "supporting_sentence": "Arsenal completed the signing of a prolific striker from Spain on Tuesday.",
        },
        by_id,
        dn,
    )
    assert reason is None
    assert cand is not None
    assert cand.topic == "sports"
    assert cand.hb_label == "H"

    # Rejects clue containing answer
    _, r1 = creator.verify_candidate_in_code(
        {
            "answer": "SENATE",
            "clue": "The senate debates a bill",
            "article_id": "A07",
            "topic": "current_affairs",
            "supporting_sentence": "Lawmakers in the senate clashed over tariff rules and trade reform.",
        },
        by_id,
        dn,
    )
    assert r1 == "clue_contains_answer"

    # Rejects fabricated sentence
    _, r2 = creator.verify_candidate_in_code(
        {
            "answer": "SENATE",
            "clue": "Upper chamber debates a bill",
            "article_id": "A07",
            "topic": "current_affairs",
            "supporting_sentence": "Not actually in the article.",
        },
        by_id,
        dn,
    )
    assert r2 == "sentence_not_in_article"


def test_create_puzzle_end_to_end_filters_and_builds_valid_grid():
    dn = _make_daily_news()
    fake = FakeLLMClient(
        gen_batches=[_good_candidates()],
        quality_overrides={"DERBY": {"dull_answer": True, "quality_score": 2, "reason": "Too generic."}},
    )
    pb = {
        "version": 1,
        "hb_by_topic": {
            "sports": {"H": 2, "B": 0},
            "entertainment": {"H": 1, "B": 2},
            "current_affairs": {"H": 3, "B": 0},
        },
        "clue_directness": "balanced",
        "lessons": [],
        "good_examples": [],
        "bad_examples": [],
    }
    # Remove DERBY via quality check, leaving 8 distinct stories matching pb:
    # A01(ARSENAL), A02(WICKET), A04(TRAILER), A05(CONCERT), A06(ACTOR), A07(SENATE), A08(CHIPSET), A09(SUMMIT)
    created = creator.create_puzzle(dn, fake, puzzle_id="train-1", playbook=pb)

    # Exactly 2 LLM calls: 1 generation + 1 quality review
    assert len(fake.calls) == 2
    assert fake.calls[0]["tag"] == "creator_generate"
    assert fake.calls[1]["tag"] == "creator_review"

    assert grid_mod.validate_grid(created.solution.grid, created.solution.words) == []
    assert created.puzzle_dict["puzzle_id"] == "train-1"
    assert created.puzzle_dict["news_date"] == "2026-12-22"
    assert created.puzzle_dict["plays"] == []

    # Same-story dedupe dropped second A01 word (STRIKER), quality check dropped DERBY
    article_ids = [m["article_id"] for m in created.word_meta.values()]
    assert len(article_ids) == len(set(article_ids)) == 8
    assert created.stats["quality_dropped"] == 1
    assert created.stats["same_story_dropped"] >= 1
    assert created.stats["rejected_in_code"]["clue_contains_answer"] == 1
    assert created.stats["rejected_in_code"]["answer_not_in_article"] == 1
    assert created.stats["rejected_in_code"]["sentence_not_in_article"] == 1
    assert created.stats["rejected_in_code"]["invalid_answer_format"] == 1
    assert created.stats["rejected_in_code"]["unknown_article_id"] == 1


def test_quality_review_rejects_vague_clue_and_obscure_person():
    dn = _make_daily_news()
    by_id = dn.by_id()
    c1, _ = creator.verify_candidate_in_code(_good_candidates()[0], by_id)  # ARSENAL
    c2, _ = creator.verify_candidate_in_code(_good_candidates()[2], by_id)  # WICKET
    c3, _ = creator.verify_candidate_in_code(_good_candidates()[4], by_id)  # TRAILER
    assert c1 and c2 and c3
    fake = FakeLLMClient(
        gen_batches=[],
        quality_overrides={
            "ARSENAL": {"vague_clue": True, "reason": "Too vague."},
            "WICKET": {"obscure_person": True, "reason": "Depends on obscure person."},
        },
    )
    kept, dropped = creator.review_candidates_with_llm([c1, c2, c3], fake)
    assert [c.answer for c in kept] == ["TRAILER"]
    assert dropped == 2


def test_quality_review_rejects_confusable_clue_word():
    dn = _make_daily_news()
    by_id = dn.by_id()
    c1, _ = creator.verify_candidate_in_code(_good_candidates()[0], by_id)  # ARSENAL
    c2, _ = creator.verify_candidate_in_code(_good_candidates()[4], by_id)  # TRAILER
    assert c1 and c2
    fake = FakeLLMClient(
        gen_batches=[],
        quality_overrides={
            "ARSENAL": {"confusable_clue_word": True, "reason": "Another word in clue competes with answer."},
        },
    )
    kept, dropped = creator.review_candidates_with_llm([c1, c2], fake)
    assert [c.answer for c in kept] == ["TRAILER"]
    assert dropped == 1


def test_create_puzzle_targets_missing_topic_before_relaxing():
    dn = _make_daily_news()
    # Batch 1 lacks current_affairs completely (only sports + entertainment)
    batch1 = [c for c in _good_candidates() if c["topic"] != "current_affairs"]
    # Batch 2 supplies current_affairs
    batch2 = [c for c in _good_candidates() if c["topic"] == "current_affairs"]

    fake = FakeLLMClient(
        gen_batches=[batch1, batch2],
        quality_overrides={"DERBY": {"dull_answer": True, "quality_score": 2, "reason": "Drop extra sports H."}},
    )
    pb = {
        "version": 1,
        "hb_by_topic": {
            "sports": {"H": 2, "B": 0},
            "entertainment": {"H": 1, "B": 2},
            "current_affairs": {"H": 3, "B": 0},
        },
        "clue_directness": "balanced",
        "lessons": [],
        "good_examples": [],
        "bad_examples": [],
    }
    created = creator.create_puzzle(dn, fake, puzzle_id="target-retry", playbook=pb, max_retries=2)
    assert created.stats["targeted_retries"] == 1
    assert "current_affairs" in fake.calls[2]["prompt"]
    for t in ("sports", "entertainment", "current_affairs"):
        assert created.stats["topic_counts"].get(t, 0) >= 2


def test_create_puzzle_retries_when_first_batch_cannot_build_grid():
    dn = _make_daily_news()
    # Batch 1: only 2 valid words -> grid fails -> retry!
    batch1 = _good_candidates()[:3]  # A01 (ARSENAL + STRIKER dup story) + A02 (WICKET)
    # Batch 2: remaining valid words -> combined pool forms 8-word grid!
    batch2 = _good_candidates()[3:]

    fake = FakeLLMClient(
        gen_batches=[batch1, batch2],
        quality_overrides={"DERBY": {"dull_answer": True, "quality_score": 2, "reason": "Drop extra sports H."}},
    )
    pb = {
        "version": 1,
        "hb_by_topic": {
            "sports": {"H": 2, "B": 0},
            "entertainment": {"H": 1, "B": 2},
            "current_affairs": {"H": 3, "B": 0},
        },
        "clue_directness": "balanced",
        "lessons": [],
        "good_examples": [],
        "bad_examples": [],
    }
    created = creator.create_puzzle(dn, fake, puzzle_id="retry-1", playbook=pb, max_retries=2)

    assert created.stats["attempts"] == 2
    assert len(fake.calls) == 4  # 2 generate + 2 review
    assert grid_mod.validate_grid(created.solution.grid, created.solution.words) == []
    # Second attempt prompt includes excluded answers
    assert "ARSENAL" in fake.calls[2]["prompt"]


def test_create_puzzle_raises_after_retry_limit():
    dn = _make_daily_news()
    tiny_batch = _good_candidates()[:1]  # only 1 valid word ever
    fake = FakeLLMClient(gen_batches=[tiny_batch, tiny_batch])
    with pytest.raises(creator.CreatorError, match="Failed to construct a valid 8-word crossword"):
        creator.create_puzzle(dn, fake, puzzle_id="fail-1", max_retries=1)


def test_creator_logs_drop_reasons_by_hb_and_records_target_vs_actual_mix():
    dn = _make_daily_news()
    fake = FakeLLMClient(
        gen_batches=[_good_candidates()],
        quality_overrides={
            "DERBY": {"dull_answer": True, "quality_score": 2, "reason": "Too generic."},
        },
    )
    pb = {
        "version": 1,
        "hb_by_topic": {
            "sports": {"H": 2, "B": 0},
            "entertainment": {"H": 1, "B": 2},
            "current_affairs": {"H": 3, "B": 0},
        },
        "clue_directness": "balanced",
        "lessons": [],
        "good_examples": [],
        "bad_examples": [],
    }
    created = creator.create_puzzle(dn, fake, puzzle_id="drops-1", playbook=pb)
    drops = created.stats["drop_reasons_by_hb"]
    assert "H" in drops and "B" in drops
    assert drops["H"].get("dull_answer", 0) == 1
    assert drops["H"].get("same_story", 0) >= 1
    assert created.stats["target_mix"]["hb_totals"] == {"H": 6, "B": 2}
    assert created.stats["actual_mix"]["hb_totals"] == {"H": 6, "B": 2}


def test_creator_retries_for_b_deficit_before_relaxing():
    dn = _make_daily_news()
    # A07 headline has "Senate", body has "tariff"; A08 headline has "chipset", body has "market"
    h_only_batch = [
        {"answer": "ARSENAL", "clue": "Club signing forward", "article_id": "A01", "topic": "sports", "supporting_sentence": "Arsenal completed the signing of a prolific striker from Spain on Tuesday."},
        {"answer": "WICKET", "clue": "Fell early at oval", "article_id": "A02", "topic": "sports", "supporting_sentence": "England lost an early wicket on the opening morning at the oval stadium."},
        {"answer": "DERBY", "clue": "City fixture ending level", "article_id": "A03", "topic": "sports", "supporting_sentence": "The fierce city derby ended in a tense draw before a packed crowd."},
        {"answer": "TRAILER", "clue": "Preview clip praised", "article_id": "A04", "topic": "entertainment", "supporting_sentence": "Fans praised the stunning trailer for the summer cinema sequel release."},
        {"answer": "ALBUM", "clue": "Fifth studio record", "article_id": "A05", "topic": "entertainment", "supporting_sentence": "The chart-topping singer teased her fifth album ahead of a concert tour."},
        {"answer": "DRAMA", "clue": "Sunday night series", "article_id": "A06", "topic": "entertainment", "supporting_sentence": "Critics hailed the acclaimed actor in the new Sunday night drama series."},
        {"answer": "SENATE", "clue": "Upper chamber debating rules", "article_id": "A07", "topic": "current_affairs", "supporting_sentence": "Lawmakers in the senate clashed over tariff rules and trade reform."},
        {"answer": "CHIPSET", "clue": "Low-power silicon unit", "article_id": "A08", "topic": "current_affairs", "supporting_sentence": "Engineers unveiled a low-power chipset aimed at faster market adoption."},
        {"answer": "SUMMIT", "clue": "Global ministers meeting", "article_id": "A09", "topic": "current_affairs", "supporting_sentence": "Finance ministers arrived at the global summit to discuss budget cuts."},
    ]
    b_fill_batch = [
        {"answer": "TARIFF", "clue": "Trade duty debated in body", "article_id": "A07", "topic": "current_affairs", "supporting_sentence": "Lawmakers in the senate clashed over tariff rules and trade reform."},
        {"answer": "MARKET", "clue": "Adoption target for chip", "article_id": "A08", "topic": "current_affairs", "supporting_sentence": "Engineers unveiled a low-power chipset aimed at faster market adoption."},
        {"answer": "CONCERT", "clue": "Live tour preceding fifth record", "article_id": "A05", "topic": "entertainment", "supporting_sentence": "The chart-topping singer teased her fifth album ahead of a concert tour."},
        {"answer": "ACTOR", "clue": "Performer hailed in series", "article_id": "A06", "topic": "entertainment", "supporting_sentence": "Critics hailed the acclaimed actor in the new Sunday night drama series."},
    ]
    fake = FakeLLMClient(gen_batches=[h_only_batch, b_fill_batch])
    pb = {
        "version": 1,
        "hb_by_topic": {
            "sports": {"H": 2, "B": 0},
            "entertainment": {"H": 2, "B": 1},
            "current_affairs": {"H": 2, "B": 1},
        },
        "clue_directness": "balanced",
        "lessons": [],
        "good_examples": [],
        "bad_examples": [],
    }
    created = creator.create_puzzle(dn, fake, puzzle_id="b-retry", playbook=pb, max_retries=2)
    assert created.stats["targeted_retries"] >= 1
    assert "TARGETED BODY-ONLY (B) RETRY" in fake.calls[2]["prompt"]
    assert created.stats["actual_mix"]["hb_totals"]["B"] >= 1
