"""Unit tests for Step 5: learner.py and run.py (no live API calls)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import learner
import llm
import news
import run as run_mod


def _sample_puzzle_with_plays(solved_counts: tuple[int, int, int]) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    words = [
        {"id": "1A", "answer": "ARSENAL", "topic": "sports", "clue": "c1"},
        {"id": "2A", "answer": "WICKET", "topic": "sports", "clue": "c2"},
        {"id": "3A", "answer": "DERBY", "topic": "sports", "clue": "c3"},
        {"id": "4A", "answer": "TRAILER", "topic": "entertainment", "clue": "c4"},
        {"id": "5A", "answer": "CONCERT", "topic": "entertainment", "clue": "c5"},
        {"id": "6A", "answer": "ACTOR", "topic": "entertainment", "clue": "c6"},
        {"id": "7A", "answer": "SENATE", "topic": "current_affairs", "clue": "c7"},
        {"id": "8A", "answer": "CHIPSET", "topic": "current_affairs", "clue": "c8"},
    ]
    word_meta = {
        "1A": {"hb_label": "H"}, "2A": {"hb_label": "B"}, "3A": {"hb_label": "H"},
        "4A": {"hb_label": "H"}, "5A": {"hb_label": "B"}, "6A": {"hb_label": "H"},
        "7A": {"hb_label": "H"}, "8A": {"hb_label": "B"},
    }
    names = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    plays = []
    for name, s_count in zip(names, solved_counts):
        atts = []
        for i, w in enumerate(words):
            guess = w["answer"] if i < s_count else "WRONG"
            atts.append({"word": w["id"], "guess": guess})
        plays.append({"persona": name, "attempts": atts, "gave_up": False, "words_solved": s_count})
    return {"puzzle_id": "p1", "news_date": "2026-12-22", "words": words, "plays": plays}, word_meta


class FakeLearnerLLM:
    def __init__(self, proposals: list[dict[str, Any]]):
        self.proposals = list(proposals)
        self.prompts: list[str] = []

    def generate_json(self, *, model: str, prompt: str, schema: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.prompts.append(prompt)
        return self.proposals.pop(0)


def test_score_plays_and_metrics():
    # Exact band [5, 6] -> distance 0, score 1.0
    p_perf, meta = _sample_puzzle_with_plays((5, 6, 5))
    m_perf = learner.compute_round_metrics(p_perf, meta)
    assert m_perf["total_distance"] == 0
    assert m_perf["in_band_count"] == 3
    assert m_perf["score"] == 1.0
    assert "sports" in m_perf["solve_rates_by_topic"]
    assert "H" in m_perf["solve_rates_by_hb"]
    assert "B" in m_perf["solve_rates_by_hb"]

    # Outside band: 2 (dist 3), 8 (dist 2), 4 (dist 1) -> total_dist=6, score=1-6/15=0.6
    p_off, _ = _sample_puzzle_with_plays((2, 8, 4))
    m_off = learner.compute_round_metrics(p_off, meta)
    assert m_off["total_distance"] == 6
    assert m_off["in_band_count"] == 0
    assert m_off["score"] == 0.6


def test_apply_proposed_changes_rejects_invalid_and_keeps_valid():
    pb = learner.initial_playbook()

    # Completely invalid proposal (sum != 8 and bad directness) -> raises PlaybookValidationError
    bad_prop = {
        "diagnosis": "Bad changes",
        "changes": [
            {"field": "hb_by_topic", "reason": "bad sum", "hb_by_topic": {"sports": {"H": 5, "B": 5}, "entertainment": {"H": 1, "B": 1}, "current_affairs": {"H": 1, "B": 1}}},
            {"field": "clue_directness", "reason": "bad enum", "clue_directness": "ultra_cryptic"},
        ],
    }
    with pytest.raises(learner.PlaybookValidationError):
        learner.apply_proposed_changes(pb, bad_prop)

    # Disallowed extra key in playbook itself fails validation
    tampered = dict(pb)
    tampered["player_model"] = "cheat"
    with pytest.raises(learner.PlaybookValidationError, match="disallowed keys"):
        learner.validate_playbook(tampered)

    # Mixed proposal: 1 invalid + 1 valid -> applies only the valid one and increments version
    mixed = {
        "diagnosis": "Make clues slightly more direct",
        "changes": [
            {"field": "add_lesson", "reason": "empty text", "text": ""},
            {"field": "clue_directness", "reason": "too hard overall", "clue_directness": "direct"},
        ],
    }
    new_pb, applied, rejected = learner.apply_proposed_changes(pb, mixed)
    assert new_pb["version"] == pb["version"] + 1
    assert new_pb["clue_directness"] == "direct"
    assert len(applied) == 1
    assert len(rejected) == 1


def test_apply_proposed_changes_merges_partial_hb_by_topic():
    pb = learner.initial_playbook()
    # Initial: sports {H:2,B:1}, entertainment {H:2,B:1}, current_affairs {H:1,B:1} (total=8)
    # Partial change omits entertainment AND omits sports.H / current_affairs.B
    partial_prop = {
        "diagnosis": "Shift one H to B in sports",
        "changes": [
            {
                "field": "hb_by_topic",
                "reason": "Balance headline/body split",
                "hb_by_topic": {
                    "sports": {"H": 1, "B": 2},
                },
            }
        ],
    }
    new_pb, applied, rejected = learner.apply_proposed_changes(pb, partial_prop)
    assert len(applied) == 1
    assert rejected == []
    assert new_pb["hb_by_topic"] == {
        "sports": {"H": 1, "B": 2},
        "entertainment": {"H": 2, "B": 1},
        "current_affairs": {"H": 1, "B": 1},
    }

    # Partial change that violates MIN_WORDS_PER_TOPIC=2 is still rejected after merging
    too_low = {
        "diagnosis": "Drop sports to 1",
        "changes": [
            {
                "field": "hb_by_topic",
                "reason": "Invalid count",
                "hb_by_topic": {
                    "sports": {"H": 1, "B": 0},
                    "entertainment": {"H": 2, "B": 2},
                },
            }
        ],
    }
    with pytest.raises(learner.PlaybookValidationError, match="at least 2"):
        learner.apply_proposed_changes(pb, too_low)


def test_learner_rolls_back_when_score_gets_clearly_worse():
    pb_best = learner.initial_playbook()
    pb_current = dict(pb_best, version=2, clue_directness="indirect")
    last_sig = learner._change_signature({"field": "clue_directness", "clue_directness": "indirect"})

    # Score dropped from 0.93 to 0.53 (diff = 0.40 > 0.08 margin)
    puzzle_worse, meta = _sample_puzzle_with_plays((2, 3, 3))  # dist = 3+2+2=7 -> score=8/15=0.5333

    # Fake LLM tries same bad change first (rejected by signature!) — verify it's blocked if repeated
    fake_same = FakeLearnerLLM([
        {
            "diagnosis": "Repeat bad idea",
            "changes": [{"field": "clue_directness", "clue_directness": "indirect", "reason": "Try again"}],
        }
    ])
    d_repeat = learner.update_playbook_after_round(
        current_playbook=pb_current,
        best_playbook=pb_best,
        best_score=0.9333,
        last_applied_signatures=[last_sig],
        failed_signatures=[],
        puzzle_dict=puzzle_worse,
        word_meta=meta,
        llm_client=fake_same,
    )
    assert d_repeat.rolled_back is True
    assert d_repeat.next_playbook["clue_directness"] == "balanced"  # reverted to best
    assert d_repeat.applied_changes == []  # repeated bad signature rejected
    assert last_sig in d_repeat.failed_signatures

    # Fake LLM proposes a DIFFERENT valid change -> applied on top of best_playbook
    fake_diff = FakeLearnerLLM([
        {
            "diagnosis": "Too hard; make clues direct",
            "changes": [{"field": "clue_directness", "clue_directness": "direct", "reason": "Help personas reach 5-6"}],
        }
    ])
    d_diff = learner.update_playbook_after_round(
        current_playbook=pb_current,
        best_playbook=pb_best,
        best_score=0.9333,
        last_applied_signatures=[last_sig],
        failed_signatures=[],
        puzzle_dict=puzzle_worse,
        word_meta=meta,
        llm_client=fake_diff,
        target_mix={"hb_totals": {"H": 5, "B": 3}},
        actual_mix={"hb_totals": {"H": 7, "B": 1}},
        relaxed_mix=True,
    )
    assert d_diff.rolled_back is True
    assert d_diff.next_playbook["version"] == 3
    assert d_diff.next_playbook["clue_directness"] == "direct"
    assert len(d_diff.applied_changes) == 1
    assert "target_mix" in fake_diff.prompts[0]
    assert "actual_mix" in fake_diff.prompts[0]
    assert '"relaxed_mix": true' in fake_diff.prompts[0]


def test_run_training_resumes_after_quota_error_and_writes_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Fake news fetcher returning minimal daily news
    def fake_news(date_str: str) -> news.DailyNews:
        articles = [
            news.Article(f"A{i:02d}", f"Headline {i}", f"https://g.com/{i}", date_str, "football", "sports", f"Body {i} text.")
            for i in range(1, 9)
        ]
        return news.DailyNews(news_date=date_str, articles=articles)

    create_calls = [0]

    def fake_create(dn, client, *, puzzle_id: str, playbook: dict[str, Any]):
        create_calls[0] += 1
        if create_calls[0] == 2:
            raise llm.LLMRateLimitError("Simulated 429 quota error on round 2")
        p_dict, meta = _sample_puzzle_with_plays((5, 5, 6))
        p_dict["puzzle_id"] = puzzle_id
        p_dict["news_date"] = dn.news_date
        class _C:
            pass
        c = _C()
        c.puzzle_dict = p_dict
        c.word_meta = meta
        c.stats = {"attempts": 1}
        return c

    def fake_plays(p_dict, dn, client, **kwargs):
        return p_dict["plays"]

    monkeypatch.setattr(run_mod.creator, "create_puzzle", fake_create)
    monkeypatch.setattr(run_mod.scorer, "play_all_personas", fake_plays)

    fake_llm = FakeLearnerLLM([
        {"diagnosis": "Round 1 on target", "changes": [{"field": "add_lesson", "text": "Keep clues crisp.", "reason": "Maintain balance"}]},
        {"diagnosis": "Round 2 on target", "changes": [{"field": "clue_directness", "clue_directness": "direct", "reason": "Test direct"}]},
    ])
    fake_llm.get_stats = lambda: {"live_calls": 0}  # type: ignore[attr-defined]

    dates = ("2026-12-22", "2026-12-23")
    with pytest.raises(llm.LLMRateLimitError):
        run_mod.run_training(
            dates=dates,
            llm_client=fake_llm,
            news_fetcher=fake_news,
            playbooks_dir=tmp_path / "playbooks",
            puzzles_dir=tmp_path / "puzzles",
            logs_dir=tmp_path / "logs",
            today=date(2026, 12, 31),
        )

    # Round 1 checkpoint must already be saved!
    state = json.loads((tmp_path / "logs" / "training_state.json").read_text(encoding="utf-8"))
    assert state["completed_rounds"] == 1
    assert (tmp_path / "puzzles" / "train-1.json").exists()

    # Resume WITHOUT reset -> completes round 2 cleanly!
    res = run_mod.run_training(
        dates=dates,
        llm_client=fake_llm,
        news_fetcher=fake_news,
        playbooks_dir=tmp_path / "playbooks",
        puzzles_dir=tmp_path / "puzzles",
        logs_dir=tmp_path / "logs",
        today=date(2026, 12, 31),
    )
    assert res["completed_rounds"] == 2
    assert (tmp_path / "puzzles" / "train-2.json").exists()
    assert (tmp_path / "logs" / "improvement_log.json").exists()
    assert (tmp_path / "logs" / "improvement_log.md").exists()
    md_text = (tmp_path / "logs" / "improvement_log.md").read_text(encoding="utf-8")
    assert "2026-12-22" in md_text and "2026-12-23" in md_text
    assert (tmp_path / "playbooks" / "playbook.json").exists()
    assert (tmp_path / "playbooks" / "best.json").exists()


def test_run_training_respects_max_rounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fake_news(date_str: str) -> news.DailyNews:
        return news.DailyNews(
            news_date=date_str,
            articles=[news.Article(f"A{i:02d}", f"Title {i}", f"https://g.com/{i}", date_str, "football", "sports", f"Body {i}.") for i in range(1, 9)],
        )

    def fake_create(dn, client, *, puzzle_id: str, playbook: dict[str, Any]):
        p_dict, meta = _sample_puzzle_with_plays((5, 6, 5))
        p_dict["puzzle_id"] = puzzle_id
        p_dict["news_date"] = dn.news_date
        class _C:
            pass
        c = _C()
        c.puzzle_dict = p_dict
        c.word_meta = meta
        c.stats = {"attempts": 1}
        return c

    monkeypatch.setattr(run_mod.creator, "create_puzzle", fake_create)
    monkeypatch.setattr(run_mod.scorer, "play_all_personas", lambda p, *a, **kw: p["plays"])

    fake_llm = FakeLearnerLLM([
        {"diagnosis": "Round 1 good", "changes": [{"field": "add_lesson", "text": "Keep clues fair.", "reason": "Stay on target"}]},
    ])
    fake_llm.get_stats = lambda: {"live_calls": 0}  # type: ignore[attr-defined]

    res = run_mod.run_training(
        dates=("2026-12-22", "2026-12-23", "2026-12-24"),
        max_rounds=1,
        llm_client=fake_llm,
        news_fetcher=fake_news,
        playbooks_dir=tmp_path / "playbooks",
        puzzles_dir=tmp_path / "puzzles",
        logs_dir=tmp_path / "logs",
        today=date(2026, 12, 31),
    )
    assert res["completed_rounds"] == 1
    assert (tmp_path / "puzzles" / "train-1.json").exists()
    assert not (tmp_path / "puzzles" / "train-2.json").exists()


def test_learner_prompt_includes_per_clue_topic_hb_and_guesses():
    puzzle, meta = _sample_puzzle_with_plays((6, 5, 4))
    pb = learner.initial_playbook()
    metrics = learner.compute_round_metrics(puzzle, meta)
    prompt = learner._build_learner_prompt(pb, puzzle, metrics, rejected_notes=[], word_meta=meta)
    assert "1A [sports/H]" in prompt
    assert "2A [sports/B]" in prompt
    assert "sports_fan=ARSENAL (CORRECT)" in prompt
    assert "current_affairs_fan=WRONG (MISS)" in prompt
    assert "`lesson` (REQUIRED every round)" in prompt


def test_learner_required_lesson_replace_when_full_and_rejects_day_specifics():
    puzzle, meta = _sample_puzzle_with_plays((5, 5, 5))
    pb_full = learner.initial_playbook()
    pb_full["lessons"] = [f"General rule number {i}." for i in range(1, learner.MAX_LESSONS + 1)]
    assert len(pb_full["lessons"]) == learner.MAX_LESSONS

    # 1. Lesson mentioning today's answer ("ARSENAL") is rejected
    fake_bad = FakeLearnerLLM([
        {
            "diagnosis": "Test",
            "lesson": {"text": "Avoid clues about ARSENAL because they are too easy.", "reason": "bad specific"},
            "changes": [],
        }
    ])
    d_bad = learner.update_playbook_after_round(
        current_playbook=pb_full,
        best_playbook=pb_full,
        best_score=1.0,
        last_applied_signatures=[],
        failed_signatures=[],
        puzzle_dict=puzzle,
        word_meta=meta,
        llm_client=fake_bad,
    )
    assert any(r["field"] == "add_lesson" and "arsenal" in r["reason"].lower() for r in d_bad.rejected_changes)
    assert d_bad.next_playbook["lessons"] == pb_full["lessons"]

    # 2. Valid general lesson replaces replace_index=2 when list is full (stays at MAX_LESSONS=8)
    fake_ok = FakeLearnerLLM([
        {
            "diagnosis": "Test",
            "lesson": {
                "text": "Anchor each body clue with a concrete role or date rather than a vague descriptor.",
                "reason": "General rule improves fairness",
                "replace_index": 2,
            },
            "changes": [],
        }
    ])
    d_ok = learner.update_playbook_after_round(
        current_playbook=pb_full,
        best_playbook=pb_full,
        best_score=1.0,
        last_applied_signatures=[],
        failed_signatures=[],
        puzzle_dict=puzzle,
        word_meta=meta,
        llm_client=fake_ok,
    )
    assert len(d_ok.next_playbook["lessons"]) == learner.MAX_LESSONS
    assert d_ok.next_playbook["lessons"][2].startswith("Anchor each body clue")
    assert any(c["field"] == "add_lesson" and c.get("replaced_index") == 2 for c in d_ok.applied_changes)


def test_update_examples_from_round_keeps_latest_three():
    puzzle, meta = _sample_puzzle_with_plays((6, 5, 4))
    # Solved counts by word index: 0..3 -> 3/3 solved (good); 4 -> 2/3 (good); 5 -> 1/3 (neither); 6..7 -> 0/3 (bad)
    pb = learner.initial_playbook()
    pb["good_examples"] = ["[sports/H] OLD1: old good clue", "[sports/H] OLD2: old good clue"]
    pb["bad_examples"] = ["[sports/B] OLDB1: old bad", "[sports/B] OLDB2: old bad"]

    updated, added_good, added_bad = learner.update_examples_from_round(pb, puzzle, meta)
    assert len(added_good) == 5
    assert len(added_bad) == 2
    assert len(updated["good_examples"]) == 3
    assert len(updated["bad_examples"]) == 3
    # Kept the LATEST 3
    assert "3A" not in updated["good_examples"][-1] and "CONCERT" in updated["good_examples"][-1]
    assert "OLDB1" not in updated["bad_examples"]
    assert "OLDB2" in updated["bad_examples"][0]
    assert "SENATE" in updated["bad_examples"][1]
    assert "CHIPSET" in updated["bad_examples"][2]


def test_improvement_log_markdown_shows_old_new_values_and_full_lesson(tmp_path: Path):
    pb_dir = tmp_path / "playbooks"
    v1 = learner.initial_playbook()
    v2 = dict(v1, version=2, clue_directness="indirect")
    v2["hb_by_topic"] = {
        "sports": {"H": 1, "B": 2},
        "entertainment": {"H": 2, "B": 1},
        "current_affairs": {"H": 1, "B": 1},
    }
    lesson_text = "Use specific verifiable details for body-only clues rather than vague phrases."
    v2["lessons"] = list(v1["lessons"]) + [lesson_text]
    learner.save_playbook(v1, pb_dir / "v001.json")
    learner.save_playbook(v2, pb_dir / "v002.json")

    rounds = [{
        "round": 1,
        "news_date": "2026-12-22",
        "playbook_version_used": 1,
        "next_playbook_version": 2,
        "target_mix": {"hb_totals": {"H": 5, "B": 3}},
        "actual_mix": {"hb_totals": {"H": 5, "B": 3}},
        "metrics": {
            "score": 0.8667,
            "total_distance": 2,
            "by_persona": {
                "sports_fan": {"words_solved": 6},
                "entertainment_fan": {"words_solved": 7},
                "current_affairs_fan": {"words_solved": 7},
            },
        },
        "rolled_back": False,
        "rollback_note": "",
        "diagnosis": "Slightly too easy.",
        "applied_changes": [
            {"field": "hb_by_topic", "hb_by_topic": {"sports": {"H": 1, "B": 2}}, "reason": "Shift sports to B."},
            {"field": "clue_directness", "clue_directness": "indirect", "reason": "Raise difficulty."},
            {"field": "add_lesson", "text": lesson_text, "reason": "Add specificity."},
        ],
        "rejected_changes": [],
    }]
    md_path = tmp_path / "logs" / "improvement_log.md"
    json_path = tmp_path / "logs" / "improvement_log.json"
    run_mod.write_improvement_logs(
        rounds, json_path=json_path, md_path=md_path, best_version=2, best_score=0.8667, playbooks_dir=pb_dir
    )
    md = md_path.read_text(encoding="utf-8")
    assert "sports: `2H/1B` -> `1H/2B`" in md
    assert "`balanced` -> `indirect`" in md
    assert "lessons `3` -> `4`" in md
    assert lesson_text in md
