"""Unit tests for Step 6: evaluate.py and final.py (no live API calls)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import evaluate
import final
import grid as grid_mod
import learner
import news
from tests.test_step2 import _sample_pool


def _fake_daily_news(date_str: str) -> news.DailyNews:
    return news.DailyNews(
        news_date=date_str,
        articles=[
            news.Article(f"A{i:02d}", f"Title {i}", f"https://g.com/{i}", date_str, "football", "sports", f"Body {i} text.")
            for i in range(1, 10)
        ],
    )


def _make_real_created(puzzle_id: str, news_date: str, solved_counts: tuple[int, int, int]):
    sol = grid_mod.build_grid(_sample_pool())
    assert sol is not None
    # Rewrite source published_date to match news_date
    p_dict = sol.to_puzzle_dict(puzzle_id=puzzle_id, news_date=news_date, plays=[])
    for w in p_dict["words"]:
        w["source"]["published_date"] = news_date
    names = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    plays = []
    for name, s_count in zip(names, solved_counts):
        atts = [
            {"word": w["id"], "guess": w["answer"] if i < s_count else "WRONG"}
            for i, w in enumerate(p_dict["words"])
        ]
        plays.append({"persona": name, "attempts": atts, "gave_up": False, "words_solved": s_count})

    word_meta = {w.id: {"hb_label": w.hb_label} for w in sol.words}

    class _Created:
        pass

    c = _Created()
    c.puzzle_dict = p_dict
    c.word_meta = word_meta
    c._plays = plays
    return c


class _DummyClient:
    def get_stats(self) -> dict[str, int]:
        return {"live_calls": 0}


def test_evaluate_reports_improvement_and_no_improvement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pb_first = learner.initial_playbook()
    pb_final = dict(pb_first, version=4, clue_directness="direct")
    first_path = tmp_path / "v001.json"
    final_path = tmp_path / "best.json"
    learner.save_playbook(pb_first, first_path)
    learner.save_playbook(pb_final, final_path)

    # Case 1: NO improvement (both playbooks solve (5, 5, 5))
    def fake_create_same(dn, client, *, puzzle_id, playbook, repeat=0):
        return _make_real_created(puzzle_id, dn.news_date, (5, 5, 5))

    def fake_plays(p_dict, dn, client, **kwargs):
        # Return matching scripted plays
        return [
            {
                "persona": name,
                "attempts": [{"word": w["id"], "guess": w["answer"] if i < 5 else "WRONG"} for i, w in enumerate(p_dict["words"])],
                "gave_up": False,
                "words_solved": 5,
            }
            for name in ("sports_fan", "entertainment_fan", "current_affairs_fan")
        ]

    monkeypatch.setattr(evaluate.creator, "create_puzzle", fake_create_same)
    monkeypatch.setattr(evaluate.scorer, "play_all_personas", fake_plays)

    res_same = evaluate.run_evaluation(
        dates=("2026-12-28", "2026-12-29"),
        repeats=2,
        first_playbook_path=first_path,
        final_playbook_path=final_path,
        llm_client=_DummyClient(),
        news_fetcher=_fake_daily_news,
        logs_dir=tmp_path / "logs1",
        puzzles_dir=tmp_path / "puzzles1",
        today=date(2026, 12, 31),
    )
    assert res_same["outcome"] == "no reliable improvement"
    assert res_same["delta"]["avg_score"] == 0.0
    assert res_same["delta"]["in_band_share"] == 0.0
    assert res_same["summary"]["first"]["num_puzzles"] == 4
    assert res_same["summary"]["final"]["num_puzzles"] == 4
    assert (tmp_path / "logs1" / "evaluation_results.md").exists()

    # Case 2: Clear improvement (first solves (3, 3, 3), final solves (5, 6, 5))
    current_ver = [1]

    def fake_create_imp(dn, client, *, puzzle_id, playbook, repeat=0):
        current_ver[0] = playbook["version"]
        return _make_real_created(puzzle_id, dn.news_date, (5, 6, 5) if playbook["version"] == 4 else (3, 3, 3))

    def fake_plays_imp(p_dict, dn, client, **kwargs):
        targets = (5, 6, 5) if current_ver[0] == 4 else (3, 3, 3)
        return [
            {
                "persona": name,
                "attempts": [{"word": w["id"], "guess": w["answer"] if i < sc else "WRONG"} for i, w in enumerate(p_dict["words"])],
                "gave_up": False,
                "words_solved": sc,
            }
            for name, sc in zip(("sports_fan", "entertainment_fan", "current_affairs_fan"), targets)
        ]

    monkeypatch.setattr(evaluate.creator, "create_puzzle", fake_create_imp)
    monkeypatch.setattr(evaluate.scorer, "play_all_personas", fake_plays_imp)

    res_imp = evaluate.run_evaluation(
        dates=("2026-12-28", "2026-12-29"),
        repeats=2,
        first_playbook_path=first_path,
        final_playbook_path=final_path,
        llm_client=_DummyClient(),
        news_fetcher=_fake_daily_news,
        logs_dir=tmp_path / "logs2",
        puzzles_dir=tmp_path / "puzzles2",
        today=date(2026, 12, 31),
    )
    assert res_imp["outcome"] == "improved"
    assert res_imp["delta"]["avg_score"] > 0
    assert res_imp["summary"]["first"]["in_band_share"] == 0.0
    assert res_imp["summary"]["final"]["in_band_share"] == 1.0


def test_evaluate_outcome_requires_higher_on_target_share():
    assert evaluate.classify_outcome(delta_score=0.0222, delta_share=0.0) == "no reliable improvement"
    assert evaluate.classify_outcome(delta_score=0.05, delta_share=-0.05) == "no reliable improvement"
    assert evaluate.classify_outcome(delta_score=-0.01, delta_share=0.05) == "improved"
    assert evaluate.classify_outcome(delta_score=0.0, delta_share=0.0) == "no reliable improvement"
    assert evaluate.classify_outcome(delta_score=-0.05, delta_share=0.0) == "no reliable improvement"


def test_final_rejects_future_date(tmp_path: Path):
    pb_path = tmp_path / "best.json"
    learner.save_playbook(learner.initial_playbook(), pb_path)
    with pytest.raises(ValueError, match="future"):
        final.generate_final_puzzles(
            dates=("2026-12-31", "2027-01-01", "2027-01-02"),
            playbook_path=pb_path,
            llm_client=_DummyClient(),
            news_fetcher=_fake_daily_news,
            puzzles_dir=tmp_path / "puzzles",
            logs_dir=tmp_path / "logs",
            today=date(2026, 12, 31),
        )


def test_final_writes_three_valid_puzzles_and_runs_checker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pb_path = tmp_path / "best.json"
    learner.save_playbook(learner.initial_playbook(), pb_path)

    # Create a tiny fake check_puzzle.py to verify subprocess integration
    fake_checker = tmp_path / "check_puzzle.py"
    fake_checker.write_text(
        "import json, sys\n"
        "p = json.load(open(sys.argv[1]))\n"
        "assert len(p['words']) == 8 and len(p['grid']) == 9\n"
        "print('OK', p['puzzle_id'])\n",
        encoding="utf-8",
    )

    def fake_create(dn, client, *, puzzle_id, playbook, repeat=0):
        return _make_real_created(puzzle_id, dn.news_date, (5, 5, 6))

    def fake_plays(p_dict, dn, client, **kwargs):
        return [
            {
                "persona": name,
                "attempts": [{"word": w["id"], "guess": w["answer"] if i < sc else "WRONG"} for i, w in enumerate(p_dict["words"])],
                "gave_up": False,
                "words_solved": sc,
            }
            for name, sc in zip(("sports_fan", "entertainment_fan", "current_affairs_fan"), (5, 5, 6))
        ]

    monkeypatch.setattr(final.creator, "create_puzzle", fake_create)
    monkeypatch.setattr(final.scorer, "play_all_personas", fake_plays)

    summary = final.generate_final_puzzles(
        dates=("2026-12-31", "2027-01-01", "2027-01-02"),
        playbook_path=pb_path,
        llm_client=_DummyClient(),
        news_fetcher=_fake_daily_news,
        puzzles_dir=tmp_path / "puzzles",
        logs_dir=tmp_path / "logs",
        checker_path=fake_checker,
        today=date(2027, 1, 3),
    )

    assert len(summary["puzzles"]) == 3
    for i, item in enumerate(summary["puzzles"], start=1):
        p_path = tmp_path / "puzzles" / f"final-{i}.json"
        assert p_path.exists()
        assert item["internal_validation_ok"] is True
        assert item["external_checker"]["ran"] is True
        assert item["external_checker"]["ok"] is True
        assert f"OK final-{i}" in item["external_checker"]["output"]


def test_real_check_puzzle_passes_sample_and_generated_puzzle(tmp_path: Path):
    import config
    import grid as grid_mod
    import scorer

    # 1. Provided sample_puzzle.json passes both check_puzzle.py and our grid.validate_grid()
    sample_path = config.BASE_DIR / "sample_puzzle.json"
    checker_path = config.BASE_DIR / "check_puzzle.py"
    assert sample_path.exists() and checker_path.exists()
    sample_data = json.loads(sample_path.read_text(encoding="utf-8"))
    assert grid_mod.validate_grid(sample_data["grid"], sample_data["words"]) == []
    res_sample = final.run_external_checker(sample_path, checker_path=checker_path)
    assert res_sample["ran"] is True and res_sample["ok"] is True, res_sample["output"]

    # 2. A puzzle generated by our grid.build_grid() + scorer.PersonaScorer passes check_puzzle.py
    sol = grid_mod.build_grid(_sample_pool())
    assert sol is not None
    # Use clean clues guaranteed not to contain answers
    clean_words = []
    for idx, w in enumerate(sol.words, start=1):
        wd = w.to_puzzle_dict()
        wd["clue"] = f"News clue number {idx}"
        clean_words.append(wd)
    puzzle_dict = {
        "puzzle_id": "compat-1",
        "news_date": "2026-12-22",
        "grid": list(sol.grid),
        "words": clean_words,
        "plays": [],
    }
    plays = []
    for spec in config.PERSONAS:
        sc = scorer.PersonaScorer.from_puzzle(puzzle_dict, spec)
        for i, w in enumerate(clean_words):
            sc.record_attempt(w["id"], w["answer"] if i < 5 else "")
        plays.append(sc.to_play_dict())
    puzzle_dict["plays"] = plays

    out = tmp_path / "compat-1.json"
    out.write_text(json.dumps(puzzle_dict, indent=2), encoding="utf-8")
    res_gen = final.run_external_checker(out, checker_path=checker_path)
    assert res_gen["ran"] is True and res_gen["ok"] is True, res_gen["output"]
