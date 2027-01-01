"""Unit tests for Step 2: grid.py (connectivity, numbering, no accidental runs, validation)."""

from __future__ import annotations

import grid as grid_mod


def _cand(
    answer: str,
    topic: str = "sports",
    hb: str = "H",
    score: float = 1.0,
) -> grid_mod.CandidateWord:
    return grid_mod.CandidateWord(
        answer=answer,
        clue=f"Clue for {answer}",
        topic=topic,
        hb_label=hb,
        source={
            "title": f"Story about {answer}",
            "url": f"https://www.theguardian.com/test/{answer.lower()}",
            "published_date": "2026-12-22",
        },
        quality_score=score,
    )


def _sample_pool() -> list[grid_mod.CandidateWord]:
    return [
        # sports
        _cand("ARSENAL", "sports", "H"),
        _cand("STRIKER", "sports", "H"),
        _cand("WICKET", "sports", "B"),
        _cand("STADIUM", "sports", "B"),
        _cand("DERBY", "sports", "H"),
        _cand("CAPTAIN", "sports", "B"),
        _cand("LEAGUE", "sports", "H"),
        # entertainment
        _cand("TRAILER", "entertainment", "H"),
        _cand("CINEMA", "entertainment", "H"),
        _cand("CONCERT", "entertainment", "B"),
        _cand("ALBUM", "entertainment", "H"),
        _cand("ACTOR", "entertainment", "B"),
        _cand("SEQUEL", "entertainment", "B"),
        _cand("DRAMA", "entertainment", "H"),
        # current_affairs
        _cand("TARIFF", "current_affairs", "H"),
        _cand("SENATE", "current_affairs", "H"),
        _cand("BUDGET", "current_affairs", "B"),
        _cand("SUMMIT", "current_affairs", "B"),
        _cand("MARKET", "current_affairs", "H"),
        _cand("CHIPSET", "current_affairs", "B"),
        _cand("REFORM", "current_affairs", "H"),
    ]


def test_build_grid_valid_connected_no_accidental_runs():
    sol = grid_mod.build_grid(_sample_pool())
    assert sol is not None
    assert len(sol.grid) == 9
    assert all(len(row) == 9 for row in sol.grid)
    assert len(sol.words) == 8
    assert sol.intersections >= 7  # 8 connected words need at least 7 intersections

    errors = grid_mod.validate_grid(sol.grid, sol.words)
    assert errors == []

    # Verify JSON shape matches Section 2 output format
    puzzle = sol.to_puzzle_dict(puzzle_id="test-1", news_date="2026-12-22")
    assert set(puzzle.keys()) == {"puzzle_id", "news_date", "grid", "words", "plays"}
    assert len(puzzle["words"]) == 8
    for w in puzzle["words"]:
        assert set(w.keys()) == {"id", "direction", "row", "col", "answer", "clue", "topic", "source"}
        assert set(w["source"].keys()) == {"title", "url", "published_date"}
        assert 1 <= w["row"] <= 9
        assert 1 <= w["col"] <= 9
        assert w["direction"] in {"across", "down"}
        assert w["id"][-1] in {"A", "D"}


def test_build_grid_honors_target_mix():
    target = grid_mod.TargetMix(
        topic_counts={"sports": 3, "entertainment": 2, "current_affairs": 3},
        hb_by_topic={
            "sports": {"H": 2, "B": 1},
            "entertainment": {"H": 1, "B": 1},
            "current_affairs": {"H": 2, "B": 1},
        },
    )
    sol = grid_mod.build_grid(_sample_pool(), target_mix=target)
    assert sol is not None
    assert grid_mod.validate_grid(sol.grid, sol.words) == []
    assert sol.topic_counts() == {"sports": 3, "entertainment": 2, "current_affairs": 3}
    assert sol.hb_counts() == {"H": 5, "B": 3}
    assert sol.mix_penalty == 0.0
    assert sol.relaxed_mix is False


def test_build_grid_relaxes_mix_when_strict_impossible():
    # Pool has only sports words, target asks for entertainment & current_affairs
    pool = [
        _cand("ARSENAL", "sports", "H"),
        _cand("STRIKER", "sports", "H"),
        _cand("WICKET", "sports", "H"),
        _cand("STADIUM", "sports", "H"),
        _cand("CAPTAIN", "sports", "H"),
        _cand("LEAGUE", "sports", "H"),
        _cand("REFEREE", "sports", "H"),
        _cand("INNINGS", "sports", "H"),
        _cand("PENALTY", "sports", "H"),
        _cand("BOWLER", "sports", "H"),
    ]
    target = grid_mod.TargetMix(
        topic_counts={"sports": 2, "entertainment": 3, "current_affairs": 3},
    )
    sol = grid_mod.build_grid(pool, target_mix=target)
    assert sol is not None
    assert sol.relaxed_mix is True
    assert grid_mod.validate_grid(sol.grid, sol.words) == []


def test_build_grid_returns_none_when_no_intersections_possible():
    # Disjoint letter sets cannot form a connected grid
    pool = [
        _cand("AAA", "sports", "H"),
        _cand("BBB", "sports", "H"),
        _cand("CCC", "sports", "H"),
        _cand("DDD", "sports", "H"),
        _cand("EEE", "sports", "H"),
        _cand("FFF", "sports", "H"),
        _cand("GGG", "sports", "H"),
        _cand("HHH", "sports", "H"),
    ]
    assert grid_mod.build_grid(pool) is None


def test_validate_grid_catches_accidental_run_disconnect_and_bad_numbering():
    sol = grid_mod.build_grid(_sample_pool())
    assert sol is not None

    # 1. Bad clue ID numbering
    bad_words = list(sol.words)
    w0 = bad_words[0]
    bad_words[0] = grid_mod.PlacedWord(
        id="99A",
        direction=w0.direction,
        row=w0.row,
        col=w0.col,
        answer=w0.answer,
        clue=w0.clue,
        topic=w0.topic,
        hb_label=w0.hb_label,
        source=w0.source,
    )
    errs = grid_mod.validate_grid(sol.grid, bad_words)
    assert any("expected" in e and "99A" in e for e in errs)

    # 2. Disconnected / accidental run synthetic grid
    g = [
        "CAT######",
        "###DOG###",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    words = [
        {"id": "1A", "direction": "across", "row": 1, "col": 1, "answer": "CAT"},
        {"id": "2A", "direction": "across", "row": 2, "col": 4, "answer": "DOG"},
    ]
    errs2 = grid_mod.validate_grid(g, words, word_count=2)
    assert any("disconnected" in e for e in errs2)

    # Accidental two-letter vertical run (C above D)
    g2 = [
        "CAT######",
        "DOG######",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    words2 = [
        {"id": "1A", "direction": "across", "row": 1, "col": 1, "answer": "CAT"},
        {"id": "2A", "direction": "across", "row": 2, "col": 1, "answer": "DOG"},
    ]
    errs3 = grid_mod.validate_grid(g2, words2, word_count=2)
    assert any("Vertical run mismatch" in e for e in errs3)


def test_standard_crossword_numbering_shared_start_cell():
    # Word 1 across and word 1 down share cell (1,1) -> both get number 1 (1A, 1D)
    g = [
        "STAR#####",
        "H########",
        "O########",
        "W########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    words = [
        {"id": "1A", "direction": "across", "row": 1, "col": 1, "answer": "STAR"},
        {"id": "1D", "direction": "down", "row": 1, "col": 1, "answer": "SHOW"},
    ]
    assert grid_mod.validate_grid(g, words, word_count=2) == []


def test_build_grid_filters_invalid_and_duplicate_candidates():
    pool = _sample_pool() + [
        _cand("AB", "sports", "H"),  # too short
        _cand("ABCDEFGHIJ", "sports", "H"),  # too long
        _cand("BAD-WORD", "sports", "H"),  # non A-Z
        _cand("ARSENAL", "sports", "B", score=5.0),  # duplicate answer, higher quality
    ]
    sol = grid_mod.build_grid(pool)
    assert sol is not None
    answers = [w.answer for w in sol.words]
    assert len(answers) == len(set(answers)) == 8
    assert grid_mod.validate_grid(sol.grid, sol.words) == []


def test_build_grid_enforces_min_per_topic():
    # Only 1 current_affairs word -> impossible when min_per_topic requires 2 per main topic
    pool = [c for c in _sample_pool() if c.topic != "current_affairs"] + [
        _cand("SENATE", "current_affairs", "H"),
    ]
    req = {"sports": 2, "entertainment": 2, "current_affairs": 2}
    assert grid_mod.build_grid(pool, min_per_topic=req) is None

    # Full pool has >=2 of each -> succeeds and honors min_per_topic even when relaxed
    target = grid_mod.TargetMix(
        topic_counts={"sports": 6, "entertainment": 1, "current_affairs": 1},
    )
    sol = grid_mod.build_grid(_sample_pool(), target_mix=target, min_per_topic=req)
    assert sol is not None
    counts = sol.topic_counts()
    for t, m in req.items():
        assert counts.get(t, 0) >= m
