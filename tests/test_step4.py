"""Unit tests for Step 4: player.py (no answer leakage, patterns, hash lock) and scorer.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import config
import news
import player
import scorer


def _make_canary_puzzle_and_news() -> tuple[dict[str, Any], news.DailyNews]:
    """Puzzle with distinctive canary answers that do NOT appear in clues or news."""
    # Simple valid connected 8-word 9x9 layout using canary strings
    grid = [
        "QXZVBMN##",
        "J########",
        "K########",
        "W########",
        "F########",
        "P########",
        "H########",
        "Y########",
        "#########",
    ]
    # Use a 2-word minimal geometry puzzle for crisp pattern tests + full 8-word canary test
    puzzle_dict = {
        "puzzle_id": "leak-test",
        "news_date": "2026-12-22",
        "grid": [
            "QXZVB#M##",
            "J#####K##",
            "W#####Y##",
            "F#####P##",
            "#########",
            "#########",
            "#########",
            "#########",
            "#########",
        ],
        "words": [
            {
                "id": "1A", "direction": "across", "row": 1, "col": 1,
                "answer": "QXZVB", "clue": "Clue one across", "topic": "sports",
                "source": {"title": "Sport headline", "url": "https://g.com/1", "published_date": "2026-12-22"},
            },
            {
                "id": "1D", "direction": "down", "row": 1, "col": 1,
                "answer": "QJWF", "clue": "Clue one down", "topic": "entertainment",
                "source": {"title": "Film headline", "url": "https://g.com/2", "published_date": "2026-12-22"},
            },
            {
                "id": "2D", "direction": "down", "row": 1, "col": 7,
                "answer": "MKYP", "clue": "Clue two down", "topic": "current_affairs",
                "source": {"title": "Policy headline", "url": "https://g.com/3", "published_date": "2026-12-22"},
            },
        ],
        "plays": [],
    }
    dn = news.DailyNews(
        news_date="2026-12-22",
        articles=[
            news.Article("A01", "Sports headline alpha", "https://g.com/1", "2026-12-22", "football", "sports", "Full sports body text alpha beta gamma."),
            news.Article("A02", "Entertainment headline beta", "https://g.com/2", "2026-12-22", "film", "entertainment", "Full entertainment body text delta epsilon."),
            news.Article("A03", "Current affairs headline gamma", "https://g.com/3", "2026-12-22", "politics", "current_affairs", "Full politics body text zeta eta theta."),
        ],
    )
    return puzzle_dict, dn


class CapturingFakeLLM:
    def __init__(self, script: list[dict[str, str]]):
        self.script = list(script)
        self.captured: list[dict[str, Any]] = []

    def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        schema: dict[str, Any],
        temperature: float = 0.0,
        repeat: int = 0,
        system_instruction: str | None = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        self.captured.append(
            {
                "model": model,
                "prompt": prompt,
                "system_instruction": system_instruction or "",
                "temperature": temperature,
            }
        )
        return self.script.pop(0) if self.script else {"word": "", "guess": ""}


def test_player_zero_answer_leakage_and_topic_scoping():
    puzzle_dict, dn = _make_canary_puzzle_and_news()
    canary_answers = [w["answer"] for w in puzzle_dict["words"]]

    fake = CapturingFakeLLM(
        [
            {"word": "1A", "guess": "APPLE"},  # wrong guess, fits 5 letters
            {"word": "1D", "guess": "AREA"},   # fits 4 letters AND starts with 'A' from player's OWN wrong guess!
            {"word": "2D", "guess": "ZZZZ"},   # wrong guess
        ]
    )
    spec = config.PERSONAS[0]  # sports_fan (reads full sports only, give_up_after=3)
    play = scorer.run_persona_play(puzzle_dict, dn, spec, fake)

    assert len(fake.captured) == 3
    for cap in fake.captured:
        combined = cap["system_instruction"] + "\n" + cap["prompt"]
        for ans in canary_answers:
            assert ans not in combined, f"LEAKED answer {ans} into player prompt!"
        # Sports fan gets FULL sports body, NOT entertainment or politics bodies
        assert "Full sports body text alpha beta gamma." in cap["prompt"]
        assert "Full entertainment body text delta epsilon." not in cap["prompt"]
        assert "Full politics body text zeta eta theta." not in cap["prompt"]
        # But gets ALL headlines
        assert "Sports headline alpha" in cap["prompt"]
        assert "Entertainment headline beta" in cap["prompt"]
        assert "Current affairs headline gamma" in cap["prompt"]
        # Never told right/wrong or miss streak
        assert "miss streak" not in cap["prompt"].lower()
        assert "incorrect" not in cap["prompt"].lower()
        # Model and temp are fixed
        assert cap["model"] == config.PLAYER_MODEL
        assert cap["temperature"] == config.PLAYER_TEMPERATURE

    # Second prompt pattern for 1D MUST show 'A___' from player's own wrong guess "APPLE", NOT "Q___"!
    assert "1D (down, 4 letters, pattern=A___)" in fake.captured[1]["prompt"]
    assert play["gave_up"] is True
    assert play["words_solved"] == 0
    assert len(play["attempts"]) == 3


def test_player_view_pattern_is_hint_and_allows_overwrite():
    puzzle_dict, dn = _make_canary_puzzle_and_news()
    view = player.build_player_view(puzzle_dict, dn, config.PERSONAS[0])

    # Too short -> does not write to board
    clue_1a = view.clues[0]
    assert view.apply_guess("1A", "AB") is False
    assert view.pattern_for(clue_1a) == "_____"

    # Fits 5 letters -> writes APPLE to board
    view.tried_ids.clear()
    assert view.apply_guess("1A", "APPLE") is True
    p_1d = next(c for c in view.untried_clues() if c.id == "1D")
    assert p_1d.pattern == "A___"

    # Conflicting first letter ('B' != 'A') IS allowed and overwrites hint 'A'
    assert view.apply_guess("1D", "BEAR") is True
    assert view._board[(1, 1)] == "B"


def test_player_invalid_word_id_reasks_once_before_miss():
    puzzle_dict, dn = _make_canary_puzzle_and_news()
    view = player.build_player_view(puzzle_dict, dn, config.PERSONAS[0])

    # 1. Invalid ID then still invalid -> re-asks once, returns empty miss on first untried ID
    fake_bad = CapturingFakeLLM([
        {"word": "99Z", "guess": "HELLO"},
        {"word": "88X", "guess": "WORLD"},
    ])
    turn_bad = player.take_turn(view, fake_bad)
    assert len(fake_bad.captured) == 2
    assert "Word ID correction (one retry only)" in fake_bad.captured[1]["prompt"]
    assert turn_bad == {"word": "1A", "guess": ""}

    # 2. Invalid ID then valid untried ID with exact length -> accepted
    fake_fix = CapturingFakeLLM([
        {"word": "99Z", "guess": "APPLE"},
        {"word": "1A", "guess": "APPLE"},
    ])
    turn_fix = player.take_turn(view, fake_fix)
    assert len(fake_fix.captured) == 2
    assert turn_fix == {"word": "1A", "guess": "APPLE"}


def test_player_pattern_conflict_accepted_without_reask_but_length_and_non_alpha_reask():
    puzzle_dict, dn = _make_canary_puzzle_and_news()
    view = player.build_player_view(puzzle_dict, dn, config.PERSONAS[0])

    # 1. Wrong length ("RIZ" for 5-letter 1A) -> re-asks once -> fixed guess accepted
    fake_len = CapturingFakeLLM([
        {"word": "1A", "guess": "RIZ"},
        {"word": "1A", "guess": "APPLE"},
    ])
    t1 = player.take_turn(view, fake_len)
    assert len(fake_len.captured) == 2
    assert "3 letters" in fake_len.captured[1]["prompt"]
    assert "5 letters" in fake_len.captured[1]["prompt"]
    assert "QXZVB" not in fake_len.captured[1]["prompt"]
    assert t1 == {"word": "1A", "guess": "APPLE"}
    assert view.apply_guess(t1["word"], t1["guess"]) is True

    # 2. Non-letter guess ("AB-CD") -> re-asks once -> still invalid -> empty miss
    fake_alpha = CapturingFakeLLM([
        {"word": "1D", "guess": "AB-C"},
        {"word": "1D", "guess": "1234"},
    ])
    t_alpha = player.take_turn(view, fake_alpha)
    assert len(fake_alpha.captured) == 2
    assert "non-letter" in fake_alpha.captured[1]["prompt"]
    assert t_alpha == {"word": "1D", "guess": ""}

    # 3. Breaks player's own pattern (1D hint is 'A___', guesses 'BEAR') -> NO re-ask, accepted & overwrites!
    fake_conflict = CapturingFakeLLM([
        {"word": "1D", "guess": "BEAR"},
    ])
    t2 = player.take_turn(view, fake_conflict)
    assert len(fake_conflict.captured) == 1
    assert t2 == {"word": "1D", "guess": "BEAR"}
    assert view.apply_guess(t2["word"], t2["guess"]) is True
    assert view._board[(1, 1)] == "B"


def test_player_hash_includes_player_py_sha256_and_fails_on_change(tmp_path: Path):
    import json

    log_path = tmp_path / "player_hash_log.jsonl"
    spec = player.get_player_spec()
    assert len(spec["player_py_sha256"]) == 64

    h1 = player.verify_and_log_player_hash(log_path, round_label="round-1")
    h2 = player.verify_and_log_player_hash(log_path, round_label="round-2")
    assert h1 == h2
    logged = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert logged["player_py_sha256"] == spec["player_py_sha256"]

    tampered_temp = player.get_player_spec()
    tampered_temp["temperature"] = 0.7
    with pytest.raises(player.PlayerIntegrityError, match="changed"):
        player.verify_and_log_player_hash(log_path, round_label="round-3", spec=tampered_temp)

    tampered_code = player.get_player_spec()
    tampered_code["player_py_sha256"] = "0" * 64
    with pytest.raises(player.PlayerIntegrityError, match="changed"):
        player.verify_and_log_player_hash(log_path, round_label="round-4", spec=tampered_code)


def test_scorer_miss_streaks_give_up_limits_and_empty_guess():
    answers = {f"{i}A": f"WORD{i}" for i in range(1, 9)}
    # sports_fan gives up after 3 misses in a row
    s_sports = scorer.PersonaScorer("sports_fan", 3, answers)
    assert s_sports.record_attempt("1A", "WORD1") is True   # solved=1, streak=0
    assert s_sports.record_attempt("2A", "") is False       # empty counts as miss, streak=1
    assert s_sports.record_attempt("3A", "WRONG") is False  # streak=2
    assert s_sports.record_attempt("4A", "WORD4") is True   # solved=2, streak resets to 0!
    assert s_sports.record_attempt("5A", "WRONG") is False  # streak=1
    assert s_sports.record_attempt("6A", "WRONG") is False  # streak=2
    assert s_sports.record_attempt("7A", "WRONG") is False  # streak=3 -> GAVE UP!
    assert s_sports.gave_up is True
    # Attempts after give-up are NOT recorded
    assert s_sports.record_attempt("8A", "WORD8") is False
    assert len(s_sports.attempts) == 7
    assert s_sports.words_solved == 2
    assert s_sports.to_play_dict() == {
        "persona": "sports_fan",
        "attempts": s_sports.attempts,
        "gave_up": True,
        "words_solved": 2,
    }

    # entertainment_fan gives up after 4 misses in a row
    s_ent = scorer.PersonaScorer("entertainment_fan", 4, answers)
    for i in range(1, 4):
        s_ent.record_attempt(f"{i}A", "WRONG")
    assert s_ent.gave_up is False
    s_ent.record_attempt("4A", "WRONG")
    assert s_ent.gave_up is True
    assert len(s_ent.attempts) == 4

    # current_affairs_fan gives up after 6 misses in a row
    s_ca = scorer.PersonaScorer("current_affairs_fan", 6, answers)
    for i in range(1, 6):
        s_ca.record_attempt(f"{i}A", "WRONG")
    assert s_ca.gave_up is False
    s_ca.record_attempt("6A", "WRONG")
    assert s_ca.gave_up is True
    assert len(s_ca.attempts) == 6
