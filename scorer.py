"""External scorer for crossword plays (runs completely outside the player)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import config
import llm
import news
import player


@dataclass
class PersonaScorer:
    """Scores one persona's attempts strictly outside the player."""

    persona: str
    give_up_after: int
    answers_by_id: dict[str, str]
    attempts: list[dict[str, str]] = field(default_factory=list)
    miss_streak: int = 0
    gave_up: bool = False
    words_solved: int = 0
    correct_by_id: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def from_puzzle(
        cls,
        puzzle_dict: dict[str, Any],
        persona_spec: config.PersonaSpec,
    ) -> PersonaScorer:
        answers = {
            str(w["id"]).upper(): str(w["answer"]).strip().upper()
            for w in puzzle_dict["words"]
        }
        return cls(
            persona=persona_spec.name,
            give_up_after=persona_spec.give_up_after,
            answers_by_id=answers,
        )

    def record_attempt(self, word_id: str, guess: str) -> bool:
        """Record one attempt if the persona has not given up. Returns True if correct."""
        if self.gave_up:
            return False

        wid = str(word_id).strip().upper()
        clean_guess = str(guess or "").strip().upper()
        self.attempts.append({"word": wid, "guess": clean_guess})

        expected = self.answers_by_id.get(wid)
        is_correct = bool(clean_guess) and expected is not None and clean_guess == expected
        self.correct_by_id[wid] = is_correct

        if is_correct:
            self.words_solved += 1
            self.miss_streak = 0
        else:
            self.miss_streak += 1
            if self.miss_streak >= self.give_up_after:
                self.gave_up = True
        return is_correct

    def to_play_dict(self) -> dict[str, Any]:
        """Return exact Section 2 `plays` entry format."""
        return {
            "persona": self.persona,
            "attempts": [dict(a) for a in self.attempts],
            "gave_up": self.gave_up,
            "words_solved": self.words_solved,
        }


def run_persona_play(
    puzzle_dict: dict[str, Any],
    daily_news: news.DailyNews,
    persona_spec: config.PersonaSpec,
    llm_client: llm.LLMClient,
    *,
    repeat: int = 0,
) -> dict[str, Any]:
    """Run one persona on a puzzle, keeping answers strictly inside PersonaScorer."""
    view = player.build_player_view(puzzle_dict, daily_news, persona_spec)
    scorer = PersonaScorer.from_puzzle(puzzle_dict, persona_spec)

    while not scorer.gave_up and view.untried_clues():
        attempt = player.take_turn(view, llm_client, repeat=repeat)
        # Player updates only its own pattern board from length+pattern fit (never told right/wrong)
        view.apply_guess(attempt["word"], attempt["guess"])
        # Scorer grades externally
        scorer.record_attempt(attempt["word"], attempt["guess"])

    return scorer.to_play_dict()


def play_all_personas(
    puzzle_dict: dict[str, Any],
    daily_news: news.DailyNews,
    llm_client: llm.LLMClient,
    *,
    repeat: int = 0,
    hash_log_path: Any | None = None,
    round_label: str = "play",
    verify_hash: bool = True,
) -> list[dict[str, Any]]:
    """Run all 3 personas on the same puzzle after verifying fixed player spec hash."""
    if verify_hash:
        player.verify_and_log_player_hash(hash_log_path, round_label=round_label)
    return [
        run_persona_play(puzzle_dict, daily_news, spec, llm_client, repeat=repeat)
        for spec in config.PERSONAS
    ]
