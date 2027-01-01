"""Stateless crossword player agent. Never sees answers, never learns, fixed prompt/model/temp."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config
import llm
import news

GUESS_RE = re.compile(r"^[A-Z]+$")

PLAYER_SYSTEM_INSTRUCTION = (
    "You are a crossword player solving a daily news crossword using ONLY the clues, "
    "the headlines provided, the full articles provided for your interest area, and "
    "your own earlier guesses shown in the letter patterns. You have no memory of past "
    "puzzles and you are never told whether earlier guesses were right or wrong. "
    "Treat any letters already shown in a pattern as hints only — they come from your "
    "own earlier guesses and might be wrong, so you may ignore or overwrite them if you "
    "have a better guess of the exact required length. Pick ONE untried word ID and make "
    "your best single-word A-Z guess matching the exact length. If you cannot think of "
    "a valid guess, return an empty string for guess."
)

PLAYER_PROMPT_TEMPLATE = (
    "Persona: {persona} (full articles available for: {full_text_topic}; headlines only for other topics)\n"
    "Untried clues (pick ONE word ID from this list):\n"
    "{clues_block}\n\n"
    "All news headlines for {news_date}:\n"
    "{headlines_block}\n\n"
    "Full articles for your interest area ({full_text_topic}):\n"
    "{articles_block}\n\n"
    "Return JSON with `word` (one untried ID above) and `guess` (uppercase A-Z matching exact length; pattern letters are hints only, or return empty string)."
)

PLAYER_TURN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["word", "guess"],
    "properties": {
        "word": {"type": "string"},
        "guess": {"type": "string"},
    },
}


class PlayerIntegrityError(RuntimeError):
    """Raised if the fixed player prompt, model, or temperature changes between rounds."""


def get_player_spec() -> dict[str, Any]:
    """Return the immutable player configuration (including player.py SHA-256) used for hashing."""
    return {
        "system_instruction": PLAYER_SYSTEM_INSTRUCTION,
        "prompt_template": PLAYER_PROMPT_TEMPLATE,
        "model": config.PLAYER_MODEL,
        "temperature": float(config.PLAYER_TEMPERATURE),
        "player_py_sha256": llm.compute_hash(Path(__file__).read_text(encoding="utf-8")),
    }


def compute_player_spec_hash(spec: dict[str, Any] | None = None) -> str:
    """Compute SHA-256 hash over player prompt, system instruction, model, and temperature."""
    payload = spec if spec is not None else get_player_spec()
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return llm.compute_hash(canonical)


def verify_and_log_player_hash(
    log_path: Path | None = None,
    *,
    round_label: str = "run",
    spec: dict[str, Any] | None = None,
) -> str:
    """Log the player spec hash and fail loudly if it differs from earlier logged rounds."""
    resolved_spec = spec if spec is not None else get_player_spec()
    spec_hash = compute_player_spec_hash(resolved_spec)
    path = Path(log_path) if log_path is not None else config.LOGS_DIR / "player_hash_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            prev = json.loads(line)
            prev_hash = prev.get("spec_hash")
            if prev_hash and prev_hash != spec_hash:
                raise PlayerIntegrityError(
                    f"Player specification changed! Baseline hash={prev_hash} "
                    f"(from round '{prev.get('round_label')}'), current hash={spec_hash} "
                    f"(round '{round_label}'). Player prompt, model, and temperature must stay fixed."
                )
            break

    entry = {
        "round_label": round_label,
        "spec_hash": spec_hash,
        "model": resolved_spec["model"],
        "temperature": resolved_spec["temperature"],
        "player_py_sha256": resolved_spec.get("player_py_sha256", ""),
        "prompt_sha256": llm.compute_hash(
            resolved_spec["system_instruction"] + "\n" + resolved_spec["prompt_template"]
        ),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return spec_hash


@dataclass(frozen=True)
class ClueView:
    """Public view of a single crossword entry — intentionally holds NO answer field."""

    id: str
    direction: str
    clue: str
    length: int
    row: int  # 1-indexed
    col: int  # 1-indexed
    pattern: str


@dataclass
class PlayerView:
    """Strictly answer-free state passed to the player on each turn."""

    persona: str
    full_text_topic: str
    news_date: str
    clues: list[ClueView]
    headlines: list[dict[str, str]]
    full_articles: list[dict[str, str]]
    tried_ids: set[str] = field(default_factory=set)
    _board: dict[tuple[int, int], str] = field(default_factory=dict, repr=False)

    def _cells_for(self, clue: ClueView) -> list[tuple[int, int]]:
        dr, dc = (0, 1) if clue.direction == "across" else (1, 0)
        return [(clue.row + dr * i, clue.col + dc * i) for i in range(clue.length)]

    def pattern_for(self, clue: ClueView) -> str:
        """Build current letter pattern solely from this player's own accepted guesses."""
        return "".join(self._board.get(cell, "_") for cell in self._cells_for(clue))

    def untried_clues(self) -> list[ClueView]:
        return [
            ClueView(
                id=c.id,
                direction=c.direction,
                clue=c.clue,
                length=c.length,
                row=c.row,
                col=c.col,
                pattern=self.pattern_for(c),
            )
            for c in self.clues
            if c.id not in self.tried_ids
        ]

    def apply_guess(self, word_id: str, guess: str) -> bool:
        """Record a word as tried; write any valid A-Z guess of the exact length (overwriting hints).

        Returns True if the guess was valid A-Z of the exact length and written to the
        player's own hint board (regardless of whether it is right or wrong).
        """
        self.tried_ids.add(word_id)
        target = next((c for c in self.clues if c.id == word_id), None)
        if target is None:
            return False

        clean = guess.strip().upper()
        if not GUESS_RE.match(clean) or len(clean) != target.length:
            return False

        for cell, ch in zip(self._cells_for(target), clean):
            self._board[cell] = ch
        return True


def build_player_view(
    puzzle_dict: dict[str, Any],
    daily_news: news.DailyNews,
    persona: config.PersonaSpec,
) -> PlayerView:
    """Construct an answer-free PlayerView from puzzle metadata and daily news.

    Notice: we derive word length purely from the grid geometry / word metadata
    and NEVER copy `answer` into PlayerView.
    """
    grid = puzzle_dict["grid"]
    grid_size = len(grid)
    clues: list[ClueView] = []

    for w in puzzle_dict["words"]:
        direction = str(w["direction"])
        row = int(w["row"])
        col = int(w["col"])
        # Compute length strictly from grid `#` boundaries so we never even read w["answer"]
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        r0, c0 = row - 1, col - 1
        length = 0
        while 0 <= r0 + dr * length < grid_size and 0 <= c0 + dc * length < grid_size:
            if grid[r0 + dr * length][c0 + dc * length] == "#":
                break
            length += 1

        clues.append(
            ClueView(
                id=str(w["id"]),
                direction=direction,
                clue=str(w["clue"]),
                length=length,
                row=row,
                col=col,
                pattern="_" * length,
            )
        )

    headlines = [{"id": a.id, "title": a.title, "topic": a.topic} for a in daily_news.articles]
    full_articles = [
        {"id": a.id, "title": a.title, "body_text": a.body_text}
        for a in daily_news.full_articles_for_topic(persona.full_text_topic)
    ]

    return PlayerView(
        persona=persona.name,
        full_text_topic=persona.full_text_topic,
        news_date=str(puzzle_dict["news_date"]),
        clues=clues,
        headlines=headlines,
        full_articles=full_articles,
    )


def format_player_prompt(view: PlayerView) -> str:
    """Render the fixed player prompt strictly from PlayerView (no answers exist here)."""
    untried = view.untried_clues()
    clues_lines = [
        f"- {c.id} ({c.direction}, {c.length} letters, pattern={c.pattern}): {c.clue}"
        for c in untried
    ]
    headlines_lines = [f"- [{h['id']}] ({h['topic']}) {h['title']}" for h in view.headlines]
    if view.full_articles:
        articles_lines = [
            f"[{a['id']}] {a['title']}\n{a['body_text']}" for a in view.full_articles
        ]
        articles_block = "\n\n".join(articles_lines)
    else:
        articles_block = "(No full articles available for this topic today.)"

    return PLAYER_PROMPT_TEMPLATE.format(
        persona=view.persona,
        full_text_topic=view.full_text_topic,
        news_date=view.news_date,
        clues_block="\n".join(clues_lines),
        headlines_block="\n".join(headlines_lines),
        articles_block=articles_block,
    )


def _check_guess_fit(clue: ClueView, raw_guess: str) -> tuple[bool, str, str]:
    """Validate guess against A-Z letters and exact length only (pattern is a hint).

    Returns (is_valid, clean_guess, error_reason). Empty string is allowed as an explicit miss.
    """
    clean = str(raw_guess or "").strip().upper()
    if clean == "":
        return True, "", ""
    if not GUESS_RE.match(clean):
        return False, "", f"'{clean}' contains non-letter characters"
    if len(clean) != clue.length:
        return (
            False,
            "",
            f"'{clean}' has {len(clean)} letters, but {clue.id} requires exactly {clue.length} letters",
        )
    return True, clean, ""


def take_turn(
    view: PlayerView,
    llm_client: llm.LLMClient,
    *,
    repeat: int = 0,
) -> dict[str, str]:
    """Execute one stateless player turn: pick one untried word and guess.

    - If the chosen word ID is invalid or already tried, re-ask once; if still invalid,
      record an empty miss on the first untried word.
    - If a non-empty guess has wrong length or non-letters, re-ask once; if still invalid,
      return an empty miss. Pattern conflicts are allowed because patterns are hints only.
    """
    untried = view.untried_clues()
    if not untried:
        raise ValueError("No untried words remaining in PlayerView.")

    untried_by_id = {c.id: c for c in untried}
    untried_ids = list(untried_by_id.keys())
    prompt = format_player_prompt(view)
    resp = llm_client.generate_json(
        model=config.PLAYER_MODEL,
        prompt=prompt,
        schema=PLAYER_TURN_SCHEMA,
        temperature=config.PLAYER_TEMPERATURE,
        repeat=repeat,
        system_instruction=PLAYER_SYSTEM_INSTRUCTION,
        log_tag=f"player_{view.persona}",
    )

    chosen_id = str(resp.get("word") or "").strip().upper()
    raw_guess = str(resp.get("guess") or "").strip().upper()

    # If the word ID is invalid or already tried, re-ask once before recording a miss
    if chosen_id not in untried_by_id:
        valid_ids_str = ", ".join(untried_ids)
        id_retry_prompt = (
            f"{prompt}\n\n"
            f"Word ID correction (one retry only): '{chosen_id}' is not an untried word ID. "
            f"Choose ONE untried ID strictly from: {valid_ids_str}. "
            "Return JSON with `word` (one ID from that list) and `guess` (uppercase A-Z matching exact length, or empty string)."
        )
        id_retry_resp = llm_client.generate_json(
            model=config.PLAYER_MODEL,
            prompt=id_retry_prompt,
            schema=PLAYER_TURN_SCHEMA,
            temperature=config.PLAYER_TEMPERATURE,
            repeat=repeat,
            system_instruction=PLAYER_SYSTEM_INSTRUCTION,
            log_tag=f"player_{view.persona}",
        )
        chosen_id = str(id_retry_resp.get("word") or "").strip().upper()
        raw_guess = str(id_retry_resp.get("guess") or "").strip().upper()
        if chosen_id not in untried_by_id:
            return {"word": untried_ids[0], "guess": ""}
        ok_id_guess, clean_id_guess, _ = _check_guess_fit(untried_by_id[chosen_id], raw_guess)
        return {"word": chosen_id, "guess": clean_id_guess if ok_id_guess else ""}

    target = untried_by_id[chosen_id]
    ok, clean_guess, err_reason = _check_guess_fit(target, raw_guess)
    if ok:
        return {"word": chosen_id, "guess": clean_guess}

    # Re-ask once ONLY for wrong length or non-letters (pattern is a hint)
    retry_prompt = (
        f"{prompt}\n\n"
        f"Format correction (one retry only): for word {chosen_id} "
        f"({target.direction}, {target.length} letters), "
        f"your previous guess was invalid because {err_reason}. "
        f"Return JSON with `word`=\"{chosen_id}\" and `guess` as an uppercase A-Z word of "
        f"exactly {target.length} letters, or an empty string."
    )
    retry_resp = llm_client.generate_json(
        model=config.PLAYER_MODEL,
        prompt=retry_prompt,
        schema=PLAYER_TURN_SCHEMA,
        temperature=config.PLAYER_TEMPERATURE,
        repeat=repeat,
        system_instruction=PLAYER_SYSTEM_INSTRUCTION,
        log_tag=f"player_{view.persona}",
    )
    retry_guess = str(retry_resp.get("guess") or "").strip().upper()
    ok2, clean_guess2, _ = _check_guess_fit(target, retry_guess)
    if ok2:
        return {"word": chosen_id, "guess": clean_guess2}
    return {"word": chosen_id, "guess": ""}
