"""Crossword learner agent: analyzes play metrics and safely evolves playbook.json only."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config
import creator
import llm

ALLOWED_DIRECTNESS = ("indirect", "balanced", "direct")
MAX_LESSONS = 8
MAX_LESSON_LEN = 180
MAX_EXAMPLES = 5
MAX_AUTO_EXAMPLES = 3
MAX_EXAMPLE_LEN = 200
MAX_PROPOSED_CHANGES = 2
MIN_WORDS_PER_TOPIC = 2
MAX_TOTAL_DISTANCE = len(config.PERSONAS) * config.TARGET_SOLVED_MIN  # 3 * 5 = 15
DEFAULT_ROLLBACK_MARGIN = 0.08  # ~1.2 distance points; triggers rollback if total distance worsens by >= 2

PLAYBOOK_KEYS = {
    "version",
    "hb_by_topic",
    "clue_directness",
    "lessons",
    "good_examples",
    "bad_examples",
}

ALLOWED_CHANGE_FIELDS = (
    "hb_by_topic",
    "clue_directness",
    "add_lesson",
    "remove_lesson",
    "add_good_example",
    "add_bad_example",
)

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["diagnosis", "lesson", "changes"],
    "properties": {
        "diagnosis": {"type": "string"},
        "lesson": {
            "type": "object",
            "required": ["text", "reason"],
            "properties": {
                "text": {"type": "string"},
                "reason": {"type": "string"},
                "replace_index": {"type": "integer", "minimum": 0, "maximum": 7},
            },
        },
        "changes": {
            "type": "array",
            "minItems": 0,
            "maxItems": 2,
            "items": {
                "type": "object",
                "required": ["field", "reason"],
                "properties": {
                    "field": {"type": "string", "enum": list(ALLOWED_CHANGE_FIELDS)},
                    "reason": {"type": "string"},
                    "clue_directness": {"type": "string", "enum": list(ALLOWED_DIRECTNESS)},
                    "hb_by_topic": {
                        "type": "object",
                        "properties": {
                            "sports": {
                                "type": "object",
                                "required": ["H", "B"],
                                "properties": {
                                    "H": {"type": "integer", "minimum": 0, "maximum": 8},
                                    "B": {"type": "integer", "minimum": 0, "maximum": 8},
                                },
                            },
                            "entertainment": {
                                "type": "object",
                                "required": ["H", "B"],
                                "properties": {
                                    "H": {"type": "integer", "minimum": 0, "maximum": 8},
                                    "B": {"type": "integer", "minimum": 0, "maximum": 8},
                                },
                            },
                            "current_affairs": {
                                "type": "object",
                                "required": ["H", "B"],
                                "properties": {
                                    "H": {"type": "integer", "minimum": 0, "maximum": 8},
                                    "B": {"type": "integer", "minimum": 0, "maximum": 8},
                                },
                            },
                        },
                    },
                    "text": {"type": "string"},
                    "lesson_index": {"type": "integer", "minimum": 0, "maximum": 7},
                },
            },
        },
    },
}


class PlaybookValidationError(ValueError):
    """Raised when a playbook or proposed change fails strict validation."""


def initial_playbook() -> dict[str, Any]:
    """Plain, reasonable starting playbook (not deliberately weak)."""
    return copy.deepcopy(creator.default_playbook())


def load_playbook(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_playbook(data)
    return data


def save_playbook(playbook: dict[str, Any], path: Path) -> None:
    validate_playbook(playbook)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(playbook, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def validate_playbook(playbook: Any) -> dict[str, Any]:
    """Strictly validate playbook structure, bounds, and allowed fields."""
    if not isinstance(playbook, dict):
        raise PlaybookValidationError("Playbook must be a JSON object.")

    extra = set(playbook.keys()) - PLAYBOOK_KEYS
    missing = PLAYBOOK_KEYS - set(playbook.keys())
    if extra:
        raise PlaybookValidationError(f"Playbook contains disallowed keys: {sorted(extra)}.")
    if missing:
        raise PlaybookValidationError(f"Playbook missing required keys: {sorted(missing)}.")

    version = playbook["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PlaybookValidationError(f"Playbook version must be positive int, got {version!r}.")

    hb = playbook["hb_by_topic"]
    if not isinstance(hb, dict) or set(hb.keys()) != set(config.PRIMARY_TOPICS):
        raise PlaybookValidationError(
            f"hb_by_topic must have keys exactly {list(config.PRIMARY_TOPICS)}."
        )

    total_words = 0
    for topic in config.PRIMARY_TOPICS:
        bucket = hb[topic]
        if not isinstance(bucket, dict) or set(bucket.keys()) != {"H", "B"}:
            raise PlaybookValidationError(f"hb_by_topic[{topic!r}] must have exact keys 'H' and 'B'.")
        for label in ("H", "B"):
            val = bucket[label]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise PlaybookValidationError(
                    f"hb_by_topic[{topic!r}][{label!r}] must be non-negative int, got {val!r}."
                )
        topic_sum = bucket["H"] + bucket["B"]
        if topic_sum < MIN_WORDS_PER_TOPIC:
            raise PlaybookValidationError(
                f"hb_by_topic[{topic!r}] must total at least {MIN_WORDS_PER_TOPIC} word(s)."
            )
        total_words += topic_sum

    if total_words != config.WORD_COUNT:
        raise PlaybookValidationError(
            f"hb_by_topic total words must equal {config.WORD_COUNT}, got {total_words}."
        )

    directness = playbook["clue_directness"]
    if directness not in ALLOWED_DIRECTNESS:
        raise PlaybookValidationError(
            f"clue_directness must be one of {list(ALLOWED_DIRECTNESS)}, got {directness!r}."
        )

    lessons = playbook["lessons"]
    if not isinstance(lessons, list) or len(lessons) > MAX_LESSONS:
        raise PlaybookValidationError(f"lessons must be a list of at most {MAX_LESSONS} strings.")
    for i, item in enumerate(lessons):
        if not isinstance(item, str) or not item.strip() or len(item.strip()) > MAX_LESSON_LEN:
            raise PlaybookValidationError(
                f"lessons[{i}] must be a non-empty string <= {MAX_LESSON_LEN} chars."
            )

    for key in ("good_examples", "bad_examples"):
        ex_list = playbook[key]
        if not isinstance(ex_list, list) or len(ex_list) > MAX_EXAMPLES:
            raise PlaybookValidationError(f"{key} must be a list of at most {MAX_EXAMPLES} strings.")
        for i, item in enumerate(ex_list):
            if not isinstance(item, str) or not item.strip() or len(item.strip()) > MAX_EXAMPLE_LEN:
                raise PlaybookValidationError(
                    f"{key}[{i}] must be a non-empty string <= {MAX_EXAMPLE_LEN} chars."
                )

    return playbook


def persona_distance(words_solved: int) -> int:
    """Distance outside the target band [5, 6]. 0 means on target."""
    if words_solved < config.TARGET_SOLVED_MIN:
        return config.TARGET_SOLVED_MIN - words_solved
    if words_solved > config.TARGET_SOLVED_MAX:
        return words_solved - config.TARGET_SOLVED_MAX
    return 0


def score_plays(plays: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute distance from 5-6 for each persona and normalized overall score (higher is better)."""
    by_persona: dict[str, dict[str, Any]] = {}
    total_distance = 0
    in_band = 0
    for p in plays:
        solved = int(p["words_solved"])
        dist = persona_distance(solved)
        total_distance += dist
        if dist == 0:
            in_band += 1
        by_persona[str(p["persona"])] = {
            "words_solved": solved,
            "gave_up": bool(p.get("gave_up", False)),
            "distance": dist,
            "in_band": dist == 0,
            "direction": "too_hard" if solved < 5 else ("too_easy" if solved > 6 else "on_target"),
        }

    score = max(0.0, 1.0 - (total_distance / MAX_TOTAL_DISTANCE))
    return {
        "score": round(score, 4),
        "total_distance": total_distance,
        "in_band_count": in_band,
        "total_personas": len(plays),
        "by_persona": by_persona,
    }


def compute_round_metrics(
    puzzle_dict: dict[str, Any],
    word_meta: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Measure persona band distances plus solve rates by topic and H/B label."""
    plays = puzzle_dict.get("plays", [])
    summary = score_plays(plays)

    answers_by_id = {
        str(w["id"]).upper(): str(w["answer"]).strip().upper()
        for w in puzzle_dict.get("words", [])
    }
    topic_by_id = {
        str(w["id"]).upper(): str(w.get("topic", "other"))
        for w in puzzle_dict.get("words", [])
    }
    hb_by_id = {
        wid.upper(): str(meta.get("hb_label", "?")).upper()
        for wid, meta in (word_meta or {}).items()
    }

    topic_stats: dict[str, dict[str, int]] = {}
    hb_stats: dict[str, dict[str, int]] = {}
    combo_stats: dict[str, dict[str, int]] = {}

    for play in plays:
        for att in play.get("attempts", []):
            wid = str(att.get("word", "")).upper()
            guess = str(att.get("guess", "")).strip().upper()
            if wid not in answers_by_id:
                continue
            correct = bool(guess) and guess == answers_by_id[wid]
            topic = topic_by_id.get(wid, "other")
            hb = hb_by_id.get(wid, "?")

            for store, key in ((topic_stats, topic), (hb_stats, hb), (combo_stats, f"{topic}:{hb}")):
                bucket = store.setdefault(key, {"solved": 0, "attempts": 0})
                bucket["attempts"] += 1
                if correct:
                    bucket["solved"] += 1

    def _with_rate(raw: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, v in sorted(raw.items()):
            rate = (v["solved"] / v["attempts"]) if v["attempts"] else 0.0
            out[k] = {"solved": v["solved"], "attempts": v["attempts"], "rate": round(rate, 3)}
        return out

    summary["solve_rates_by_topic"] = _with_rate(topic_stats)
    summary["solve_rates_by_hb"] = _with_rate(hb_stats)
    summary["solve_rates_by_topic_hb"] = _with_rate(combo_stats)
    return summary


def _change_signature(change: dict[str, Any]) -> str:
    """Stable canonical fingerprint of a single proposed change."""
    field_name = str(change.get("field", ""))
    payload: dict[str, Any] = {"field": field_name}
    if field_name == "hb_by_topic":
        payload["hb_by_topic"] = change.get("hb_by_topic")
    elif field_name == "clue_directness":
        payload["clue_directness"] = change.get("clue_directness")
    elif field_name == "lesson_index" or field_name == "remove_lesson":
        payload["lesson_index"] = change.get("lesson_index")
    else:
        payload["text"] = str(change.get("text", "")).strip().lower()
    return llm.compute_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def apply_proposed_changes(
    playbook: dict[str, Any],
    proposal: dict[str, Any],
    *,
    rejected_signatures: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    """Validate and apply 1-2 proposed changes onto a copy of playbook.

    Returns (new_playbook, applied_changes, rejected_changes).
    Raises PlaybookValidationError if NO valid change could be applied.
    """
    validate_playbook(playbook)
    if not isinstance(proposal, dict):
        raise PlaybookValidationError("Proposal must be a JSON object.")
    raw_changes = proposal.get("changes")
    if not isinstance(raw_changes, list) or not (1 <= len(raw_changes) <= MAX_PROPOSED_CHANGES):
        raise PlaybookValidationError(
            f"Proposal must contain 1 to {MAX_PROPOSED_CHANGES} changes."
        )

    blocked = rejected_signatures or set()
    candidate = copy.deepcopy(playbook)
    applied: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for ch in raw_changes:
        if not isinstance(ch, dict):
            rejected.append({"field": "?", "reason": "Change entry is not an object."})
            continue
        field_name = str(ch.get("field") or "").strip()
        reason = str(ch.get("reason") or "").strip()
        if field_name not in ALLOWED_CHANGE_FIELDS:
            rejected.append({"field": field_name, "reason": "Disallowed field."})
            continue
        if not reason:
            rejected.append({"field": field_name, "reason": "Missing reason."})
            continue

        sig = _change_signature(ch)
        if sig in blocked:
            rejected.append({"field": field_name, "reason": "Change matches a previously rolled-back attempt."})
            continue

        trial = copy.deepcopy(candidate)
        try:
            if field_name == "hb_by_topic":
                new_hb = ch.get("hb_by_topic")
                if not isinstance(new_hb, dict):
                    raise PlaybookValidationError("hb_by_topic value must be an object.")
                merged = copy.deepcopy(trial["hb_by_topic"])
                for topic, bucket in new_hb.items():
                    if topic not in merged or not isinstance(bucket, dict):
                        merged[topic] = copy.deepcopy(bucket)
                        continue
                    merged_bucket = copy.deepcopy(merged[topic])
                    for label, val in bucket.items():
                        merged_bucket[label] = val
                    merged[topic] = merged_bucket
                trial["hb_by_topic"] = merged
            elif field_name == "clue_directness":
                trial["clue_directness"] = ch.get("clue_directness")
            elif field_name == "add_lesson":
                text = str(ch.get("text") or "").strip()
                if not text:
                    raise PlaybookValidationError("Lesson text is empty.")
                if len(trial["lessons"]) >= MAX_LESSONS:
                    raise PlaybookValidationError(
                        f"Cannot add lesson: already at max {MAX_LESSONS}. Remove one first."
                    )
                if text.lower() in {l.lower() for l in trial["lessons"]}:
                    raise PlaybookValidationError("Duplicate lesson text.")
                trial["lessons"].append(text)
            elif field_name == "remove_lesson":
                idx = ch.get("lesson_index")
                if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(trial["lessons"])):
                    raise PlaybookValidationError(f"Invalid lesson_index {idx!r}.")
                trial["lessons"].pop(idx)
            elif field_name == "add_good_example":
                text = str(ch.get("text") or "").strip()
                if not text:
                    raise PlaybookValidationError("Good example text is empty.")
                if len(trial["good_examples"]) >= MAX_EXAMPLES:
                    trial["good_examples"].pop(0)
                trial["good_examples"].append(text)
            elif field_name == "add_bad_example":
                text = str(ch.get("text") or "").strip()
                if not text:
                    raise PlaybookValidationError("Bad example text is empty.")
                if len(trial["bad_examples"]) >= MAX_EXAMPLES:
                    trial["bad_examples"].pop(0)
                trial["bad_examples"].append(text)

            validate_playbook(trial)
        except PlaybookValidationError as exc:
            rejected.append({"field": field_name, "reason": str(exc)})
            continue

        candidate = trial
        record = dict(ch)
        record["signature"] = sig
        applied.append(record)

    if not applied:
        raise PlaybookValidationError(
            f"All proposed changes were invalid/rejected: {rejected}"
        )

    candidate["version"] = int(playbook["version"]) + 1
    validate_playbook(candidate)
    return candidate, applied, rejected


def _collect_clue_rows(
    puzzle_dict: dict[str, Any],
    word_meta: dict[str, dict[str, str]] | None,
) -> list[dict[str, Any]]:
    """Build per-clue summary with topic, H/B label, answer, clue, and every persona's guess."""
    hb_by_id = {
        wid.upper(): str(meta.get("hb_label", "?")).upper()
        for wid, meta in (word_meta or {}).items()
    }
    plays = puzzle_dict.get("plays", [])
    guesses_by_persona: dict[str, dict[str, str]] = {}
    for p in plays:
        pname = str(p.get("persona", ""))
        guesses_by_persona[pname] = {
            str(a.get("word", "")).upper(): str(a.get("guess", "")).strip().upper()
            for a in p.get("attempts", [])
        }
    persona_order = [str(p.get("persona", "")) for p in plays]

    rows: list[dict[str, Any]] = []
    for w in puzzle_dict.get("words", []):
        wid = str(w.get("id", "")).upper()
        ans = str(w.get("answer", "")).strip().upper()
        clue = str(w.get("clue", "")).strip()
        topic = str(w.get("topic", "other"))
        hb = hb_by_id.get(wid, "?")
        per_persona: dict[str, str] = {}
        solved_count = 0
        for pname in persona_order:
            gmap = guesses_by_persona.get(pname, {})
            if wid not in gmap:
                per_persona[pname] = "NOT_TRIED"
            elif gmap[wid] == ans and ans:
                per_persona[pname] = f"{gmap[wid]} (CORRECT)"
                solved_count += 1
            elif gmap[wid] == "":
                per_persona[pname] = "(EMPTY MISS)"
            else:
                per_persona[pname] = f"{gmap[wid]} (MISS)"
        rows.append(
            {
                "id": wid,
                "topic": topic,
                "hb_label": hb,
                "answer": ans,
                "clue": clue,
                "solved_count": solved_count,
                "guesses": per_persona,
            }
        )
    return rows


def _format_example_entry(row: dict[str, Any]) -> str:
    prefix = f"[{row['topic']}/{row['hb_label']}] {row['answer']}: "
    max_clue = MAX_EXAMPLE_LEN - len(prefix)
    clue_text = row["clue"]
    if len(clue_text) > max_clue:
        clue_text = clue_text[: max(0, max_clue - 3)].rstrip() + "..."
    return f"{prefix}{clue_text}"


def update_examples_from_round(
    playbook: dict[str, Any],
    puzzle_dict: dict[str, Any],
    word_meta: dict[str, dict[str, str]] | None,
    *,
    max_examples: int = MAX_AUTO_EXAMPLES,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Populate good_examples (>=2 personas solved) and bad_examples (0 solved) in code.

    Keeps only the latest `max_examples` (default 3) of each.
    """
    updated = copy.deepcopy(playbook)
    rows = _collect_clue_rows(puzzle_dict, word_meta)
    good_list = list(updated.get("good_examples", []))
    bad_list = list(updated.get("bad_examples", []))
    added_good: list[str] = []
    added_bad: list[str] = []

    for row in rows:
        entry = _format_example_entry(row)
        if row["solved_count"] >= 2:
            if entry not in good_list:
                good_list.append(entry)
                added_good.append(entry)
        elif row["solved_count"] == 0:
            if entry not in bad_list:
                bad_list.append(entry)
                added_bad.append(entry)

    updated["good_examples"] = good_list[-max_examples:]
    updated["bad_examples"] = bad_list[-max_examples:]
    return updated, added_good, added_bad


def _forbidden_day_terms(puzzle_dict: dict[str, Any]) -> set[str]:
    """Collect puzzle answers and distinctive story proper nouns that must not appear in general lessons."""
    forbidden: set[str] = set()
    common_ok = {
        "sports", "entertainment", "current", "affairs", "headline", "headlines",
        "body", "clue", "clues", "answer", "answers", "word", "words", "persona",
        "personas", "fan", "fans", "news", "article", "articles", "story", "stories",
        "british", "english", "american", "premier", "league", "world", "club", "team",
        "film", "movie", "music", "show", "book", "city", "town", "year", "game", "match",
        "west", "east", "north", "south", "united", "kingdom", "states", "bbc", "nba",
        "actor", "player", "singer", "coach", "mp", "uk", "us", "tv", "ai",
    }
    for w in puzzle_dict.get("words", []):
        ans = re.sub(r"[^a-z]", "", str(w.get("answer", "")).lower())
        if len(ans) >= 3:
            forbidden.add(ans)
        # Multi-word capitalized proper names from clue or source title (skip sentence-first token)
        for text in (str(w.get("clue", "")), str((w.get("source") or {}).get("title", ""))):
            tokens = re.findall(r"[A-Za-z]+", text)
            for idx, tok in enumerate(tokens):
                low = tok.lower()
                if idx == 0 or len(low) < 4 or low in common_ok:
                    continue
                if tok[0].isupper() and tok[1:].islower():
                    forbidden.add(low)
    return forbidden


def _lesson_contains_day_specifics(text: str, puzzle_dict: dict[str, Any]) -> str | None:
    """Return the offending term if a lesson mentions a name or answer from that day, else None."""
    forbidden = _forbidden_day_terms(puzzle_dict)
    words = re.findall(r"[A-Za-z]+", text.lower())
    for w in words:
        if w in forbidden:
            return w
    return None


def _apply_required_lesson(
    playbook: dict[str, Any],
    lesson_obj: Any,
    puzzle_dict: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, str] | None]:
    """Validate and apply one general add_lesson (replacing an old one if at MAX_LESSONS)."""
    if not isinstance(lesson_obj, dict):
        return playbook, None, {"field": "add_lesson", "reason": "Missing lesson object."}
    text = str(lesson_obj.get("text") or "").strip()
    reason = str(lesson_obj.get("reason") or "").strip()
    if not text:
        return playbook, None, {"field": "add_lesson", "reason": "Lesson text is empty."}
    if len(text) > MAX_LESSON_LEN:
        return playbook, None, {"field": "add_lesson", "reason": f"Lesson exceeds {MAX_LESSON_LEN} chars."}
    if not reason:
        return playbook, None, {"field": "add_lesson", "reason": "Lesson reason is empty."}

    offending = _lesson_contains_day_specifics(text, puzzle_dict)
    if offending is not None:
        return playbook, None, {
            "field": "add_lesson",
            "reason": f"Lesson must be a general clue-writing rule with no names/stories from that day (found '{offending}').",
        }

    if text.lower() in {l.lower() for l in playbook["lessons"]}:
        return playbook, None, {"field": "add_lesson", "reason": "Duplicate lesson text."}

    trial = copy.deepcopy(playbook)
    replaced_index: int | None = None
    replaced_text: str | None = None
    if len(trial["lessons"]) >= MAX_LESSONS:
        req_idx = lesson_obj.get("replace_index")
        if isinstance(req_idx, int) and not isinstance(req_idx, bool) and 0 <= req_idx < len(trial["lessons"]):
            replaced_index = req_idx
        else:
            replaced_index = 0
        replaced_text = trial["lessons"][replaced_index]
        trial["lessons"][replaced_index] = text
    else:
        trial["lessons"].append(text)

    validate_playbook(trial)
    rec: dict[str, Any] = {
        "field": "add_lesson",
        "text": text,
        "reason": reason,
        "signature": _change_signature({"field": "add_lesson", "text": text}),
    }
    if replaced_index is not None:
        rec["replaced_index"] = replaced_index
        rec["replaced_text"] = replaced_text
    return trial, rec, None


def _build_learner_prompt(
    playbook: dict[str, Any],
    puzzle_dict: dict[str, Any],
    metrics: dict[str, Any],
    *,
    rejected_notes: list[str],
    word_meta: dict[str, dict[str, str]] | None = None,
    target_mix: dict[str, Any] | None = None,
    actual_mix: dict[str, Any] | None = None,
    relaxed_mix: bool | None = None,
) -> str:
    clue_rows = _collect_clue_rows(puzzle_dict, word_meta)
    lines = [
        "You are tuning ONLY the crossword creator's playbook.json to hit the target difficulty.",
        "Target: EACH of the 3 personas (sports_fan, entertainment_fan, current_affairs_fan) solves 5 or 6 of the 8 words.",
        "Fewer than 5 means too hard; more than 6 means too easy.",
        "Notice: sports_fan gives up after 3 misses in a row, entertainment_fan after 4, current_affairs_fan after 6.",
        "Each persona reads FULL articles only in their own topic and HEADLINES ONLY elsewhere.",
        "",
        "Current playbook:",
        json.dumps(playbook, indent=2, ensure_ascii=False),
        "",
    ]
    if target_mix is not None or actual_mix is not None:
        lines.extend(
            [
                "Target vs actual puzzle mix in the latest round:",
                json.dumps(
                    {
                        "target_mix": target_mix,
                        "actual_mix": actual_mix,
                        "relaxed_mix": relaxed_mix,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                "",
            ]
        )
    lines.extend(
        [
            "Measured results from the latest round:",
            json.dumps(metrics, indent=2, ensure_ascii=False),
            "",
            "Per-clue breakdown (topic, H/B, clue, answer, and every persona's guess):",
        ]
    )
    for r in clue_rows:
        guesses_str = " | ".join(f"{p}={g}" for p, g in r["guesses"].items())
        lines.append(
            f"- {r['id']} [{r['topic']}/{r['hb_label']}] ({r['solved_count']}/{len(r['guesses'])} solved) "
            f"answer={r['answer']} | clue: {r['clue']}"
        )
        lines.append(f"    guesses: {guesses_str}")

    if rejected_notes:
        lines.append("")
        lines.append("Changes that previously made the score worse (DO NOT repeat these):")
        for note in rejected_notes:
            lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "Required output:",
            f"1. `lesson` (REQUIRED every round): propose ONE new general clue-writing rule "
            f"(<= {MAX_LESSON_LEN} chars) with a clear `reason`. It MUST be a general rule about "
            "HOW to write or select clues — DO NOT include any person names, place names, titles, "
            "answers, or stories from today's puzzle. "
            f"If `lessons` already has {MAX_LESSONS} items, set `replace_index` (0-7) to replace the weakest/oldest one.",
            "2. `changes` (0 to 2 optional parameter tweaks): allowed fields are "
            "`hb_by_topic` (counts must sum to 8, min 2 per topic; partial updates allowed), "
            "`clue_directness` (indirect|balanced|direct), or `remove_lesson` (`lesson_index` 0-based). "
            "Do NOT include `add_good_example` or `add_bad_example` (code populates those automatically).",
            "Never suggest changing the player, scorer, prompts, or source code.",
        ]
    )
    return "\n".join(lines)


@dataclass
class LearnDecision:
    next_playbook: dict[str, Any]
    best_playbook: dict[str, Any]
    best_score: float
    rolled_back: bool
    diagnosis: str
    applied_changes: list[dict[str, Any]] = field(default_factory=list)
    rejected_changes: list[dict[str, str]] = field(default_factory=list)
    rollback_note: str = ""
    failed_signatures: list[str] = field(default_factory=list)


def update_playbook_after_round(
    *,
    current_playbook: dict[str, Any],
    best_playbook: dict[str, Any],
    best_score: float,
    last_applied_signatures: list[str],
    failed_signatures: list[str],
    puzzle_dict: dict[str, Any],
    word_meta: dict[str, dict[str, str]] | None,
    llm_client: llm.LLMClient,
    target_mix: dict[str, Any] | None = None,
    actual_mix: dict[str, Any] | None = None,
    relaxed_mix: bool | None = None,
    model: str | None = None,
    repeat: int = 0,
    rollback_margin: float = DEFAULT_ROLLBACK_MARGIN,
) -> LearnDecision:
    """Evaluate the latest round, roll back if clearly worse, and propose 1-2 new changes."""
    metrics = compute_round_metrics(puzzle_dict, word_meta)
    current_score = float(metrics["score"])

    rolled_back = False
    rollback_note = ""
    updated_failed = list(failed_signatures)
    base_playbook = copy.deepcopy(current_playbook)
    new_best_playbook = copy.deepcopy(best_playbook)
    new_best_score = float(best_score)

    if current_score >= new_best_score:
        new_best_score = current_score
        new_best_playbook = copy.deepcopy(current_playbook)
    elif current_score < new_best_score - rollback_margin:
        rolled_back = True
        base_playbook = copy.deepcopy(best_playbook)
        # Preserve monotonically increasing version number when saving the next candidate
        base_playbook["version"] = int(current_playbook["version"])
        for sig in last_applied_signatures:
            if sig not in updated_failed:
                updated_failed.append(sig)
        rollback_note = (
            f"Score dropped from best {new_best_score:.4f} to {current_score:.4f} "
            f"(margin {rollback_margin:.4f}); reverted to best playbook v{best_playbook['version']} "
            "before proposing a different change."
        )

    rejected_notes = [f"signature={s[:12]}" for s in updated_failed[-6:]]
    if rollback_note:
        rejected_notes.append(rollback_note)

    prompt = _build_learner_prompt(
        base_playbook,
        puzzle_dict,
        metrics,
        rejected_notes=rejected_notes,
        word_meta=word_meta,
        target_mix=target_mix,
        actual_mix=actual_mix,
        relaxed_mix=relaxed_mix,
    )
    resolved_model = model or config.LEARNER_MODEL
    proposal = llm_client.generate_json(
        model=resolved_model,
        prompt=prompt,
        schema=PROPOSAL_SCHEMA,
        temperature=0.2,
        repeat=repeat,
        log_tag="learner",
    )

    working_pb = copy.deepcopy(base_playbook)
    applied: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    # 1. Always populate good_examples (>=2 solved) and bad_examples (0 solved) in code (latest 3 each)
    working_pb, added_good, added_bad = update_examples_from_round(
        working_pb, puzzle_dict, word_meta, max_examples=MAX_AUTO_EXAMPLES
    )

    # 2. Apply optional parameter changes (0-2) if present
    raw_changes = proposal.get("changes") or []
    if raw_changes:
        try:
            working_pb, ch_applied, ch_rejected = apply_proposed_changes(
                working_pb,
                {"changes": raw_changes},
                rejected_signatures=set(updated_failed),
            )
            applied.extend(ch_applied)
            rejected.extend(ch_rejected)
        except PlaybookValidationError as exc:
            rejected.append({"field": "changes", "reason": str(exc)})

    # 3. Validate and apply required general lesson (replacing oldest/selected if full)
    lesson_obj = proposal.get("lesson")
    if lesson_obj is not None:
        working_pb, lesson_rec, lesson_err = _apply_required_lesson(
            working_pb, lesson_obj, puzzle_dict
        )
        if lesson_rec is not None:
            applied.append(lesson_rec)
        if lesson_err is not None:
            rejected.append(lesson_err)
    elif not any(c.get("field") == "add_lesson" for c in applied):
        rejected.append({"field": "add_lesson", "reason": "Missing required lesson."})

    # Ensure version bumps once when any update (parameter, lesson, or code examples) landed
    if applied or added_good or added_bad:
        working_pb["version"] = int(base_playbook["version"]) + 1
        validate_playbook(working_pb)
    else:
        working_pb = base_playbook

    return LearnDecision(
        next_playbook=working_pb,
        best_playbook=new_best_playbook,
        best_score=new_best_score,
        rolled_back=rolled_back,
        diagnosis=str(proposal.get("diagnosis", "")),
        applied_changes=applied,
        rejected_changes=rejected,
        rollback_note=rollback_note,
        failed_signatures=updated_failed,
    )
