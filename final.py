"""Generate 3 final puzzles using the frozen final playbook and run checks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import config
import creator
import grid as grid_mod
import learner
import llm
import news
import player
import scorer


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def estimate_final_calls(num_dates: int = len(config.FINAL_DATES)) -> dict[str, int]:
    """Conservative API call estimate for generating the 3 final puzzles."""
    creator_calls = num_dates * 3
    player_calls = num_dates * (8 * len(config.PERSONAS))
    return {
        "puzzles": num_dates,
        "creator_flash_est": creator_calls,
        "player_flash_lite_max": player_calls,
        "total_max_calls": creator_calls + player_calls,
    }


def validate_output_format(puzzle_dict: dict[str, Any]) -> list[str]:
    """Validate grid rules and Section 2 JSON schema for a completed puzzle."""
    errors = grid_mod.validate_grid(puzzle_dict.get("grid", []), puzzle_dict.get("words", []))
    required_top = {"puzzle_id", "news_date", "grid", "words", "plays"}
    if set(puzzle_dict.keys()) != required_top:
        errors.append(f"Top-level keys must be {sorted(required_top)}, got {sorted(puzzle_dict.keys())}.")
    news_date = puzzle_dict.get("news_date")
    for w in puzzle_dict.get("words", []):
        src = w.get("source") or {}
        if src.get("published_date") != news_date:
            errors.append(f"Word {w.get('id')} published_date {src.get('published_date')} != news_date {news_date}.")
        if not str(src.get("url", "")).startswith(("http://", "https://")):
            errors.append(f"Word {w.get('id')} source URL must start with http/https.")
    plays = puzzle_dict.get("plays", [])
    if len(plays) != len(config.PERSONAS):
        errors.append(f"Expected {len(config.PERSONAS)} persona plays, got {len(plays)}.")
    return errors


def run_external_checker(puzzle_path: Path, checker_path: Path | None = None) -> dict[str, Any]:
    """Run check_puzzle.py against puzzle_path if present in the workspace."""
    checker = checker_path or (config.BASE_DIR / "check_puzzle.py")
    if not checker.exists():
        return {
            "ran": False,
            "ok": None,
            "output": f"check_puzzle.py not found at {checker}.",
        }
    proc = subprocess.run(
        [sys.executable, str(checker), str(puzzle_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return {
        "ran": True,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "output": combined,
    }


def generate_final_puzzles(
    *,
    dates: tuple[str, ...] = config.FINAL_DATES,
    playbook_path: Path | None = None,
    llm_client: llm.LLMClient | None = None,
    news_fetcher: Any = news.fetch_news_for_date,
    puzzles_dir: Path = config.PUZZLES_DIR,
    logs_dir: Path = config.LOGS_DIR,
    checker_path: Path | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Run the frozen final playbook on 3 dates and write puzzles/final-1.json .. final-3.json."""
    # Fail fast if any final date is in the future (e.g. before 2027-01-03)
    validated_dates = [config.validate_news_date(d, today=today) for d in dates]

    pb_path = playbook_path or (config.PLAYBOOKS_DIR / "best.json")
    if not pb_path.exists():
        raise FileNotFoundError(
            f"Frozen final playbook not found at {pb_path}. Run training (run.py) first."
        )
    frozen_pb = learner.load_playbook(pb_path)

    client = llm_client or llm.LLMClient(prompt_log_dir=config.PROMPT_LOG_DIR)
    hash_log_path = logs_dir / "player_hash_log.jsonl"
    player.verify_and_log_player_hash(hash_log_path, round_label="final")

    reports: list[dict[str, Any]] = []
    for idx, d in enumerate(validated_dates, start=1):
        puzzle_id = f"final-{idx}"
        out_path = puzzles_dir / f"{puzzle_id}.json"
        dn = news_fetcher(d)

        created = creator.create_puzzle(
            dn,
            client,
            puzzle_id=puzzle_id,
            playbook=frozen_pb,
            repeat=0,
        )
        plays = scorer.play_all_personas(
            created.puzzle_dict,
            dn,
            client,
            repeat=0,
            hash_log_path=hash_log_path,
            round_label=puzzle_id,
            verify_hash=False,
        )
        created.puzzle_dict["plays"] = plays
        _atomic_write_json(out_path, created.puzzle_dict)

        internal_errors = validate_output_format(created.puzzle_dict)
        external = run_external_checker(out_path, checker_path=checker_path)
        metrics = learner.compute_round_metrics(created.puzzle_dict, created.word_meta)

        reports.append(
            {
                "puzzle_id": puzzle_id,
                "news_date": d,
                "path": str(out_path),
                "playbook_version": int(frozen_pb["version"]),
                "metrics": metrics,
                "internal_validation_ok": len(internal_errors) == 0,
                "internal_errors": internal_errors,
                "external_checker": external,
            }
        )

    summary = {
        "playbook_version": int(frozen_pb["version"]),
        "dates": validated_dates,
        "puzzles": reports,
        "llm_stats": client.get_stats() if hasattr(client, "get_stats") else {},
    }
    _atomic_write_json(logs_dir / "final_report.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final 3 crossword puzzles from frozen playbook.")
    parser.add_argument("--estimate", action="store_true", help="Print API call estimate and exit.")
    parser.add_argument("--playbook", type=Path, default=None, help="Path to frozen playbook JSON.")
    args = parser.parse_args()

    if args.estimate:
        print(json.dumps(estimate_final_calls(), indent=2))
        return

    res = generate_final_puzzles(playbook_path=args.playbook)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
