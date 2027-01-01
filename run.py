"""Resumable 5-round training loop that evolves only playbooks/playbook.json."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import config
import creator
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


def estimate_training_calls(num_rounds: int = len(config.TRAINING_DATES)) -> dict[str, int]:
    """Conservative API call estimate for a full training run."""
    creator_calls = num_rounds * 3  # 1 gen + 1 review (+ occasional grid retry)
    player_calls = num_rounds * (8 * len(config.PERSONAS))  # worst-case 8 turns * 3 personas
    learner_calls = num_rounds * 1
    return {
        "rounds": num_rounds,
        "creator_flash_est": creator_calls,
        "learner_flash_est": learner_calls,
        "player_flash_lite_max": player_calls,
        "total_flash_est": creator_calls + learner_calls,
        "total_max_calls": creator_calls + learner_calls + player_calls,
    }


_ROLLBACK_BASE_RE = re.compile(r"reverted to best playbook v(\d+)")


def _load_playbook_if_exists(playbooks_dir: Path | None, version: int) -> dict[str, Any] | None:
    if playbooks_dir is None:
        return None
    path = playbooks_dir / f"v{version:03d}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_hb_bucket(bucket: dict[str, Any] | None) -> str:
    if not isinstance(bucket, dict):
        return "?"
    return f"{bucket.get('H', '?')}H/{bucket.get('B', '?')}B"


def _format_applied_change(
    ch: dict[str, Any],
    old_pb: dict[str, Any] | None,
    new_pb: dict[str, Any] | None,
) -> str:
    """Format one applied change with its old and new values, including full lesson text."""
    field = ch.get("field", "?")
    reason = ch.get("reason", "")

    if field == "clue_directness":
        old_val = old_pb.get("clue_directness", "?") if old_pb else "?"
        new_val = ch.get("clue_directness", new_pb.get("clue_directness", "?") if new_pb else "?")
        detail = f"`{old_val}` -> `{new_val}`"
    elif field == "hb_by_topic":
        proposed = ch.get("hb_by_topic") or {}
        old_hb = (old_pb or {}).get("hb_by_topic") or {}
        new_hb = (new_pb or {}).get("hb_by_topic") or {}
        parts = []
        for topic in proposed:
            o_str = _format_hb_bucket(old_hb.get(topic))
            n_str = _format_hb_bucket(new_hb.get(topic) or proposed.get(topic))
            parts.append(f"{topic}: `{o_str}` -> `{n_str}`")
        detail = "; ".join(parts) if parts else f"`{proposed}`"
    elif field == "add_lesson":
        new_text = str(ch.get("text") or "").strip()
        if ch.get("replaced_index") is not None:
            idx = ch["replaced_index"]
            old_text = str(ch.get("replaced_text") or "")
            detail = f"replaced lesson[{idx}]: \"{old_text}\" -> \"{new_text}\""
        else:
            old_cnt = len((old_pb or {}).get("lessons") or []) if old_pb else None
            new_cnt = len((new_pb or {}).get("lessons") or []) if new_pb else None
            if old_cnt is not None and new_cnt is not None:
                detail = f"lessons `{old_cnt}` -> `{new_cnt}`; added: \"{new_text}\""
            else:
                detail = f"added: \"{new_text}\""
    elif field == "remove_lesson":
        idx = ch.get("lesson_index")
        old_lessons = (old_pb or {}).get("lessons") or []
        old_text = old_lessons[idx] if isinstance(idx, int) and 0 <= idx < len(old_lessons) else "?"
        detail = f"removed lesson[{idx}]: \"{old_text}\""
    elif field in {"add_good_example", "add_bad_example"}:
        detail = f"added: \"{ch.get('text', '')}\""
    else:
        detail = json.dumps({k: v for k, v in ch.items() if k not in {"field", "reason", "signature"}}, ensure_ascii=False)

    return f"- **Change ({field}):** {detail} — *Reason:* {reason}"


def write_improvement_logs(
    rounds: list[dict[str, Any]],
    *,
    json_path: Path,
    md_path: Path,
    best_version: int,
    best_score: float,
    playbooks_dir: Path | None = config.PLAYBOOKS_DIR,
) -> None:
    """Write logs/improvement_log.json and a human-readable logs/improvement_log.md."""
    payload = {
        "best_playbook_version": best_version,
        "best_score": round(best_score, 4),
        "rounds": rounds,
    }
    _atomic_write_json(json_path, payload)

    md_lines = [
        "# Crossword Engine Improvement Log",
        "",
        f"- **Best playbook version:** v{best_version}",
        f"- **Best score:** {best_score:.4f} (1.0000 = all 3 personas solved 5 or 6 of 8)",
        "",
        "| Round | Date | Playbook | Target H/B | Actual H/B | sports_fan | entertainment_fan | current_affairs_fan | Dist | Score | Rolled Back |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rounds:
        by_p = r["metrics"]["by_persona"]
        sf = by_p.get("sports_fan", {}).get("words_solved", "-")
        ef = by_p.get("entertainment_fan", {}).get("words_solved", "-")
        cf = by_p.get("current_affairs_fan", {}).get("words_solved", "-")
        t_hb = (r.get("target_mix") or {}).get("hb_totals") or {}
        a_hb = (r.get("actual_mix") or {}).get("hb_totals") or {}
        t_str = f"{t_hb.get('H', '-')}/{t_hb.get('B', '-')}" if t_hb else "-"
        a_str = f"{a_hb.get('H', '-')}/{a_hb.get('B', '-')}" if a_hb else "-"
        md_lines.append(
            f"| {r['round']} | {r['news_date']} | v{r['playbook_version_used']} -> v{r['next_playbook_version']} "
            f"| {t_str} | {a_str} | {sf} | {ef} | {cf} "
            f"| {r['metrics']['total_distance']} | {r['metrics']['score']:.4f} "
            f"| {'yes' if r['rolled_back'] else 'no'} |"
        )

    md_lines.append("")
    md_lines.append("## Round-by-round changes")
    md_lines.append("")
    for r in rounds:
        md_lines.append(f"### Round {r['round']} ({r['news_date']})")
        if r.get("diagnosis"):
            md_lines.append(f"- **Diagnosis:** {r['diagnosis']}")
        if r.get("rollback_note"):
            md_lines.append(f"- **Rollback:** {r['rollback_note']}")

        base_ver = int(r["playbook_version_used"])
        rb_match = _ROLLBACK_BASE_RE.search(str(r.get("rollback_note") or ""))
        if r.get("rolled_back") and rb_match:
            base_ver = int(rb_match.group(1))
        old_pb = _load_playbook_if_exists(playbooks_dir, base_ver)
        new_pb = _load_playbook_if_exists(playbooks_dir, int(r["next_playbook_version"]))

        changes = r.get("applied_changes", [])
        if changes:
            for ch in changes:
                md_lines.append(_format_applied_change(ch, old_pb, new_pb))
                # Track sequential changes within the same round using the updated value
                if old_pb is not None and ch.get("field") == "clue_directness" and ch.get("clue_directness") is not None:
                    old_pb = dict(old_pb, clue_directness=ch["clue_directness"])
        else:
            md_lines.append("- **Change:** None applied.")
        if r.get("rejected_changes"):
            md_lines.append(f"- **Rejected proposals:** {r['rejected_changes']}")
        md_lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines), encoding="utf-8")


def regenerate_improvement_markdown(
    *,
    logs_dir: Path = config.LOGS_DIR,
    playbooks_dir: Path = config.PLAYBOOKS_DIR,
) -> None:
    """Regenerate logs/improvement_log.md directly from the saved improvement_log.json."""
    json_path = logs_dir / "improvement_log.json"
    md_path = logs_dir / "improvement_log.md"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    write_improvement_logs(
        data["rounds"],
        json_path=json_path,
        md_path=md_path,
        best_version=int(data["best_playbook_version"]),
        best_score=float(data["best_score"]),
        playbooks_dir=playbooks_dir,
    )


def run_training(
    dates: tuple[str, ...] = config.TRAINING_DATES,
    *,
    max_rounds: int | None = None,
    llm_client: llm.LLMClient | None = None,
    news_fetcher: Any = news.fetch_news_for_date,
    playbooks_dir: Path = config.PLAYBOOKS_DIR,
    puzzles_dir: Path = config.PUZZLES_DIR,
    logs_dir: Path = config.LOGS_DIR,
    reset: bool = False,
    today: date | None = None,
) -> dict[str, Any]:
    """Run all training rounds sequentially with per-round checkpointing and resume support."""
    selected_dates = dates if max_rounds is None else dates[:max_rounds]
    if max_rounds is not None and max_rounds < 1:
        raise ValueError(f"--rounds must be >= 1, got {max_rounds}.")
    # Fail fast on future dates before spending any API calls
    validated_dates = [config.validate_news_date(d, today=today) for d in selected_dates]

    state_path = logs_dir / "training_state.json"
    log_json_path = logs_dir / "improvement_log.json"
    log_md_path = logs_dir / "improvement_log.md"
    hash_log_path = logs_dir / "player_hash_log.jsonl"
    active_pb_path = playbooks_dir / "playbook.json"
    best_pb_path = playbooks_dir / "best.json"

    if reset or not state_path.exists():
        pb_v1 = learner.initial_playbook()
        learner.save_playbook(pb_v1, playbooks_dir / "v001.json")
        learner.save_playbook(pb_v1, active_pb_path)
        learner.save_playbook(pb_v1, best_pb_path)
        state: dict[str, Any] = {
            "completed_rounds": 0,
            "current_playbook": pb_v1,
            "best_playbook": pb_v1,
            "best_score": -1.0,
            "last_applied_signatures": [],
            "failed_signatures": [],
            "rounds": [],
        }
        _atomic_write_json(state_path, state)
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))

    client = llm_client or llm.LLMClient(prompt_log_dir=config.PROMPT_LOG_DIR)

    start_idx = int(state["completed_rounds"])
    for idx in range(start_idx, len(validated_dates)):
        round_num = idx + 1
        news_date = validated_dates[idx]
        puzzle_id = f"train-{round_num}"
        current_pb = state["current_playbook"]

        # Verify player prompt/model/temperature hash before each round
        player.verify_and_log_player_hash(hash_log_path, round_label=puzzle_id)

        daily_news = news_fetcher(news_date)
        created = creator.create_puzzle(
            daily_news,
            client,
            puzzle_id=puzzle_id,
            playbook=current_pb,
        )

        plays = scorer.play_all_personas(
            created.puzzle_dict,
            daily_news,
            client,
            repeat=0,
            hash_log_path=hash_log_path,
            round_label=puzzle_id,
            verify_hash=False,  # already verified above for this round
        )
        created.puzzle_dict["plays"] = plays
        _atomic_write_json(puzzles_dir / f"{puzzle_id}.json", created.puzzle_dict)

        metrics = learner.compute_round_metrics(created.puzzle_dict, created.word_meta)
        target_mix = created.stats.get("target_mix")
        actual_mix = created.stats.get("actual_mix")
        relaxed_mix = created.stats.get("relaxed_mix")

        decision = learner.update_playbook_after_round(
            current_playbook=current_pb,
            best_playbook=state["best_playbook"],
            best_score=float(state["best_score"]),
            last_applied_signatures=list(state["last_applied_signatures"]),
            failed_signatures=list(state["failed_signatures"]),
            puzzle_dict=created.puzzle_dict,
            word_meta=created.word_meta,
            llm_client=client,
            target_mix=target_mix,
            actual_mix=actual_mix,
            relaxed_mix=relaxed_mix,
            repeat=0,
        )

        next_ver = int(decision.next_playbook["version"])
        learner.save_playbook(decision.next_playbook, playbooks_dir / f"v{next_ver:03d}.json")
        learner.save_playbook(decision.next_playbook, active_pb_path)
        learner.save_playbook(decision.best_playbook, best_pb_path)

        round_record = {
            "round": round_num,
            "puzzle_id": puzzle_id,
            "news_date": news_date,
            "playbook_version_used": int(current_pb["version"]),
            "next_playbook_version": next_ver,
            "target_mix": target_mix,
            "actual_mix": actual_mix,
            "metrics": metrics,
            "rolled_back": decision.rolled_back,
            "rollback_note": decision.rollback_note,
            "diagnosis": decision.diagnosis,
            "applied_changes": decision.applied_changes,
            "rejected_changes": decision.rejected_changes,
            "creator_stats": created.stats,
        }

        state["completed_rounds"] = round_num
        state["current_playbook"] = decision.next_playbook
        state["best_playbook"] = decision.best_playbook
        state["best_score"] = decision.best_score
        state["last_applied_signatures"] = [
            c["signature"] for c in decision.applied_changes if "signature" in c
        ]
        state["failed_signatures"] = decision.failed_signatures
        state["rounds"].append(round_record)

        _atomic_write_json(state_path, state)
        write_improvement_logs(
            state["rounds"],
            json_path=log_json_path,
            md_path=log_md_path,
            best_version=int(decision.best_playbook["version"]),
            best_score=float(decision.best_score),
            playbooks_dir=playbooks_dir,
        )

    return {
        "completed_rounds": state["completed_rounds"],
        "best_playbook_version": int(state["best_playbook"]["version"]),
        "best_score": float(state["best_score"]),
        "rounds": state["rounds"],
        "llm_stats": client.get_stats() if hasattr(client, "get_stats") else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 5-round crossword learning loop.")
    parser.add_argument("--estimate", action="store_true", help="Print API call estimate and exit.")
    parser.add_argument("--reset", action="store_true", help="Reset saved training state and start from round 1.")
    parser.add_argument("--rounds", type=int, default=None, help="Maximum total training rounds to complete (1-5).")
    args = parser.parse_args()

    if args.estimate:
        count = args.rounds if args.rounds is not None else len(config.TRAINING_DATES)
        est = estimate_training_calls(num_rounds=count)
        print(json.dumps(est, indent=2))
        return

    result = run_training(max_rounds=args.rounds, reset=args.reset)
    print(json.dumps({
        "completed_rounds": result["completed_rounds"],
        "best_playbook_version": result["best_playbook_version"],
        "best_score": result["best_score"],
        "llm_stats": result["llm_stats"],
    }, indent=2))


if __name__ == "__main__":
    main()
