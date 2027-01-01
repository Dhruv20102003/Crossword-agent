"""Evaluate first vs. final playbook on unseen dates (2 repeats each)."""

from __future__ import annotations

import argparse
import json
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


def estimate_eval_calls(
    num_dates: int = len(config.EVAL_DATES),
    repeats: int = 2,
) -> dict[str, int]:
    """Conservative API call estimate for comparing first and final playbooks."""
    runs = 2 * num_dates * repeats  # 2 playbooks * dates * repeats
    creator_calls = runs * 3
    player_calls = runs * (8 * len(config.PERSONAS))
    return {
        "dates": num_dates,
        "repeats_per_playbook": repeats,
        "total_puzzles": runs,
        "creator_flash_est": creator_calls,
        "player_flash_lite_max": player_calls,
        "total_max_calls": creator_calls + player_calls,
    }


def _summarize_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "num_puzzles": 0,
            "avg_score": 0.0,
            "avg_total_distance": 0.0,
            "in_band_plays": 0,
            "total_persona_plays": 0,
            "in_band_share": 0.0,
        }
    scores = [float(r["metrics"]["score"]) for r in records]
    dists = [int(r["metrics"]["total_distance"]) for r in records]
    in_band = sum(int(r["metrics"]["in_band_count"]) for r in records)
    total_plays = sum(int(r["metrics"]["total_personas"]) for r in records)
    return {
        "num_puzzles": len(records),
        "avg_score": round(sum(scores) / len(scores), 4),
        "avg_total_distance": round(sum(dists) / len(dists), 3),
        "in_band_plays": in_band,
        "total_persona_plays": total_plays,
        "in_band_share": round((in_band / total_plays) if total_plays else 0.0, 4),
    }


def _write_eval_markdown(results: dict[str, Any], md_path: Path) -> None:
    first = results["summary"]["first"]
    final = results["summary"]["final"]
    delta_score = results["delta"]["avg_score"]
    delta_share = results["delta"]["in_band_share"]

    lines = [
        "# Evaluation Results (First vs Final Playbook)",
        "",
        f"- **Dates:** {', '.join(results['dates'])}",
        f"- **Repeats per playbook per date:** {results['repeats']}",
        f"- **First playbook:** v{results['first_playbook_version']}",
        f"- **Final playbook:** v{results['final_playbook_version']}",
        f"- **Outcome:** {results['outcome']}",
        "",
        "| Playbook | Puzzles | Avg Score | Avg Dist | Persona Plays in 5-6 | Share in 5-6 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| First (v{results['first_playbook_version']}) | {first['num_puzzles']} "
            f"| {first['avg_score']:.4f} | {first['avg_total_distance']:.3f} "
            f"| {first['in_band_plays']}/{first['total_persona_plays']} | {first['in_band_share']:.1%} |"
        ),
        (
            f"| Final (v{results['final_playbook_version']}) | {final['num_puzzles']} "
            f"| {final['avg_score']:.4f} | {final['avg_total_distance']:.3f} "
            f"| {final['in_band_plays']}/{final['total_persona_plays']} | {final['in_band_share']:.1%} |"
        ),
        "",
        f"- **Delta (Final - First):** avg_score `{delta_score:+.4f}`, in_band_share `{delta_share:+.1%}`",
        "",
        "## Per-run breakdown",
        "",
        "| Playbook | Date | Repeat | sports_fan | entertainment_fan | current_affairs_fan | Score |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("first", "final"):
        for r in results["runs"][label]:
            bp = r["metrics"]["by_persona"]
            lines.append(
                f"| {label} | {r['news_date']} | {r['repeat']} "
                f"| {bp['sports_fan']['words_solved']} "
                f"| {bp['entertainment_fan']['words_solved']} "
                f"| {bp['current_affairs_fan']['words_solved']} "
                f"| {r['metrics']['score']:.4f} |"
            )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def classify_outcome(delta_score: float, delta_share: float) -> str:
    """Report 'improved' only if the on-target share (5-6 solved) rises."""
    if delta_share > 0:
        return "improved"
    if delta_score > 0:
        return "no reliable improvement"
    if delta_score == 0 and delta_share == 0:
        return "no_improvement"
    return "regressed"


def regenerate_eval_outputs(logs_dir: Path = config.LOGS_DIR) -> dict[str, Any]:
    """Recompute outcome and regenerate evaluation_results.md from the saved JSON."""
    json_path = logs_dir / "evaluation_results.json"
    md_path = logs_dir / "evaluation_results.md"
    results = json.loads(json_path.read_text(encoding="utf-8"))
    delta_score = float(results["delta"]["avg_score"])
    delta_share = float(results["delta"]["in_band_share"])
    results["outcome"] = classify_outcome(delta_score, delta_share)
    _atomic_write_json(json_path, results)
    _write_eval_markdown(results, md_path)
    return results


def run_evaluation(
    *,
    dates: tuple[str, ...] = config.EVAL_DATES,
    repeats: int = 2,
    first_playbook_path: Path | None = None,
    final_playbook_path: Path | None = None,
    llm_client: llm.LLMClient | None = None,
    news_fetcher: Any = news.fetch_news_for_date,
    logs_dir: Path = config.LOGS_DIR,
    puzzles_dir: Path = config.PUZZLES_DIR,
    today: date | None = None,
) -> dict[str, Any]:
    """Run first and final playbooks on the same unseen dates with `repeats` runs each."""
    validated_dates = [config.validate_news_date(d, today=today) for d in dates]

    first_path = first_playbook_path or (config.PLAYBOOKS_DIR / "v001.json")
    final_path = final_playbook_path or (config.PLAYBOOKS_DIR / "best.json")

    first_pb = learner.load_playbook(first_path) if first_path.exists() else learner.initial_playbook()
    if not final_path.exists():
        raise FileNotFoundError(
            f"Final playbook not found at {final_path}. Run training (run.py) first."
        )
    final_pb = learner.load_playbook(final_path)

    client = llm_client or llm.LLMClient(prompt_log_dir=config.PROMPT_LOG_DIR)
    hash_log_path = logs_dir / "player_hash_log.jsonl"
    player.verify_and_log_player_hash(hash_log_path, round_label="evaluation")

    # Fetch news once per date so both playbooks are judged on identical articles
    news_by_date = {d: news_fetcher(d) for d in validated_dates}

    runs: dict[str, list[dict[str, Any]]] = {"first": [], "final": []}
    for label, pb in (("first", first_pb), ("final", final_pb)):
        for d in validated_dates:
            dn = news_by_date[d]
            for rep in range(repeats):
                puzzle_id = f"eval-{label}-{d}-r{rep + 1}"
                created = creator.create_puzzle(
                    dn,
                    client,
                    puzzle_id=puzzle_id,
                    playbook=pb,
                    repeat=rep,
                )
                plays = scorer.play_all_personas(
                    created.puzzle_dict,
                    dn,
                    client,
                    repeat=rep,
                    hash_log_path=hash_log_path,
                    round_label=puzzle_id,
                    verify_hash=False,
                )
                created.puzzle_dict["plays"] = plays
                _atomic_write_json(puzzles_dir / f"{puzzle_id}.json", created.puzzle_dict)
                metrics = learner.compute_round_metrics(created.puzzle_dict, created.word_meta)
                runs[label].append(
                    {
                        "puzzle_id": puzzle_id,
                        "news_date": d,
                        "repeat": rep + 1,
                        "playbook_version": int(pb["version"]),
                        "metrics": metrics,
                    }
                )

    sum_first = _summarize_runs(runs["first"])
    sum_final = _summarize_runs(runs["final"])
    delta_score = round(sum_final["avg_score"] - sum_first["avg_score"], 4)
    delta_share = round(sum_final["in_band_share"] - sum_first["in_band_share"], 4)

    outcome = classify_outcome(delta_score, delta_share)

    results = {
        "dates": validated_dates,
        "repeats": repeats,
        "first_playbook_version": int(first_pb["version"]),
        "final_playbook_version": int(final_pb["version"]),
        "summary": {"first": sum_first, "final": sum_final},
        "delta": {"avg_score": delta_score, "in_band_share": delta_share},
        "outcome": outcome,
        "runs": runs,
        "llm_stats": client.get_stats() if hasattr(client, "get_stats") else {},
    }

    _atomic_write_json(logs_dir / "evaluation_results.json", results)
    _write_eval_markdown(results, logs_dir / "evaluation_results.md")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate first vs final playbook on unseen dates.")
    parser.add_argument("--estimate", action="store_true", help="Print API call estimate and exit.")
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per playbook per date.")
    parser.add_argument("--first", type=Path, default=None, help="Path to first playbook JSON.")
    parser.add_argument("--final", type=Path, default=None, help="Path to final playbook JSON.")
    args = parser.parse_args()

    if args.estimate:
        print(json.dumps(estimate_eval_calls(repeats=args.repeats), indent=2))
        return

    res = run_evaluation(
        repeats=args.repeats,
        first_playbook_path=args.first,
        final_playbook_path=args.final,
    )
    print(json.dumps({
        "outcome": res["outcome"],
        "summary": res["summary"],
        "delta": res["delta"],
        "llm_stats": res["llm_stats"],
    }, indent=2))


if __name__ == "__main__":
    main()
