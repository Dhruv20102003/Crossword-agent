# Crossword Engine That Learns

Two-agent Python system that turns one day's Guardian news into a 9×9, 8-word crossword and evolves its creator playbook using only how three fixed player personas perform.

- **Creator (`creator.py`, `grid.py`)** — drafts and reviews clue candidates grounded in that day's Guardian articles, verifies every candidate in code (format, verbatim sentence, exact answer match, `check_puzzle.py` leak rule, own-headline `H`/`B` label, same-story dedupe), and places 8 connected words via deterministic backtracking.
- **Player (`player.py`, `scorer.py`)** — solves each puzzle statelessly as three personas (`sports_fan` / give up after 3 misses, `entertainment_fan` / 4, `current_affairs_fan` / 6). Never sees answers, never gets right/wrong feedback, treats pattern letters as overwriteable hints, and is hash-locked (prompt, model, temperature, and SHA-256 of `player.py`).
- **Learner (`learner.py`, `run.py`)** — updates **only** `playbooks/playbook.json` (`hb_by_topic`, `clue_directness`, up to 8 general `lessons`, and latest 3 code-filled `good_examples`/`bad_examples`) to target **5–6 of 8 words solved** per persona, with automatic rollback if score drops > `0.08`.

## Requirements

- Python 3.11+ (tested on Python 3.13.14)
- Free [Gemini API key](https://aistudio.google.com/)
- Free [Guardian Open Platform API key](https://open-platform.theguardian.com/access/)

## Setup

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your keys in `.env` (never commit `.env` or print keys):

```env
GEMINI_API_KEY=...
GUARDIAN_API_KEY=...

# Models used for the logged training and evaluation runs:
CREATOR_MODEL=gemini-3.1-flash-lite
PLAYER_MODEL=gemini-3.5-flash-lite
```

Optional overrides: `LEARNER_MODEL` (defaults to `CREATOR_MODEL`), `LLM_MIN_DELAY_SECONDS` (default `4.0`), `LLM_TIMEOUT_SECONDS` (default `180`). `config.py` defaults to `CREATOR_MODEL=gemini-3.8-flash` and `PLAYER_MODEL=gemini-3.5-flash-lite` if unset in `.env`.

## Structure

```text
config.py      # Paths, models, personas, Guardian section mapping, dates
llm.py         # Single Gemini REST gateway (schema check, cache, 429/5xx handling, counter)
news.py        # Guardian fetcher, HTML strip, dedupe, sensitive-story filter, cache
grid.py        # Deterministic 9x9 8-word backtracking builder & validator
creator.py     # Candidate generation, code verification, own-headline H/B, LLM review, B retries
player.py      # Answer-free PlayerView, hint patterns, 1x ID/length re-ask, SHA-256 hash lock
scorer.py      # External grader: miss streaks, give-up limits, Section 2 format
learner.py     # Per-clue diagnosis, required general lesson, auto examples, rollback
run.py         # Resumable training loop (--rounds, --reset, --estimate) + improvement logs
evaluate.py    # First (v001) vs final (best.json) on unseen dates, 2 repeats each
final.py       # Frozen best.json on 3 dates -> puzzles/final-1..3.json + check_puzzle.py
check_puzzle.py / sample_puzzle.json  # Reference checker & format sample (unmodified)
tests/         # 53 offline unit tests (no live API calls)
playbooks/     # v001.json..v006.json, playbook.json, best.json (v004)
puzzles/       # train-1..5.json, eval-first/final-*.json, final-1..3.json
logs/          # improvement_log.{json,md}, evaluation_results.{json,md}, player_hash_log.jsonl
```

## Verify & Test (Offline, Zero API Calls)

```powershell
python -m pytest -v
python check_puzzle.py sample_puzzle.json
```

Last recorded offline suite: `53 passed in 3.90s`.

## Run Commands

Check estimated calls before any live run:

```powershell
python run.py --estimate
python evaluate.py --estimate
python final.py --estimate
```

1. **5-round training (`2026-12-22` to `2026-12-26`)**

   ```powershell
   python run.py --reset
   ```

   If interrupted by quota or a network timeout, resume without `--reset`:

   ```powershell
   python run.py
   ```

   Validate outputs:

   ```powershell
   python check_puzzle.py puzzles/train-1.json puzzles/train-2.json puzzles/train-3.json puzzles/train-4.json puzzles/train-5.json
   ```

   Observed in the final 5-round run: `165` requests (`29` cache hits, `136` live calls: `38` `gemini-3.1-flash-lite`, `98` `gemini-3.5-flash-lite`, `0` retries). All 5 puzzles printed `PASS`.

2. **Unseen evaluation (`2026-12-28` to `2026-12-30`, 2 repeats each: `v001` vs `best.json` / `v004`)**

   ```powershell
   python evaluate.py --repeats 2
   ```

   Observed in the logged evaluation run: `402` requests (`0` cache hits, `436` live calls including `35` retries: `97` `gemini-3.1-flash-lite`, `339` `gemini-3.5-flash-lite`).

3. **3 final puzzles (`2026-12-31`, `2027-01-01`, `2027-01-02`; run on or after `2027-01-03`)**

   ```powershell
   python final.py
   ```

   Refuses future dates. Writes `puzzles/final-1.json`–`final-3.json`, runs `check_puzzle.py` on each, and saves `logs/final_report.json`.

## Summary of Logged Results

See [SUMMARY.md](SUMMARY.md), [logs/improvement_log.md](logs/improvement_log.md), and [logs/evaluation_results.md](logs/evaluation_results.md):

- **Training best playbook:** `playbooks/best.json` (`v004`, score `0.9333` on training Round 4, tied with `v002`).
- **Evaluation (`v001` vs `v004`, 6 puzzles / 18 persona plays each):**
  - Average score: `0.7889` (`v001`) → `0.8111` (`v004`), delta `+0.0222`.
  - **On-target share (5–6 solved): did NOT improve** — `5/18` (`27.8%`) for both `v001` and `v004` (delta `+0.0%`).

## Git Hygiene

`.gitignore` excludes `.env`, `cache/`, `**/logs/prompts/` (covering both `logs/prompts/` and archived prompt logs containing raw article text), Python caches, and `*.tmp`. Logs (`logs/improvement_log.*`, `logs/evaluation_results.*`, `logs/player_hash_log.jsonl`), playbooks (`playbooks/*.json`), and generated puzzles (`puzzles/*.json`) are left unignored so they can be committed.
