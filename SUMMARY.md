# Crossword Engine That Learns — Summary

## 1. How it works

A creator turns one day's news into an 8-word, 9×9 crossword using a written playbook of targets, style settings, and lessons. A separate player solves it as three news-reader personas, each aiming for 5 or 6 words out of 8. After each round, a learner reads the plays and updates only the playbook, rolling back when the score drops clearly.

## 2. Key choices

- **Models:** The Flash creator (`gemini-3.8-flash`, then `gemini-3.5-flash`) hit demand spikes and its daily quota, so creator and learner moved to `gemini-3.1-flash-lite`; the player stayed fixed on `gemini-3.5-flash-lite`.
- **News:** Daily Guardian articles sorted by section into sports, entertainment, and current affairs, filtering out sensitive stories.
- **Code-built grid:** Backtracking search places words, checks connectivity, blocks accidental runs, and numbers clues; the model never places letters.
- **Frozen player:** The player is never given the answers, never learns between puzzles, and receives no right/wrong feedback.
- **Rejected:** LLM-placed grids, agent frameworks, in-player scoring, and code or prompt self-modification.

## 3. What the creator learned

Over 5 training rounds (`2026-12-22` to `2026-12-26`), `v004` tied `v002` at the top score (`0.9333`) and became `playbooks/best.json`. From `v001` to `v004`, sports shifted from 2 headline / 1 body to 1 headline / 2 body (overall target `5/3` to `4/4`), clue directness changed from `balanced` to `indirect`, and 3 solved examples were saved (0 unsolved). Two new lessons were added, urging specific, verifiable, multi-fact background details for body clues instead of headline recall. Those lessons were not tested individually.

Earlier runs had a bug where lessons and examples were optional and never chosen. Requiring one general lesson per round and filling examples in code fixed this before restarting from `v001`. During the run, the learner rolled back twice after score drops: Round 3 (`0.9333` to `0.7333`) and Round 5 (`0.9333` to `0.6667`).

## 4. Did it improve?

On 3 unseen dates (`2026-12-28` to `2026-12-30`, 2 repeats each, 18 persona plays per playbook):

| Playbook | Avg solved | Avg score | Too easy (>6) | Too hard (<5) | On target (5–6) |
|---|---:|---:|---:|---:|---:|
| `v001` | 6.94 | 0.7889 | 13/18 | 0/18 | 5/18 (27.8%) |
| `v004` | 5.89 | 0.8111 | 9/18 | 4/18 | 5/18 (27.8%) |

It did **not** improve reliably: average score rose `+0.0222`, but the on-target share stayed flat at `5/18`, with more too-hard plays (`4` vs `0`) and give-ups (`2` vs `0`).

**Final puzzles (`v004`, S/E/CA, all PASS):** `2026-12-27`: `7/4/5` (0 gave up); `2026-12-31`: `7/6/7` (0 gave up); `2027-01-01`: `6/4/3` (0 gave up) — 3/9 on target. (Early archived trial `2026-12-21`: `2/0/4`, sports and entertainment gave up.)

## 5. Why, and next step

One puzzle per round is noisy. Headline/body (`H/B`) targets were often missed (3 of 5 training rounds relaxed the mix; 3 of 12 evaluation puzzles missed total `H/B` counts), and `H/B` is a rough difficulty measure. **Next step:** test several puzzles per playbook before changing it.

## 6. How the player differs from a person

- Knows broad facts beyond its persona's topic even with headlines only.
- Tries each clue once instead of skipping and returning with crossing letters.
- Uses fixed miss-streak limits (3, 4, 6) rather than real frustration or insight.
- Reads full topic articles verbatim instead of skimming unevenly.
- Has made spelling and word-length mistakes, so it is not free of human-like slips.
