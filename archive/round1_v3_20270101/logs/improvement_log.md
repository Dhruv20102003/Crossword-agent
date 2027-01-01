# Crossword Engine Improvement Log

- **Best playbook version:** v1
- **Best score:** 0.8000 (1.0000 = all 3 personas solved 5 or 6 of 8)

| Round | Date | sports_fan | entertainment_fan | current_affairs_fan | Dist | Score | Playbook | Rolled Back |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | 2026-12-22 | 7 | 7 | 7 | 3 | 0.8000 | v1 -> v2 | no |

## Round-by-round changes

### Round 1 (2026-12-22)
- **Diagnosis:** The puzzle is currently too easy for all personas, with most solving 7/8 words. The high solve rate is driven by an over-reliance on headline-level clues (H=21/21) which are too accessible. I will increase the proportion of body-level (B) clues to make the puzzle more challenging.
- **Change (hb_by_topic):** Increasing the number of body-level clues across all topics to increase difficulty and reduce the solve rate to the target 5-6 range.
- **Change (clue_directness):** Shifting to indirect clues to increase the cognitive load required to solve the crossword.
