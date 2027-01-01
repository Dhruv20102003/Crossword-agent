# Crossword Engine Improvement Log

- **Best playbook version:** v1
- **Best score:** 0.9333 (1.0000 = all 3 personas solved 5 or 6 of 8)

| Round | Date | sports_fan | entertainment_fan | current_affairs_fan | Dist | Score | Playbook | Rolled Back |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | 2026-12-22 | 4 | 5 | 5 | 1 | 0.9333 | v1 -> v2 | no |

## Round-by-round changes

### Round 1 (2026-12-22)
- **Diagnosis:** sports_fan was slightly below target at 4/8 solves due to missing the sports body clue (7A), where guessing 'DUAN' instead of 'TWIN' caused a failure. Sports headline clues (H) had a 100% solve rate across all personas. Converting the 1 sports body word to a sports headline word will raise sports_fan's score to 5 while keeping entertainment_fan and current_affairs_fan within the target range of 5-6 solves.
- **Change (hb_by_topic):** Shift sports count from 2 Headline / 1 Body to 3 Headline / 0 Body to increase sports_fan's solve count by 1 without over-simplifying the puzzle for other personas.
