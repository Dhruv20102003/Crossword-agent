# Crossword Engine Improvement Log

- **Best playbook version:** v1
- **Best score:** 0.4667 (1.0000 = all 3 personas solved 5 or 6 of 8)

| Round | Date | sports_fan | entertainment_fan | current_affairs_fan | Dist | Score | Playbook | Rolled Back |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | 2026-12-22 | 3 | 2 | 2 | 8 | 0.4667 | v1 -> v2 | no |

## Round-by-round changes

### Round 1 (2026-12-22)
- **Diagnosis:** All three personas failed to reach the target band (sports_fan: 3, entertainment_fan: 2, current_affairs_fan: 2), making the puzzle too hard overall. Headline-based clues had a dismal 14.3% solve rate compared to 62.5% for body-based clues, causing early give-ups. Direct clueing and shifting more words from headlines to body articles in domain topics will boost solve rates toward 5-6 solved per persona.
- **Change (clue_directness):** Switch clue directness from balanced to direct to make word definitions clearer and easier for readers to solve.
- **Rejected proposals:** [{'field': 'hb_by_topic', 'reason': "hb_by_topic must have keys exactly ['sports', 'entertainment', 'current_affairs']."}]
