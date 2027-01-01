# Crossword Engine Improvement Log

- **Best playbook version:** v3
- **Best score:** 0.9333 (1.0000 = all 3 personas solved 5 or 6 of 8)

| Round | Date | Playbook | Target H/B | Actual H/B | sports_fan | entertainment_fan | current_affairs_fan | Dist | Score | Rolled Back |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2026-12-22 | v1 -> v2 | 5/3 | 5/3 | 6 | 7 | 7 | 2 | 0.8667 | no |
| 2 | 2026-12-23 | v2 -> v3 | 5/3 | 5/3 | 7 | 7 | 5 | 2 | 0.8667 | no |
| 3 | 2026-12-24 | v3 -> v4 | 4/4 | 4/4 | 6 | 4 | 5 | 1 | 0.9333 | no |
| 4 | 2026-12-25 | v4 -> v5 | 5/3 | 3/5 | 5 | 7 | 4 | 2 | 0.8667 | no |
| 5 | 2026-12-26 | v5 -> v6 | 7/1 | 3/5 | 3 | 4 | 2 | 6 | 0.6000 | yes |

## Round-by-round changes

### Round 1 (2026-12-22)
- **Diagnosis:** The puzzle is currently too easy for entertainment and current affairs fans, who are solving 7/8 words. I need to increase the difficulty by shifting the balance towards more 'H' (Headline-only) clues for those topics, as 'B' (Body-only) clues are being solved at a 100% rate.
- **Change (hb_by_topic):** Increasing the proportion of Headline-only clues for entertainment and current affairs to reduce solve rates for those personas.
- **Change (clue_directness):** Shifting to 'indirect' to make the clues slightly more challenging for all personas, helping to bring the solve counts down into the 5-6 range.

### Round 2 (2026-12-23)
- **Diagnosis:** The puzzle is currently too easy for sports and entertainment fans, who are solving 7/8 words. To increase difficulty, I will shift the clue directness from indirect to balanced and increase the proportion of body-text clues (B) relative to headline clues (H) for sports and entertainment, as the current H-heavy mix is too accessible.
- **Change (clue_directness):** Shifting from indirect to balanced will make the clues slightly more challenging to interpret, helping to lower the solve rate for sports and entertainment fans.
- **Change (hb_by_topic):** Increasing the proportion of body-text clues (B) for sports and entertainment forces fans to rely on deeper article content rather than just headlines, which should reduce the solve rate to the target 5-6 range.

### Round 3 (2026-12-24)
- **Diagnosis:** The entertainment_fan is struggling (4/8) because their topic-specific clues are too hard, particularly the body-of-article clues which have a 0% solve rate. I will shift the entertainment mix to favor headlines (H) to make it more accessible.
- **Change (hb_by_topic):** Increase the proportion of headline-based (H) clues for entertainment to improve solve rates for the entertainment_fan, while maintaining the overall balance.
- **Change (hb_by_topic):** Adjusting entertainment to 3H/0B to meet the target solve rate.

### Round 4 (2026-12-25)
- **Diagnosis:** The entertainment fan is solving too easily (7/8), while the current affairs fan is struggling (4/8). The current affairs fan failed to solve any 'B' (body-text) clues, suggesting these are too obscure or difficult to infer from the headline alone. I will shift the entertainment mix toward more headlines (H) to increase difficulty and shift the current affairs mix toward more headlines (H) to improve solve rates for that persona.
- **Change (hb_by_topic):** Adjusting the mix to increase headline (H) frequency for current affairs to help the persona solve more, and increasing headline (H) frequency for entertainment to make it slightly harder.
- **Change (clue_directness):** Shifting to direct clues to help the current affairs fan solve more consistently while maintaining the challenge for others.

### Round 5 (2026-12-26)
- **Diagnosis:** The current puzzle is too hard across all personas. The solve rates for Headlines (H) are significantly lower than for Body (B) clues. To improve performance, I will shift the balance toward more Body-based clues and increase the directness of the clues to help the personas solve more words.
- **Rollback:** Score dropped from best 0.9333 to 0.6000 (margin 0.0800); reverted to best playbook v3 before proposing a different change.
- **Change (hb_by_topic):** Increasing the proportion of Body (B) clues relative to Headlines (H) to make the content more accessible, as B clues are easier for personas to solve.
- **Rejected proposals:** [{'field': 'clue_directness', 'reason': 'Change matches a previously rolled-back attempt.'}]
