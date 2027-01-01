# Crossword Engine Improvement Log

- **Best playbook version:** v4
- **Best score:** 0.9333 (1.0000 = all 3 personas solved 5 or 6 of 8)

| Round | Date | Playbook | Target H/B | Actual H/B | sports_fan | entertainment_fan | current_affairs_fan | Dist | Score | Rolled Back |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2026-12-22 | v1 -> v2 | 5/3 | 5/3 | 6 | 7 | 7 | 2 | 0.8667 | no |
| 2 | 2026-12-23 | v2 -> v3 | 4/4 | 5/3 | 4 | 5 | 5 | 1 | 0.9333 | no |
| 3 | 2026-12-24 | v3 -> v4 | 4/4 | 6/2 | 7 | 8 | 7 | 4 | 0.7333 | yes |
| 4 | 2026-12-25 | v4 -> v5 | 4/4 | 2/6 | 4 | 5 | 5 | 1 | 0.9333 | no |
| 5 | 2026-12-26 | v5 -> v6 | 5/3 | 5/3 | 1 | 4 | 6 | 5 | 0.6667 | yes |

## Round-by-round changes

### Round 1 (2026-12-22)
- **Diagnosis:** The puzzle is currently too easy for entertainment and current affairs fans, who are solving 7/8 clues. The sports fan is on target at 6/8. I need to increase the difficulty by shifting the balance toward more challenging 'B' (Body/Background) clues, which require more specific knowledge, and away from 'H' (Headline) clues, which are often easier to guess from general context.
- **Change (hb_by_topic):** sports: `2H/1B` -> `1H/2B` — *Reason:* Increasing the proportion of background (B) clues relative to headline (H) clues to raise the difficulty level for entertainment and current affairs fans.
- **Change (clue_directness):** `balanced` -> `indirect` — *Reason:* Shifting from balanced to indirect to make the clues less straightforward and harder to solve for casual readers.
- **Change (add_lesson):** lessons `3` -> `4`; added: "For background-focused clues, prioritize specific, verifiable details over general descriptions to increase the cognitive load for the solver." — *Reason:* The current 'B' clues are being solved too easily; adding more specific, granular detail will make them more challenging for non-experts.

### Round 2 (2026-12-23)
- **Diagnosis:** The sports_fan is struggling because the sports clues are too heavily weighted toward Headlines (H), which are harder to solve without full article access. Increasing the proportion of Background (B) clues for sports will allow the sports_fan to leverage their full article access to solve more items.
- **Change (hb_by_topic):** sports: `1H/2B` -> `1H/2B` — *Reason:* Shift sports clues toward background (B) to leverage the sports_fan's full article access and improve their solve rate.
- **Change (clue_directness):** `indirect` -> `balanced` — *Reason:* Shift to balanced directness to make clues slightly more accessible while maintaining the challenge.
- **Change (add_lesson):** lessons `4` -> `5`; added: "Balance headline-based clues with background-focused clues to ensure solvers with full article access can utilize their deeper knowledge to solve more complex items." — *Reason:* The current distribution relies too heavily on headlines, which limits the advantage of full article access for specific topic fans.

### Round 3 (2026-12-24)
- **Diagnosis:** The puzzle was too easy across all personas, with too many headline-based (H) clues which are easier to solve. To increase difficulty, I need to shift the balance toward background-based (B) clues and increase the clue directness to 'balanced' to make the clues slightly more challenging.
- **Rollback:** Score dropped from best 0.9333 to 0.7333 (margin 0.0800); reverted to best playbook v2 before proposing a different change.
- **Change (add_lesson):** lessons `4` -> `5`; added: "Incorporate more specific, non-obvious background details that require synthesis of multiple facts rather than simple recall of a single headline." — *Reason:* The current clues are too easily solved by headline recall; requiring synthesis of background information will increase the cognitive load and reduce the solve rate.
- **Rejected proposals:** [{'field': 'changes', 'reason': "All proposed changes were invalid/rejected: [{'field': 'hb_by_topic', 'reason': 'Change matches a previously rolled-back attempt.'}, {'field': 'clue_directness', 'reason': 'Change matches a previously rolled-back attempt.'}]"}]

### Round 4 (2026-12-25)
- **Diagnosis:** The sports_fan is struggling (4/8) because the current mix is too heavy on background clues (B) and lacks enough headline-based (H) clues to anchor their knowledge. Increasing the headline-based ratio for sports while maintaining the current balance for others will help stabilize the solve rates.
- **Change (hb_by_topic):** sports: `1H/2B` -> `2H/1B` — *Reason:* Increasing the headline-based (H) ratio for sports to help the sports_fan reach the target solve range of 5-6.
- **Change (add_lesson):** lessons `5` -> `6`; added: "Ensure that background-focused clues provide at least one clear, objective anchor point that links directly to the subject's primary field of activity." — *Reason:* Solvers are missing background clues because they lack sufficient context to bridge the gap between the specific detail and the answer; an anchor point provides the necessary mental hook.
- **Rejected proposals:** [{'field': 'clue_directness', 'reason': 'Change matches a previously rolled-back attempt.'}]

### Round 5 (2026-12-26)
- **Diagnosis:** The current difficulty is too high, particularly for background-based clues (B), which have a near-zero solve rate. Sports and entertainment fans are struggling because they rely on background details that are too obscure or require too much synthesis. I need to shift the balance toward headlines (H) to ensure they can solve at least 5 words, while keeping the current_affairs_fan on target.
- **Rollback:** Score dropped from best 0.9333 to 0.6667 (margin 0.0800); reverted to best playbook v4 before proposing a different change.
- **Change (add_lesson):** lessons `5` -> `6`; added: "For background-focused clues, ensure the key detail is explicitly mentioned in the primary headline or lead paragraph of the source article to facilitate easier recall." — *Reason:* Background clues are currently too difficult because they require synthesis of details not immediately present in the main narrative, causing solvers to give up.
- **Rejected proposals:** [{'field': 'changes', 'reason': "All proposed changes were invalid/rejected: [{'field': 'hb_by_topic', 'reason': 'hb_by_topic total words must equal 8, got 9.'}, {'field': 'clue_directness', 'reason': 'Change matches a previously rolled-back attempt.'}]"}]
