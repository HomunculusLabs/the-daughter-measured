---
note_type: project-brief
project_id: daughter-eim1
brief_id: D09
date: 2026-12-24
run: runs/20261224-wave1-D09
tags: [project-brief, miso, daughter-eim1]
---
# D09 — Pointer offset preference

**Question (preregistered):** When the pointer copies, how far back does it reach, and is that distance preference the one written in its own position table (`position.2`)?

## Verified (run 20261224-wave1-D09: 24 poems, seeds 1..24, temp 0.85, 1440 generation steps)

Offset k counts back from the character she has just written: k = 0 copies that character again, k = 2 continues a three-character loop (我唱。我唱。). The steps are positions t = 20 to 79 of each poem; earlier ones are left out because they have no far targets to choose from. "Uniform" is what picking any position so far at random would give.

- Prereg verdict: **REFUTED**. The prediction was that at least 0.50 of top copy targets sit at k ≤ 2, and that copy mass follows the table's bias over k = 0..20 with a Spearman correlation of at least 0.70. Both failed, one clearly and one by a hair.
- Near preference, a clear miss: 0.208 of top targets sit at k ≤ 2 (95% interval 0.166 to 0.256). That is 3.05 times uniform (0.068), but far from half.
- Fit to the table, missed by 0.002: the correlation is 0.698 (0.506 to 0.713). Treat this half as undecided. The table gives k = 0 and k = 2 exactly the same bias, and breaking that tie one way gives 0.684, the other way 0.710.

| offset k | 0 | 1 | 2 | 3-5 | 6-10 | 11+ |
| --- | --- | --- | --- | --- | --- | --- |
| share of top targets | 0.020 | 0.043 | 0.145 | 0.300 | 0.154 | 0.338 |
| uniform | 0.023 | 0.023 | 0.023 | 0.068 | 0.114 | 0.749 |
| share of all copy mass | 0.009 | 0.032 | 0.092 | 0.182 | 0.158 | 0.528 |

- The median top target is at k = 5, and over half of the copy mass (0.528) comes from 11 or more characters back. The probability-weighted mean offset is 16.9 (uniform 24.8).
- The two profiles disagree at the near end. The table favours k = 1 most (+0.70), while copy mass peaks at k = 2. The rest of the pointer's score, the part she learned, pushes k = 0 and 1 down (-0.74 and -0.57 nats against its own average) and lifts k = 2 and 3 (+0.43 each).
- With the table taken out of the pointer's score and nothing else changed, the share of top targets at k ≤ 2 is 0.077, about uniform, so the near lean comes from the table. The table usually does not pick the target, though: 0.603 of top targets stay the same without it.
- When the top character appears more than once, she takes its most recent copy 0.650 of the time (chance 0.254). Without the table that is 0.347.
- D01 asked whether the chosen target drifts as material accumulates. With text length it does not: the k ≤ 2 share is 0.219, 0.171 and 0.235 over t 20-39, 40-59 and 60-79. With stanza depth (characters since the last `~`) it moves somewhat farther back: 0.311 at depth 2-5, 0.198 at 16+ (95% interval for the change: -0.208 to -0.020).
- Checks: the mean copy budget over all 1920 steps is 0.261, as in D01. The table's bias at k = 0..3 is +0.39/+0.70/+0.39/+0.21, as on evening 1. The opening `~` is never the top target (0.000). A second script, working step by step from the raw pointer scores, reproduced the headline numbers (`crosscheck.txt`).

**Exploratory**, added after the verdict was known and logged under Deviations in PREREG.md (so were the tie check and the stanza-depth interval above):

- `position.2` is a formula, 0.70 - 0.45 * ln(1 + |k - 1|), with a largest error of 2.3e-07 over every cell the model can use. `position.0` and `position.1`, used by the attention heads, have the same form with slopes 2.50 and 0.70. The model card counts 491,520 of the 638,976 numbers as trainable; the 147,456 left over is exactly the size of the descriptors, the output bias and the three position tables together.
- The learned part follows repetition. Call a target a match when the character before it is the one she has just written. Before the table is added, a match typically gets 58 times the weight of other targets (4.05 nats); the table, between k = 20 and k = 1, is worth a factor of 3.85. 1032 of the 1440 steps have at least one match, and on those the top target is a match 0.808 of the time (chance 0.095).
- The learned part leans only mildly toward recent matches: one at k = 2 is worth 4.62 nats, one at k = 11 or more still 3.76. Matches at k = 0 and 1 count for less (1.81 and 3.40, from only 15 and 42 cases).
- How often matches turn up at each offset tracks the learned part of the profile closely (Pearson 0.968). They are rare at k = 0 and 1 (0.010 and 0.029) and most common at k = 2 and 3 (0.111 and 0.114).

## What it means
Repetition picks the target; distance mostly settles ties. She looks for an earlier place where the character she just wrote appeared, and copies what came next there, even from far back. When there are several such places, the table does most of the work of tipping her toward the latest one. The peak at k = 2 is her short phrases showing through: in a line like 我唱。你唱。 the current character last appeared three characters back.

The table looks hand-set, not learned: round constants, one formula used three times, and a size that fits the untrained remainder on the model card. If so, the +0.70 at k = 1 is a design choice that training then worked against, since copying from k = 0 doubles a character and copying from k = 1 writes x-y-x. For later briefs: a position table shows what she was given. What she learned shows in the attention and copy patterns.

## Open questions
- The fit to the table is unresolved at 24 poems: 0.097 of bootstrap resamples reach 0.70. A rerun on fresh seeds could test k = 0..1 and k = 2..20 separately; over k = 2..20 alone the correlation is already 0.954 (exploratory).
- Is D01's rising copy budget just a rising chance of a match? The mean budget is 0.372 when the current character has appeared before and 0.165 when it has not (exploratory). Redo D01's stanza-depth profile with that held fixed.
- Evening 1 found L1H0 looking 3-5 back, yet it shares `position.0`, the steepest table (slope 2.50), with L0H0. What does its learned part see that beats that bias?
- Zeroing the table raises the copy budget on the same text from 0.313 to 0.391. Would she loop more in free generation without it? A possible follow-up to D06.
