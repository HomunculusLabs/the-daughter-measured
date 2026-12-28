---
tags: [daughter-eim1, brief, runner-astra]
---
# D105 — 想你 or 想唱? Less “you” doesn’t mean more “sing”

## Verified

**PARTIALLY SUPPORTED, 2/3.** Change 我想 to 我不想 and the chance of 你 next falls from 31.37% to 15.01%. But 唱 also slips, from 0.82% to 0.78%. 不, 沒 and 別 do form a distinctive group in what follows 想 overall. They don’t make a common switch from people to actions.

I took 512 different poem openings through a clause boundary, none a prefix of a poem in D100. On every one I supplied both 我 and 你, then either nothing, one of 不沒別, or a single modifier from the original panel C (也還又只真再) or replacement B (都就很曾總更). I supplied the indicated frame even if unlikely and read the next character at temperature 1, with ＊ blocked. Subjects and members of a group count equally. The panels match length, not frequency or grammatical fit.

**What followed.** Person starts P = 我你妳她他君汝吾. Action-like starts A = 唱聽說寫走去來看見回喚問. The first two columns are absolute probabilities after 想. The others give the action share among just those alternatives, A/(P+A), calculated on each prompt before averaging. 想要 and 想起 are separate supplied frames, not classified as actions after 想.

| Insert | P after 想 | A after 想 | Share after 想 | After 想要 | After 想起 |
|---|---:|---:|---:|---:|---:|
| Nothing | 35.13% | 11.28% | 24.83% | 32.11% | 55.08% |
| 不 | 21.64% | 9.52% | 30.65% | 31.27% | 58.78% |
| 沒 | 16.39% | 13.46% | 45.00% | 31.41% | 56.43% |
| 別 | 21.38% | 11.91% | 35.82% | 35.76% | 62.90% |
| Trio | 19.81% | 11.63% | 37.16% | 32.81% | 59.37% |
| C | 23.47% | 12.55% | 35.85% | 30.40% | 58.25% |
| B | 27.25% | 9.67% | 26.64% | 29.05% | 54.75% |

**Replication and robustness passed.** Compare how much next-character probability must move between each pair of modifiers on the same prompt (total variation). The score is the average distance across groups minus the average of their two within-group distances. A trio must rank in the top four, score above 0.005 and have each member closer on average to its partners than to controls. The shorter blank arm stays out of this ranking.

| After 想 | Rank vs C | Rank vs B |
|---|---:|---:|
| Full distribution | 1/84 | 2/84 |
| Condition on Han characters only | 2/84 | 1/84 |
| Remove direct copying on the same text | 1/84 | 1/84 |
| Both restrictions | 2/84 | 1/84 |
| Person vs action choice alone | 75/84 | 9/84 |

On C, the full score here was +0.033763, first in 5000/5000 background resamples. Across all ways to choose six of the pooled controls, the trio passed all four distribution tests for 904 of 924 panels. On action share alone it passed 0/924, with or without copying. These are overlapping panels and fixed-list ranks, not independent trials or p-values. Other groups also pass: 都就總 led the full comparison on B.

**Common action shift failed.** Against the blank, the trio gained +12.33 percentage points of action share, mostly by losing person starts (-15.32 points) rather than adding actions (+0.35). Against B it gained +10.52 points; against C just +1.31 [+1.18, +1.44]. The individual differences vs C were 不 -5.19, 沒 +9.15, 別 -0.03 points. Removing copying left the trio at +1.44 [+1.33, +1.55] vs C. The registered test required a gain above five points throughout the 99% interval against every comparator, with every marker positive, on both readouts. Intervals resample whole backgrounds within the original subject strata, not words or model weights.

**Longer frames differ.** After 想要 the full stock rank was 1/84 on both panels, but without copying it was 21/84 on C and 2/84 on B. After 想起 even the stock ranks were 20/84 and 26/84. These are descriptive checks. The apparent action advantage for 想起 over 想要 was opposite my prediction.

## What it means

**A character can belong to the wrong phrase.** In 280000 separate spontaneous poems from the stock D53 archive at temperature 0.85, 757/850 action-list hits after 想起 were 來. In 想起來了。 it can finish “now I remember,” not introduce “come.” As a post hoc check, leaving 來 out of the action list took the blank-arm shares after 想起 and 想要 to 19.95% and 20.79%, respectively. The big difference vanished. This is a sensitivity check, not a corrected sense count.

The other side is ambiguous too. The sample includes 我想你。 but also 我想你來。 (“I want you to come” is possible), 想你的聲音。 and 我想唱你名字。 Among 23320 person starts with another character available, 15.81% continued with 的 and 7.42% with an action-list character. Conversely, 我不想叫了。 has a plausible action outside the list. At boundaries followed by 我 or 你, the archive had 140 instances with 不想, 4 with 沒想 and 0 with 別想. The forced comparisons are not typical frequencies of those constructions.

**What did group them?** On C the person and action characters together supplied only 13.59% of the signed full score. Exploratory breakdown: 的 was the largest term (+0.012401); its mean probability after 想 was 0.08902 for the trio vs 0.04421 for C. Conditioning it out still left rank 4/84. On B the largest term was 你 instead. Similar ranks need not have the same explanation.

Reproduce locally with `dpy analyze.py`, then `dpy explore.py` for the labeled addendum and percentage formatting. Live suppression of copy logits matched the subtraction check on 3072 readouts. Weight and preregistration hashes stayed unchanged.

## Open questions

Does the extra 的 in 不想的 lead into a noun phrase, or does the model tend to stop there? Compare what comes after 的 with the same modifiers around other verbs before treating it as a pattern specific to 想.
