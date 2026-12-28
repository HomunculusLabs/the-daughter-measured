---
tags: [daughter-eim1, brief, runner-astra]
---
# D171 — More probability for 知, but no edge over 見 after 不 or 我

## Verified

**REFUTED for both false alarms.** When neuron n97 responds strongly to 不 (“not”) or 我 (“I”), 知 (“know”) gains more probability points than any other next character. But 見 (“see”) gets a slightly bigger boost relative to where it started. Only after 相 does the average tilt favour 知 over 見, as in 相知 (“know each other”) versus 相見 (“meet”).

A high response usually means the model has just read 相. I kept the earlier cutoff for L1 n97, activation at least 0.714310359104622. Of 2260 high responses in 24576 fresh poems, 1985 were on 相. The 275 others are “false alarms” for that reading rule, not mistakes in the poems. 不 accounted for 139 in 137 poems and 我 for 115 in 109 poems. Both cleared the preregistered minimum of 64 distinct poems.

I kept each prefix fixed and clipped only the part of n97 above the cutoff at the current character. Gains below are intact minus clipped. I scored the vocabulary alone and the final mix with copies from earlier text, both at sampling temperature 0.85 with ＊ blocked. The last column measures the change in log[P(知)/P(見)] per prefix, then averages. Positive favours 知; negative favours 見.

| High response on | Prediction | 知 gain, points | 見 gain, points | Log-ratio change, nats [97.5% interval] |
|---|---|---:|---:|---:|
| 相 | Vocabulary | +0.1713 | +0.0763 | +0.000898 [+0.000615, +0.001192] |
| 相 | Final | +0.1683 | +0.0771 | +0.000639 [+0.000322, +0.000941] |
| 不 | Vocabulary | +0.0731 | +0.0323 | -0.000383 [-0.000746, -0.000040] |
| 不 | Final | +0.0681 | +0.0315 | -0.000490 [-0.000936, -0.000083] |
| 我 | Vocabulary | +0.0583 | +0.0150 | -0.000121 [-0.000352, +0.000099] |
| 我 | Final | +0.0527 | +0.0136 | -0.000320 [-0.000596, -0.000057] |

The predicted 知 preference required a positive gain in points **and** log ratio in both predictions. For 我 the vocabulary direction alone is uncertain. The final ratio changes are tiny: on a geometric average, +0.064% after 相, -0.049% after 不 and -0.032% after 我. Including all 2353 occurrences of 相, even those untouched by clipping, gave +0.1420 and +0.0650 points for 知 and 見, close to the gains of 0.146 and 0.068 in the earlier D102 run.

**What held up in the controls**

- I took 109 disjoint triples of poems, one high case per cue. For each history I tried every ending and each of the actual excesses, always comparing cutoff plus excess against cutoff. The final log-ratio changes were 相 +0.001639, 不 -0.001201 and 我 -0.001076. The vocabulary signs agreed. These are forced comparisons, not natural firing rates.
- Every high case had suitable active neurons in the same layer. I reduced each separately by the same length of contribution to the model state, then averaged within prefix. Compared with those cuts, cutting n97 cost 知 an extra +0.0617 points on 不 and +0.0475 on 我. Yet its final log-ratio effect minus theirs was -0.000980 and -0.003019 respectively, versus +0.005076 on 相.
- I matched high to lower responses on the same cue in different poems by pre-edit 知:見 odds and combined probability in both predictions. At identical imposed activation levels the high histories showed **less** tilt toward 知 on 我 (109 pairs; final difference -0.000427 [-0.000707, -0.000179]). On 不 (137 pairs), the final gap was negative but vocabulary inconclusive. Reducing both from their own natural levels by equal amounts gave negative gaps in both predictions for 不 and 我 (137 and 101 feasible pairs). For 相 only 210/1562 high poems matched; amplification there remains uncertain.

Intervals use 5000 paired bootstrap draws of whole contributing poems or fixed matched groups. The comparisons reuse the same sample. No selection on what came next. Stock replay checked every input; direct edits in the stock forward pass checked the intervention code. Weight and preregistration hashes stayed unchanged.

## What it means

**The neuron helps the pair more than it chooses between them.** After high 不, 知 already had 19.47% of the final prediction versus 8.25% for 見. Giving the pair its measured gain while keeping each prefix’s original split would give 知 +0.06871 points. Changing the split contributed just -0.00065. After 我 the corresponding terms were +0.05272 and -0.00006. Neither redistribution estimate clearly differs from zero in points; unlike the log ratio, it weights a shift more when the pair is likely. Even after 相, shared growth explained 95.3% of the mean 知 gain.

This was not an equal lift to every likely word. On each cue, both 知 and 見 gained more in log probability than the average of the 5 other leading Chinese characters. The final rescaling matters: after 不, holding the divisor at its intact value gives a direct +0.001455 nats toward 知. Recomputing it contributes -0.001838, reversing the sign before copying. After 我, copying contributes a further -0.000199. These are parts of the same next-character calculation, not evidence of a switch at the cutoff or a change in whole-poem phrase counts.

## Open questions

What triggers the false alarms? Exploratory only: 時 immediately preceded 我 in 55/109 high histories versus 0/109 matched lower histories. Before 不 it appeared in 21/137 versus 0/137. Does 時 itself raise n97, or does it mark a longer pattern that does?
