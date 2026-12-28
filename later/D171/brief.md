---
tags: [daughter-eim1, brief, runner-astra]
---
# D171 — More probability for 知, but no edge over 見 after 不 or 我

## Verified

**A preference for 知 over 見 on both kinds of false alarm: REFUTED.** When neuron n97 responded strongly to 不 (“not”) or 我 (“I”), 知 (“know”) had the largest **average gain in probability points** of any next character in this sample. But relative to their starting probabilities, 見 (“see”) gained slightly more than 知 in the final prediction. Of the cues tested, only 相 tilted the average toward 知 over 見, as in 相知 (“know each other”) versus 相見 (“meet”).

A high response usually meant the model had just read 相. The test kept the earlier cutoff for L1 n97: activation at least 0.714310359104622. Of 2260 high responses in 24576 fresh poems, 1985 were on 相. The 275 others are “false alarms” for that reading rule, not mistakes in the poems. 不 accounted for 139 in 137 poems and 我 for 115 in 109 poems. Both cleared the preregistered minimum of 64 distinct poems.

The model wrote from `~` at temperature 0.85 with ＊ blocked. The analysis held each prefix fixed and clipped only the part of n97 above the cutoff at the current character. Gains are intact minus clipped, averaged over high occurrences. The vocabulary-only prediction and the final prediction including copies both use the same temperature and mask. The last column averages the change in log[P(知)/P(見)] computed separately on each prefix. Positive favours 知; negative favours 見.

| High response on | Prediction | 知 gain, points | 見 gain, points | Log-ratio change, nats [97.5% interval] |
|---|---|---:|---:|---:|
| 相 | Vocabulary | +0.1713 | +0.0763 | +0.000898 [+0.000615, +0.001192] |
| 相 | Final | +0.1683 | +0.0771 | +0.000639 [+0.000322, +0.000941] |
| 不 | Vocabulary | +0.0731 | +0.0323 | -0.000383 [-0.000746, -0.000040] |
| 不 | Final | +0.0681 | +0.0315 | -0.000490 [-0.000936, -0.000083] |
| 我 | Vocabulary | +0.0583 | +0.0150 | -0.000121 [-0.000352, +0.000099] |
| 我 | Final | +0.0527 | +0.0136 | -0.000320 [-0.000596, -0.000057] |

The predicted preference required positive lower bounds for both the 知 point gain and the log-ratio change in both predictions. The final log-ratio interval lies below zero for each false-alarm cue. For 我 the vocabulary direction alone remains uncertain. The final effects are tiny: the geometric mean 知:見 ratio changed by +0.064% after 相, -0.049% after 不 and -0.032% after 我. Including all 2353 occurrences of 相, even those untouched by clipping, gave +0.1420 and +0.0650 points for 知 and 見, close to the earlier D102 gains of 0.146 and 0.068.

**Controls**

- Equal doses across cues. Each of 109 disjoint triples combined a high case on 相, one on 不 and one on 我 from different poems. Each history was tried with every ending and each of the actual excesses, comparing cutoff plus excess against cutoff. The final mean log-ratio changes were 相 +0.001639, 不 -0.001201 and 我 -0.001076. The vocabulary signs agreed. These are forced comparisons, not natural firing rates.
- Other active neurons. All 2239 high cases on the tested cues had eligible controls in the same layer. Reducing each separately removed the same length of contribution to the model state as clipping n97. Against the average control within each prefix, clipping n97 cost 知 an extra +0.0617 points on 不 and +0.0475 on 我 in the final prediction. Yet its final log-ratio effect minus theirs was -0.000980 and -0.003019 respectively, versus +0.005076 on 相.
- Matched histories. The first high response per poem and cue was matched where possible to a lower response on the same cue in another poem, by pre-edit 知:見 odds and combined probability in both predictions. With identical imposed activation levels, high histories showed **less** tilt toward 知 on 我 (109 pairs; final high-minus-lower difference -0.000426 [-0.000707, -0.000179]). On 不 (137 pairs) the final gap was negative but vocabulary inconclusive. Reducing both from their own natural levels by equal amounts gave negative gaps in both predictions for 不 and 我 (137 and 101 feasible pairs). For 相 only 210/1562 high poems matched; amplification there remains uncertain.

The intervals are marginal, from 5000 paired bootstrap draws of whole contributing poems or fixed matched groups. The comparisons reuse the sample. No examples were selected by what the model wrote next.

## What it means

**The neuron helps the pair more than it chooses between them.** After high 不, 知 already had 19.47% of the intact final prediction versus 8.25% for 見. Giving the pair its measured gain while keeping each prefix’s intact split would give 知 +0.06871 points. Changing the split contributed just -0.00065. After 我 the corresponding terms were +0.05272 and -0.00006. Neither redistribution estimate clearly differs from zero in points. Unlike the log ratio, this measure weights a shift more when the pair is likely. Even after 相, shared growth accounted for 95.3% of the mean 知 gain.

The lift was not uniform across likely words. The test compared each word’s log-probability gain with the mean gain of the 5 leading alternatives among Chinese characters, excluding 知 and 見. Averaged over prefixes, both 知 and 見 beat that comparison for every tested cue. The final rescaling matters: after 不, holding the divisor at its intact value gives a direct +0.001455 nats toward 知. Recomputing it contributes -0.001838, reversing the sign before copying. After 我, copying contributes a further -0.000199. These are parts of the same next-character calculation, not evidence for a switch at the cutoff or a change in whole-poem phrase counts.

## Open questions

What triggers the false alarms? Exploratory only: 時 immediately preceded 我 in 55/109 high histories versus 0/109 matched lower histories. Before 不 it appeared in 21/137 versus 0/137. Does 時 itself raise n97, or does it mark a longer pattern that does?

## Verification

Fresh same-model check, separate code. Stock replay matched all 1966080 draws. Rebuilt the matches and triples, recomputed 10564 intervention pairs and 43748 matched neuron reductions with the stock forward pass, and reproduced 457/457 registered intervals at the original precision. The weights and preregistration hashes were unchanged. No change to the registered verdict.

- Corrected double rounding of the matched 我 final log-ratio gap. The ledger mean -0.0004264660677328483 rounds directly to -0.000426, not -0.000427. The original compact table rounded the already printed -0.0004265 again. The interval and interpretation stand.
- `corrected_compact.txt` also fixes the lower endpoints in the compact table for the 相 vocabulary redistribution (+0.00735), 相 final active-control log-ratio gap (+0.004584), 相 final local matched gap (-0.000528) and 不 vocabulary crossed log ratio (-0.001418). These display corrections do not affect the registered tables or event files.
- Specified that the leading gain is a rank of sample means, not a win on every prefix. In a descriptive verifier count, 知 had the largest final point gain on 133/139 high 不 prefixes and 58/115 high 我 prefixes. Limited the control-coverage claim to the tested cues: 21 other high responses were counted but not tested against active controls. The index now specifies the averaged comparison.
