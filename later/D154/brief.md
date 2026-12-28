---
tags: [daughter-eim1, brief, runner-astra]
---
# D154 — What follows 疼 when it isn't a person?

Removing likely clause endings didn't break the match. With both person markers and endings excluded, the learned vector for 疼 still came closest to each of 給喚叫教讓 when tested on the 疼 card. For 愛 it came ninth. Yet among intact characters, 疼 came closest to 愛. What changed was the competition.

## Verified

**The interrupted run's pattern REPLICATED.** The model reads a character as a fixed description projected into the model (its “card”) plus a learned vector. Replaying the donor test from `20261225-burn-D26-repl.cut1` reproduced 512/512 selected prefixes and both ranks in 564/564 table rows. This checks that result, not the rest of the draft.

The fresh test took 512 prefixes starting with `~` and containing neither 愛 nor 疼 in the next 15 characters. They were sampled with copying at temperature 0.85. At position 16, each prefix received a test character. The comparison used its next-character probabilities without copying at T=1, including the unknown symbol ＊. Each forecast was normalized over the allowed characters on that prefix. Lower mean Jensen–Shannon divergence in bits means a closer match to the intact target.

The intact test compared 47 characters from verb row 79, excluding 愛. The donor test kept the 疼 card fixed and tried the learned vectors of those same characters, matching their lengths to 疼's. A zero vector was a separate, unranked control. The ordinary targets here are the fixed set 給喚叫教讓.

| Allowed next characters | Intact 疼 vs 愛 | 疼 vector on 疼 vs 愛 | Ordinary targets where that vector ranked first |
|---|---:|---:|---:|
| Exclude person markers | 1/47 | 13/47 | 5/5 |
| Exclude person markers and closures | 1/47 | 9/47 | 5/5 |

With person markers excluded, the registered pattern held in 2000/2000 paired prefix resamples: intact 疼 first for 愛, its vector first for all the ordinary targets but rank 5 or worse for 愛. The exact rank of 13 recurred in 1996/2000 resamples. Both rows' 疼 ranks also held on the stricter 481 prefixes with none of the ordinary targets. With the full vocabulary, the 疼 vector ranked 1/47 for 愛, but its lead over 等 was small: +0.001152 bits, paired 95% interval [-0.001889, +0.004204]. Intervals here are pointwise and describe prefix sampling, not variation across verbs or models.

**Closures as the main explanation: REFUTED.** After dropping the 18 person markers, the 疼 vector on its own card cut distance relative to the mean of its 46 rivals by 0.082617 bits for the ordinary targets and 0.022774 for 愛. The difference, +0.059843 [+0.057459, +0.062365], split into:

- +0.005346 for how much probability went to a closure rather than the remaining characters;
- +0.019834 for which closure it was;
- +0.034663 for which remaining character it was.

The closure terms account for 42.08% of that gap, the remaining characters for 57.92%. Twice the closure contribution minus the gap was -0.009483 [-0.012485, -0.006250] bits, below the majority threshold. The split weights each class by the forecasts' actual masses on each prefix. Reranking after removing closures instead normalizes each forecast afresh. This cost 疼 a top-decile place on 0/5 ordinary targets; the prediction required at least 3/5.

The 16 closure markers include punctuation, layout and particles such as 了 and 嗎. The 350 remaining symbols aren't all content words. Also removing ＊ left the 疼 vector's ranks on its own card unchanged for every target.

**The card matters; half-retention is UNRESOLVED with people excluded.** The same length-matched vectors were crossed with every target card. On cards other than 疼 and the ordinary target's own, the 疼 vector beat the mean rival in 24/25 comparisons and zero in 21/25. It won outright in 3/25, all on the 愛 card. Its mean advantage was +0.040483 bits, retaining 49.00% of its advantage on 疼. Twice the transferred gain minus the original was -0.001651 [-0.003364, +0.000064] bits. That interval crosses zero.

Comparing each ordinary target with 愛 on the same alternative cards, omitting both targets' own cards, gave an average gap of +0.039026 bits. The 疼 card enlarged it by +0.020817 [+0.019351, +0.022309]. After also removing closures, ordinary-target retention fell below half at 45.65% (twice the transferred gain minus the original: -0.007882 [-0.009458, -0.006305]). On the 愛 card specifically, 疼 now ranked first for every ordinary target.

The source scorer matched stock minus copying to 7.771561172376096e-16 maximum absolute error on the fresh checks. Weight and registration hashes held. No departure from the registered tests was found.

## What it means

With person markers excluded, 疼's distance to 愛 was 0.101833 bits in both competitions. Intact 等 was farther away at 0.128518. Put its length-matched vector on the 疼 card and it won at 0.056185. Even zero beat native 疼 at 0.092799. Removing closures flipped that zero comparison (native 0.106674, zero 0.122143), but 等 still won at 0.077733.

One clue is 的. Among the remaining symbols, 愛 gave it 13.06%, 疼 gave it 3.46% and the 等 transplant gave it 8.43%. Other symbols pull differently: 著 took 8.25% after 疼 and 8.77% after 愛, against 3.60% on average after the ordinary verbs. These are conditional forecasts, not counts of what she wrote or evidence that the verbs mean the same thing.

## Open questions

Why does the 愛 card also let the 疼 vector win across the ordinary targets once endings are removed? Would exchanging the shared affection tags transfer that pattern, or does it require the rest of the card?

## Verification

Fresh same-model audit, `20261227-burn-D154-v` against `20261227-burn-D154`. The source registration, analysis and tables stand. The audit regenerated both prefix banks, used stock forward with copy subtraction across the full grid and recomputed the divergence split, ranks and paired intervals. See `rerun.py`, `verify.py` and the verifier's `output.txt` for the replay and the additional counts below.

- Defined what the 2000/2000 resamples reproduced. The exact first table row recurred in 1996/2000; rank 13 for 愛 was not required by the registration.
- Narrowed “donor ranks unchanged” to 疼's ranks. Across all candidates on the 疼 card, removing ＊ changed 47/282 donor–target ranks.
- Clarified the switch on the 愛 card: before removing closures, 疼 won only for 喚叫讓 there; afterwards it won for all the ordinary targets. The corrected follow-up asks about matching forecasts, not predicting the verbs themselves.
- Made the closure-majority and half-retention rules and their precision explicit. No registered decision or index headline changed.
