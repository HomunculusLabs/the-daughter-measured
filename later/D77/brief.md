---
tags: [daughter-eim1, brief, runner-astra]
---
# D77 — What the position tables buy

## Verified

Preregistered roles: SUPPORTED, 3/3. The steep head table carries immediate order (A: 3/3); the shallower head table weights a broader neighborhood (B: 3/3); the pointer table controls both how much to copy and where to look (C: 5/5). The clearest behavioral split: removing the first and last tables both increased copying, but short repeats went in opposite directions. No deviations. The original weight hash matched before and after.

Formula recovery: EXACT. The approximate curves in D09 and the mask in D15 can be turned into a generator for every stored bit. All 49152/49152 entries match, including the unused triangle. This identifies a recipe, not uniquely the code that made it.

Let t be the query row, j the key column and k = t − j. The query predicts the character AFTER t. For j > t store −100000 in all tables. Else let f round to IEEE binary32 and let L = f(ln(1 + |k − 1|)), using a double-precision natural log before rounding. Then:

- position.0 (H0 in both layers): −f(f(2.50) × L)
- position.1 (H1 in both layers): −f(f(0.70) × L)
- position.2 (pointer): f(f(0.70) − f(f(0.45) × L))

Negating the product preserves negative zero at k = 1 in the first two tables. Simply evaluating the intercept-minus-product expression in double and casting once misses 1413, 1582 and 4917 entries respectively. Selecting precision/order on k = 0..63 gave no errors on k = 64..127 in any table. Replacing all three by the reconstructions changed neither forward output nor cache at length 128 (maximum absolute difference 0.0).

Experiments. Each ablation zeros the legal entries of one table, not the head, mask or copy mechanism. Fixed readings use 81920 queries in 1024 stock poems. Routing measurements use t = 20..79. Free writing uses 2048 matched seeds per arm, bare `~`, 80 new characters, ＊ blocked, temperature 0.85. Intervals are 95% paired bootstraps over seeds, not individual characters. D09 anchors reproduced (copy budget 0.261, induction 0.808). The accelerated writer matched generate() on 4/4 tested seeds in each arm.

On identical text. Mean KL(stock || ablated) between raw next-character distributions was 0.237636, 0.010497 and 0.014155 nats for position.0, .1 and .2 respectively. Reversing the legal part of each row instead, preserving every score in the row but moving it to the wrong distance, gave 0.375768, 0.038912 and 0.025083. There was no access to future characters. These are distances from the unedited model, not claims about accuracy on training text.

- position.0 pulls both H0s into the immediate neighborhood. Without it, mean attention to the preceding slot fell from 0.452941 to 0.018112, mean lag went from 2.245683 to 24.877110 characters, and mass before the latest `~` rose from 0.065172 to 0.554654. Removing just the L0H0 or just the L1H0 position term gave KL 0.110868 or 0.071714. The change already shows in vocabulary alone (joint removal, KL 0.236116), not just in copying.
- The sign effect changes direction with stanza age. On a 。 at depth 1..5 after an internal `~`, the L0H0 weight on that mark fell from 0.714063 to 0.351053. Raw P(`~` next) rose from 0.161023 to 0.233233. Removing only the L0H0 position term gave 0.228411. This fits the young-stanza brake in D34. But at depth ≥16 the same full position.0 removal lowered closure from 0.166259 to 0.101786; across all 。 it fell from 0.188820 to 0.147814. A whole-table deletion is not a selective cut of the 。→`~` link.
- position.1 weights a wider span. Removing it lowered mean H1 mass at k = 3..10 from 0.296353 to 0.181482 and raised mean lag from 15.401370 to 25.346183. In free writing its distinct-pair change was small and uncertain (-0.003387 [-0.008437, +0.001360]), though it added +0.230957 [+0.119141, +0.341309] stanza marks when removed.
- position.2 has opposing effects. On t = 20..79, raw copy share was 0.300912 stock, 0.197055 without the +0.70 intercept alone, 0.517105 without the distance penalty alone, and 0.382792 with both gone. Removing the entire table lowered copying at t = 0..9 (0.072937 → 0.058122) but raised it at t = 60..79 (0.355480 → 0.474581). The conditional mean lag moved from 17.404591 to 22.145258. On 44079 eligible queries, the top slot still followed an earlier occurrence of the current character: 0.804419 → 0.829556. Thus distance steers the pointer without creating its matching rule.

Order test. On the first 512 stock poems, exchange two distinct past characters, keeping the current character, length and counts fixed. Measure the total variation distance between the next-character distributions before and after that exchange within each model. At lags 1/2 this fell from 0.233331 to 0.067045 without position.0 (fraction lost +0.712661 [+0.701036, +0.723928]). At 4/5 the loss was only +0.149348. Without position.1 the losses were much smaller but reversed in order: +0.028303 and +0.073664. The registered difference of these mid-minus-near losses was +0.608675 [+0.578258, +0.638733]. This means relatively broader, not that position.1 dominates at 4/5. At 16/17 all three removals increased sensitivity. Swaps test sensitivity, not whether either ordering is correct.

Free writing. Distinct = within-poem fraction of distinct adjacent pairs, excluding the prompt. Tandem = fraction of generated positions ending two immediately consecutive copies of a block of width 2..6 (one vote per endpoint, overlaps allowed). Copy is raw probability mass allocated to the pointer, not the fraction of draws proven to be copies. The last column counts newly written stanza marks per poem.

| Intervention | Distinct | Tandem | Copy | `~` |
|---|---:|---:|---:|---:|
| Stock | 0.681838 | 0.039539 | 0.256271 | 3.681641 |
| Zero position.0 | 0.624240 | 0.110889 | 0.320197 | 2.061523 |
| Zero position.1 | 0.678451 | 0.033820 | 0.259657 | 3.912598 |
| Zero position.2 | 0.642584 | 0.027100 | 0.326585 | 3.959961 |
| Change copy amount only | 0.635316 | 0.046777 | 0.330221 | 3.692383 |
| Change copy targets only | 0.689849 | 0.024988 | 0.249461 | 3.988770 |

The last two arms recompute stock and position.2-off on each evolving prefix. One swaps in only the ablated probability of copying (gate); the other swaps in only the ablated distribution over slots conditional on copying (route). Because their histories diverge, an unchanged gate rule need not give the same average gate.

Without position.2, the distinct-pair fraction fell (-0.039254 [-0.043661, -0.034822]), but short tandems also fell (-0.012439 [-0.015814, -0.009259]). Changing amount alone cut distinct pairs (-0.046523) and increased tandems (+0.007239); changing targets alone did the opposite (+0.008010 and -0.014551). These are interventions, not an additive decomposition: the tandem interaction was -0.005127 [-0.008332, -0.001752].

## What it means

The shared shape peaks one place back, not at the current character. Within an ordinary attention softmax a row-wide constant cancels. The pointer's scores, by contrast, compete with vocabulary logits. Its intercept can change how much probability goes to copying without changing the relative order of the copy slots. As the page fills, the distance penalty restrains the growing field of alternatives.

The two ways of getting more copying produce different poems. Remove the steep head prior and short repeats surge. Remove the pointer prior and she reuses more pairs but repeats fewer blocks immediately. The hybrid arms explain how: more copying promotes repetition, but reaching farther back makes it less local. Measuring only distinct pairs would miss that reversal.

## Open questions

Does losing position.0 start new loops, or make existing loops harder to leave? Test the layer-specific removals with the pointer on and off, separating vocabulary and copied mass at opportunities to start versus extend a repeated block. These probes establish function under intervention, not authorial intent or human judgments of verse quality.
