---
tags: [daughter-eim1, brief, runner-astra]
run: 20261225-burn-D79
---
# D79 — Does L0 n25 pass its vote for 見 to L1 n64?

## Verified

REFUTED as a substantial two-step circuit. There is a positive relay, but it accounts for only 2.640 percent [2.614, 2.665] of n25’s effect on the probability of 見 after 聽. The preregistered bar was 10% in each direction. Both neurons matter much more than the link between them.

I replayed all 21673 prefixes ending in 聽 from 10569 of D26’s 20000 stock poems, whether or not 見 came next. The page stayed fixed. I silenced n25 throughout the prefix and exchanged only n64’s post-ReLU values, position by position, between that run and the intact one. Everything downstream, including normalization and copying, ran again. These are mean next-character probabilities with ＊ blocked at temperature 0.85. Differences were computed before rounding. Brackets are 95% intervals from 4000 paired whole-poem bootstrap draws.

| Intervention | P(見) | What changed |
|---|---:|---|
| Intact | 0.406119 | Reference |
| Silence n25 | 0.362371 | Lost 4.3748 percentage points |
| Silence n64 instead | 0.354807 | Lost 5.1312 points |
| Silence n25, restore n64 to its intact values | 0.363579 | Recovered 0.1209 points [0.1189, 0.1228] |
| Keep n25, give n64 its values from the n25-off run | 0.405018 | Lost 0.1101 points [0.1083, 0.1119] |

The rescue recovered 2.763 percent of the n25 loss; cutting only the path cost 2.518 percent. Their average is the headline share, not a fraction of all 見. Both effects were positive, both clearly below the bar. This was not an insensitive test: with n25 already absent, removing n64 outright cost 0.054597 in probability, 12.480 times the bar.

Silencing n25 barely changed n64. Its mean activation fell from 0.800026 to 0.781951; its firing rate fell from 0.992248 to 0.990357. The mean absolute relay effect (0.001160) was almost identical to the signed mean (+0.001155), so large opposing effects were not canceling out. Its share stayed small at the first 聽 (2.579 percent), later ones (2.743 percent), with n25 only halved (2.478 percent), and on 10000 other poems at temperature 1.0 (2.979 percent).

Secondary path tests:

- The weak link is direct. Of the loss when cutting this path on an intact background, +0.001149 came through the residual input to n64 and -0.000047 through changed attention, averaging the two orders of substitution. Patching only the current n64 gave +0.001165 versus +0.001155 for the whole prefix.
- Before the ReLU, n25’s direct projection contributed +0.042251 at fixed scale, but input normalization took back 0.023029. This is not an unusually strong connection. Holding attention fixed and substituting other L0 output directions at n25’s own strength and timing, the actual direction ranked 24/128 by signed change in n64 activation and 85/128 by magnitude.
- D32’s broader lead fares better. The shares through n51 and n117 alone were 8.140 and 4.756 percent. Exchanging n64, n51 and n117 together carried 15.543 percent [15.479, 15.608]. That is a joint patch, not a sum.
- In a sweep of all L1 receivers on 851 steps in the first 400 eligible main poems, n51 ranked 1/128 by signed relay effect and n64 ranked 7/128. No single receiver cleared the bar in both directions, even by point estimate. These ranks are descriptive.
- Most of n25’s contribution was still in the incoming stream, not in what L1 wrote. At the final residual addition, swapping the incoming stream, L1 heads and L1 MLP in all orders allocated +75.574, -3.076 and +27.502 percent respectively. This split shares nonlinear interactions across orders; it is not a count of tokens assigned to separate causes.

Checks: the reader reproduced D32’s 773 positions on its first 400 eligible poems (P(見) 0.4076, drops +0.0445 and +0.0523). Both swaps matched a stock-forward cache hook on 94 individually truncated prefixes to within 1e-9. D32 was the anchor only, not part of the estimate. Stock weights unchanged; no deviations.

## What it means

聽見 means “hear.” The strongest individual vote for its second character need not be the strongest messenger. When n25 is missing, n64 still supplies most of its usual vote. Restoring that small difference cannot replace what n25 wrote directly into the state the model reads out. The better description is mostly parallel support, with a smaller shared route through several later neurons.

This is not evidence for a general “seeing” mechanism. In an exploratory comparison on the first 2000 main poems, n25’s mean activation was 0.676825 after 聽 but only 0.007126 after 夢 (“dream”). Relative to the baseline probability of 見, the relay added +0.2945% after 聽 versus +0.0239% after 夢. This test measures a single prediction on fixed text, not how the changed page might amplify it in free writing.

## Open questions

What keeps n64 active without n25: the representation of 聽 itself, or a combination of earlier writes?

The receiver sweep found almost opposite shares through n97 and n101 (+5.852 and -5.676 percent). Do those two paths cancel on the same prefixes, or does each matter in different contexts? The averages alone cannot tell.
