---
tags: [daughter-eim1, brief, runner-astra]
---
# D182 — Random splits get the direction right, but reverse far less often

When rescaling changed which part of a character better predicted what came next, the shorter part always took the lead in the real model. Random splits of exactly the same character usually flipped that way too. The surprise was how seldom they flipped at all: in the full model, the real split reversed on 8/48 transitions, while both kinds of random split averaged less than one.

## Verified

The model reads each character as the sum of a projection of its description (P) and a learned character-specific vector (L). P was longer for 44/44 cues. I kept only P, then only L, at the current character on identical prefixes. A win means higher probability for the specified next character, not first place in the vocabulary.

I compared two ways of scaling the survivor: hold the root-mean-square divisors at the intact values, or let them recompute normally. The bare test reads directly into the vocabulary with the count bias. The full test includes both layers and copying, holding or recomputing all five divisors. For each transition I took the log odds of each side’s mean raw target probability, then subtracted L’s from P’s. A clear reversal requires opposite signs and a gap of at least 0.10 nat each way.

I kept all 48 cue–target pairs from D113, including repeats. From 2048 fresh stock poems I sampled up to 160 occurrences per cue without replacement, 6784 distinct positions. They counted whether or not the target followed. In each random panel a cue got one split, shared across histories, targets and tests.

I held the part of P along the intact sum fixed, rotated the perpendicular part uniformly at its original length and subtracted the result from the sum to get its partner. One control used all perpendicular directions. The other restricted them to the leading 58 input directions, accounting for 90.07993% of the intact vocabulary’s squared length. Each control had 199 panels.

| Clear reversals out of 48 | Real | All directions: mean [central 95%] | Input subspace: mean [central 95%] |
|---|---:|---:|---:|
| Bare | 19/48 | 5.739 [2.00, 10.00] | 6.377 [2.00, 11.00] |
| Full | 8/48 | 0.357 [0.00, 2.00] | 0.799 [0.00, 3.00] |

- Frequency: 0/199 random panels reached the real count in each comparison. The registered excess prediction was SUPPORTED in 2/2 readouts against both controls. Each add-one upper-tail rank was 0.005 against a cutoff of 0.0125. This is the simulation’s resolution, not an exact tail probability: each marginal 95% binomial interval for the exceedance chance was [0.00000, 0.01837].
- Direction: every clear real reversal went from P held to L under normal scaling. Among random bare reversals, 98.25% and 98.42% went that way, respectively. In full, 71/71 and 159/159 did. Those are pooled reversals, not counts of panels: 143 and 78 panels respectively had no clear full reversal.
- Stability: the same full reversals survived on all 51208 fresh cue positions: 梨花 風聲 聽見 夢裏 名字 那麼 花開 枝上. The archived D113 replay gave 9; 長長 fell below the margin on fresh poems. In 400 paired whole-poem resamples of the matched sites, the real full count exceeded each random mean 400/400 times. Central 95% intervals for the excess were [6.61, 9.65] and [6.14, 9.19]. At the stricter 0.25 nat margin the paired counts were 16/48 bare and 5/48 full; the latter was 4/48 using all sites.

Checks before comparison: maximum absolute error in either component length was 3.33e-16 and in any sum coordinate 2.78e-17. Recombining the parts recovered intact probabilities to 5e-16 bare and 1.78e-15 full. Stock generation matched 3/3 spot checks. Direct prefix replays agreed for both scaling rules, including both random families. Weights and preregistration hashes were unchanged. No design deviations. Per-split probabilities are in splits.tsv.gz; counts are in counts.tsv.

## What it means

The length difference gives the shorter survivor a bigger boost at input. It does not guarantee that the boost goes toward the target. For 聽→見 the full model with divisors held gave P alone 10.9395% versus L alone 4.0672%. With normal scaling that became 18.3013% versus 27.4909%. With the same lengths but random directions in the input subspace, the normally scaled sides averaged 27.5205% versus 11.5006% instead. The intact chance was the same throughout: 34.2402%.

So the one-way pattern can arise without the actual component directions. Its frequency on these selected, predictive transitions does not follow from the preserved geometry alone under either control. These are artificial activation splits, not proposed replacements implementable by a shared descriptor map. The test neither assigns shares of the intact prediction nor estimates a rate for Chinese words in general.

## Open questions

If the split also preserved each part’s alignment with the target against its competitors in the bare readout, would that recover the full reversal rate? Or does the model need other directions that the intervening layers can use?
