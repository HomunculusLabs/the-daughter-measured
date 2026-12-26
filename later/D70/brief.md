---
note_type: project-brief
project_id: daughter-eim1
brief_id: D70
date: 2026-12-25
run: runs/20261225-xmas-D70
tags: [project-brief, miso, daughter-eim1, runner-astra]
---
# D70 — The consistency battery

**Question (preregistered):** D68 raised the counts of 16 characters in a copy of the released Daughter. What else changes when she writes? Can the comparison tell us whether she trained on more of those words than the released counts say?

**CONSISTENT.** All seven measurements stayed within their limits. Of 20,000 same-seed pairs, 5,396 part company. Every time, the first difference is the **fork** writing one of the 16. The fork writes 貓 in 108 poems against stock's 1, yet on eligible queries at steps 20–79 the pointer finds an induction match almost as often: 80.06% on stock, 79.97% on the fork.

That checks the edit, **not the history of her training text**. The fork inherited every learned number that might remember that history. A separate comparison using the released model alone favours the released counts under a particular fit, with important qualifications below.

## Verified

Opus ran the experiment (`runs/20261225-xmas-D70`); Astra wrote the documentary brief. The original `verify.txt` says **ALL PASS**. It checks the main battery and planned vector results, **not** the later POSTHOC section of `output.txt`. None of the vector or post-hoc results enters the card verdict.

**Which Daughter.** Stock is the public model. The furnished fork is D68's copy with the output bias raised toward counts suggested by vocabulary order ([[D36 - the missing passages|D36]]). For 妹, *younger sister*, that means 8 → 49. The code and configuration match; 30 of 31 tensors and 368 of 384 columns of the remaining one agree bit for bit. Only the intended bias columns differ. Neither the dictionary nor the learned vectors changed.

**Same page.** When both read stock's poems, final states, pointer scores, the moon neuron's activation and L0H0's attention to the opening `~` matched exactly. The top copy target changed on 0 of 800,000 steps, also zero with the sound sheet removed. The bias comes last: multiply the vocabulary contribution for each edited character by the exponential of its **actual stored bias change**, leave the unnormalized copy scores alone and renormalize. This predicted the checked post-bias quantities to a maximum error of 5.3e-15 (limit 1e-9). The separate check of the bias changes against the intended log count ratios had maximum error 2.8e-07 in the single-precision file.

**Their own pages.** Bare `~`, 80 generated characters, temperature 0.85, matched seeds 70000001..70020000. Main text counts use 20,000 poems per arm; main forward statistics and the separate pointer-off generations use the first 10,000. With identical prefixes, all unedited candidates get the same rescaling. Under this sampler's shared per-character random draws they keep their order; if a different character wins on the fork, it must be one of the 16. That accounts for 5,396 of 5,396 first splits with the pointer on and 3,394 of 3,394 with it off. **After** the split the pages can differ anywhere. In the separate ritual pair (`poem.txt`), stock opens `~色是有。有你~`, the fork `~色髮有。有你~`. They agree again all the way to the end.

**The edit took.** The fork wrote 16 of 16 edited characters more often. 貓 occurred 119 times in those 108 fork poems; D68's rate gave a reference band of 102 to 146 **poems**. The 324 control characters together held at 0.9897 of stock (band 0.98 to 1.02). Don't treat 妹's 11.98× here as a stable multiplier: the post-hoc count (P4) found 575 uses in 258 fork poems, up to 53 in one, against 48 in 34 stock poems.

**The battery.** Each group had to pass on the same page **and** put each whole paired 95% interval inside its registered tolerance on the models' own pages. The run resampled seeds together 2,000 times. All seven groups passed; none was open or suspicious. The largest **point** shift relative to its tolerance was pointer-off entropy, +0.02431 bits out of ±0.057 (43%). Several individual intervals exclude zero. These are per-measure intervals, not a simultaneous confidence region or proof that nothing moved.

| Own pages | Stock | Fork | Fork minus stock [95%] | Tolerance |
|---|---:|---:|---:|---:|
| a1 Top copy target is an induction match, % of eligible queries | 80.06 | 79.97 | -0.08 [-0.16, -0.00] | ±0.6 |
| a2 Cue discrimination, nats | -0.1837 | -0.1733 | +0.0104 [+0.0044, +0.0166] | ±0.044 |
| a3 Same, excluding row 97 | -0.0756 | -0.0577 | +0.0180 [+0.0089, +0.0271] | ±0.044 |
| b1 Copy budget, mean | 0.2553 | 0.2554 | +0.0000 [-0.0006, +0.0007] | ±0.008 |
| b2 At `~` | 0.1062 | 0.1051 | -0.0011 [-0.0016, -0.0006] | ±0.008 |
| b3 One character later | 0.1206 | 0.1189 | -0.0016 [-0.0023, -0.0009] | ±0.008 |
| b4 At 2-3 | 0.1830 | 0.1821 | -0.0009 [-0.0016, -0.0002] | ±0.008 |
| b5 At 4-7 | 0.2172 | 0.2164 | -0.0008 [-0.0015, -0.0001] | ±0.008 |
| b6 At 8-15 | 0.2526 | 0.2520 | -0.0006 [-0.0013, +0.0001] | ±0.008 |
| b7 At 16+ | 0.3463 | 0.3459 | -0.0003 [-0.0017, +0.0010] | ±0.008 |
| b8 Rise, 16+ minus 2-3 | 0.1633 | 0.1639 | +0.0006 [-0.0010, +0.0022] | ±0.008 |
| b9 Rise at equal absolute position, 3+ generated `~` | 0.0702 | 0.0709 | +0.0007 [-0.0011, +0.0027] | ±0.008 |
| c1 Distinct bigrams, share | 0.6831 | 0.6855 | +0.0024 [+0.0018, +0.0030] | ±0.015 |
| c2 Same, pointer off | 0.8176 | 0.8198 | +0.0022 [+0.0017, +0.0028] | ±0.015 |
| c3 Raw next-character entropy, bits | 4.221 | 4.241 | +0.019 [+0.016, +0.023] | ±0.057 |
| c4 Same, pointer off | 4.568 | 4.592 | +0.024 [+0.022, +0.026] | ±0.057 |
| c5 愛你 per poem | 1.467 | 1.452 | -0.014 [-0.024, -0.005] | ±0.148 |
| c6 Same, pointer off | 1.853 | 1.842 | -0.011 [-0.022, +0.000] | ±0.191 |
| d1 Rhyme tilt, 19 sheet rows plus fallback | 1.077 | 1.084 | +0.007 [-0.002, +0.017] | ±0.041 |
| d2 Rhyme tilt, 13 kinds | 1.046 | 1.053 | +0.007 [-0.000, +0.014] | ±0.041 |
| d3 Rhyme tilt, 18 classes | 1.099 | 1.108 | +0.008 [-0.002, +0.019] | ±0.041 |
| e1 Silencing n125: relative change in chance of 月, % | 0.116 | 0.118 | +0.002 [+0.001, +0.003] | ±0.02 |
| e2 n125 mean activation | 0.02803 | 0.02825 | +0.00022 [+0.00004, +0.00040] | ±0.0014 |
| e3 n125 active, % of steps | 11.95 | 12.00 | +0.05 [-0.01, +0.11] | ±0.59 |
| e4 Largest activation observed | 0.8682 | 0.8682 | +0.0000 [-0.0094, +0.0000] | ±0.104 |
| f1 Chance of `~` after 。 at 1-5 characters into a stanza, pointer muted for scoring, % | 17.72 | 17.59 | -0.13 [-0.19, -0.07] | ±0.66 |
| f2 Same, L0H0's link to the opening `~` cut | 33.50 | 33.24 | -0.26 [-0.34, -0.18] | ±0.66 |
| f3 Lift from the cut, points | 15.78 | 15.66 | -0.13 [-0.17, -0.08] | ±0.66 |
| g1 Strip rows 96-127: change in cue discrimination, row 97 excluded, nats | -0.2543 | -0.2551 | -0.0007 [-0.0020, +0.0005] | ±0.044 |
| g2 Same, all eligible events | -0.1579 | -0.1592 | -0.0013 [-0.0023, -0.0004] | ±0.044 |
| g3 Excluding row 97 and particles | -0.2507 | -0.2514 | -0.0007 [-0.0020, +0.0006] | ±0.044 |
| g4 Strip: change in exact matches, Chinese queries, points | -1.966 | -1.958 | +0.008 [-0.036, +0.050] | ±0.65 |

Differences use unrounded values; changes in percentages are in points. The a1 interval ends just below zero before rounding.

- **Eligible queries.** For a and g, steps 20–79 only, counting the starter as step 0. A match points to the position immediately after an earlier occurrence of the current character. Only queries with a match available enter a1. Cue discrimination compares raw pointer scores for wrong Chinese cues in the same rhyme group versus other groups, on Chinese queries with a match and both kinds of wrong cue. The strip reuses the same text and cue labels.
- **Different readings of the same model.** The matched rise b9 averages within-position contrasts where all distance bins are represented. The bigrams include the starter; c3 and c4 use probabilities **before** temperature and the ＊ mask. The pointer-off 愛你 count is a free-generation rate, not a lower bound or the chance of 你 given 愛. For f the poems were written **with** the pointer; only the next-character distribution is scored without it, with the mask and temperature applied. The link cut affects the current query only.
- **Why the budget looks unchanged.** The bias shift on stock's pages is -0.0010. Reading the fork's own pages gives it +0.0010 back. Post hoc (P2), the fixed opening drives the largest gap between the cumulative budget distributions: 0.0125 with that step, 0.0011 without it. For f2 the effects add instead: -0.12 points from the bias and -0.14 from the different pages.
- **D63 qualification (post hoc, P3).** Its 81.21% hit rate came back on the original 400 poems, but was high relative to the other stock sets (79.86% to 80.85%; MAIN 80.06%). The ±0.6 point tolerance was based on treating queries as independent. Resampling whole poems gives D63 a wider interval, 80.43 to 81.97. The stricter registered tolerance stayed in force; it compares matched arms, not MAIN with D63.

**D58's rhyme question.** Take adjacent complete lines within a stanza and keep each unordered pair of different endings once per poem. In d1, 兒 而 耳 二 share a fallback group beyond the 19 rows; in d2 they join 一七. Tilt divides the observed rate by the expected rate from reassigning second endings, conditional on different characters. By the 13 kinds, stock has 158,602 pairs and rhymes 12.18% against 11.65%: tilt 1.046 [1.034, 1.058]. The fork gives 12.27% against 11.65%, tilt 1.053. Both exceed the reassignment baseline.

A different comparison shuffles **rhyme labels across characters** on the same pairs. Both tilts fall inside the central 95% of those shuffles (stock 0.945 to 1.063; fork 0.944 to 1.061). The plus-one upper-tail estimates are 0.0740 and 0.0450 respectively. That's a near-tail result, especially for the fork, not proof of chance-level rhyme. It depends on the grouping: for the 18 classes those tails are 0.0055 and 0.0040. These label comparisons are descriptive. The registered question was whether **the fork changes tilt** beyond its band. It does not.

**What the fork comparison cannot test — stock alone, no weight in the verdict.**

- **X1, planned.** Does the length of a character's learned input vector fit its released count or the higher estimate from vocabulary order? Fit log length as a quadratic in log(count + 1) on the 324 controls. In simulated sets this separated the two count predictions better than a probe on both learned vectors (AUC 0.9841 against 0.9192), so length decided. 貓 and 幸 have count zero, outside the calibration range; the decision used the other 14. The registered call was **READ AT THE TABLE'S COUNTS** (likelihood ratio 3.54e+05 : 1 for the released table, bar 10:1). This assumes independent deviations with common Gaussian scatter about the fitted curve. It compares two predictions; it is not odds that the corpus story is true. Even the table simulations were this far toward short vectors only 0.005 of the time.
- **The important discount.** The investigator already knew the lengths of 妹 and 兮. The post-hoc split (P1) gives **18602.6 : 1** for the table from those alone, extreme even in table simulations (0.2% as far). On the other 12, the **planned** length comparison still gives **19.1 : 1** for the table, but the weaker probe leans **4.34 : 1 the other way**, below the bar. Neither the character selection nor the investigator's earlier knowledge is simulated by the calibration.
- **X2, planned, not blind.** If the bias had been too low throughout training on a richer text, did the learned output vectors compensate? Over 32,000 states, the estimated share of the predicted average logit correction was -0.04 (model-based standard error 0.07; 0 means none, 1 full compensation). No sign of this particular offset; it is not the only possible way a model could adapt.

**Checks and provenance.** The main run records 28 of 28 anchor lines reproduced, forward-pass discrepancy of 7.1e-15 at displayed precision and passing sampler spot checks. The 愛你 anchors (1.483 on, 1.911 off) are D06's, not D35's. D63's strip excluding row 97 returned -0.2511 nats on its own seeds. D18's n125 peak of 0.7965 also came back; it was a sample maximum, not a ceiling (0.8682 here). Resampling observed maxima cannot rule out extremes not seen in these poems.

The same-page check detected a change of 0.001 to one entry in each of the 26 trained tensors, tested separately. The first perturbation was the registered gate; the rest demonstrated sensitivity beyond it. The original verification used each model's own `daughter.py` and recovered the same interval decisions with fresh resampling. Both weights files kept their hashes and modification times (stock `7a1e5c2a…`, fork `87d96e80…`). `PREREG.md` records the omitted D51 anchor seeds restored before measurement, a meter-curve bug caught on a synthetic smoke test and fixed before the real run, the expanded alarm, and the exploratory checks added after the verdict. The completed queue card logs that the original run exceeded the lane's wall-clock limit.

## What it means

The furnished fork isolates what changing the count table alone buys. **It is a separate comparison, not D71's twin control or its starting weights.** The frozen D69 protocol specifies fresh stock as the base and a separately generated twin corpus targeting the training census. This battery also says nothing about whether the fork reads as well.

As the preregistration warned, both a faithful account and an edited account predict this same agreement: the fork is a copy, not a second witness. A larger shift could likewise have come from the new words changing the rest of the poem. **The battery cannot authenticate the weights, confirm the two-drafts account or rule out an edit.** Under the fitted assumptions, only the separate vector evidence weighs against lowering the counts after training. A cut made **before** training, with bias and training text in agreement, leaves no such discrepancy for this test to reveal.

## Open questions

- Can an independently dated text or count record tell us which version came first, or why the vocabulary and bias disagree?
- Would a blind test on characters with independently known exposure favour the length estimate over the conflicting probe? Why are 妹 and 兮 so short even against the released counts?
- Does the effect stay within the same bands with another opening, temperature or longer poem?

## Verification

Independent filing check: `runs/20261225-burn-D70-brief-v`. The documentary worker's folder has no separate `output.txt`; its cited run `runs/20261225-xmas-D70` has the primary one. All 32 table rows match that output and the unrounded results, and the frozen registration plus amendments preserve the decision rules. The verifier independently recalculated the full paired estimates and intervals for 14 rows, including induction, pointer-off entropy and all rhyme tilts. For the rest, the check was against the code, original verification, raw results and registered rules, not a second full paired run. The CONSISTENT verdict and numeric table stand. Corrections:

- Restored the query window, matched-rise subset, raw entropy definition and distinction between pointer-off generation and scoring. Including earlier eligible queries changes both induction rates (verifier `output.txt`, “a1 query steps”). Removed the misleading lower-bound reading of the 愛你 rate.
- Distinguished the stored bias factors from the ideal count ratios, stated the sampler coupling behind first divergence and separated the binding alarm from the added sensitivity checks.
- Spelled out the extra rhyme group, conditional baseline and corrected shuffle tails. Limited the equivalence claim to paired changes, not absence of rhyme.
- Distinguished the planned restricted fit from the post-hoc split and added its assumptions, calibration limits and the sample-maximum limitation.
- Replaced the D71 control designation with the actual roles in `runs/20261225-xmas-D69/CONSENSUS-PROTOCOL.md`.
