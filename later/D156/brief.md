---
tags: [daughter-eim1, brief, runner-astra]
---
# D156 — Which assumption moves the overlap estimate?

Changing how we measure disorder moved the estimate more, on average, than changing how we simulated edits. But the simulator mattered in opposite directions for the two measures. Neither earlier percentage can be read as the amount of text that actually changed. **Historical size transfer: REFUTED under the registered rule.**

## Verified

The Daughter’s vocabulary looks roughly sorted by frequency. Her fixed output bias gives a separate count for each sign in the training text. If another text supplied the order, how much material would have to differ? In each simulation we know what was shared. We count occurrences private to either side, add both sides, and divide by the same 57,330 training signs. That percentage, G, is not a percentage of passages recovered or a one-sided deletion rate.

**The premise checks out, with a source correction.** D36’s exploratory 8.5% came from 51 two-sided matches. I reproduced both private lengths in 400/400 draws, matched fitted scatter exactly on 29 checks, and reapplied the selection to the archived fits. The 12.29% belongs to the interrupted `20261225-burn-D36-repl.cut1`, not the later checked replication, which used a different grid. I regenerated the cut-off draft’s planted simulation: 4000/4000 matches on both private lengths and the disorder score, including its original 958/1000 self-coverage. This checks the premise, not the whole draft.

**Crossing the assumptions.** V fits how much ordinary training counts vary around a descending curve, allowing outliers; it reports variance divided by mean at count 14. Q compares nearby ranks among the last 256 Han characters and averages the smaller half of the squared differences scaled by the pair’s total count. The real scores are V = 0.09560964 and Q = 0.02742279.

- D redraws both texts from a bank of generated stanzas, sharing some and sometimes favoring a theme on the vocabulary side.
- P fixes the training counts, plants 29 increases and 4 decreases on the vocabulary side using gaps inferred from the real order, then adds random stanzas and removes individual tokens. U, withheld from calibration, uses that background without those plants, adding only support for the zero-count signs.

Both scores were computed on every world. We gave equal weight to each two-point G bin from 4 up to but not including 18. For each question we took the median G among the nearest 60 of 672 calibration worlds. Here is what that procedure returns for the real scores, even when the nearest worlds are poor matches:

| Calibration | V alone | Q alone | Both together |
|---|---:|---:|---:|
| D, stanzas | 8.77% | 14.71% | 11.55% |
| P, planted | 11.47% | 12.27% | 11.42% |

Switching from V to Q added **+5.94 points on D but +0.81 on P**. Switching D to P added +2.69 at V but subtracted 2.44 at Q. The average signed effects were +3.37 for the measure and +0.13 for the simulator, opposite my prediction. The small latter average hides a large interaction (-5.13 points). In 1000 within-bin bootstrap resamples, the central 95% range for the difference in absolute average effects, simulator minus measure, was [-3.64, -2.52] points. That measures simulation noise, not historical uncertainty. The matched diagonal gap was +3.50 points versus +3.83 for the unrounded archive medians; the older selection rules and budget distributions differed too.

**Recovery on unseen worlds.** Coverage is how often the middle 95% of the neighbors’ G values included the known answer. Each row tests 560 new draws, not new poem banks. Both measures together use distance after scaling each by its calibration interquartile range.

| Calibrate → test | V | Q | Both |
|---|---:|---:|---:|
| D → D | 91.1% | 90.0% | 90.7% |
| P → P | 93.0% | 92.7% | 93.6% |
| D → P | 58.2% | 78.9% | 94.5% |
| P → D | 53.9% | 67.3% | 87.7% |
| D → U | 93.8% | 90.0% | 93.0% |
| P → U | 57.3% | 47.5% | 92.7% |

Only the combination cleared all the unstressed recovery requirements: at least 85% coverage, median absolute error at most 2 points, absolute median bias at most 1.5 and median width at most 8. That does **not** mean these simulations often produce the real pair.

**Where do both real scores look ordinary together?** Within each G bin I compared the real pair’s distance to its fifth nearest reference pair with the same distances for independent simulations. At p > 0.05, P accepted [8,10), [10,12), [12,14) and [14,16) in percent. D and U accepted no bin. The lowest and highest bins never passed for each other on D or P (0/80 in each direction). These are separate compatibility checks, not simultaneous bounds.

D was borderline at [14,16), p = 0.04938. Splitting further by the fraction of private occurrences that cancel, D and P both accepted [14,16) below 0.50, and [10,12) and [14,16) at or above 0.50. These smaller cells are noisy; the high-cancellation P cell at [4,6) was too sparse to test. Post hoc, reshuffling reference/test assignments within bins gave D and P a common bin in 28/200 splits and all families a common bin in 0/200. Among the 60 held-out worlds closest in V, Q reached the real value in 0/60 D, 18/60 P and 0/60 U. P had the advantage of building in real discrepancies.

**Cancellation: SUPPORTED.** If a character disappears in one passage and reappears in another, both occurrences can be private while the count stays unchanged. In 280 paired tests per family, I varied which side got each occurrence while fixing the training histogram, private lengths, combined multiplicity of every changed sign, vocabulary support and tie breaks. These are count reallocations, not intact stanzas; which signs gain can also change. From a low-cancellation allocation to the maximum feasible one:

| Family | Median fraction canceled, low → high | V fell | Q fell | Joint coverage, own calibration, low → high |
|---|---:|---:|---:|---:|
| D | 0.00506 → 0.67254 | 277/280 | 276/280 | 38.2% → 31.1% |
| P | 0.02507 → 0.62909 | 268/280 | 277/280 | 32.5% → 34.6% |

No method passed the stress tests. The paired shifts are not evidence that cancellation alone explains the historical discrepancy.

Numerical repair: an extreme simulated 侯 (65 versus 5) gave a nonfinite likelihood in both the original fit and the new implementation. I kept the draw and used wider-range arithmetic for tiny path sums. The repaired likelihood agreed with a separate log-space calculation; 8 of 3024 unstressed fits used the fallback. The earlier 259 successful V values changed by 0.0. See `DEVIATIONS.md`, `worlds.tsv`, `predictions.tsv` and `output.txt`. Weight and registration hashes matched before and after.

## What it means

The near agreement of the joint estimates is misleading. A nearest-neighbor search always returns neighbors. In D, worlds matching the fitted scatter typically have too little disorder among rare characters. The historical pair sits off that relationship. The generator that does accommodate it was partly designed from the same observations.

There is also an exact ambiguity. `witness.tsv` gives two possible ledgers with **identical training counts, identical vocabulary-side counts and the same 282 affected signs**. Allow ties in vocabulary order and keep the reserved pair fixed. Reclassifying shared occurrences as matching private occurrences on opposite sides changes the gross total from 4873 to 7045, or about 8.5% to 12.29%, while the visible count difference stays 2673. These are possible count ledgers, not reconstructed passages. No statistic of these counts and ranks can distinguish them.

## Open questions

Does the real combination of modest fitted scatter and high local disorder require those particular planted characters, or would a few concentrated changes on unrelated, frequency-matched characters do as well? A useful test would predict the locations of large upward jumps without using those jumps to choose the edits.
