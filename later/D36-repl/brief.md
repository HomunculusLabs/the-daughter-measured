---
tags: [daughter-eim1, brief, runner-astra]
---
# D36-repl — Which count list put the sisters ahead?

PARTIALLY. The alphabet closely tracks the training census, but sorting that census does not give this alphabet. 妹 and 姊 appear much earlier than their counts suggest, as do 白, 髮 and 貓. 酒 goes the other way. The independent size test did not reproduce D36’s estimate of an 8.5% difference.

## Verified

### Phase 1 — exact replay

Astra replayed the final Opus analysis in `runs/20261224-wave4-D36` from the read-only weights and archived inputs. All 418 main output lines matched except for elapsed seconds. The displacement table and simulated pairs were byte-identical. This reproduces the exploratory refit; it does not validate the preregistered noise test it replaced.

The refit called 29 counts low and 4 high among 368 Han characters. It put the surplus on the low side at 987 [861, 1,353] occurrences on the training scale (median and 90% model interval). In 51 simulated pairs with similar scatter and passages unique to each side, the combined length unique to either side was 8.5% [6.2, 11.3] of training length. The source-only part was 3,478 [383, 5,980] signs. Those last two ranges describe the central 95% of the selected simulations, not hard bounds.

At least 4 high calls occurred in 0/186 simulated supersets, but also in only 2/214 two-sided simulations. In the 51 selected two-sided pairs, the maximum was 2. The observed count was unusual under both alternatives. That is a check on the number of high calls, not on D36’s likelihood comparison.

### Phase 2 — independent measurements

**A. Order passed.** Under D17’s count-plus-one convention the bias represents 57,330 training signs. Of the unequal-count Han pairs, 95.39% descend in vocabulary order (999 order shuffles, p = 0.0010). But the longest nonincreasing subsequence retains only 183/376 Han characters. Sorting requires at least 193 single-character moves, even allowing ties.

**B. Character predictions passed.** For each Han character, take the median count of up to 5 Han neighbours on each side, then the geometric mean of the two medians. Its own count does not enter this estimate. Scoring omits the first 8 Han characters. These are count comparisons, not recovered words or phrases.

| Sign | Training / D36 estimate | Training / local estimate |
|---|---:|---:|
| 妹 younger sister | 8/49 | 8/47.99 |
| 姊 older sister | 19/58 | 19/57.39 |
| 白 white | 68/163 | 68/160.39 |
| 髮 hair | 17/47 | 17/44.43 |
| 貓 cat | 0/18 | 0/17.97 |
| 幸 luck | 0/9 | 0/9.00 |
| 酒 wine | 30/20 | 30/19.97 |

All 7 named low signs, including 老, were at most 0.441149 of their estimates; all 4 named high signs were at least 1.333946 times theirs. The descriptive shortfall was 955.09 occurrences, ranging from 886.79 to 972.41 across the registered cutoffs. It is not a lower bound on missing text.

Of 93 eligible tags, row 7 (girls, women and children) and row 88 (living beings) passed against 49,999 shuffles within rank bands. Row 7 had the larger mean fractional shortfall, 0.347163 vs 0.287797. Row 88 had the smaller permutation p, 0.00002 vs 0.00008. Removing row 7 members left no passing row. These tags overlap, and the comparison was informed by D36, not a blind discovery.

**C. The simulation power test passed.** Compare each eligible training count with the median of up to 15 preceding Han counts, dividing the difference by the square root of the median, floored at 1. The largest upward jumps were 個 酒 滴 杯. The fourth largest, H, was 1.212678. If a frequency-sorted source contains the training text, each earlier ranked character must have a source count at least as large as the later character’s training count.

Astra generated 1536 fresh continuations from `~` (seed 703604, temperature 1, ＊ allowed), then separately resampled the D19 bank also used by D36. Each simulated pair drew passages without replacement within that draw. Difference means total volume unique to either side, divided by 57,330. At the 8.5% target, each bank’s cutoff was the higher of the random and thematic superset 95th percentiles. The thematic control targeted about half the added length to passages with women or hair/age signs.

| Simulations exceeding the cutoff | Fresh | D19 |
|---|---:|---:|
| Random superset | 11/400 | 18/400 |
| Thematic superset | 18/400 | 19/400 |
| Random passages unique to each side | 376/400 | 381/400 |
| Same design plus 37 training occurrences planted at frequency-matched signs | 400/400 | 400/400 |

The first two rows include the draws used to set the cutoff. Setting it on the first half alone gave held-out false alarms of 6/200 and 4/200 fresh, 8/200 and 12/200 on D19, respectively. Both two-sided alternatives cleared the 80% power bar in both banks.

The observed H exceeded every tested superset draw **and every random two-sided draw at 8.5%** (plus-one p = 0.002494 per comparison). It was not extreme with the planted gains (p = 0.403990 and 0.428928). Detecting a difference at the calibrated cutoff is distinct from reproducing the size of the observed jumps. These probabilities are conditional on the simulated passage banks, not odds of a historical edit.

**D. Size failed.** Q averages the smaller half of nearby count contrasts at the rare end of the list. Observed Q = 0.027423. At 8.5% total difference, the central 95% bands for random two-sided changes ended at 0.020221 fresh and 0.019736 on D19. In both banks only the 16% grid point covered the observation, and its median was closest. Even there H was unusually high (p = 0.009975 and 0.017456). Disjoint draws were far noisier (median Q 0.340718 and 0.352422). The nearest grid point is not an estimate of manuscript overlap that can replace D36’s figure.

Checks and deviations: rounding only after taking logs failed. Rounding the ratio to float32 before the log as in D17 gave 0 mismatches in 49152 stored cells. A check on per-symbol capacity had also been applied to the entire text. Both stops were recorded and repaired without changing seeds or verdict rules (`DEVIATIONS.md`, `attempt1.txt`, `attempt2.txt`). Cached sampling was checked against stock on 5120 distributions. Weight and registration hashes matched before and after.

## What it means

The order makes the tested simple supersets a poor fit, not a mathematical impossibility. Leave `~` and `＊` in their reserved positions with unchanged counts. For each remaining sign, including punctuation and whitespace, assign the highest training count at or after that position. This gives a nonincreasing list **after the reserved pair**. Each value is necessary to cover every later training count, and together they suffice. The minimum addition under those assumptions is 2,673 occurrences (`nested.tsv`). That is a feasible histogram, not evidence of particular passages.

## Open questions

Could different weighting of the same passages explain the order? Is there an independently dated inventory? In a fresh simulated pair, scrambling and regrouping the source took its exact passage matches from 2638/2742 to 0/2742 while preserving all 384 counts. Neither the order nor the gaps recover wording, establish chronology or prove a second manuscript existed.

## Verification

Fresh Astra instance, same model as the replication worker. The original replication is in `runs/20261225-burn-D36-repl`. The registered result remains PARTIALLY: the anchor and A, B, C passed; D failed.

- Corrected the scope of the 2,673 minimum. “Every sign” incorrectly included the reserved pair; the witness starts after them.
- Distinguished the larger row 7 score from the smaller row 88 p-value. Limited the white/hair finding to separate signs, not a phrase.
- Clarified what the intervals and percentages measure. The index now states that the observed jumps also exceeded the random two-sided controls at 8.5% and specifies which grid was compared.
- Checked the replay against the archive, reran the original exploratory fit on the observed counts, and independently recomputed the order, local estimates, tag permutations, fresh draws and both simulation grids. No changes to the worker’s data, code or decision rules.
