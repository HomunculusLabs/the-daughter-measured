---
tags: [daughter-eim1, brief, runner-astra]
---
# D36-repl — Which count list put the sisters ahead?

PARTIALLY. The alphabet looks like a close relative of the training census, not a sort of that census. The sisters, white hair, cat and reverse wine signal survive. The estimate that 8.5% differed does not replicate independently.

## Verified

Phase 1 passed. This is an independent Astra replication of Opus runs/20261224-wave4-D36. From the read-only weights, all 418 main output lines matched apart from elapsed seconds. The displacement table and simulated pairs were byte-identical. This replays the final exploratory model, not a validation of the noise test it replaced.

The refit called 29 low and 4 high out of 368. Its estimated surplus on the low side was 987 [861, 1,353]. Among 51 selected two-sided simulations, the volume unique to either side was 8.5% [6.2, 11.3] of training length. Source-only volume was 3,478 [383, 5,980]. These are different quantities.

Why add a power test? In the replay, at least 4 high calls occurred in 0/186 simulated supersets, but also in only 2/214 simulated pairs with changes on both sides. Among the 51 two-sided pairs selected for similar scatter, the maximum was 2. The observed count is unusual under both simulation families. This check concerns the number of high calls, not the original likelihood comparison.

Phase 2 passed the order and content tests. With the count-plus-one reading, there are 57,330 training signs. Of unequal-count Han pairs, 95.39% are in descending order. Yet even allowing ties, the longest exactly descending-or-flat subsequence is only 183/376. At least 193 characters would have to move to sort the list. The order is highly related to the census but cannot be that census plus a few manual moves.

I estimated each position from the median counts of its 5 neighbours on each side, taking the geometric mean. Here are read counts / estimates without that character, next to the replay.

| Sign | D36 | Independent |
|---|---:|---:|
| 妹 younger sister | 8/49 | 8/47.99 |
| 姊 older sister | 19/58 | 19/57.39 |
| 白 white | 68/163 | 68/160.39 |
| 髮 hair | 17/47 | 17/44.43 |
| 貓 cat | 0/18 | 0/17.97 |
| 幸 luck | 0/9 | 0/9.00 |
| 酒 wine | 30/20 | 30/19.97 |

Among 93 tags, the women-and-children row 7 passes again (p = 0.00008). The overlapping living-beings row 88 is stronger by this score (p = 0.00002). Remove row 7 members and none passes. These are comparisons against 49,999 shuffles within rank bands, not a blind discovery. The descriptive deficit sum is 955.09, ranging from 886.79 to 972.41 with the registered cutoffs, not a lower bound on missing text.

### Testing whether the source simply contained the training text

The new test searches the full eligible list. Compare each count to the median of up to 15 preceding Han counts, scaling the difference by the square root of that median. The fourth-largest upward jump was H = 1.212678. The leaders were 個 酒 滴 杯. Under containment, each earlier character must have had at least as many occurrences in the source as the later character has in training.

I generated 1536 fresh samples (seed 703604, temperature 1, ＊ allowed) and separately resampled D19's bank. At a target difference of 8.5%, each bank's cutoff was the higher of the random and theme-enriched superset 95th percentiles. The theme control concentrated about half the added text on passages with women or hair/age signs. Counts over cutoff:

| Simulated pair | Fresh | D19 |
|---|---:|---:|
| Random superset | 11/400 | 18/400 |
| Themed superset | 18/400 | 19/400 |
| Both sides have their own random passages | 376/400 | 381/400 |
| Both sides plus 37 planted training occurrences at frequency-matched random signs | 400/400 | 400/400 |

The superset rates above include the calibration draws. Using only the first half to set cutoffs, held-out false alarms were 6/200 and 4/200 fresh, 8/200 and 12/200 on D19. Observed H was more extreme than every registered superset comparison (plus-one p = 0.002494). It also exceeded all random two-sided draws at 8.5%, but not the planted controls. Detection is not identification of the underlying edit.

### The size test failed

I measured local scatter Q using the quieter half of nearby count contrasts in the rare end of the list. Observed Q = 0.027423. At 8.5% two-sided random replacement volume, the central simulation bands ended at 0.020221 fresh and 0.019736 on D19. In both banks only the 16% grid point covered the observation. Even there the high jumps remained unusual (p = 0.009975 and 0.017456). This is not a replacement estimate of historical overlap: different scatter measures and edit models need not calibrate alike. Disjoint samples were far noisier (median Q 0.340718 and 0.352422).

Checks and deviations: the first independent attempt rounded only after taking logs. Rounding the ratio to float32 first as in D17 gave 0 mismatches in 49152 stored cells. Another stop came from applying a per-symbol size check to the whole text. Both checks were repaired and rerun without changing rules or seeds (DEVIATIONS.md, attempt1.txt, attempt2.txt). Cached sampling checked against stock on 5120 distributions. Weights and preregistration hashes unchanged. No interrupted worker files used.

## What it means

The bias and the order do not imply that a superset is impossible. Give every sign the highest training count at or after its position. The result is sorted and contains every training count. It needs 2,673 additional occurrences, the smallest possible addition under that assumption; see nested.tsv. Such a list could arise by design even if it is improbable under random passage sampling.

## Open questions

Could a different way of weighting the same passages explain the list? Can an independently dated inventory settle this? In the fresh control, scrambling and regrouping the source took exact passage matches from 2638/2742 to 0/2742 while preserving all 384 counts. Neither the matching ranks nor the gaps recover passages, establish chronology, or prove that a second manuscript existed.
