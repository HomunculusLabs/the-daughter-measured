---
tags: [daughter-eim1, brief, runner-astra]
---
# D103 — The full stops drift apart, but putting them back widens the gap

## Verified

REFUTED, 0/3 joint tests of the full-stop explanation. Give each character another poem’s history and the model’s states spread across more directions. The states for 。 do become a little less alike. But restoring just those states to their natural values makes the spread larger still.

I generated 480 fresh poems from `~` at temperature 0.85, seeds 1032719001..1032719480. In each of 48 blocks of 10 poems I kept the current character and its position fixed, substituting each other poem’s intact prefix in turn. Edits never accumulated. I included all 81 positions, even the prompt and the last draw. Of 38880 natural rows, 6703 were full stops. I averaged the 9 shifts within each block; brackets are 95% intervals from 10000 paired bootstrap draws of whole blocks.

Participation ratio (PR) measures how evenly variance is distributed across directions. Higher means more spread. Natural minus mismatched, as a percent of each block’s natural PR:

| Stage | Natural PR | Mismatched PR | Contrast, % |
|---|---:|---:|---:|
| Before final RMS normalization | 14.202751 | 14.464248 | -1.85859 [-2.40531, -1.41108] |
| After | 16.328757 | 17.284508 | -5.86022 [-6.33638, -5.45654] |

**Putting the stops back.** After every patch I recomputed the mean of the whole cloud. Recovery divides the average PR reduction by the average mismatch increase, both measured relative to each block’s natural PR. The prediction was to close more than 50% and beat the controls. Negative recovery means the gap grew.

| Final rows restored | PR | Gap closed, % |
|---|---:|---:|
| All 。 only | 17.384796 | -10.60893 [-13.82318, -7.49020] |
| Same count at each position, sampled at random | 17.280892 | 0.39143 [-0.91587, 1.59751] |
| Matched subset of 。 | 17.384858 | -10.61266 [-13.80064, -7.53711] |
| Strictly non-。 controls for that subset | 17.228949 | 5.90170 [4.59990, 7.13425] |

The random masks included 26.0224% stops. For strictly disjoint masks I trimmed both sides wherever stops outnumbered other rows at that position, retaining 99.5823% of stops. With 32 draws per block per control family, the paired recovery differences in percentage points were -11.00036 [-13.56883, -8.35515] for stops minus random and -16.51436 [-19.99985, -13.00806] for matched stops minus non-stops.

**Where the change sits.** Subtract the cloud mean from each row to get xᵢ. Let E be the sum of their squared lengths. Inverse PR is the sum of (xᵢ · xⱼ)² / E² over all ordered pairs, including self-pairs. Below are natural minus mismatched contributions, computed before averaging. A positive term favors greater spread on mismatched histories.

| Full stops in pair | Before RMS | After RMS | Share of final net change, % |
|---|---:|---:|---:|
| Both | -0.000743052 | 0.000418401 | 12.3744 [10.4811, 14.3538] |
| One, either order | -0.002105315 | -0.000793469 | -23.4673 [-26.3867, -20.6690] |
| Neither | 0.004119829 | 0.003756240 | 111.0928 [108.2313, 114.0278] |
| Total | 0.001271462 | 0.003381172 | 100.0000 |

**Direction versus length.** Among distinct occurrences of 。, mean cosine fell from 0.76658552 to 0.75604602. Mean squared cosine about the final cloud center fell from 0.48857057 to 0.47171382. But restoring just their directions at fixed mismatched lengths closed -10.60877% [-13.82304, -7.49005] of the gap. That reversal failed the direction test despite both alignment changes.

I crossed natural and mismatched directions and lengths for each exact character occurrence at its position, before centering. Averaging the two orders of restoration across all rows, direction contributed 5.27301502 percentage points before RMS and length offset it by -3.41442363. After RMS the terms were 5.86038497 and -0.00016767. Making every row exactly unit length before centering still gave a 5.860430% increase [5.456756, 6.336590].

Stock states matched on all natural pages and on 450 literal hybrid prefixes (maximum hybrid error 1.7764e-15). Direct pair sums and explicitly rebuilt patches passed the numerical checks. Weights and preregistration hashes were unchanged. No preregistration deviations. See output.txt, blocks.tsv and tokens.tsv; the additional patch calculation below is labeled in POSTHOC.md and patch_terms.tsv.

## What it means

Most of the widening after normalization comes from removing a length effect that had opposed the directional change. RMS rescales rows; it does not rotate them about the origin. The main shift in concentration is among pairs with no full stop. Their share exceeds the net change because mixed pairs push the other way.

Why did restoring full stops backfire? In a post hoc calculation on the patched cloud, inverse PR rose by 0.000257250 on stop–stop pairs but fell by 0.000526870 on mixed pairs, mostly from lower energy-weighted squared cosine. Even the untouched pairs changed by -0.000077380 because the center and total energy changed. The net was -0.000347000. Being more alike among themselves did not make the stops more aligned with the rest of the page.

Exploratory: crediting each ordered pair to its first character splits mixed pairs evenly. The largest final shares of the concentration loss were `~` (14.4031%), 了 (7.5529%), 的 (6.3821%) and 字 (5.8665%). Restoring `~` alone closed 18.1969% of the PR gap. These shares are not independent patch effects. Nothing here tests whether greater spread improves prediction.

## Open questions

Is the stanza mark `~` sensitive mostly to the character immediately before it? On fresh pages, would matching that predecessor as well as position preserve the mark’s direction even when the rest of the prefix comes from another poem?
