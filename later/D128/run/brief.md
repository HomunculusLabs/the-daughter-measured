---
tags: [daughter-eim1, brief, runner-astra]
---
# D128 — The character before winter changes who wins

Yes. Keep the earlier poem fixed. After the stanza mark `~`, 冬 (winter) makes 月 more likely next than 歲 (year) does. Replace only the mark with 的 and 歲 wins instead. The reversal survives without copying. It also survives removing the message sent directly from that preceding position through first-layer attention.

## Verified

PARTIALLY SUPPORTED, 3/4. The reversal passed with copying, without copying, and on histories where the model itself had chosen 冬 or 歲. The prediction that cutting the preceding value would erase the interaction failed.

### Changing the ending on the same page

From D68's 40000 stock poems (seeds 68000001..68040000), I excluded 3 exact text matches to D30/D37. I sampled 2048 internal `~` positions and 2048 的 positions regardless of what came next: 4096 sites in 3873 poems. The prompt never counts. I stopped just before each position and tried every combination of `~`, 的, 。 or 一 with 冬 or 歲. No further text was generated for these comparisons.

The table gives the difference in the probability of 月 next, **冬 minus 歲**, in percentage points. The swing is the difference after `~` minus the difference after 的. The first column identifies the original site, not the ending tested. Brackets are 95% intervals from 2000 paired whole-poem bootstrap draws. All differences use unrounded probabilities.

| Original site | Copy | After `~` | After 的 | Swing |
|---|---|---:|---:|---:|
| `~` | on | +5.445 [+5.220, +5.683] | -15.980 [-16.185, -15.772] | +21.425 [+21.249, +21.602] |
| 的 | on | +5.357 [+5.129, +5.602] | -19.875 [-20.071, -19.677] | +25.232 [+25.012, +25.439] |
| `~` | muted | +4.101 | -15.526 | +19.626 [+19.466, +19.786] |
| 的 | muted | +4.849 | -18.968 | +23.817 [+23.618, +24.005] |

These are raw, unmasked probabilities at temperature 1, as in corrected D80. Muting removes the copy pointer and renormalizes the vocabulary. With copying, both predicted signs held on the very same stem at 84.717% and 85.010% of sites respectively. The controls did not behave alike: 。 also favored 冬 (+5.481 and +2.791), while 一 nearly tied (+0.414 and +0.047), with 月 unlikely after either cue. Under the actual writing rule (mask `＊`, temperature 0.85), the predicted swings were +25.997 and +32.401 points. These are sampling probabilities, not counts.

### What she actually wrote

All eligible occurrences of the main pairs in the archive, with neither input changed. These groups have different histories, so the rows alone cannot establish causality.

| Natural pair | Raw 月 | Raw, copy muted | Writing probability | Observed 月 next |
|---|---:|---:|---:|---:|
| `~冬` | 45.202% | 47.293% | 62.033% | 331/540 |
| `~歲` | 38.847% | 42.509% | 48.888% | 1440/2895 |
| 的冬 | 37.343% | 41.929% | 48.147% | 239/504 |
| 的歲 | 57.987% | 61.119% | 70.483% | 1437/2054 |

**Intervening at those sites:** Of these 5993 sites, 91 also entered the broad sample. Repeating the cross on the 1044 histories originally leading to 冬 gave +5.436 after `~` versus -17.943 after 的 (+4.328 versus -17.534 muted). On the 4949 originally leading to 歲: +6.050 versus -17.164 (+5.043 versus -16.800 muted). The signs held even splitting by the exact original pair. This is a selection check, not an independent replication.

### Which message matters?

At the final cue only, I changed both first-layer heads and recomputed downstream predictions. The table shows **how much swing remains**, in raw points, on the broad sample.

| Edit | `~` sites | 的 sites | `~` sites muted | 的 sites muted |
|---|---:|---:|---:|---:|
| None | +21.425 | +25.232 | +19.626 | +23.817 |
| V: subtract the preceding slot’s weighted value, no redistribution | +14.098 | +13.442 | +14.213 | +13.766 |
| K: remove the preceding half of the cue's own key, recompute attention | +17.350 | +20.702 | +15.593 | +19.167 |
| E: subtract a matched earlier slot's weighted value | +21.772 | +25.517 | +20.238 | +24.058 |

The registered removal band was ±0.20 of the intact swing. V left +0.6580 [+0.6510, +0.6647] and +0.5327 [+0.5248, +0.5410] with copying; muted, +0.7242 and +0.5780. K and E both cleared their retention bar of 0.50 throughout. K nearly erased winter's advantage after `~` (+0.324 and +0.110) but left a large disadvantage after 的. Losing the lead is not the same as losing the interaction.

The earlier control was the closest available match in weighted message lengths across heads and main endings, held fixed per stem. It was a poor size match: ratios of mean combined lengths were 0.20650 and 0.16125. Artificially scaling that earlier message to match the preceding one's length before subtraction left +13.514 and +19.983 points with copying. In the `~` group this perturbation was as damaging as V; size matters.

Checks: direct stock predictions agreed at all 5993 main natural sites (maximum error 1.89e-15). The optimized edits agreed with a full-sequence implementation across 80 test endings. Original weight and registration hashes held. A print-format error before the analysis is logged in PREREG.md; no design change. Site keys and all tested cells are in sites.npz.

## What it means

Much of the flip is a gain for 歲, not a loss for 冬. On histories originally leading to `~`, changing `~` to 的 took 歲→月 from 39.373% to 60.007%, while 冬→月 barely moved, 44.819% to 44.028%. On histories originally leading to 的, both moved: 歲 rose from 41.709% to 57.756% and 冬 fell from 47.066% to 37.881%.

The direct message matters even though removing it leaves the reversal. In a diagnostic, I exchanged just the `~` and 的 values while keeping their original attention weights. The swing itself changed sign (-8.306 and -6.200 points). That did not produce a mirror image: 歲 then led after both. Deleting a message and changing what it says are different tests.

## Open questions

Does the remaining swing come from how the first layer allocates attention, or from reading the preceding character again in the next layer? Some forced endings are unnatural, and the test cannot tell whether 月 means moon, month, or something else.
