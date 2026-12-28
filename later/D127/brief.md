---
tags: [daughter-eim1, brief, runner-astra]
---
# D127 — After 聽, the two votes really do cancel, but not every time

## Verified

SUPPORTED for cancellation on the same prefixes. When the Daughter predicts 見 after 聽 (聽見, “to hear”), one route from an early neuron helps and another pushes back. Together they cancel 54.91% [54.40, 55.43] of their combined strength, compared with 45.52% under a matched shuffle. That is a majority of the effect, not a majority of the occasions: the pair erased at least half the strength on only 46.81% of prefixes. What survives also depends on the context.

I used 21112 positions ending in 聽 from 10474 of 20000 archived stock poems, on seeds independent of D79. Every eligible 聽 counted, regardless of what the model actually wrote next. I kept the text fixed and computed the probability of 見 as sampled (＊ blocked, temperature 0.85). Brackets are 95% intervals from 3000 paired resamples of whole poems, including poems with no qualifying position.

The test. Silencing first-layer neuron n25 throughout the prefix lowered mean P(見) from 0.400933 to 0.356742, a loss of 4.41916 percentage points. How much of that message passed through second-layer neurons n97 and n101? I restored just their activations from the intact run into the silenced run, separately and together. In reverse I put the silenced run’s values into the intact run and measured the loss. Both directions count help for 見 as positive. Everything after the exchange ran again, including normalization and copying.

Effects in percentage points of P(見). “Separate size” adds the two absolute single effects on each prefix; “pair size” takes the absolute effect of actually exchanging both. Only then are sizes averaged. The last row averages the two directions within each prefix before taking sizes.

| Test | n97 signed | n101 signed | Pair signed | Separate size | Pair size | Fraction left |
|---|---:|---:|---:|---:|---:|---:|
| Restore | +0.27060 | -0.24600 | +0.02621 | 0.52125 | 0.23268 | 0.44640 [0.44119, 0.45153] |
| Reverse cut | +0.24237 | -0.21859 | +0.02165 | 0.46547 | 0.21226 | 0.45601 [0.45072, 0.46111] |
| Average | +0.25648 | -0.23230 | +0.02393 | 0.49333 | 0.22245 | 0.45091 [0.44567, 0.45602] |

The single paths carried +5.804% and -5.257% of n25’s total effect, the actual pair +0.541%. The signed result conceals quite a bit: the pair helped on 56.17% of prefixes and hindered on 43.42%. The single effects pointed opposite ways on 75.18%.

The shuffle. I reassigned n101’s effect inside bins of intact P(見) of width 0.05, keeping first and repeated 聽 separate. I computed the exact average over such shuffles anew in each resample. Shuffled effects can only be added, not jointly patched across pages. For a like-for-like comparison, adding the real singles before taking absolute values left fractions of 0.44892 and 0.45216, also below the registered 0.50 bar in both directions. Shuffling left 0.54116 and 0.54960. The excess left after shuffling was +0.09223 [+0.08903, +0.09505] and +0.09743 [+0.09409, +0.10030]. The gaps against actual joint patches were +0.09475 and +0.09359. With finer 0.01 bins the averaged joint gap was still +0.09116.

What happened last time? On repeats, I looked only at what followed the most recent earlier 聽. “Balance” is the signed mean pair effect divided by the separate size in that group. A positive balance favors 見.

| Earlier follower | Sites | Intact P(見) now | Signed pair, points | Balance | Fraction left |
|---|---:|---:|---:|---:|---:|
| 見 | 4235 | 0.75256 | +0.04433 | +0.08794 | 0.38756 |
| Anything else | 6403 | 0.20466 | -0.03778 | -0.11187 | 0.50506 |

The balance gap was +0.19981 [+0.17653, +0.22287]. Holding earlier copy keys fixed in each receiving run, including the delayed part of the current key, reduced the gap to +0.11770 [+0.09454, +0.14064]. Using intact earlier keys for both runs gave +0.11446. This control still lets a changed query read unchanged keys. Removing copying altogether on the same pages reversed the unadjusted contrast to -0.10741 [-0.13139, -0.08268].

The groups have very different starting probabilities. Weighting both toward bins where both histories occur gave gaps of +0.15981 with the full patch and +0.11295 with earlier keys held. Without copying the adjusted gap was -0.01923 [-0.05934, +0.02270], so the reversal is not robust to that comparison. Overlap was thin at the extremes; this is an association, not an experiment changing the earlier character.

Checks. The separate D79 calibration reproduced +5.852% and -5.676% on its 851 positions. The reader matched 2496 distributions on 78 individually truncated prefixes, worst absolute error 2.776e-15. Weight and preregistration hashes stayed unchanged. No registered test changed. The exploratory breakdown below is documented separately in ADDENDUM.md.

## What it means

The small average hides both real cancellation and a change in which side wins. The important comparison is 0.22245 points left on the same pages against 0.26878 after shuffling, not the much smaller signed mean of +0.02393. The two paths line up more closely than expected from the model’s starting confidence and repetition alone. That does not tell us whether they were learned as a coordinated pair.

Exploratory: an opposite effect somewhere in the prefix need not mean both neurons were responding at the current 聽. When only the current activations were exchanged, the rate of opposite signs fell from 75.18% to 51.29%, but the fraction of strength left barely moved, from 0.45091 to 0.45182. On the 10976 sites where n25 changed the current n101 activation, the current-only effects opposed on 98.66% and left a fraction of 0.28388. On the other 10136 sites, n101 had no current change to exchange, while n97 still moved 見 by 0.24061 points in absolute value on average. The pushback is concentrated, not constant.

## Open questions

Does the balance favor repeating 聽見 because the current exchange redirects copying toward the earlier 見, or would simply mixing in the same fixed copy distribution be enough? Holding earlier keys still leaves both possibilities open.
