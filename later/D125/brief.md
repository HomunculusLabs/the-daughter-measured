---
tags: [daughter-eim1, brief, runner-astra]
---
# D125 — The copier amplifies short loops. It doesn’t have to start them.

## Verified

Taking away the attention heads’ strong preference for nearby text made the Daughter repeat herself even when she could only choose from the vocabulary. Copying made the effect much larger. But give both versions exactly the unfinished poems written by the original model, and the edit actually made an existing run easier to leave. It made a new repeat easier to complete.

PARTIALLY SUPPORTED, 2/4. The large increase replicated (A), and most extra endpoints extended runs (C). More survived without the pointer than predicted (B missed). Direct reinforcement of existing runs on the original pages went the wrong way (D missed).

I removed only the position.0 scores that favor looking one place back, from the first attention head in either layer or both. All heads stayed live. The pointer normally lets earlier positions compete with vocabulary entries to supply the next character. Off means no such bids, not a change to its distance table. Each arm used the same 1024 new seeds, bare `~`, 80 draws at temperature 0.85, unknown blocked. Intervals are paired 95% bootstraps over whole seeds, 3000 resamples.

A start completes the first adjacent pair of identical blocks, as in ABA → ABAB. An extension keeps that period going, ABAB → ABABA. Widths 2 through 6, punctuation included, prompt excluded. Overlaps count, but each ending gets one vote; extension wins ties. These are fractions of all generated positions, not fractions of poems.

| Prior removed from | Pointer on: start | Extend | Total | Pointer off: start | Extend | Total |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 0.014856 | 0.024976 | 0.039832 | 0.001831 | 0.000354 | 0.002185 |
| L0H0 | 0.022266 | 0.040784 | 0.063049 | 0.005310 | 0.004810 | 0.010120 |
| L1H0 | 0.020117 | 0.046753 | 0.066870 | 0.002148 | 0.000403 | 0.002551 |
| Both | 0.030859 | 0.079565 | 0.110425 | 0.009009 | 0.016125 | 0.025134 |

Removing both raised the total by +0.070593 [+0.060888, +0.079798] with copying and +0.022949 [+0.020385, +0.025733] without. The difference between gains was +0.047644 [+0.038121, +0.057020]. The fraction surviving was 0.325091 [0.275325, 0.385355], above the 0.20 ceiling. Without copying, L1H0 alone had little effect (+0.000366 [-0.000134, +0.000855]), but removing both exceeded the sum of the single effects by +0.014648 [+0.011804, +0.017468].

What repeated without copying? Exploratory: **年年年年**. Every position ending in at least four consecutive 年 counts, since 年年 is a legal block. Those endings supplied 1519 of the 1880 extra endpoints without copying, versus 1766 of 5783 with copying. Without copying, poems with such a run went from 1 to 325. Excluding all endings in four identical characters from the count, not the generation, left +0.036548 with copying and +0.002124 without, a surviving fraction of 0.058116 [0.038720, 0.081991]. This narrower result does not rescue B.

### The same next choice on the same page

Before seeing the draw, I found all characters that would start or extend a repeat. On original pointer-on pages, the table gives changes after removing both priors. Vocabulary and copy are separate contributions to raw probability with the pointer on, summing all slots spelling an eligible character. The draw columns instead apply the sampler’s mask and temperature after merging, or normalize vocabulary alone when off.

| Opportunity | Steps | Raw vocabulary | Raw copy | Draw on | Draw off |
|---|---:|---:|---:|---:|---:|
| Start | 3840 | +0.004786 | +0.058818 | +0.078261 | +0.025431 |
| Extend | 3210 | -0.004633 | -0.034216 | -0.033803 | -0.020078 |

For starts, +0.049018 of the copy gain came from the matching positions in the immediately preceding blocks. For extensions, the draw probability fell from 0.643968 to 0.610165, change -0.033803 [-0.043247, -0.024855]. Switch to the pages written without either prior, still with copying, and the same comparison over 8901 opportunities goes from 0.540940 to 0.729859, change +0.188918 [+0.171808, +0.206500]. Both raw contributions now rise: vocabulary +0.066495, copy +0.097707.

A whole block is different from its first character. On 4599 eligible suffixes after 40 generated characters, I scored the exact path to another copy, then supplied that copy and scored a third. With the pointer, removing both priors lowered the chance of the third block’s first character (0.181270 → 0.164789) yet raised the chance of its entire sequence (0.026787 → 0.033113). These are forced-prefix comparisons, not frequencies in free verse.

## What it means

More extensions need not mean a stronger urge to continue every loop. With copying, extensions account for 0.773301 of the extra endpoints. But starts per poem rose from 1.188477 to 2.468750, and each start creates more chances to extend. Endpoints per start rose from 2.681183 to 3.578323. Splitting their product change equally between the two possible orders gives +0.050087 from more starts and +0.020507 from longer observed runs. The poem can end mid-run.

The edit also changes which loops she reaches. Averaging the immediate change on the two sets of pointer-on pages gives +0.016262 expected endpoints per step; switching page histories accounts for +0.054649 of the +0.070911 expected change. This is a symmetric comparison, not a unique causal split. Exploratory matching on the exact repeated suffix and whether the pair had just formed shrank the extension contrast to +0.010169 versus +0.031175. The shared groups had only 1161 matched opportunities’ worth of weight per side, so this cannot settle the difference outside that overlap.

## Open questions

Why does 年 in particular get stuck? Does the local head normally tell a legitimate 年年 from a third 年, or does removing the prior simply put her in contexts where another 年 already wins? The year result and matching check were found after the registered tests, on the same poems.

Receipts: `output.txt`, `pages.jsonl.gz`, `by_seed.tsv.gz`. Run `analyze.py`, then `explore.py` and `residual.py` for the explicitly exploratory appendices. The accelerated writer matched reference generation in every arm tested; all 8192 poems passed literal endpoint and opportunity checks. The original weight hash and primary registration stayed unchanged.
