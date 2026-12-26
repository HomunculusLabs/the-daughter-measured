---
tags: [daughter-eim1, brief, runner-astra]
---
# D80 — Winter calls the moon

Winter's lead over 歲 in the model's raw probability of 月 comes almost entirely from the text that precedes it. On the same histories that led to 冬, substituting 歲 even gives 月 a slightly higher raw probability. That last comparison reverses under the writing sampler; it is not a claim about how often she would actually write 月.

## Verified

**PARTIALLY SUPPORTED 3/4.** P1 (lead and table dependence), P2 (first-layer attention reverses the ranking) and P4 (winter versus autumn) passed. P3 (cue beats history) failed. No deviations from the registered analysis.

Recomputing D37 on its saved poems reproduces 36.04% after 冬 and 22.76% after 歲, including the original ablation losses. The main test uses the separate D30 archive: 20000 stock poems, seeds 30000001..30020000, bare `~`, 80 draws at temperature 0.85. The registered chances are raw next-character probabilities at temperature 1, before masking `＊`, including copy unless muted. Sampled counts are labeled separately. Brackets are 95% percentile intervals from 2000 paired whole-poem resamples of the 6274 poems containing either cue at a prediction site. Differences use unrounded means. pp = percentage points.

Across 1600000 sites, 冬 ranks first for 月 and 歲 second at both minimum counts tested (100 and 500). Strongest does not mean most frequent: of the 25053 sampled 月, only 725 (2.89%) follow 冬 versus 2946 (11.76%) after 歲.

### Swap only the character she just read

| Text up to, but not including, the cue | Read 冬 | Read 歲 | 冬 minus 歲 |
|---|---:|---:|---:|
| Originally led to 冬 (1465 sites) | 35.28% | 36.19% | -0.91pp [-1.67, -0.20] |
| Originally led to 歲 (10445 sites) | 24.17% | 23.07% | +1.10pp [+0.86, +1.31] |

The diagonal gives the natural lead: +12.21pp [+11.01, +13.32]. Average the within-row changes, giving each row equal weight, and the cue contributes just +0.09pp [-0.30, +0.46]. Average the within-column changes and the history contributes +12.11pp [+10.95, +13.21]. The prediction that the cue wins in both rows and contributes more than history failed. This is an average, not indifference on each line. After `~` the paired winter advantage is +7.55pp and +7.89pp in the respective rows; after 的 it is -19.35pp and -19.36pp. Those subgroup comparisons are descriptive.

### What reverses the lookup?

| Same natural sites, one change at a time | 月 after 冬 | 月 after 歲 | Gap |
|---|---:|---:|---:|
| Bare lookup: normalized input → output + bias, no layers or copy | 29.50% | 42.16% | -12.65pp |
| Intact | 35.28% | 23.07% | +12.21pp |
| Remove the descriptor projection from all inputs | 4.30% | 7.60% | -3.30pp |
| Remove the first MLP | 36.89% | 19.94% | +16.94pp |
| Remove the second MLP | 27.29% | 21.73% | +5.56pp |
| Mute copy, renormalize vocabulary | 37.87% | 25.84% | +12.03pp |
| Remove first-layer attention (A0) | 29.23% | 37.90% | -8.68pp |

- **Support for 月:** the table cut costs 87.81% [87.10, 88.47] of winter's probability, versus 67.08% for 歲. With both attention layers present, averaging over all orders of restoring D37's four components gives the table +27.14pp after 冬 and +15.59pp after 歲. Copy supplies only 5.84% and 5.43% of the respective intact probabilities; its competition with the vocabulary more than offsets that help.
- **Winter's lead:** keep the input intact instead and average over all orders of restoring attention and MLP in each layer plus copy. Of the +24.86pp swing from bare lookup, A0 accounts for +14.53pp (58.46% [56.95, 59.99]), mostly by suppressing 歲→月 (+1.95pp after 冬, -12.58pp after 歲). The second MLP favors winter by +13.50pp; the first MLP offsets this by -7.19pp. Second-layer attention adds +2.91pp and copy +1.11pp. These contributions sum within this decomposition, not across the two different baselines.
- **Where the history enters:** without A0 the history component falls to +1.70pp and the cue component is -10.38pp. Muting copy alone leaves history at +12.56pp. Cutting only what earlier positions contribute through A0 at the current slot, leaving the self terms and not redistributing attention, already flips the lead to -1.17pp. Neither head's removal alone flips it. Without the table on the earlier text only, winter falls to 22.91% while 歲 stays at 23.55%.

### Why not autumn?

On the equal mix of histories, 冬 gives 29.73%, 歲 29.63%, 春 3.02%, 夏 13.31% and 秋 3.40%. 秋 has every on-tag of 冬 plus row 45. Give 秋 the trained input vector of 冬 while keeping 秋's projected descriptors: 21.05%. The reverse hybrid gives 7.12%. Averaged over both swap orders, the trained vector accounts for 75.06% of the winter–autumn log-odds difference. For 冬 versus 歲, projected descriptors (+0.271) and trained vectors (-0.267) almost cancel on that scale.

On natural winter sites, turning off just the time mark (row 17) costs 23.50% of the chance, the largest loss among its individual marks. Turning off cold (row 34) costs 4.25%; removing season (row 16) actually raises the chance to 37.31%. On the output side the largest positive mark on 月 after 冬 is light (row 39, +0.689 nats); after 歲 it is years/ages (row 15, +0.540). These are D15's descriptive row labels, not decoded meanings.

### Free writing

Recounted on the archived D37 arms (4000 matched seeds 3700001..3704000, bare `~`, temperature 0.85). This counts actual successors, not probabilities on the same prefixes.

| Removed throughout generation | 月 after 冬 | 月 after 歲 |
|---|---:|---:|
| Nothing | 149/303 = 49.17% | 611/2042 = 29.92% |
| Input descriptor projection | 5/353 = 1.42% | 88/1110 = 7.93% |
| First MLP | 105/224 = 46.88% | 547/2489 = 21.98% |
| Second MLP | 114/306 = 37.25% | 773/2435 = 31.75% |
| Pointer | 193/346 = 55.78% | 758/2078 = 36.48% |
| Learned input vectors | 51/202 = 25.25% | 142/1423 = 9.98% |

Checks in `runs/20261225-burn-D80/output.txt`: sample regenerations match the archives. Stock edits, swaps and identities passed (max error 1.11e-15), and all natural cue sites match full-page stock (max error 1.44e-15). Both Shapley sums and endpoints passed. Registration and original weight hashes unchanged.

## What it means

Her input for each character adds a trained word vector to a trained projection of fixed marks. Removing the projection hurts both pairs. That does not mean the marks alone specify 冬月: the word vector distinguishes winter from its near twin 秋. Against 歲, the comparison changes. First-layer attention reads the page and often holds 歲 back. For example, after 歲歲, removing that attention takes 月 from 5.83% to 38.52%. In the full model the histories that attract 冬 are favorable to either cue. Muting the pointer preserves this pattern, so reading context and copying it are different operations.

The history split includes position and everything on the earlier page. The swaps can make unnatural text, and ablated states need not occur in ordinary generation. The intervals capture page variation under this sampler, not uncertainty about other models or training data.

## Open questions

Does the mark-versus-的 reversal follow the immediately preceding character when it alone is replaced, or does it need a longer phrase? And does 月 denote a moon or a month here? A next-character experiment measures the character, not its sense.

## Verification

- Corrected the lead and index to specify raw probability, not writing frequency. Clarified in the method that the registered calculation precedes both the unknown-character mask and temperature adjustment.
- Added a scope check, post hoc and separate from the registered verdict. At the same sites, applying the `＊` mask and temperature 0.85 gives 冬 a higher mean sampling probability of 月 in both history groups. History still contributes more than cue. The small raw advantage for 歲 on winter histories does not carry through to sampling. These are probabilities, not newly sampled continuations. See `runs/20261225-burn-D80-v/output.txt`.
- Independent archive counts, stock forwards, interventions, both Shapley decompositions and paired whole-poem resampling reproduce the registered results. No change to any registered number, test or verdict.
