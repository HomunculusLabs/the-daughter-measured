---
tags: [daughter-eim1, brief, runner-astra]
---
# D37-repl — How much of 歲月 is a lookup?

**REPLICATED.** With no attention, MLPs or copying, 歲 gives 月 a 42.16% chance. The intact model gives it 22.06% on fresh poems. The descriptor matters even when replaced by another of the same length. But neither input component is as strong alone as the original deletion test suggests: normalization amplifies whichever one remains.

## Verified

### Anchor

I replayed the archived poems of `runs/20261224-wave4-D37` (Opus) against the stock model and its in-memory cuts. The original seeds 3700001..3704000 reproduced every next draw on its own prefix: 1600000 draws across 5 arms, 0 mismatches. All 16/16 anchor groups matched at published precision, including the original 3/4 result. This replicates D37's finding, not its rejected prediction about the order of the smaller effects.

- At 10323 sites following 歲, 夜, 年 or 我是, removing the projected descriptors from all inputs cut raw P(月) from 5.78% to 1.87% (67.7% lost). Weighted free writing: 6.99% to 1.93% (72.4% lost).
- After 歲, 22.76% intact versus 42.16% layer-free. The latter was exploratory in D37. On the original swap subsets, the learned input vector accounted for 65% of the 歲 versus 年 log-odds gap on 歲 histories, 71% on 年 histories. 冬 led at 36.04%. The median table loss for 47 other strong pairs was 71.2%.

### Fresh replication

I wrote a separate cached sampler and probability calculation. Each arm uses 4000 matched seeds, 174392001..174396000, prompt `~`, 80 draws at temperature 0.85 with `＊` blocked. Fixed-prefix probabilities are raw (temperature 1, `＊` allowed, copy included unless muted). The free column counts actual successors, weighting each cue as often as it appears in intact text. Loss is the fraction of the intact value lost, not percentage points. Brackets are paired 95% intervals from 2000 whole-poem resamples. Differences use unrounded values.

**A — Same original tests pass and fail.** At 10512 pooled sites in 3107 poems:

| Removed alone | Fixed P(月) | Fixed loss | Free rate | Free loss |
|---|---:|---:|---:|---:|
| Nothing | 5.90% | — | 6.75% | — |
| Input descriptor projection | 1.96% | 66.7% [65.7, 67.7] | 1.75% | 74.2% [67.9, 79.4] |
| First MLP | 5.95% | -0.9% | 7.15% | -5.9% |
| Second MLP | 5.63% | 4.4% | 8.54% | -26.4% |
| Pointer | 6.56% | -11.3% | 8.40% | -24.4% |

The table's smallest lead in fixed loss was 62.3 percentage points [60.8, 63.7], over the second MLP. It cost more than half and led in free writing too, where its cut changed the weighted rate by -5.01 points [-5.65, -4.36]. The second MLP mattered more than the first on fixed text, contrary to the original ordering. P1, P3 and P4 passed; P2 failed.

**B — The layers hold back an already strong answer.** At all 2212 歲 sites, layer-free minus intact was 20.09 points [18.90, 21.31]. The bare value is constant across seeds by construction; the fresh test concerns the gap. Intact raw P(月) was 22.06% [20.85, 23.26], versus 2.40% after 夜, 1.58% after 年 and 1.05% after 我是. At 歲 the writing sampler instead assigned 26.96%; it drew 月 on 592/2212 occasions (26.76%).

- Cutting the projection everywhere took 歲 to 7.29% (66.9% lost); cutting only the current 歲 took it to 9.50% (57.0% lost). On the same 歲 histories, substituting just 年's projection gave 14.14%, just 年's learned vector 8.46%, both 3.72%. Averaging both swap orders on the logit of the mean, the learned share was 64.5% [64.0, 65.0] on 歲 histories and 70.4% [70.1, 70.8] on 年 histories.
- After 歲歲, cutting first-layer attention raised 月 from 5.93% to 37.22%; after a 歲 preceded by neither 歲 nor 年, from 26.25% to 36.44%. Context matters even when the bare lookup is strong.
- Among cues read at least 100 times, 冬 still led at 36.29%. The bare and full rankings for 月 correlated at +0.878. For 48 other targets passing D37's strong-pair screen, median table loss was 70.4%: reliance on descriptors is not unique to 月.

### C — Does any projected vector of the right length work?

No. Keeping the learned input of 歲, I replaced only its current projection with each other Han character's projection scaled to the same length. Earlier text, copy identities and output side stayed fixed. The full-model panel used the same 256 random 歲 sites from 224 poems for every donor. These are ranks in the finite vocabulary, not significance tests.

| Readout | True 歲 | Projection deleted | Median donor | Donors beaten |
|---|---:|---:|---:|---:|
| No layers | 42.158% | 31.431% | 5.475% | 372/375 (99.20%) |
| Full model, panel sites | 22.459% | 9.892% | 4.840% | 369/375 (98.40%) |

Both cleared 95%; the full advantage over the median was +17.619 points against a 5 point bar. The true pairing is strong, not uniquely optimal: 冬's projection on 歲's learned vector reached 30.582% on the panel. Among *unmodified* Han inputs, 歲 ranks 1/376 for bare 月.

**Normalization diagnostic.** The bare calculation divides the input by its root mean square before scoring. With the usual recomputation, the projection alone gives 23.157% and the learned vector alone 31.431%. Keeping the divisor of the intact sum instead gives 12.545% and 8.728%, respectively. Bias alone gives 1.275%. Holding the divisor fixed is a diagnostic, not the normal model.

Checks: the cached sampler matched stock generation on 3/3 fresh seeds per arm. Across 8 fresh pages per condition the largest probability discrepancy was 1.05e-15. The bare readout matched stock with both blocks and copy disabled to 3.61e-16. Model and preregistration hashes unchanged. No code, measurements or poems reused from the interrupted attempt. Deviations: none.

## What it means

“Lookup” means the current input, output vectors and counts already favor 歲月. It does not mean someone wrote a 歲→月 rule in the descriptor sheet. The marks are fixed; their projections and the character-specific vectors are learned. The normalizer makes a surviving input component louder, enough here to reverse which component looks stronger alone. Neither isolated probability is a share of the intact result.

The substitutions test direction at matched projection length, not matched length of the sum or a natural phrase. The intervals describe variation across poems from this model and sampler, not other checkpoints, training examples or whether 月 means moon or month.

## Open questions

Across other strong pairs, how often does holding the normalization divisor fixed reverse which input component appears sufficient? Do the same pairs still reverse when the layers process the altered embedding?
