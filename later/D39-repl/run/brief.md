---
tags: [daughter-eim1, brief, runner-astra]
---
# D39-repl — The dictionary leads, but what counts as a vote?

## Verified

REPLICATED at the original sampling temperature. On 4096 fresh poems the dictionary won 48.4503% of draws (95% interval [48.1885, 48.7177]). It led the census by 14.3546 percentage points [13.9084, 14.8123], yet its entire interval was below 50.0%. Fresh checks: 14/14 passed. Original: Opus `runs/20261224-wave5-D39`. Replication: Astra `runs/20261225-burn-D39-repl`.

**What a vote is.** Start with `~`, draw 80 characters at temperature 0.85, blocking ＊. On the same intact prefix, compare the raw log probability of what she actually wrote with and without each part, copying included, before masking or temperature scaling. The largest positive loss wins: dictionary = descriptor table, census = output bias, self = learned input and output character vectors together. Nobody wins if no removal hurts. Keep signs and nonwinners in the denominator. There were no ties.

**Anchor: 20/20.** Regenerating seeds 3900001..3902000 matched 2000/2000 archived poems byte for byte after decompression in each arm, intact and no census. The original self-share ratios returned at 0.67 for openings and 0.05 for 愛 or 你. Self won 89.3% of `~` and 81.5% of newlines. Averaging own vectors within groups sharing identical descriptor columns cost +2.707 nats on `~`. Writing without the census took 愛你 from 1.509 to 0.003 per poem.

**Independent estimate.** Seeds 73952001..73956096. Intervals resample whole poems, 4000 draws.

| Winner | Anchor, 160000 draws | Fresh, 327680 draws | Fresh 95% interval (%) |
|---|---:|---:|---:|
| Dictionary | 48.5% | 48.4503% | [48.1885, 48.7177] |
| Census | 34.2% | 34.0958% | [33.8782, 34.3137] |
| Self | 15.5% | 15.5261% | [15.3497, 15.7016] |
| Nobody | 1.9% | 1.9278% | [1.8783, 1.9797] |

D39’s original predictions still pass 0/3. Besides the majority miss, self was less frequent after `~` than from the sixth place on (ratio 0.7126 [0.6848, 0.7407]), and less frequent on 愛 or 你 than elsewhere (0.0435 [0.0373, 0.0498]). Both missed the 1.5 bar. Self won 89.9% of `~` and 82.2% of newlines. The signs `~。⏎？！` share a descriptor column; averaging within all identical-column groups cost +2.708 nats on `~`. In paired free writing, removing the census reduced 愛你 from 5996 to 11 occurrences (99.8165%).

**Power.** At the anchor's whole-poem dispersion, a center of 48.5% was classified below half at rate 0.2139 with 40 poems, versus 1.0000 with 4096. At 51.5% the above-half rate with 4096 was also 1.0000. These are rates over 10000 simulated samples holding dispersion fixed. The 0.0250 lower-tail rate at 50.0% is calibrated on the same errors, not independent evidence.

**Control.** Rotate targets among poems within blocks of 64 at each absolute position. This preserves exact character counts by step, but not the match to the prefix. The census now led at 70.2643%; dictionary fell to 10.4593%, a drop of 37.9910 points [37.6757, 38.3167] resampling blocks. Removing the dictionary went from hurting actual targets (+1.039 nats) to helping mismatches (-1.04308 nats).

**Which target?** On those same prefixes, the most likely writable character gave the dictionary 51.4725% [51.1291, 51.8152]. Weighting every writable candidate by its actual sampling probability instead gave 48.5331% [48.3165, 48.7479]. Realized minus expected was -0.0828 points [-0.2172, 0.0573]. Cooling only that draw to 0.50 raised expected share to 50.8649% [50.5789, 51.1504].

**Cooling the entire poem (secondary).** At 0.50 on the same seeds the dictionary actually won 69.8212% [69.4326, 70.2143]. Its expected share was 69.9034%. The expected increase of 21.3703 percentage points splits into 2.3318 [2.2437, 2.4231] from reweighting the next draw on the original prefixes and 19.0385 [18.5853, 19.4779] from replacing those prefixes with the colder ones while keeping the next draw cold. This split depends on the order of the changes.

**Checks and deviation.** I wrote the incremental generator and an independent reader that mixes separately normalized vocabulary and page distributions. The anchor used stock scoring. The fresh reader's largest checked log-probability discrepancy on the main sample was 9.77e-15. All 31 stock tensors matched a fresh load. The weights and preregistration hashes were unchanged. No original analysis code or cut-run measurements were used. NumPy was absent at import. Before any model computation I switched the bootstrap generator to torch.Generator with seeds and rules unchanged (deviations.md).

## What it means

The lead depends on matching a character to its context, not just how often she writes it. The control does not distinguish the last character, longer history and copying. The majority depends on what we count: even without changing the prefix, the top choice and an actual draw give different answers. Excluding signs also changes it: dictionary wins 60.1550% of nonsigns.

Cooling changes which contexts she writes herself into. That accounts for most of the jump in dictionary wins in this comparison. More wins need not mean more damage when the dictionary is removed: its mean cost per emitted character was +1.039 nats at 0.85 and +1.041 at 0.50, while census cost fell from +0.778 to +0.524. These are descriptive averages, not an equivalence test.

“Self” is narrow. The learned projections of the dictionary, attention and copying are not included in that label. Winner counts measure sensitivity to removing the released components; they are not fractions of authorship. All intervals concern this generator, prompt and sampling procedure.

## Open questions

Does cold writing create runs where the pointer can supply a frequent character without its census bias, letting the dictionary win by default? Repeat the history comparison with copying muted only at scoring, then separately during generation.
