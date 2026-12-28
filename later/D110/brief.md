---
tags: [daughter-eim1, brief, runner-astra]
---
# D110 — The newest stanza mark helps, but another can do the job

## Verified

PARTIALLY SUPPORTED. At a full stop (`。`) near the start of a stanza, copying raised the average chance that the next character would close it (`~`). Copying at random or by distance alone turned that average help into a small hindrance. The model leaned heavily on the mark that opened the current stanza, but **it did not always need that particular mark**. Where another earlier `。~` was visible, the average benefit survived taking the newest one out of its usual delivery slot.

### What changed on the same page

I generated 3072 fresh stock poems, each from a bare `~` with 80 draws. At each of 42568 full stops I froze the text, hidden state and vocabulary scores. OFF uses just the vocabulary. Every copier spent exactly the stock probability of copying for that prefix, before masking `＊` and applying temperature 0.85. Only the destinations or the characters they delivered changed. Repeated characters were pooled **before** sampling probabilities were calculated.

Effects below are mean changes from OFF in percentage points (pp), not counts of sampled endings. Brackets are marginal 95% intervals clustered by poem, paired across readings. Young means the full stop is 1 through 5 positions after the latest `~`.

| Opening of the young stanza | Full stops | OFF | Stock | Stock minus OFF, pp |
|---|---:|---:|---:|---:|
| Only the prompt `~` | 2165 | 24.2634% | 23.4143% | -0.8491 [-0.9710, -0.7272] |
| Latest `~` immediately after `。` | 7628 | 15.1855% | 20.6422% | +5.4567 [+5.1119, +5.8015] |
| Other internal `~` | 693 | 25.3832% | 28.8112% | +3.4280 [+2.3096, +4.5464] |
| All young | 10486 | 17.7337% | 21.7544% | +4.0207 [+3.7249, +4.3165] |

The prompt has no predecessor. Its depth also fixes absolute position, so the first row is a separate description, not a matched test of the preceding `。`.

### Which changes reverse the boost?

The last column is the share of the copy branch aimed at the **actual opening slot** in young stanzas opened by `。~`. It is not the share aimed at all copies of `~`.

| Copy destinations | All young, pp | Young after `。~`, pp | Opening share after `。~` |
|---|---:|---:|---:|
| Stock | +4.0207 | +5.4567 | 0.14259 |
| Uniform over visible positions | -0.2232 [-0.3182, -0.1282] | -0.2464 [-0.3570, -0.1357] | 0.03338 |
| Position table only | -0.5393 [-0.6258, -0.4528] | -0.4779 [-0.5767, -0.3792] | 0.04936 |
| Rotate predecessor scores | +3.9701 [+3.7264, +4.2139] | +5.1244 [+4.8416, +5.4072] | 0.12143 |

Uniform and position-only passed the sensitivity requirement in both groups: the lower interval limit on lost opening share exceeded 0.05. The uniform reversal is small and sampler-specific: before masking and temperature, its effects were +0.0045 and +0.0185 pp, respectively. By contrast, at depths 41 through 79, suppression was large even with uniform copying (-17.8339 pp; stock -20.2144 pp).

Rotation moved only the predecessor part of the pointer score among nonprompt positions, retaining the destination's own key contribution and distance. I averaged predictions over every nonzero circular shift within each prefix; 8 full stops had no possible shift and kept stock. **Rotation failed the sensitivity gate.** It lost only +0.00079 [-0.00080, +0.00237] of opening share overall when young and +0.02116 [+0.01947, +0.02286] after `。~`. It preserved the boost, but it also largely preserved the target. This does not establish that predecessor information is dispensable.

### Exchange the delivered character, not the history

At 7605 young full stops after `。~`, I exchanged the opening slot's delivered `~` with a nearby Chinese character that itself followed a Chinese character. The prefix and slot weights never changed. There was no eligible partner in 23 cases. The net conditional share lost to `~` was +0.13112 [+0.12852, +0.13371], well over the sensitivity bar.

- Stock: +5.44613 pp. Swapping the opener: +0.09946 [-0.14128, +0.34020] pp. The drop was +5.3467 [+5.2147, +5.4787] pp, but the predicted **negative** mean was not established. Of the individually positive cases, 3137/5918 lost the boost.
- Same partner, same page, swap the prompt mark instead: +5.52495 pp. Swap a different nearby Chinese character instead: +5.53887 pp. Only 22/5918 and 28/5918 positives disappeared, respectively.
- On 5573 of those pages with an earlier `。~` as well, stock gave +6.90492 pp. Swapping that earlier pair's mark gave +4.39760 pp; swapping the latest gave **+0.97599 [+0.66804, +1.28393] pp**, still positive. The paired difference was +3.4216 [+3.3340, +3.5093] pp. The newest mark's advantage in conditional copy share exceeded the position-only advantage by +0.05496 [+0.05318, +0.05674]. Preference, yes; necessity for a positive mean here, no.

Post hoc, subtracting that subgroup from the full swap totals leaves 2032 cases with no other `。~`. Their mean went from approximately +1.445 to -2.305 pp; 1239/1372 positives disappeared. This is descriptive arithmetic, not a registered subgroup test. Other kinds of `~` can still be present.

### Young and older at the same position with the same number of marks

For stanzas opened by `。~`, I matched absolute full-stop position and visible `~` count including the prompt. Each of 351 shared cells had at least 4 full stops per side and received the same weight on both sides, proportional to the harmonic mean of the counts. Coverage: 6824/7628 young and 19311/20293 older (depths 6 through 79). Intervals hold these overlap weights fixed.

| Reader minus OFF, pp | Young | Older |
|---|---:|---:|
| Stock | +3.8724 [+3.6766, +4.0682] | -2.8226 [-3.1837, -2.4615] |
| Uniform | -0.9628 | -8.8251 |
| Position only | -1.0272 | -10.0386 |
| Rotated | +3.6294 | -5.8563 |
| Uniform with a bonus for any `~` | +5.0277 | -1.1777 |

The stock sign changed, but the predicted extra targeting in young stanzas failed. Stock opening share was actually **lower** when young (0.12972 vs 0.13426); the young-minus-older difference after subtracting the position-only preference was -0.02195 [-0.02441, -0.01950]. OFF already gave `~` 14.9680% when young versus 32.7571% when older. Matching does not randomize stanza age or equalize those floors.

Post hoc accounting explains how this is possible. Before sampling adjustments, young copies added about +6.2350 pp of `~` but displaced +3.0162 pp of vocabulary `~`. Older copies added **more**, +8.9360 pp, but displaced +9.5374 pp. The raw difference in effects was +3.8202 pp; masking and temperature together added +2.8748 pp to the gap. These are means of per-prefix contributions, not products of average shares.

A stricter comparison against depths 41 through 79 retained just 542/7628 young cases. On that narrower overlap the young effect was unresolved, +0.1265 [-0.2441, +0.4972] pp, versus -18.8720 pp on the older side. The broad young average does not travel to every slice of the page.

### A copier that likes the sign anywhere

On 512 separate calibration poems I fitted a single multiplier, 3.106393, for every visible `~` in an otherwise uniform copier. It matched stock's mean raw copy mass on `~` at young `。~` openings in calibration, not the outcome on test pages. On held-out young `。~` pages it gave +6.6977 [+6.4608, +6.9346] pp. It even reproduced both matched signs above, though the matched age gap was smaller than stock's by +0.4896 [+0.2606, +0.7185] pp.

Moving that copier's entire `~` allocation onto older marks, including the prompt, left opening share 0.00000 and the same +6.6977 pp. This equality follows from pooling identical character ids. The empirical result is that a single, separately calibrated bonus sufficed, not that the model learned such a rule.

Checks: 245760 test draws and 40960 calibration draws replayed against the stock model with 0 mismatches. Maximum raw budget drift 5.5511e-16. The opening-sensitivity failures are scientific results, not numerical failures. Weights and preregistration hashes were unchanged. No changes to the registered tests. The labeled arithmetic in `output.txt` comes from `contrasts.py` after `analyze.py`; `POSTHOC.md` records its scope.

## What it means

The model can copy a stanza mark and still make closing less likely. Copying takes probability away from the vocabulary, which may already favor closing more strongly. On these pages the newest `。~` supplies much of the early help, but another mark can carry enough to keep the average positive. A preference for the right character and a requirement to find its newest occurrence are different claims.

This tests the next draw on stock histories. It does not show what stanzas a less accurate copier would write for itself, or which upstream circuit made an opening attractive.

## Open questions

Does an earlier `。~` actually supply the remaining boost when the newest delivery is swapped, or does it mainly identify pages that already favor short stanzas? A crossed removal of the latest and older deliveries on the same pages could separate those explanations.
