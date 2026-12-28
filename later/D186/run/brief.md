---
tags: [daughter-eim1, brief, runner-astra]
---
# D186 — One shared neuron helps finish 聲音 and 時候 in different ways

ASYMMETRIC. The two words share some help, but not the same strongest team. Only L0n41 appeared on both lists. With the message from 的 intact, this first-layer neuron was **less** active on every test page at both words. Restoring that lower activity helped the model finish both 聲音 (“sound”) and 時候 (“time”), even when it couldn't change the final scale of the scores.

The list found at 聲音 passed the transfer test at 時候. The reverse patch helped too, but wasn't exceptional among equally many neurons matched for layer and roughly how much they changed. The passing direction was sensitive to whether L0n41 just made the list.

## Verified

### What was taken away

At the end of 的聲 or 的時 the Daughter predicts the next character. Its first attention head, L0H0, sends a weighted message from 的. I removed only the part perpendicular to 11 ending directions, each measured against the same mean of 355 other Chinese character outputs. This part has no direct effect on those score differences at fixed scale (largest absolute dot product 3.289e-16). It can still change later computations and scores of rivals.

I kept attention weights fixed at their intact values in both layers, not the values the heads transmit. At the last position I let the later computations respond unless explicitly patched. I scored 音 or 候 against all other Chinese characters in a pool of 376, excluding copying and punctuation. Gains are mean changes in log odds, in nats, before sampling temperature.

The original D118 test pages reproduced the losses of +0.9256 and +0.9998, or +0.0450 and +0.1805 when both feed-forward networks (MLPs) were held at their intact outputs. For the new test I generated 320 distinct 24-character prefixes from `~` at temperature 0.85. Separate sets of 64 per word served for discovery. I appended each test suffix to the same remaining 192 prefixes, without selecting on the continuation.

| Tested | Mean chance intact → cut | Loss | Loss with both MLPs held intact | Rescue by restoring both MLPs |
|---|---:|---:|---:|---:|
| 聲音 | 74.6373% → 54.7151% | +0.9132 | +0.0424 | +0.8708 |
| 時候 | 96.9324% → 91.8991% | +1.0259 | +0.1881 | +0.8378 |

### Which neurons carried over?

I ranked all 256 neurons by how much restoring each one alone after the cut helped its word on discovery pages. I patched the best 8 together on test pages. Only the **identities** crossed words: restored values always came from the intact version of the recipient's own prompt. Unpatched downstream neurons could respond. Brackets are paired 95% bootstrap intervals over test prefixes, not over the discovery ranking or the choice of words.

| List found at → tested at | Live rescue | Fixed final divisor | Layer-matched cutoff, live / fixed | Layer + response cutoff, live / fixed |
|---|---:|---:|---:|---:|
| 聲音 → 聲音 | +0.5550 [+0.5446, +0.5661] | +0.4041 | +0.1126 / +0.0901 | +0.3175 / +0.2376 |
| 時候 → 時候 | +0.4500 [+0.4371, +0.4635] | +0.5333 | +0.1301 / +0.1356 | +0.3498 / +0.3368 |
| 聲音 → 時候 | +0.1947 [+0.1898, +0.1997] | +0.1780 | +0.1858 / +0.1723 | +0.1733 / +0.1367 |
| 時候 → 聲音 | +0.1712 [+0.1616, +0.1814] | +0.1569 | +0.1161 / +0.0944 | +0.2086 / +0.1745 |

Both same-word checks passed. Transfer required a positive lower limit, at least 0.10 nat and 25% of the recipient's own rescue, and beating the 95th percentile of each family of 255 random sets. The stricter matching also preserved counts by how much each neuron's output moved at the recipient on discovery pages: silent, then quartiles. 時候 → 聲音 beat 224/255 of those sets live and 236/255 fixed, missing only that control. These are benchmarks, not significance tests.

Changing the word starter mattered. Keeping the transferred list and target but averaging over the other 9 starters gave -0.0142 for 候 and +0.0216 for 音. Swapping just the anchors gave -0.2535 for 聲候 and -0.2910 for 時音. Both correct-starter advantages over the wider mismatch panel cleared the 0.05 bar live and fixed.

### A change in score or just a change in scale?

I held the final root-mean-square (RMS) divisor at the intact page's value for both cut and patched states. Earlier normalizations stayed live. The first two columns below add to fixed rescue; the last is the additional change in odds when the divisor can respond for **all** words. Positive competition means rivals lose ground relative to the reference mean.

| Patch → tested at | Centered target, fixed | Competition, fixed | Net final RMS effect |
|---|---:|---:|---:|
| Both MLPs → 聲音 | +0.6234 | -0.1188 | +0.3661 |
| Both MLPs → 時候 | +0.1684 | +0.2005 | +0.4689 |
| 聲音 list → 時候 | +0.1230 | +0.0550 | +0.0167 |
| 時候 list → 聲音 | +0.1927 | -0.0358 | +0.0143 |

So the final scale explains much of the all-neuron rescue, especially for 候, but little of either cross-list gain. Both transfers improved the target score itself.

### The overlap and its limits

L0n41 alone restored +0.0477 at 聲音 and +0.1815 at 時候. The other 7 from the 聲音 list together gave only +0.0107 at 時候. The other 7 from 時候 gave +0.1287 at 聲音. These interventions need not add. Selecting explicitly for help at **both** words instead, by the smaller discovery rescue, also found shared support: 8/8 helped each word separately on test, and jointly restored +0.2424 and +0.3682. That's not a blind transfer test.

**Exploratory sensitivity.** L0n41 ranked first at 時候 but barely eighth at 聲音 (+0.0491 vs +0.0490 next). Resampling the 聲音 discovery pages put it in 1037/2000 lists. At 時候 the live 0.10 size check passed for 1037/1037 lists with it and 0/963 without. Matching total movement within 5% as well as response bins put it in 255/255 controls there: the original +0.1947 barely beat +0.1935 live, and +0.1780 missed +0.1830 fixed. This comparison tests the rest of the list, not the shared neuron's importance.

**Exploratory path check.** Restoring L0n41 lowered activation on 192/192 pages per word. Its immediate change in the fixed, centered target score was +0.0541 for 音 but **-0.0371** for 候. The later MLP added +0.0030 for 音 and **+0.1539** for 候. The latter reverses the target-score sign. That's not the same as reversing the odds: with later writes held at their cut values, 候 still gained +0.0307 in fixed log odds and +0.1860 live.

Stock replay including copying, full-sequence frozen edits, score identities and unchanged weight digest passed. No primary deviations. POSTHOC.md documents the supplement's donor check repair: exact agreement with the actual cached donor, at most 4.441e-16 difference from local recomputation. Reproduce with the campaign dpy running analyze.py then sensitivity.py. See output.txt, pages.jsonl, sets.json, neurons.tsv, paired.tsv and controls.tsv.

## What it means

A common neuron is not necessarily a common instruction to write the ending. Lowering the same neuron's activity directly favored 音, while the next layer turned an initially unfavorable score change into support for 候. The registered asymmetry describes these shortlists, not a general one-way relationship between words. These are forced prefixes and partial activation restorations, not a frequency study of her poetry.

## Open questions

Which later neurons turn L0n41's negative direct contribution to 候 into positive support? Do they change which word wins, or mostly replace a gain the final normalization would have supplied anyway?
