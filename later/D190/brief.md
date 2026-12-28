---
tags: [daughter-eim1, brief, runner-astra]
---
# D190 — Does a question start the same stanza clock?

Yes, but the mark doing the reading matters more. A stanza break after ？ still discourages another stanza break soon afterward. That restraint wears off. At a given distance, a current ？ generally reads the break more weakly than a current 。 does.

**PARTIALLY SUPPORTED, 3/4.** When only the earlier mark was a question, changing how one attention head recognized it closed 81.15% of the gap to the full-stop curve. With questions at both ends, changing only the head’s current query helped more than changing only the earlier key, but closed 48.81%, just short of the registered 50%.

## Verified

### The same characters, different marks

Read `P X [k Han characters] Q`. P is the mark immediately before a break X; Q is the mark at which the model predicts what comes next. Thus `？。` below means a question **before** the break and a full stop **after** the intervening text. For each combination, change only X from `~` (stanza) to ⏎ (literal newline). Copying is off: these are raw vocabulary scores, before sampling or masking.

For each output sign, measure the change in its log probability relative to the combined probability of all 376 Han characters. Call those changes N for newline and T for stanza. G = N − T, in nats. Negative G means a tilt **away** from repeating the earlier format; positive G means a tilt **toward** it. Neither says which sign wins.

I used 384 disjoint pairs of archived model poems from D53. Each supplied a history and a sequence of 24 Han characters. Sliding P and X through the sequence kept the words in order and the final position fixed. Each of 9 gaps had all 18 variants per source. These constructed strings need not read like poems. Intervals are pointwise 95% bootstrap intervals from 2000 resamples of whole sources.

| P Q | N / T at k=3 | N / T at k=16 | G short → long | G with link cut, short → long |
|---|---:|---:|---:|---:|
| 。。 | +0.77499 / +1.17315 | +0.34090 / +0.25926 | -0.39816 → +0.08164 | +0.27171 → +0.17932 |
| 。？ | +0.76039 / +0.98583 | +0.31494 / +0.18733 | -0.22544 → +0.12761 | +0.31051 → +0.17786 |
| 。！ | +0.71825 / +1.01265 | +0.31334 / +0.20018 | -0.29440 → +0.11316 | +0.28422 → +0.15814 |
| ？。 | +0.78580 / +1.15161 | +0.33441 / +0.23336 | -0.36580 → +0.10105 | +0.27850 → +0.17695 |
| ？？ | +0.75549 / +0.94281 | +0.31108 / +0.17600 | -0.18731 → +0.13509 | +0.31393 → +0.17521 |
| ？！ | +0.75517 / +0.99948 | +0.30857 / +0.18768 | -0.24430 → +0.12089 | +0.28897 → +0.15632 |
| ！。 | +0.73983 / +1.09592 | +0.31430 / +0.21202 | -0.35609 → +0.10228 | +0.26143 → +0.16508 |
| ！？ | +0.70038 / +0.88562 | +0.28920 / +0.16284 | -0.18524 → +0.12636 | +0.29170 → +0.16134 |
| ！！ | +0.71579 / +0.94603 | +0.28923 / +0.17391 | -0.23024 → +0.11532 | +0.26923 → +0.14642 |

**A passed.** In every row both responses shrank, the stanza response more. Cutting just the link from Q to X in the first attention head (L0H0), redistributing its weight and recomputing downstream, made every short mean positive. For `？。`, after X=`~`, the cut raised mean P(`~`) from 0.11156 to 0.25592 short, but only from 0.29845 to 0.31815 long. The rise in G was +0.46685 intact, -0.10155 cut, and +0.47616 cutting the preceding slot instead. The link’s contribution to the rise exceeded half the intact rise by +0.33498 [+0.32867, +0.34154].

**C passed.** Changing 。 to ？ at Q moved the short-to-long rise by 0.13940 nats on average, versus 0.03143 at P. These are absolute changes within each source, averaged over the other mark. Difference +0.10797 [+0.10423, +0.11162]. At k=8 the same history set gave -0.11667 for `。。`, -0.05653 for `？。`, +0.03272 for `。？` and +0.06754 for `？？`. The first positive tested means for `。。` and `？？` were at 11 and 6, but **both intervals include zero there**. These are not fixed cutoffs.

### What the earlier key can restore

At X, half of L0H0’s key comes from P. For the final read only, I replaced those 64 coordinates with the ones for 。, leaving X’s own half, its value, all other slots and the text alone. Separately I replaced only Q’s query vector with the full-stop vector, over all slots. Error is the mean absolute difference in G from `。。` on the **same** source and gap, averaged over the grid.

| Recipient | Intact error | Earlier key half | Current query | Both |
|---|---:|---:|---:|---:|
| ？。 | 0.04047 | 0.00763 | 0.04047 | 0.00763 |
| 。？ | 0.10805 | 0.10805 | 0.03969 | 0.03969 |
| ？？ | 0.13208 | 0.10833 | 0.06761 | 0.04105 |
| ！。 | 0.05387 | 0.01375 | 0.05387 | 0.01375 |
| ！！ | 0.11744 | 0.08146 | 0.06870 | 0.03481 |

**B passed.** For `？。`, the transplant added +0.27408 to the score at X for either break. It restored short and long G to -0.39092 and +0.07942. Replacing the key for every causal read instead closed 79.72% of the error. Even with Q held at ？, the key closed 72.06% of the gap from `？？` to `。？`. It mostly fixes the earlier mark’s part, not the current mark’s.

**D missed.** From `？？` to `。。`, the key closed 17.98%, the query 48.81%, both 68.92%. The query beat the key by 0.04072 nats of error, but half the original error minus the query error was -0.00157 [-0.00308, -0.00005]. Giving X exactly its full-stop attention weight while keeping the other slots in their original proportions closed 75.56%. Even then short G was -0.29724 rather than -0.39816.

### On lines the model actually wrote

These are separate checks on archived stock poems at temperature 0.85, not extra votes. Only one X is observed in any pair. Nothing was selected by what followed Q.

- **Same-page swaps.** Cross all marks on 192 original histories per band. At 2–4 and 12–20 intervening Han, `？。` gave -0.42023 and +0.06112. The key transplant moved those to -0.44201 and +0.02797, near the `。。` targets -0.45103 and +0.02697. Different poems can supply the two bands.
- **Keep the written P and Q.** With only X varied, `？。` gave -0.34796 on 192 short pages and +0.05633 [+0.03402, +0.07770] on 54 long ones. Cutting the link gave +0.23038 and +0.17965. `。？` gave -0.25424 short and +0.10643 long. Only 10 long `？？` pages qualified, and no long `！！` pages.
- **Match different poems** on exact gap, absolute Q position and original X. In 192 short matches per comparison, `？。` versus `。。` differed by +0.08606 and `。？` versus `。。` by +0.21343. The long differences were +0.06317 in 43 matches and +0.08108 in 63. These subsets overlap the other checks. Words can differ; the long `。。` mean matched to `？。` was itself slightly negative (-0.01132).

**Checks.** The earlier D123 run’s full-stop endpoints and cuts reproduced. Against unpadded stock calculations with copying disabled, 72 prefixes per condition agreed within 5.5511e-16 in probability. Model, source and registration hashes stayed unchanged. No scoring deviations. Run `analyze.py` then `summarize.py` via the campaign launcher. `clock.svg` and `gaps.tsv` show the curves; `scores.jsonl.gz` and `natural.json.gz` retain paired scores and source keys. The display supplement adds intervals and export checks, not votes.

## What it means

A question can start the same kind of restraint as a full stop. What changes is how far that restraint outweighs the competing preference to repeat the format. The earlier mark helps the head find the break. The current mark has the larger effect on the distance pattern, but changing the mark changes more than its query vector. The similar result with ！ argues against reading this as evidence that the model understands a question. This tests the next prediction on fixed pages, not stanza lengths in free writing.

## Open questions

Why does the short-gap difference survive even when X gets exactly the full-stop attention weight? Does it come from what L0H0 reads at the remaining slots, or from how the current character and later layers respond to the same head output?
