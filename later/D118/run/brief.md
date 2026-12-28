---
tags: [daughter-eim1, brief, runner-astra]
---
# D118 — What 的 tells the Daughter about the end of a word

MIXED. The same message from 的 helps the model finish 聲音 (“sound”) and 時候 (“time”). The endings are easier to pull apart in one direction than the other. After 聲, removing the part pointing toward 音 hurts 音 much more than removing the part pointing toward 候. After 時, either cut hurts 候 almost equally. Neither clean separation nor a single broadly transferable completion signal passed its test.

## Verified

The Daughter predicts a character at a time. At 聲 in 的聲, for example, its first attention head (L0H0) looks back at 的. How strongly it looks varies, but the vector sent by 的 before weighting is identical every time. I changed just that contribution at the last character, keeping attention in both layers fixed. I let the later computations respond, including the feed-forward networks (MLPs). No text, keys, earlier states or other first-layer writes changed within a comparison.

I appended 的 or 一 and a word starter to the same 128 fresh, 24-token model-generated prefixes. CUT removes all or part of the 的 vector on 的聲, 的時, etc. PUT leaves 一聲, 一時, etc. on the page but replaces all or part of 一’s vector with 的’s. A partial edit changes only the projection along the chosen ending’s output vector, centered against the mean of 355 non-panel word outputs. The effects below exclude the copy pointer and renormalize over 376 Chinese characters. Punctuation cannot win the missing probability. Probabilities are means before sampling temperature; log odds are computed per prefix, then averaged.

### The whole message works; the two endings overlap

Removing the whole write took 音 after 的聲 from 75.4393% to 21.3768% and 候 after 的時 from 97.1986% to 73.6028%. The full transplant took 音 after 一聲 from 2.9830% to 60.8802% and 候 after 一時 from 4.0086% to 85.6395%. Both anchors passed in both directions.

Here is the change in log odds against all other word characters, in nats. Positive means the 的 component helps: loss on removal, gain on transplant.

| Component changed | CUT 聲音 | CUT 時候 | PUT 聲音 | PUT 時候 |
|---|---:|---:|---:|---:|
| 音 | +1.2878 | +0.5521 | +1.7482 | +0.5763 |
| 候 | +0.2633 | +0.6327 | +0.2555 | +1.5670 |

On CUT, own versus other was 4.890 times for 聲音 but only 1.146 for 時候, below the required 2×. The smaller difference was real on these prompts: +0.0807 [+0.0547, +0.1085] nats, paired 95% bootstrap over prefixes. Both own cuts beat 63/63 equal-length random directions in absolute effect. Even so, a small reliable advantage is not clean separation. Both transplants favored their own target.

As a further test, I removed the part of each ending direction shared with the span of all other tested readouts before projecting the 的 write. The resulting 音 cut cost 聲音 +0.7352 versus 時候 +0.1264; the 候 cut cost 時候 +0.4770 versus 聲音 +0.0603. Selective edits exist if constructed that way. This does not show that the model itself splits the message that way.

### What transferred

The shared direction averages how the other core endings’ scores respond to a small change in the write, measured at half strength on 32 separate prefixes. Each core test excluded its pair; all new candidates used the same direction estimated from the core alone. The new nouns were chosen from the vocabulary before measurement, not by the model’s scores. The table shows CUT effects at each component’s actual projected length.

| Pair | Whole | Own | Largest other cut by magnitude | Shared |
|---|---:|---:|---:|---:|
| 聲音 | +2.4863 | +1.2878 | 候 +0.2633 | +0.7788 |
| 時候 | +2.5247 | +0.6327 | 音 +0.5521 | +0.7056 |
| 歲月 | +0.8862 | +0.7404 | 亮 +0.4549 | +1.0139 |
| 花兒 | +1.5086 | +1.1420 | 音 +0.4955 | +0.5937 |
| 月亮 | +0.6083 | +1.1588 | 兒 -0.5528 | +0.0140 |
| 眼淚 | +1.8929 | +1.1559 | 亮 -0.2283 | +0.5063 |
| 心情 | +0.1772 | -0.1066 | 兒 -0.2313 | -0.0816 |
| 身影 | +1.6816 | +0.8818 | 亮 +0.6994 | +1.0462 |
| 童年 | -0.3104 | +0.3195 | 月 +0.2436 | +0.7484 |
| 星光 | +0.9187 | +1.0507 | 月 +0.6664 | +0.9794 |
| 歌曲 | +0.4501 | +0.5949 | 兒 -0.2526 | +0.0107 |

For either test the whole effect had to reach 0.50 nat. The shared projection had to recover at least 50% of that effect, and the shared direction at the own edit’s length had to help and beat at least 60/63 random controls. Only 歲月 (1/5 core) and 身影 and 星光 (2/6 new) passed, short of 4/5 and 3/6. At equal length the shared effects on 聲音 and 時候 were +0.6996 and +0.3903, also beating 63/63 randoms. Some support is shared; it falls short of sufficiency.

The less stringent own-direction test required beating every other single cut, not doubling it, plus the registered size and random controls. It passed on 5/5 core and 3/6 new, more new hits than predicted. Only 3/6 new pairs had enough whole effect to qualify. Two hits, 眼淚 and 身影, had stock probabilities of just 0.0537% and 0.0817%. And rotating the starters within each panel still gave 3/5 and 4/6 hits. Those rotations are mismatches to the chosen pairs, not necessarily nonsense: one is 月兒. Targeting an output is not evidence for recognizing its word.

### What the rest of the model adds

For the whole CUT on 聲音 and 時候 respectively, the direct changes in target score relative to the reference mean were +2.0896 and +1.4037 at the original final scale. The first MLP added +0.5669 and +0.4363; the second added +0.3592 and +0.6342. These are logit accounts, not independent knockouts. Later attention values, final normalization and competition among words also enter the log odds.

Holding both MLP outputs at their original values cut the whole effects to +1.0746 and +1.1092 nats, versus +2.4863 and +2.5247 with them active. For the isolated own edits the MLPs added only +0.1333 and +0.0509 nats. Across the panels, there was no convincing general bonus for the correct pairing. Removing the attention weight and final scale from the whole-write MLP contribution, the matched-minus-mismatched gap was +0.0762 of mean absolute direct support in core (permutation p = 0.233333), -0.2065 in new pairs (p = 0.950000).

### Exploratory: why the near tie?

On 時候 the final normalization offset the 候 cut by -1.1197 in the score margin but the 音 cut by just -0.0089. Holding only that final divisor at its original value changed the own-to-cross log-odds ratio from 1.146 to 2.907. Matching edit lengths without freezing the divisor gave 1.919. Neither diagnostic changes the registered result.

Even the remainder of 的 perpendicular to all 11 centered readouts mattered. Removing it cost +0.9256 and +0.9998 nats on the anchors, falling to +0.0450 and +0.1805 with both MLPs held fixed. That remainder was defined using all endings, not held out. Its direct contribution to those margins is zero by construction; downstream changes, including scaling and other words, are not.

Checks: the D72 free-attention transplant replay matched both published anchors. Stock and frozen-edit replay passed, and the weights’ digest stayed unchanged. No registered changes. See output.txt for all grids, matrix.tsv for the paired 11 × 11 cross-effects, PREREG.md and analyze.py for the main run, then POSTHOC.md and diagnose.py for the exploratory checks.

## What it means

The head sends one vector with several usable, overlapping directions. A large part of its help comes from how later computations respond to the full vector, not just its direct push toward the next character. Neither an equal-length random edit nor competition with punctuation explains the anchor results. But a failed shared-direction estimate cannot rule out every shared signal, and an editable output is not a separate word circuit. These were fixed, sometimes awkward prompts, not counts of what she writes freely.

## Open questions

Does the part invisible to the direct ending scores recruit the same MLP neurons after 聲 and 時, or do different neurons change the final scale in each context?