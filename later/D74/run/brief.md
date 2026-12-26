---
tags: [daughter-eim1, brief, runner-astra]
brief_id: D74
run: 20261225-burn-D74
---
# D74 — L1H0 reads back to 愛, not 你

## Verified

**PARTIALLY SUPPORTED, 3/5.** At a period, L1H0 often looks back to the first character of the clause. In 愛你。 it is the message from the 愛 position that helps her close the stanza. Silence the head and she writes 愛你 **more** often, but is **less** likely to end a stanza there.

I used 2048 matched seeds per arm, bare `~`, 80 draws at temperature 0.85, plus 256 separate calibration poems. “Cut” zeros only L1H0's output and recomputes what follows. Unless marked local, it acts at every step. Fixed-page comparisons reuse the intact model's text. Probabilities follow the sampler with ＊ blocked; entropy and KL use the raw law including ＊. Brackets are 99% intervals from 2000 paired resamples of whole poems. Replacement means and the donor pool are fixed across resamples.

### Where it looks (H2 passed)

Across 163840 steps the head puts 0.42365 of its attention one place back. Removing that link costs 0.07050 bits of next-token KL; removing all links six or more back costs 0.00136. But D06's odd look 3–5 places back at 。 has a target: at query positions t>=20, **0.77171 of the mass in that band lands on the first character of the current clause**. A clause here is a run between marks, not a linguistic annotation.

At 15606 periods after 3–5 unbroken characters, I changed the head only at the period. Each key is partly about the character itself and partly about its predecessor.

| What the head can use | Attention to first character |
|---|---:|
| Intact | 0.46551 |
| Position alone | 0.02908 |
| Remove predecessor half of the scores | 0.05774 |
| Remove own half instead | 0.38172 |
| Exchange only the predecessor scores of first and second | 0.04544 |

Deleting the link to the first character and redistributing its weight moved the next draw by 0.07097 total variation, versus 0.02518 for the nearer second character. Difference 0.04579 [0.04427, 0.04748]. This is more than a visual pattern in attention. On these clauses cutting the first link **raised** P(`~`) by 0.03085 on average. A look at an opener does not always say “close.”

### Which message closes 愛你。 (H3 passed, H4 reversed)

On 2415 actual endings from 1211 poems, I kept the earlier prefix and period fixed and replaced 愛你 with a sampled non-愛你 pair from the ends of calibration clauses. With the pointer off, P(`~`) was 0.64208 on 愛你。 against 0.26375 on the substitutes. The mean within-site gain in log odds was 1.83511 nats.

Following D34, I switched each head's access to the preceding text between the two pages, recalculating the state at the period. Averaging marginal gains over every switch order assigns shares of 0.38846 to L0H0, 0.24296 to L0H1, **0.35389 [0.33990, 0.36650] to L1H0**, and 0.01469 to L1H1. This credits information coming in through each head's access to history, not all upstream computation used to form its query.

I then split L1H0's contribution in every other-head configuration, switching the two values and each affected key half separately. Values are the messages; keys help decide where to look.

| Component | Contribution to the gain, nats |
|---|---:|
| Value from 愛 | 0.69683 [0.65957, 0.73261] |
| Value from 你, my predicted winner | -0.01791 [-0.02180, -0.01413] |
| All changed key parts together | -0.02950 [-0.03480, -0.02437] |
| L1H0 total | 0.64942 [0.61023, 0.68720] |

The 愛 term exceeds the total because the other terms oppose it. Both values are contextualized, not bare character vectors. Even when neither donor character matches, the values contribute 0.70738 versus -0.02194. The network as a whole still uses 你: restoring it alone adds 0.22851 nats and the pair's input interaction adds 0.82188. Crossed endings need not be fluent.

With the pointer **on**, the simpler intervention agrees. Zero only L1H0 at the final 。: P(`~`) moves 0.53261 → 0.41891 on the actual phrase but 0.20258 → 0.20441 on the substitutes. On fixed pages with the head zero at **all** steps, the average change after any 。 looks negligible, 0.00131 [-0.00030, 0.00296]. It hides opposite effects: -0.11709 after 愛你。 and 0.01249 after other periods.

### What it writes elsewhere (H1 passed)

On the same pages, total variation averaged 0.12078 and the most likely draw changed on a fraction 0.15374 of steps. KL from stock was 0.07684 bits for zero, 0.07138 for replacing each write by its grand mean and 0.06358 for the mean given the current input character. That last replacement still costs 0.82748 [0.81923, 0.83533] of zeroing: just knowing the current character misses most of the head's work. For comparison L1H1 alone cost 0.03105 and cutting both cost 0.10546.

Switching vocabulary logits and unnormalized pointer scores separately, then merging copied and vocabulary mass as usual, put 0.71968 [0.71500, 0.72376] of the KL on the vocabulary side. Both H1 lower bounds clear their bars of 0.40 and 0.50. With the pointer absent, KL was still 0.07925 bits. Holding the final MLP write intact while changing the residual cost 0.08107 bits; changing only the MLP write cost 0.00473. These are interacting interventions, not additive costs.

The largest mean absolute probability shift was for 。 (0.047924); signs together account for 0.30006 of total variation. The head also distinguishes word continuations. Among frequent input pairs selected on the first half, 一年 moved most; its held-out TV was 0.22080. On the held-out half, cutting the head raised P(。) after 我來 by 0.14588 but lowered it after 記得 by 0.10108. These rankings are descriptive.

### Why there is more 愛你 without it (H5 narrowly failed)

| Free writing | Intact | Cut |
|---|---:|---:|
| 愛你 per poem | 1.46533 | 1.66602 |
| Fraction of 愛你。 followed by `~` | 0.52215 | 0.42085 |
| Same after other 。 | 0.20949 | 0.21402 |
| Distinct bigram fraction | 0.68434 | 0.66107 |
| Raw entropy in bits | 4.21063 | 4.09577 |
| Raw copy budget | 0.25575 | 0.25833 |

The phrase rose by 0.20068 [0.09473, 0.32227], passing that part. The change in distinct bigrams was -0.02327 [-0.03047, -0.01584]. The interval slips outside the registered ±0.030 equivalence band. A decrease is clear; equivalence is not, nor is a large decrease established.

At each of the 79 possible starts per poem, I multiplied P(愛) by P(你) after forcing 愛 there. Switching the page distribution and the readers for each decision in every order gave an expected increase of 0.19113: **0.14806 [0.09208, 0.20808] from the different prefixes encountered**, 0.02031 from choosing 愛 and 0.02276 from completing it with 你. Each reader includes its own past pointer keys. This locates the increase mainly in changed histories, without identifying the earlier event that created them.

## What it means

The head mostly uses nearby text to adjust the vocabulary. At a period it can use the preceding mark to find the clause's first word. **Where it looks and what that word says are separate.** This resolves why a small average repetition or closure effect can coexist with a strong local effect on 愛你。 The head is neither a general stanza closer nor simply a repeater.

**Exploratory after H4.** Attention to 愛 was 0.79112 when it started a clause and 0.23242 otherwise. To isolate the address, I changed only the part of the key at 愛 derived from the character *before* 愛. That part was held constant in the ending swap above. With the pointer off, substituting a calibration mean for 。 instead of a mean for non-marks took attention to 愛 from 0.10834 to 0.81564, and P(`~`) from 0.52064 to 0.78493. In other two-character endings that attention also rose sharply, but P(`~`) changed by only 0.02840 versus 0.26429 for 愛你。 This is a controlled internal score edit, not a claim about inserting punctuation in free text.

Checks: D06 anchors reproduced. The cached generator matched the reference on 4/4 checks per arm. Forced-prefix, patch endpoint, attribution-sum and probability checks passed. A separate implementation using full patched key and value tensors reproduced the nested attribution on a sample (`audit.txt`). Weights and PREREG hashes were unchanged. No registered test changed. `atlas.tsv` covers all 384 IDs (381 observed queries); `writes.tsv`, `contexts.tsv`, `endings.tsv` and `READOUT.md` give the output, context, site and method details. Results concern this sampler, not readability or training-text frequencies.

## Open questions

Does failing to stop after 愛你。 cause the extra 愛你 later, or are the relevant prefixes already different before the first occurrence? A period-only cut followed by stock continuation would distinguish those explanations. Would ordinary text edits reproduce the exploratory key effect when they also change the values and pointer?
