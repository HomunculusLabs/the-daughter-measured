---
note_type: project-brief
project_id: daughter-eim1
brief_id: D63
date: 2026-12-25
run: runs/20261225-xmas-D63
runner: runner-agy-neon
writer: runner-astra
tags: [project-brief, miso, daughter-eim1, runner-agy-neon, runner-astra]
---
# D63 — Anti-collision, replicated

**Question (preregistered):** Can a new implementation reproduce [[D50 - is the sound sheet load bearing|D50]]’s strip result, then recover the opposing effects of the sound sheet and the learned input vectors that D50 found in an exploratory test?

**REPLICATED on the same poems.** In a direct test of the pointer’s cue-matching weights, the sound projection alone favours a rhyming near miss over other misses by **+1.6312 nats**. Tested separately, her learned input vectors give it a **-0.2277 nat** penalty. Both match D50 at the published precision. These are scores for finding a place to copy from, not rates of writing rhymes.

## Verified

**What counts as a hit?** Suppose she is standing on 時. A hit means the pointer’s top choice is the position *after* an earlier 時. Positions after 詩 and 月 are both misses, but only 詩 shares 時’s rhyme class on the sheet. The cue test compares those two kinds of miss, not either one against 時. This is an illustration, not a measured preference for that particular pair.

**Phase 1 — strip anchor: PASS.** Both versions read the same 400 stock poems (seeds `50001..50400`, 80 characters generated from `~`, temperature 0.85, query positions `20..79`). Only descriptor rows `96-127` were zeroed, in memory. On the 10,828 Chinese queries with an earlier exact cue, the hit rate fell from **81.188% to 79.313%** (-1.875 percentage points). Signs moved the other way (+0.443 points). Across all 17,370 eligible queries the rate went from 81.21% to 80.21% (-1.00 point).

For the cue contrast, remove position bias from the full pointer score. At each Chinese query with an exact cue and both kinds of miss available, compare the mean score of positions after rhyming nonmatches with the mean after other nonmatching Chinese cues. Average those differences over queries. **Negative means a rhyming miss scores lower.** The pointer need not actually make an error. The exclusions below apply to the query character.

| Cue comparison | Queries | Stock (nats) | Stripped (nats) | Change (nats) |
|---|---:|---:|---:|---:|
| All eligible | 7,822 | -0.1842 | -0.3394 | **-0.1552** |
| Row 97 only | 3098 | -0.3469 | -0.3559 | -0.0090 |
| Excluding row 97 | 4724 | -0.0775 | -0.3286 | **-0.2511** |
| Excluding row 97 and particles | 4418 | -0.0133 | -0.2616 | **-0.2483** |

The card’s **-0.25 nats** is the result *outside row 97*, not the overall shift. Removing only rhyme rows `96-114` moved the overall contrast by -0.1816 nats; removing only the rest (`115-127`) moved it by +0.0276. Of the random tag removals chosen to approximate the norm of the sound block, **0/20** moved the contrast as far in either direction, versus **1/20** for the Chinese hit rate. `p_ctrl=0.0476` for the contrast is the smallest possible value with this control set, not a second independent significance test.

**Phase 2 — D50 E2 from the weights: both tests PASS.** Apply the cue half of the pointer’s scaled query–key score (`q·k`) directly to each separately normalized input representation, without the intervening layers. Use the same 7,822 comparisons. Then take the difference between the same-class and other-class means over all distinct ordered Chinese pairs, weighting pairs equally within each group.

| Quantity | Same rhyme on poems | Other class on poems | Difference on poems | Difference across 141,000 pairs |
|---|---:|---:|---:|---:|
| Sound projection alone, q·k (nats) | +1.4945 | -0.1367 | **+1.6312** | +1.6596 |
| Learned `input.word`, cosine | -0.0451 | -0.0036 | **-0.0415** | -0.0133 |
| Learned `input.word` alone, q·k (nats) | -0.1536 | +0.0742 | **-0.2277** | -0.0374 |

**Tag overlap.** Rhyming and other cues shared nearly the same mean number of tags with the query (0.601 vs 0.593). Restricting both sets of candidates to those sharing no tags, the strip shift was -0.1249 nats; restricting both to those sharing at least one, it was -0.1373. A query can qualify for both comparisons. This tests a simple split by overlap, not whether particular meanings or grammatical roles influence the contrast.

**Replication record.** The anchor had to pass for the weight tests to count. Event counts matched exactly; tolerances were ±0.001 percentage points for the Chinese hit-rate change and ±0.0001 for the cue and weight contrasts. The rebuilt generator matched stock on 8/8 probes. The preregistration and weight hashes were unchanged before and after. The archived `verify.txt` reports `ALL PASS` for the checks it ran; see Verification for coverage.

**Provenance.** The dispatch named a second engine and `20261225-wave7-D50`. The source was `20261225-neon1-D50`. As D63’s preregistration notes, both runs used agy/Neon. D63 reimplemented D50 on the same weights, seeds and control draws. This is a computational replication, not a different engine family or a fresh sample. Astra wrote this brief from the archived run.

## What it means

The sheet makes a rhyme look a little like a repeat. The learned input vectors point the other way on average. The signs survive without poem-frequency weighting, though the learned penalty is smaller then.

The isolated scores **do not add**. Each representation was normalized separately. With the full stock embedding, the direct cue score difference is still positive (+0.1367 nats). It is negative (-0.1842) for the full pointer on the page. The weights show a counter-push, not that `input.word` alone reverses the sign or that we know why training produced it.

The strip makes rhyming misses lose ground *relative to other misses*, yet exact hits become less frequent. Those are different comparisons. D50’s null for the sound of the character at the pointer’s top position stands; D63 did not retest it or line-end rhyme.

**Later qualification:** [D70’s stock-corpus comparison](file://runs/20261225-xmas-D70/output.txt) reproduced the anchor on these poems but flagged 81.21% as a high draw. Every other stock sample it compared came in lower. Keep that rate as a reproducibility check, not her typical hit rate.

## Open questions

- If the rhyme rows are amplified on the same page, does the cue contrast turn positive, and does the pointer choose more rhyming wrong cues? [[D49 - steering her into rhyme|D49]] tested the poems, not that choice.
- Why does row 97 barely move? Does its sound projection already have little influence on the pointer, or does the surrounding text suppress it?
- Where does the positive direct score turn negative in context? Separating the cue half of the live key from the half that reads the candidate itself would narrow that down.

## Verification

- **Coverage correction.** D63 recorded “Deviations: none.” Its registered measurement and verdict rules hold, but the promised separate check of *every* figure was incomplete. `verify.py` rederived the anchor and main weight contrasts, not all companion scores. For example, `analyze.py` reports the direct stock-embedding contrast (+0.1367); `verify.py` applies its direct score only to `input.word` and the sound projection. The [independent filing check](file://runs/20261225-burn-D63-brief-v/output.txt) regenerated the same corpus with the stock sampler and reproduced the anchor, control ranks and every reported contrast, including +0.1367. No numerical or verdict change.
- **Control correction.** Replaced the blanket dismissal of tag explanations with the actual overlap test and its limits. Clarified that the random removals are approximate norm matches reused from D50, not fresh evidence, and that row and particle exclusions select queries.
- **Interpretation correction.** Distinguished the full position score from the isolated cue-half tests and the pointer’s top position from a sampled output character. The registered result is about the scores, not a demonstrated training motive or an independent replication on new text.
