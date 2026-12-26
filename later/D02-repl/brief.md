---
tags: [daughter-eim1, brief, runner-astra]
---
# D02-repl — A favourite is not a detector

## Verified

REPLICATED for D02's strict rule. On each fresh sample, 0/256 ReLUs qualified as single-character detectors. But if we choose a different cutoff for each neuron on one set of poems, 4/256 can reliably pick out a full stop or a line break on another set.

A firing means a response above 0.10 of that neuron's maximum on the sample. A detector must reserve at least 90% of its firings for one current input character (precision) and catch at least 90% of its appearances (recall). That character must occur at least 5 times and lead by mean activation among eligible characters.

**Anchor.** I regenerated the Opus D02 samples (runs/20261224-wave1-D02) from stock weights. The 24 and 240 poem sets each gave 0/256 strict hits. The smaller census had 187 broad, 62 context-dependent and 7 multi-character readers. Every class and K90 (characters covering 90% of firings) matched the original, 512/512. Between sets, 235/256 kept their class. D02's loose alternative gave 11/256 and 7/256. On seed 99 the top-3 shortcut also matched: the strongest positions shared a character for 27.3% of neurons versus 29.2% of Gaussian directions.

**Fresh seeds.** I wrote an incremental reader from the tensors. Its ReLUs and next-character log probabilities were checked against stock forward at every natural position. Bare `~`, temperature 0.85, 80 inputs per poem including the starter; 744 poems and 59520 positions in all. Cutoffs were computed separately, never pooled.

| Sample | Poems | Eligible ids | Strict | Loose | Best min(precision, recall) at the fixed cutoff |
|---|---:|---:|---:|---:|---:|
| A | 24 | 61/384 | 0/256 | 11/256 | 0.731544 |
| B | 240 | 202/384 | 0/256 | 8/256 | 0.772633 |
| C | 480 | 286/384 | 0/256 | 2/256 | 0.775513 |

Loose means exactly one eligible character reaches 90% recall and the neuron fires on at most 5% of non-target positions. In C, L0 n126 caught all 287 instances of 見, but they were only 3.59% of its firings. L0 n95 caught 349 of 350 還, only 5.58% of its firings. Both were still favourites by mean response.

**Changing the test.** I searched every positive cutoff, dropping the mean requirement, then froze the target and cutoff selected on B. All 4/4 qualifying pairs passed both 90% bars on C: L0 n8, n30 and n121 for 。 and n122 for a line break. None passed if only the target prevalence was reset to 1/384, holding recall and pooled false-alarm rate fixed. For n8, precision fell from 0.943626 to 0.172250 by that calculation.

I also inserted every id, including ＊, after the same 158 prefixes per grid, separately from B and C. Both grids gave 0/256 even allowing each neuron its best cutoff on that very grid. These were forced inputs, not poems. On the C grid, n8 at its frozen cutoff had precision 0.097739 and recall 0.930380.

**Power check.** On the C grid, artificial sensors responded at full strength on their target and otherwise followed a real neuron's activity scaled to at most 0.08. The strict test recovered 384/384, falling to 0/384 after shuffling labels within prefixes. Raising the background ceiling to 0.20 also gave 0/384, even though a half-peak cutoff still recovered 384/384. On natural C, the same change took recovery from 286/286 to 3/286 eligible targets.

Weights and preregistration hashes matched before and after. Protocol deviations: none.

## What it means

D02's zero describes which neurons fire almost exclusively for a character at its chosen cutoff. It does not mean no character can be read from a neuron's strongest responses. The power check shows the distinction even for perfectly separable signals. The high responses for punctuation generalize to new poems, but their precision depends on how common the marks are. The forced grids change the mix of other characters and their histories too; they do not estimate natural precision.

## Open questions

L1 n97 also picked out 相 when allowed to choose its cutoff on C itself, not in the B discovery set. Would the C cutoff hold on fresh poems, and does that strong response help write 見 after 相? The read census alone cannot answer the second question.
