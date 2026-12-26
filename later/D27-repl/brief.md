---
tags: [daughter-eim1, brief, runner-astra]
---
# D27-repl — How copying keeps a stanza open

## Verified

REPLICATED. All 19/19 anchor groups matched and all 4/4 fresh D27 tests passed. On the same late 。 prefixes, switching the pointer off raised the chance of a stanza mark (`~`) from 11.40% to 30.57%. Making it copy uniformly instead, without cutting its raw budget, raised that chance only to 13.68%.

### Anchor and independent run

Original: `20261224-wave4-D27`. The replication used the archived poems as candidate paths, not as ground truth. Starting from `~`, it recomputed the stock model's probabilities from the weights at every prefix and redrew with seeds 2700001 through 2705000. All 1600000 draws matched across the four arms. The original late probabilities were 11.2% and 31.0% on pointer-written pages, 21.4% and 31.9% on pointer-free pages. The direct share was 0.73 [0.70, 0.77]. Exact matches refer to sampled tokens and preregistered numbers at published precision, not unreported digits.

Fresh: 5000 new seeds, 322792001 through 322797000, paired across four arms. The replication generated poems and scored natural prefixes with its own incremental engine, normalizing copying and vocabulary separately. The edited-prefix test below used the stock forward. The fresh experiment did not reuse the original analysis code or the interrupted worker's data. Bare `~`, 80 draws, ＊ masked, temperature 0.85 after combining the two sources by character. Stock checks matched 10240 draws across 128 poems, with 128 clipped-prefix checks; maximum probability or copy-mass error 2.665e-15. Brackets are marginal 95% intervals from 2000 resamples of whole seeds, paired across arms. Pointer effects are ON minus OFF in percentage points (pp).

### H1 — Direct effect, different histories

Late means 41 through 79 characters since the last `~`. Each row reads the same prefixes both ways. Entries are mean next-character probabilities, not realized counts.

| Writer | Late 。 | Read ON | Read OFF | ON minus OFF |
|---|---:|---:|---:|---:|
| ON | 6771 | A 11.40% | B 30.57% | -19.16 pp [-19.85, -18.52] |
| OFF | 2426 | C 20.65% | D 31.23% | -10.58 pp [-10.91, -10.25] |

The mean of B−A and D−C divided by D−A is 0.7502 [0.7169, 0.7866], above 2/3. The separate routes give 0.9667 and 0.5338. Copying holds the stanza open more strongly on pages it helped write: interaction (B−A)−(D−C) is +8.58 pp [+7.90, +9.34]. Without copying the page contrast D−B is +0.66 pp [-0.40, +1.73], not proof of equality. The writers also differ in which stanzas last this long.

This is not a universal closing rate. ON actually closed after 11.52% of late 。 but 23.66% of all 。. Over all depths the direct share was 0.6484 [0.6264, 0.6730]. At depths 1 through 5 the pointer even helped close: +3.61 pp [+3.40, +3.81]. On all 69332 ON period prefixes the effects on `~`, 。 and 你 were -5.18, +0.05 and -0.74 pp; on 10572 愛 prefixes they were +0.06, +5.40 and -4.98 pp.

### H2 and H3 — What she copies

An induction target is the position just after an earlier 。. On pages written with the pointer, the fraction of targets other than `~` averaged 75.4% across eligible prefixes overall and 95.1% late. The pooled share of raw copying going to `~` was 4.79% across all steps, 14.353% after 。 and 1.754% after late 。.

- No blanket block: at 46346 periods offering both kinds of target, `~` received a mean 0.3385 of the pointer weight within those targets versus 0.2956 from distance alone. Difference +0.0429 [+0.0401, +0.0459], passing the stricter positive-lower-bound test.
- Edited histories: at one late 。 in each of 1761 poems, put `~` after every earlier period of the current stanza and the pointer's effect on closure was +29.38 pp. Put a newline there instead and it was -34.43 pp; the effect on newline was +69.68 pp. These are constructed pairs, not natural late stanzas after editing.
- Masking the non-`~` induction targets restored 0.7319 [0.7151, 0.7487] of B−A. Masking as many of the heaviest other non-`~` positions restored 0.0542 [0.0507, 0.0577]. The difference was 0.6777 [0.6602, 0.6962]. But those cuts left very different raw copy budgets: 0.2547 versus 0.5512.

### New control — Wrong targets, same budget

On the 6771 late ON prefixes the replication rotated only the predecessor part of each pointer score among nonprompt positions, averaging every nonzero cyclic shift within each prefix. Words, positions, hidden states and vocabulary logits stayed put. The fixed version also restored the original total raw probability of copying at each prefix.

| Readout | Mean budget | Mean share aimed just after earlier 。 given copy | P(`~`) | Fraction of B−A restored |
|---|---:|---:|---:|---:|
| Stock | 0.5883 | 0.7742 | 11.40% | 0.0000 |
| Rotate, let budget change | 0.4519 | 0.4072 | 16.20% | +0.2503 |
| Rotate, fix budget | 0.5883 | 0.4072 | 12.01% | +0.0318 |
| Uniform over visible positions, fix budget | 0.5883 | 0.1608 | 13.68% | +0.1187 |

The manipulation worked: actual-follower share fell by 0.3671 [0.3578, 0.3758], clearing the 0.30 sensitivity bar. Yet fixed-budget rotation restored only +0.0318 [+0.0295, +0.0342] of the lost closure probability and uniform copying only +0.1187 [+0.1152, +0.1222]. Maximum gate drift 4.441e-16. The replication's check rotating the key vectors themselves on 24 prefixes agreed to 1.110e-15.

A follow-up registered after the anchor split the deletion into changing the budget and redistributing its remainder. Changing only the budget gave P(`~`) 21.876%; only the destinations, 18.608%; both, 25.430%. Averaging the two orders assigned the budget 0.6165 [0.5945, 0.6370] of the deletion effect. The ancillary prediction of more than 2/3 **failed**. This deletion explicitly spares `~` and concentrates the remaining copies differently from rotation.

### H4 — Freeing the stanza mark does not explain the rise in 愛你

The mixed arms take the probability of `~` from one reader and the conditional distribution over everything else from the other, on each arm's own evolving text.

| Writer | Decides `~` | Decides which non-`~` | 愛你 per 1000 draws | New `~` per poem |
|---|---|---|---:|---:|
| ON | ON | ON | 17.99 | 3.70 |
| FREE | OFF | ON | 17.68 | 4.08 |
| HELD | ON | OFF | 23.28 | 4.07 |
| OFF | OFF | OFF | 22.90 | 4.11 |

Per stanza including the starter: ON 0.306, OFF 0.358. OFF gained in every distance band, from +3.27 to +10.89 per 1000. Averaging FREE−ON and OFF−HELD, then dividing by OFF−ON, assigns the boundary switch -0.0692 [-0.1265, -0.0250] of the gain, opposite to the proposed explanation. This tests the switch, not all pathways through stanza length. Even HELD, with the ON boundary rule, wrote 4.07 new marks per poem versus ON's 3.70: changing the other characters can also change later boundaries.

D27's direct share on the log scale was 0.8506 [0.8044, 0.9021] here, versus 0.86 originally. That calculation combines the mean chance of starting 愛 with the mean chance of 你 at observed 愛 prefixes. It is not a rollout forcing 愛 at every possible start. The optional joint rollout missed its prespecified time cutoff and was not run.

Checks: weights and PREREG hashes unchanged. A local helper name collided with a standard-library import before fresh analysis; renamed and reran without changing the analysis or regenerating poems. See `DEVIATIONS.md`, `RUN.md` and `output.txt` in `20261225-burn-D27-repl`.

## What it means

She copies what followed earlier periods, and those matches help the pointer win probability away from the vocabulary. But once it has won that much, it need not find the right line to keep a long stanza going. Almost any place it lands is something other than `~`. The deletion experiment shows that the matching positions matter; it does not show that their exact destinations explain most of the suppression. The controls hold the page fixed, so they do not tell us whether an inaccurate copier would write pages that survive this long.

## Open questions

Does accurate targeting matter more for the early sign reversal? In a young stanza, a recent 。 may have been followed by `~`. Can a uniform copier with the same budget still help close there, or does this direction of the effect require knowing exactly where to look?

## Verification

- Narrowed H4 from a claim about shorter stanzas to the effect of switching the rule for `~`. Added the mixed-arm definitions and observed boundary counts: the rule does not fix the realized boundaries.
- Clarified which reader scored the edits. Fresh natural readouts came from the independent engine; `collect.py` used the stock forward for edited prefixes. The deletion follow-up was registered after the anchor, not part of the original replication verdict.
- Replaced the blanket deviations statement with the actual H3 check. The replication code compared deletion and heavy-control point estimates; the original D27 code also required their difference's interval to exclude zero. The stronger check passes too: 0.6777 [0.6602, 0.6962] on fresh seeds. No verdict or measured value changed.
- Independent stock reread on both sets of ON/OFF histories, fresh and original edits, all new late rotations and paired resampling reproduced the findings. Draw replay by the verifier was sampled, separate from the replication's full original replay. Receipts: `20261225-burn-D27-repl-v/output.txt`.
