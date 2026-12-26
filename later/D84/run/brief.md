---
tags: [daughter-eim1, brief, runner-astra]
---
# D84 — The look-at-the-world switch

L0H0 is the main head. At the new stanza mark it mostly reads the mark itself. What matters is the value it writes from that position, much more than the change in where it looks. The largest single neuron effect is a brake coming off: L1n4 fires after the full-stop control and goes quiet on `~`.

## Verified

PARTIALLY SUPPORTED 2/4. The switch replicated and the short neuron list worked. I overestimated the direct path from the sign to the output and could not establish that every head carries less than half.

### Two contrasts, same pages

I recovered D47's place-weighted 8.5% → 19.0% on its saved poems (8.0% with a second 。). I ranked neurons on 512 of those pages, then generated 2048 fresh poems, bare `~`, temperature 0.85, seeds 84026001–84028048. One randomly selected internal 。 before a word per eligible poem; 1964 eligible, 5 exact discovery-prefix repeats excluded, 1959 tested. The numbers below average paired pages equally. Brackets are 95% intervals from 2000 paired bootstrap draws.

- Actual insertion: probability of a D47 image character given a word next rises from 8.420% to 18.998%, or 2.256× [2.182, 2.335]. Without conditioning on a word it rises from 5.391% to 18.759%.
- Isolate the sign: compare `。~` with `。。` at the same position. The descriptor is identical, only the learned input differs, and copying either last sign cannot produce a word. Changing only the final `~` read vector to that of 。 gives the same conditional answer as `。。`. No earlier sign changes. The control gives 7.944%, a gap of 11.054 [10.870, 11.232] percentage points (pp).

### What carries the sign difference?

Swap one head's output or a neuron's post-ReLU activation at the last position, leaving the earlier text untouched. Recompute everything downstream. Loss is how much the control activation takes away on `~`; rescue is how much the `~` activation adds on the control. The score averages the two. These scores can overlap; do not add them.

| Patch | Loss (pp) | Rescue (pp) | Score (pp) |
|---|---:|---:|---:|
| L0H0 | +6.451 | +4.548 | 5.499 |
| L0H1 | +0.020 | +0.008 | 0.014 |
| L1H0 | +1.332 | +0.153 | 0.742 |
| L1H1 | -1.109 | -0.326 | -0.718 |
| Both MLPs | +4.533 | +3.464 | 3.999 |
| Discovery top eight together | +3.920 | +2.465 | 3.193 |

L0H0 takes 18.998% down to 12.548% in one direction and lifts 7.944% to 12.493% in the other. Its score is 0.498 [0.493, 0.502] of the gap. The interval crosses 0.50: the preregistered upper-bound test missed, not proof of a majority. Its attention to its own position is 83.957% on `~` versus 60.643% on 。. Exchange attention weights and values in both orders and average: the change in the current value accounts for 5.225 pp, the change in attention weights for 0.275 pp, rounded. All earlier values are identical.

The same 8/8 neurons lead on held-out pages, in the same order. Scores in pp: L1n4 0.522, L0n86 0.495, L0n108 0.490, L0n33 0.406, L1n113 0.374, L0n61 0.300, L0n122 0.280, L1n100 0.214. Together: 0.289 [0.284, 0.294] of the gap; 0/128 random groups matched on counts per layer reach their score (maximum +1.111 pp). No single unit is close to the head. L1n4's firing fraction is 0.998469 on the control and 0.000000 on `~`; L0n86 and L0n108 instead fire on every `~` tested. L0n8 is the strongest opponent (-0.256 pp). The line-opener candidate L1n87 weakly opposes this switch (-0.043 pp). The complete census is in `neurons.tsv`.

For an additive accounting, I averaged each contribution over all orders of exchanging the sign and the head and MLP outputs (exact Shapley, 128 subsets). Holding the other writes at their observed values, the direct sign path gets 0.272 [0.269, 0.276] of the gap, below my 0.40 bar. The heads together get 0.363 and the MLPs 0.365. A different question is which module first reads the raw sign, letting its changes propagate. L0H0 gets 0.518 there, versus 0.365 as a final writer. These are different divisions of the same gap.

### Checks on the interpretation

- Against the actual page without an extra sign, L0H0 still leads (4.172 pp), and the eight give 2.615 pp. At 1840 naturally occurring stanza starts, changing just the current mark gives 6.838% versus 18.527%; L0H0 scores 6.088 pp and the eight 3.153 pp. These transfer checks are not independent samples.
- Against a newline, L0H0 still scores 4.896 pp but the eight shrink to 0.702 pp. L1n4 now scores 0.000 pp, L0n108 reverses (-0.188), and L0n86 still helps (+0.523). The neuron ranking depends on what the stanza mark replaces. So does L1H1: its negative effect against a second 。 becomes positive (0.520 pp) against no insertion.
- Muting the copy pointer on the same pages leaves 1.153 [1.136, 1.172] of the sign gap. Even conditioning on a word other than 我你妳君, images rise from 13.888% to 26.449%. Of the 51 image characters, 47 gain probability; removing 月花梨枝 from the numerator still leaves +5.021 pp. Other concrete things rise too, from 2.326% to 4.427%.

### Exploratory: is the head just driving those neurons?

No. Against the second 。, holding the eight activations at their original values during the L0H0 exchange retains 0.859 [0.856, 0.862] of the head score. Even holding both MLPs fixed retains 0.751. Transplanting the head and the eight together gives 8.347 pp, or 0.755 [0.749, 0.761] of the sign gap. Against no insertion, the joint score is 6.906 pp, or 0.653 [0.646, 0.660] of the actual insertion gap.

The value alone is not a portable switch. Keep the attention pattern fixed and replace only the current value. Giving `~` the value of 。 costs 7.104 pp. The reverse gives back 3.501 pp on `。。`, but just 0.305 pp on the original page ending in a single 。. Where the value lands matters. This single swap is different from averaging both swap orders above.

Batched generation matched stock on 6/6 fresh checks. The cached reader matched stock on 22 pages with maximum raw or copy discrepancy 4.72e-16. A separate full-sequence calculation checked 368 entries on 8 pages (maximum absolute error 4.999e-13). Original weights had the same SHA256 before and after. Run `analyze.py` then `paths.py` with the campaign's dpy wrapper; the latter includes `crosscheck.py` and `verify.py`. See `output.txt`, `primary-sites.tsv` and `natural-sites.tsv` for receipts.

## What it means

The strongest route is local: the head transforms the sign under it into an opening cue. The input also reaches the output directly, and several neurons amplify or resist the change. It is a tendency to start with something out in the world, not just a drop in pronouns or a copied moon. It is not evidence for a dedicated image detector. These are interventions on the next character of fixed pages; mixed activations need not occur in ordinary writing.

## Open questions

Does the split between a generic line opening and a specifically stanza-opening signal survive past the first character, if the same word is forced after both a newline and `~`? In particular, do L0n86 and L1n113 still distinguish them after that word?
