---
note_type: project-brief
project_id: daughter-eim1
brief_id: D07
date: 2026-12-24
run: runs/20261224-wave1-D07
tags: [project-brief, miso, daughter-eim1]
---
# D07 — Effective dimensionality

**Question (preregistered):** how many of her 128 dimensions does she actually use, in the
384-character embedding table and in her hidden states on real poems?

## Verified (run 20261224-wave1-D07: 10 poems, seeds 1..10, temp 0.85, 810 states per depth)
Measured as participation ratio (PR): 1 means all the variance lies on one line, 128 means it
is spread evenly over the full width.

- Prereg verdict: **SUPPORTED**, all three predictions held. One caveat: the bar for the third
  (PR grows with depth) was too low, see the post hoc checks.
- Embedding table: PR 42.3 (predicted 30 to 75). Random directions with her row lengths give
  93.9, so her characters share directions far more than chance would.
- Hidden states: under the predicted ceiling of 32 at every depth, and at least 1.10x the
  input after both layers, as predicted.

| depth | PR | vs input | variance on the top axis | variance left once you know the current character |
|---|---|---|---|---|
| input embeddings | 8.1 | | 30.9% | 0.0% |
| after layer 0 | 11.6 | x1.45 | 24.2% | 19.5% |
| after layer 1 | 14.3 | x1.78 | 19.8% | 27.6% |
| final rms_norm | 16.7 | x2.07 | 16.8% | 26.7% |

- Repetition: six characters (。 我 一 `~` 你 年) fill 43.6% of the text. Random directions on
  the same text give PR 11.8 at the input; hers give 8.1.
- Replication: ten separate blocks of 10 poems (seeds 1..100). Both hidden-state predictions
  held in 10 of 10; mean PR by depth 7.8, 11.3, 14.2, 16.4.
- What the table is made of: the projection of each character's fixed descriptor carries 68.9%
  of the variance (PR 32.9), the character's own vector 19.1% (PR 60.8). The rest is overlap
  between the two.
- The reimplemented forward is exact: max log-prob difference from stock 0.000e+00 on the
  fixed input and on all 100 poems. A deliberately wrong version is off by 3.303e+00.

Post hoc checks (not preregistered, logged in PREREG.md under Deviations):
- Shuffling the entries of every layer matrix still raises PR, to 9.6, 10.3 and 12.8 on
  average, which also clears the 1.10x bar. The trained layers do beat the highest of 20
  shuffles at every depth (10.9, 11.3, 13.9).
- The rise is only partly context. Each character run alone, attending only to itself, gives
  10.5, 11.5 and 10.3. So after layer 0 most of the rise is the character being re-encoded;
  context supplies most of it only at the final state.
- The top axis is mainly the full stop (r² 0.63 at the input and at the final state). Without
  the 。 positions PR runs 13.7 → 16.8 → 18.9 → 20.1: the rise survives but is smaller.
- The top 1% of character pairs have a raw embedding cosine above 0.48. For random directions
  that mark is 0.20.

## What it means
Her dictionary has a few dozen working dimensions; her states on a poem have 8.1 to 16.7. The
drop from 42.3 to 8.1 is all about which characters she uses and how often, because at the
input the network has not done anything yet. Any table would shrink on text this repetitive:
random directions fall from 93.9 to 11.8. Hers ends lower still because her characters share
directions to begin with.

The layers then spread the states out again, further than scrambled layers would. Even so, the
character she is on dominates to the end: only 26.7% of the final variance is left once you
know it.

For the neighbour lists in D08 and D14: large cosines come cheap in a table this concentrated,
so treat a neighbour under about 0.48 as ordinary.

## Open questions
- PR counts variance, not usefulness. How many top axes of the final state can she keep before
  her next-character predictions get worse? Worth its own prereg.
- The trained layers spread her states more than shuffled ones. Is that the heads or the MLPs?
  Shuffling them separately would tell. Related to D06.
- The final state's top axis says little about whether the next character is 。 (r² 0.18), so
  D05's ending probe should look beyond it.
