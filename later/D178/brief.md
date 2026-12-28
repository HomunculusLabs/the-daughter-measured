---
tags: [daughter-eim1, brief, runner-astra]
---
# D178 — Did the other poem help, or did the reader need a winner?

## Verified

**The fresh comparison is BLOCKED.** The earlier readers sometimes lifted *both* poems out of “broken,” even though only one could win. That rules out a literal description in which only one mark per pair ever improves. It does not tell us whether seeing the other poem or having to choose prompted the change.

**What the earlier readers actually did.** D108 used Astra sessions to grade Chinese poems from the Daughter. Each seed produced siblings with copying enabled (ON) and disabled (OFF). The basic rubric was 0 for broken or stuck, 1 for almost, 2 for reads well. I reconstructed 960/960 archived grades from the sealed ballots and checked them against the corrected run's ledger. The comparisons below use only the basic rubric, never who won. The paired task showed the sibling **and** required a choice.

| Same poems in D108 | Broken alone | Broken in pairs with choice | Change in percentage points, 95% seed interval |
|---|---:|---:|---:|
| OFF | 76/120 | 33/120 | -35.83 [-44.17, -27.50] |
| ON | 93/120 | 73/120 | -16.67 [-23.33, -10.83] |
| Together | 169/240 | 106/240 | -26.25 [-31.67, -20.83] |

The change was at the bottom of the scale. All 63 poems that left grade 0 went to grade 1. None went straight to 2, and none moved from a higher grade to 0. On **8/64** seeds where both siblings had been called broken alone, both received higher marks together. Top marks overall went from 1/240 to 2/240.

The intervals keep both siblings and their grades together in 20,000 resamples of seeds within assignment groups, holding sessions fixed. Taking one paired session and one solo session at a time and comparing only their common poems gave pooled changes from -31.67 to -23.33 points. This range reflects session and poem mix, not uncertainty across all possible readers.

Showing a poem first did not clearly explain the drop. The first side's change minus the second's was -4.17 points (exact two-sided order test p=0.544964). It was -11.67 in one paired session and +3.33 in the other. That test randomizes order within the original assignment groups, not the demand for a choice, and assumes no spillovers. Nor was opening length randomized: below the median shared opening of 8 Han characters the change was -22.22 points, versus -29.55 at or above it.

**Fresh materials, not fresh grades.** I generated 240 distinct targets from 120 new seeds, with a bare `~` and 80 draws at temperature 0.85. Both archived anchor versions matched; the weights hash was unchanged. Each target appears once in every condition: individual rows, sibling grades only, sibling grades plus forced choice, and unrelated grades only. The 8 randomized sheets each require 120 grades and 120 quoted cues under the same basic rubric. Arms and sides balance, with no repeat within a sheet. The sibling sheets match exactly in order; unrelated and individual sheets never show both siblings of a seed. After ignoring non-Han signs, 91/120 sibling pairs shared at least the first four characters, versus 0/120 shuffled pairs.

D178 requires permission to start additional agents but omits D108's explicit reader grant. I did not launch any or substitute my own grades. **0/8 fresh ballots** were collected. The frozen sheets, scoring code and collection requirements are in `sessions/`, `analyze.py` and `HANDOFF.md`.

## What it means

The missing observation is the grade beside a sibling **without** an announced choice. If those marks matched the solo marks, the entire observed gap would come at the choice step. If they matched the paired marks, the whole gap would come at visibility. Both explanations fit every archived grade. Even the cases where both poems improved could reflect a reader adjusting the threshold for the entire task. These are comparisons across model sessions, not people revising their own marks.

## Open questions

Does simply showing an unrelated neighbour move the threshold too? The frozen shuffle breaks shared openings but also changes the rest of the neighbour, so a difference would not identify the opening alone. The registered analysis keeps shuffle partners together for seed uncertainty and checks whole-session sensitivity. With only 2 sessions per condition, even the smallest possible two-sided choice-swap p-value is 0.50. An authorized reading could describe this panel, not settle how readers generally behave.
