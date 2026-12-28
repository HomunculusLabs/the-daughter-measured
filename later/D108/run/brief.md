---
tags: [daughter-eim1, brief, runner-astra]
---
# D108 — Picking the better poem is not the same as calling it good

## Verified

Astra preferred the poem written without copying, with or without grading examples. The examples made top marks more common, especially when the poems appeared side by side. There was no large gap between displays to close in the first place. Whether the examples bring Astra and Opus closer is OPEN: only Astra was available.

The Daughter is a Chinese poetry model. Her pointer lets her copy characters from earlier in the poem. For each of 120 fresh seeds we generated the same prompt twice, with copying available (ON) and disabled (OFF). Paired readers graded both poems, then chose which to hand a reader, even if the grades tied.

- **Preference SURVIVES.** OFF won 87/120 with the basic rubric (72.50%, Wilson 95% interval [63.91%, 79.70%]) and 92/120 with calibration (76.67% [68.34%, 83.33%]). OFF won a majority in every paired session: 45/60 and 42/60 without calibration, 49/60 and 43/60 with it. The two sets of choices agreed on 113/120 seeds. Yet only 2/120 winners and 21/120 winners, respectively, earned a top grade.
- **Raw pairing lift UNRESOLVED.** Grade 2 meant “reads well,” 1 “almost,” and 0 “broken.” These are the same poems in every row. Differences are in percentage points, calculated before rounding.

| Grading instructions | Grade 2 alone | Grade 2 paired | Paired minus alone, 95% seed interval |
|---|---:|---:|---:|
| Basic | 1/240 (0.42%) | 2/240 (0.83%) | +0.42 [+0.00, +1.25] |
| Calibrated | 9/240 (3.75%) | 23/240 (9.58%) | +5.83 [+2.92, +9.17] |

- **The gap widened in this panel.** Calibration raised top marks by +3.33 points alone and +8.75 paired. The pairing gap grew by +5.42 [+2.50, +8.75], opposite the prediction. The basic gap was already below the registered 10-point threshold. With calibration, OFF earned 5/120 top marks alone and 16/120 paired; ON earned 4/120 and 7/120.
- The intervals resample whole seeds, keeping both versions and all their scores together, with the sessions fixed. **Few sessions limit the conclusion.** Every matched sheet got more top marks with calibration. Across all ways to take one paired and one singleton session, the change in gap ranged from +2.50 to +8.33 points. But there were only 4 independent calibration assignments. Of 16 possible within-sheet label swaps under no calibration effect, 2/16 were at least as extreme for the mean lift (+6.04 points, p=0.1250) and 10/16 for the gap change (p=0.6250), both two-sided. These are not strong grounds to generalize beyond the sessions.

**How the readings were kept separate.** Each of 8 fresh Astra sessions received only instructions and its own shuffled sheet. The singleton sessions split the siblings, with 60 ON and 60 OFF per sheet and no reader seeing both versions of a seed. The paired sheets balanced which version came first. Each sheet ran in separate sessions with and without calibration, in the same order, with calibration randomly assigned within sheet. Calibration added the same 4 scored Chinese examples and allowed up to 3 odd lines if the rest held together. The sessions returned 960 grades and 240 choices; 960 of 960 quoted cues matched their poems. Inputs and ballots were sealed before analysis. Generation used a bare `~` plus 80 draws at 0.85; the archived D24 control matched both versions and the weights hash was unchanged.

## What it means

D24 had changed both reader and display: Opus gave 99/240 top marks in pairs, Astra 12/240 alone, a 36.25-point difference. Showing Astra both versions here did not reproduce anything like that jump. That does not assign the remainder to Opus: these are fresh poems, sessions and instructions, not a missing Opus comparison.

The basic grades moved more at the bottom of the scale. Of the OFF poems, 76 were called broken alone versus 33 in pairs; for ON it was 93 versus 73. A reader can prefer a poem that has fewer problems without finding it ready. Keep the choice and the absolute grade separate.

The readers were not told the intervention or previous rates. That is not proof the styles were indistinguishable: the poem with more distinct adjacent character pairs was OFF on 109/120 seeds, with 5/120 ties. This was a mechanical check, not a reader guess. OFF also won more often when shown first, though it still won 38/60 and 41/60 when shown second. Identical ordering across calibration can contribute to agreement. These are language-model judgements, not human reception.

## Open questions

Would Opus give more top marks on the same sheets at fixed presentation, and would the common examples narrow that difference? The frozen sheets and prompts are available for that comparison. Separately, does seeing a sibling rescue a poem from “broken,” or does being asked to choose a winner do it? The paired task did both.
