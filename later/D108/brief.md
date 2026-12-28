---
tags: [daughter-eim1, brief, runner-astra]
---
# D108 — Picking the better poem is not the same as calling it good

## Verified

Astra preferred the poem written without copying under both grading instructions. With the basic instructions, only 2/120 winners earned a top mark. With calibration, 21/120 did. Calibration added scored examples and an explicit rule for forgiving odd lines together. We cannot tell which part mattered. Only Astra was available, so the comparison with Opus is OPEN.

The Daughter is a Chinese poetry model. Her pointer lets her copy characters from earlier in the poem. For each of 120 fresh seeds we generated a poem with copying available (ON) and another with it disabled (OFF). Paired readers were asked to grade both poems, then choose which to hand a reader even if the grades tied.

**Preference SURVIVES for this panel.** OFF won 87/120 with the basic rubric (72.50%, Wilson 95% interval [63.91%, 79.70%]) and 92/120 with calibration (76.67% [68.34%, 83.33%]). Both lower limits beat chance and every paired session gave OFF a majority: 45/60 and 42/60 without calibration, 49/60 and 43/60 with it. The choices agreed on 113/120 seeds. The Wilson intervals treat seed choices as independent within each arm, not the two arms as independent replications.

**Raw pairing lift UNRESOLVED.** Grade 2 meant “reads well,” 1 “almost,” and 0 “broken.” The table follows the same poems across all conditions. Differences are in percentage points, calculated before rounding.

| Grading instructions | Grade 2 alone | Grade 2 paired | Paired minus alone, 95% seed interval |
|---|---:|---:|---:|
| Basic | 1/240 (0.42%) | 2/240 (0.83%) | +0.42 [+0.00, +1.25] |
| Calibrated | 9/240 (3.75%) | 23/240 (9.58%) | +5.83 [+2.92, +9.17] |

**The gap widened in this panel.** The basic gap was below the registered 10-point threshold, so there was no large observed gap to close. The calibrated sessions gave more top marks on every matched sheet. The increase was +3.33 points alone and +8.75 paired. The pairing gap grew by +5.42 [+2.50, +8.75], opposite the prediction. With calibration, OFF earned 5/120 top marks alone and 16/120 paired; ON earned 4/120 and 7/120.

The grade-difference intervals resample whole seeds within the assignment groups, keeping both versions and all their scores together, with sessions fixed. Across all ways to take one full paired sheet and one full singleton sheet, the change in gap ranged from +2.50 to +8.33 points. That range also reflects which poems were on each sheet.

**Few sessions limit the conclusion.** There were only 4 independent calibration assignments. Under the hypothesis of no effect of the calibration package on any session, 2/16 possible within-sheet label swaps were at least as extreme for the mean lift (+6.04 points, p=0.1250), and 10/16 for the gap change (p=0.6250), both two-sided. The mean lift reached the smallest possible two-sided p-value in this design. The higher marks describe this panel; the experiment does not establish a general calibration effect.

**How the readings were kept separate.** Each of 8 fresh Astra sessions was given instructions and its own shuffled sheet. Singleton sessions split the siblings, with 60 ON and 60 OFF per sheet and no twin on the same sheet. Paired sheets balanced which version came first. Each sheet ran in separate sessions with and without calibration, in the same order, with calibration randomly assigned within sheet. The calibrated instructions included the same 4 scored Chinese examples and allowed up to 3 odd lines if the rest held together, subject to an overriding rule for broken or stuck poems. The sessions returned 960 grades and 240 choices; 960 of 960 quoted cues matched their poems. Inputs and ballots were sealed before analysis. Generation used a bare `~` plus 80 draws at 0.85. The archived D24 control matched both versions and the weights hash was unchanged.

## What it means

D24 and its reread changed both reader and display: Opus gave 99/240 top marks in pairs, Astra 12/240 alone, a 36.25-point difference. Showing Astra both versions here did not reproduce anything like that jump. That does not assign the remainder to Opus: these are fresh poems, sessions and instructions, not a missing Opus comparison.

The basic grades moved more at the bottom of the scale. Of the OFF poems, 76 were called broken alone versus 33 in pairs; for ON it was 93 versus 73. A reader can prefer a poem that has fewer problems without finding it ready. The top marks among winners are descriptive, not part of the preference test.

The reader prompts disclosed neither the intervention nor previous rates. That does not mean the styles were indistinguishable: the poem with more distinct adjacent character pairs was OFF on 109/120 seeds, with 5/120 ties. This was a mechanical check, not a reader guess. OFF won more often when shown first, though it still won 38/60 and 41/60 when shown second. Identical ordering across calibration can contribute to agreement. These are language-model judgements, not human reception.

## Open questions

Would Opus give more top marks on the same sheets at fixed presentation, and would the common calibration package narrow that difference? The frozen sheets and prompts are available. Separately, does seeing a sibling rescue a poem from “broken,” or does being asked to choose a winner do it? The paired task did both.

## Verification

- Corrected the attribution to examples alone. The prompts changed the examples and the grading threshold together. The preregistration tests the package, not its ingredients. The rise was directional across these sheets, not a demonstrated general effect.
- Distinguished the Wilson intervals for preferences from the seed bootstrap for grade differences and the whole-session swaps for calibration. Labelled the winner-grade counts as descriptive. No numerical result or registered decision changed.
- A fresh same-model verifier replayed all 240 fresh poems and the matched D24 texts from the unchanged weights, rebuilt the ledger from the ballots and displayed texts, and reproduced the assignment, controls, intervals and swap counts. The original data, date poem and follow-up are unchanged.
