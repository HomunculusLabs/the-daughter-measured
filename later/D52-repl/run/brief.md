---
tags: [daughter-eim1, brief, runner-astra]
---
# D52-repl — The first 貓 can make the shortlist

## Verified

REPLICATED on the registered fresh panel, 5/5. Not a universal cutoff. In 12,000 new poems 貓 never made the allowed top 200 before its first appearance. Yet a separate stock replay confirmed a path from bare `~` that needs only the top 191 at every draw.

**Anchor.** I regenerated all 4,000 poems of `runs/20261225-wave7-D52` (Opus) from stock weights. The decoded text matched byte for byte and 29/29 headline values matched at published precision. On 320,000 steps, best 貓 rank was 207/384 raw, 206/383 after masking ＊. Lift after 的 was 6.23×, falling to 1.18× without 貓’s output tags. Reading AUC was 0.704. Echo gain was 0.0380 vs a rare-word median of 0.0406.

**Fresh seeds 957252001..957264000.** Bare `~`, 80 draws, temperature 0.85. Rank uses the mixed distribution. Draw probability also accounts for the mask and temperature. The bias census gives 57,330 positions, with only 貓 and 幸 at zero.

- **First cat.** Of 960,000 steps, 959,929 preceded or produced the first 貓. We exclude 71 later steps because the pointer can then copy it. Best raw ranks by block were 207, 205, 205; best allowed rank was 204/383. The largest draw probability was 0.000164513732, after `~衣上我穿上的`. For either a top-200 place or a probability of at least 0.001, 0/12,000 poems gives a one-sided 95% upper bound of 0.000249613 per independent poem. She still drew 貓 in 2 poems, against summed first-hit chances of 2.1535099. Stock replay puts the actual draws at allowed ranks 380 and 288.
- **Context.** The highest 1% of opportunities carried 0.138179 of the summed chance. Lift means mean vocabulary probability before copying, inside a context divided by outside. After 的 it was 6.27 [6.22, 6.31], falling to 1.18 [1.17, 1.18] with output entries 88 and 89 zeroed. For 幸 it was 0.53.
- **Tags.** In the top decile for other living or house words (rows 88 and 89), 貓’s lifts were 2.13 and 3.76 vs rare noncarrier medians 1.25 and 1.71. The stronger house ratio was 2.201 (97.5% interval [2.166, 2.240]). Zeroing both entries removed 0.735 of log lift; the real pair beat 197/200 alternatives. These intervals resample poems.
- **Reading.** Across 1,200 insertion slots, next-character distributions after 貓 were closer to those after tag-mates than noncarriers with AUC 0.703 [0.699, 0.705]. The point estimate barely cleared 0.70; the slot-bootstrap interval straddled it. House alone scored 0.925, living alone 0.520. Removing both input tags gave 0.471 combined.
- **Count and control.** On fixed prefixes, neutralizing 貓’s bias multiplied summed draw probability by 362.68×; removing its learned output vector gave 1.30×. Lowering each rare word’s bias alone to 貓’s still let 25/29 reach the allowed top 200, 4/29 the top 40, and 7/29 a draw probability of 0.001. Unedited 幸 entered the allowed top 200 on 344 steps.

**Echo, outside the verdict.** Across 600 repeated cues, inserting 貓 after the first raised its probability after the second by 0.0427 vs 0.0470 for the median rare word. The gain again missed 0.05. After `~我的貓。我的`, 貓 ranked 2 at mixed probability 0.125.

**Reachability control.** The registered search found `~穿著過的` → 貓 with allowed ranks [183, 17, 47, 1, 200]. Under top-200 sampling at 0.85, that exact path has probability 2.533952151e-13. The top-40 search found no witness (width 64, depth 8), not a proof of impossibility.

**Post-verdict check.** After seeing the interrupted worker’s leads, I regenerated the selected seeds and checked every transition by stock forward, counting ties against the path. All 5/5 qualified under top-200; none actually drew 貓 there. At seed 852527980, draw 9, after `~一年。我衣上住的`, 貓 ranked 192/384 raw and 191/383 allowed. She wrote 心. These are verified counterexamples to a hard cutoff, not a frequency estimate or a validation of the whole earlier run.

Independent sampler and insertion code matched stock checks. Output edits matched explicit in-memory interventions. Weights and preregistration hashes were unchanged. Deviations: none. Descriptive replays are separate from the verdict; see `RUN.md`.

## What it means

The tags shift where a cat fits; the count makes it scarce. The count alone does not impose a rank limit. A top-200 sampler would have discarded both cats this panel actually produced, but it can write a first cat on another path. The reading comparison mostly reflects house words, not evidence that the model understands animals.

## Open questions

How much first-cat probability survives when the shortlist changes the entire poem, not just the final draw? Which features of the words before 的 separate the few reachable paths from the many ordinary 的 contexts?
