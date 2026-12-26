---
tags: [daughter-eim1, brief, runner-astra]
---
# D81 — The -in family: the tilt returns, mostly in 音 君 心

## Verified

REPLICATED on the achieved sample, with a timing deviation. In 103,000 fresh poems, neighbouring lines ended on different members of row 108 **775 times against 495.68 expected**. That is **1.564×** chance (95% interval [1.465, 1.668]), close to D51’s exploratory 1.57. The two halves gave 1.617 and 1.511. Both cleared chance and the full interval lay above 1, as required. The interval straddles 1.5: this does not establish a tilt of *at least* that size.

**What was counted.** The target was the entire sheet row 音君心新今金盡雲琴親信尋, not just the three common endings and not a literal Pinyin spelling. A line ends at 。？！, newline or `~`, not a comma; a cut-off line is dropped. Within each stanza, take adjacent completed lines, exclude identical ends and keep each unordered pair only at its first occurrence per poem. Chance recombines the observed first and second ends across the sample, excluding identical characters. Among 817,637 retained pairs, row 108 accounted for 0.0948% versus 0.0606% expected. Only 754 poems (0.732%) had a hit. The surplus was 2.712 pairs per 1000 poems.

**Which words?** The three internal pairs of 音 君 心 contributed 460 hits against 242.13 expected, or 78.00% of the excess. 君 and 音 alone met 241 times against 128.870. These are line endings, not adjacent characters in the text. Excluding all three internal pairs still left 315 against 253.55, tilt 1.242 [1.116, 1.382]. With neither end from the trio there were only 44 against 23.20, tilt 1.897 [1.389, 2.539]. That last estimate is imprecise. The full tilt also survived conditioning chance separately on each first character (1.608) or counting repeated pairs (1.650).

**Against other finals.** Row 108 ranked 1/12 at D51’s exposure floor of 100 expected pairs per 30,000 poems, but 4/19 without that floor. Sparse row 102 (-u) was higher: 150 against 69.70, tilt 2.152. Across all rows plus the separate er bucket, Bonferroni simultaneous intervals put 108 at [1.414, 1.728]; 7/18 other finals also cleared chance and 13/18 had upper bounds below 1.57. The other finals pooled had tilt 1.066. In paired contrasts, 108 beat that pool (ratio 1.467 [1.361, 1.580]) but did not clearly beat 110 (-eng, tilt 1.461; ratio 1.070 [0.968, 1.182]). These contrasts use 97.5% intervals each.

**Power check.** I resampled blocks of 100 whole poems 2000 times, recalculating chance each time. Shifting the centered log errors to a 1.57 effect at the observed dispersion, the adjusted interval cleared chance in 1.0000 of simulations for 108 (null 0.0005); 16/18 other finals had at least 80% estimated power. The exceptions were 101 (0.7880) and 112 (0.1530). At 1.20, estimated power was 0.9895 for 108 but only 11/18 other finals reached 80%. An independent-pair binomial benchmark gave 17/18 at 1.57; it ignores within-poem dependence. These are sensitivity estimates for detecting a departure from chance, not power to distinguish 1.57 from 1.5.

**Specificity.** Keeping the poems intact, only 20/2000 unrelated sets of 12 characters matched to within 20% of the row’s expected count tilted this far (add-one p=0.01049). But when allowed to pick the highest eligible family in each shuffled sheet, 252/5000 matched or beat it (p=0.05059). A fixed family replicating and a search for *any* unusually strong family are different tests.

**Receipts and deviation.** An independent parser first recovered the discovery result from `runs/20261225-wave7-D51` and its reused poems: 232 against 147.494725. None entered the fresh estimate. Stock `~`, 80 new tokens, temperature 0.85, pointer on, fresh seeds 81000001..81103000. Under shared CPU pressure the run missed the registered minimum of 120,000. `TIME-CONTINGENCY.md`, recorded before reading fresh outcomes, set a clock cutoff and a whole-block prefix rule. Of 103279 complete records I used the first 103000, 3.43× D51’s sample, with no archival top-up. The optional word swap was omitted. Stock generation matched 16/16 spread checks on the retained file. A separate regex recount agreed on the totals, expectation and trio split. Weights and the frozen preregistration hashed unchanged. `output.txt` has the full row, power and pair tables; `analyze.py` reruns the analysis from the saved sample.

## What it means

The strongest evidence is for words keeping company within a poem. Once a line ends in this family, a different member ends the next line 2.909% of the time, but even lines at least 3 away in the same poem reach 2.671%. The next-line advantage is only 1.089 [1.017, 1.166]. Against non-neighbours at least 2 lines away in the same stanza it is 1.117 [1.013, 1.232]. Each comparison uses only first ends with an available alternative; these are nominal paired intervals, not the all-poem tilt.

So there is a small local association too. It could reflect paired phrases, register or shared subject matter. The old point estimate survived almost exactly, but that does not show that the model chose the next ending *because of its sound*.

## Open questions

If only the first ending’s supplied final changes, with the written character, meaning tags and copy identity fixed, does the small next-line advantage move to the new final? Test both directions between rows 108 and 110, scoring nonidentical candidates and comparing line endings with interior positions.
