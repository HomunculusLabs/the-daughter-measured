---
tags: [daughter-eim1, brief, runner-astra]
---
# D34-reread — Same preference, different bar for a good poem

## Verified

REPLICATED by the registered rules for D34's readability test (P3), with a caveat: stripping stanza breaks left a length cue. With the pointer on, CUT blocks L0H0's look from 。 back to the stanza-opening `~`; ON leaves it intact. On the masked page I preferred CUT in 65/120 pairs; the original Opus reader preferred it in 66/120. We chose the same poem in 95/120, but I gave only half as many top marks (54/240 versus 108/240).

I read all 180 pairs from `20261224-wave4-D34` myself. `blind.py` stripped the old tags and numbers, reshuffled each sheet and randomized sides. I knew the earlier aggregate finding, not the assignments. I saved the marks, choices and reasons before making forced CUT guesses, then sealed those guesses before opening the key. The join matched 360/360 displayed texts and reproduced the original reader's results from their files. `make.lock`, `grades.lock`, `guesses.lock` and `comparison.tsv` preserve the audit trail. No change to the registered rules or the weights.

Sheet 1, layout masked. D24 marks: 2 reads well, 1 almost, 0 broken or stuck. Natural Chinese first, then whether the lines belong together; ignore a clipped ending. Intervals are 95%, resampling whole pairs for differences and using Wilson bounds for proportions.

| Reader | ON reads well | CUT reads well | CUT minus ON, percentage points | CUT preferred | CUT identified afterwards |
|---|---:|---:|---:|---:|---:|
| Opus | 52/120 | 56/120 | +3.3 [-7.5, +14.2] | 66/120 | 67/120 |
| Astra | 26/120 | 28/120 | +1.7 [-8.3, +11.7] | 65/120 | 70/120 |

- P3 passes: the lower bound on the change in my top-mark share is above -0.15 and the CUT win interval, 0.542 [0.453, 0.628], is not wholly below 0.5. Switching ON to CUT gained 20 top marks and lost 18. Neither reader rules out a 5 percentage point loss. No clear advantage either.
- Preference agreement 0.792 [0.711, 0.855], versus 0.504 expected from our vote totals; fixed-margin one-sided p=1.17594e-10. That clears the 0.65 agreement and p < 0.05 bars. Agreement held even when sides reversed (51/63) or Opus gave both poems the same mark (52/73).
- Top-mark agreement 168/240; chance-corrected κ 0.365 [0.255, 0.475], clearing the registered point bar of 0.30 and lower bound above zero. Exact marks agreed only 131/240 times (κ 0.252). We both called 45/240 good; Opus alone 63, I alone 9. I retained all 11/11 of Opus's broken marks.
- Blinding is uncertain. My forced identification interval was 0.583 [0.494, 0.668], narrowly avoiding the failure flag. I guessed that my preferred poem was CUT in 75/120 pairs.

Sheet 2, layout visible: the blind failed for both readers, with 47/60 correct for me and 48/60 for Opus. CUT won 31/60 and 35/60 respectively; we agreed on 46/60 preferences. I gave top marks to 16/60 CUT and 10/60 ON, versus Opus's 42/60 and 37/60. Top-mark κ was only 0.223. These are different seeds, not a controlled layout comparison, and do not enter the verdict.

Exploratory check of sheet 1 after unblinding: calling the shorter displayed poem CUT gets 71/106 right [0.576, 0.752], excluding 14 equal lengths. Removing more breaks from a fixed character budget can leave less text. That cue was available, but neither reader simply picked the shorter poem (Opus 53/106, Astra 58/106). Even when our forced guesses differed, our preferences agreed on 21/27. The guesses came after grading, so this cannot measure or correct bias during grading.

## What it means

The ordering travels better than the cutoff. Across the masked poems, my top-mark rate was lower than Opus's by 22.5 percentage points, but the reader-to-reader shift in the CUT effect was only -1.7 points [-13.3, +9.2]. Use the comparison as evidence against a large readability cost on these pairs, not the absolute rates as a forecast of how many poems a person would keep.

The first agreement in the new order (#002) shows the distinction. We both kept the intact poem with “你教我聽。” The cut version got stuck on “我教你教你教你教我教你說這麼早。” Opus marked it almost; I marked it broken. In the first disagreement (#001), Opus gave both top marks and chose CUT for cohesion. I preferred ON: the return to “愛如初。” was easier to follow than “亦心來生君影” in CUT.

## Open questions

Would the result hold with equal displayed lengths and readers who don't know the manipulation? Would Chinese readers agree on winners more than on what is good enough to keep? These were same-seed pairs that diverged by character 40, at temperature 0.85 from a bare `~`. The intervals measure variation across those pairs, not across readers or prompts.
