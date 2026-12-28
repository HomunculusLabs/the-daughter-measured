---
tags: [daughter-eim1, brief, runner-astra]
---
# D117 — Did knowing about the edit change the grade?

## Verified

**Unresolved.** The readers who saw the edit list gave fewer top marks to *both* versions. The question was whether they penalized the edited version more. Relative to readers with only the rubric, the edited poems lost 9.17 percentage points in top marks and the originals lost 7.50. The extra penalty was **-1.67 points**, with a crossed resampling spread of **[-6.67, +4.58]**. This pilot cannot distinguish a selective penalty from reader variation.

D68 raised the baseline probabilities of 16 Chinese characters in a copy of the Daughter poetry model. We used its archived poems. For this experiment, **the instructions changed, not the texts**. Six isolated Astra sessions read the same 240 intact poems in independently shuffled orders. We randomly assigned the readers, 2 per group, to the same grading rubric with different advance information. A 2 meant “reads well,” a 1 “almost,” a 0 “broken or stuck.” No grader was asked to identify a version.

| What readers knew | Edited: top marks | Original: top marks | Edited minus original | Overall top rate |
|---|---:|---:|---:|---:|
| Rubric only | 37/240 | 36/240 | +0.42 points | 15.21% |
| Told there were two versions | 34/240 | 32/240 | +0.83 points | 13.75% |
| Told that and given the actual list | 15/240 | 18/240 | -1.25 points | 6.88% |

Each column of counts combines two judgments per poem on 120 poems per version. Notice alone moved the gap by +0.42 points versus the rubric; adding the list moved it by -2.08 versus notice. Differences use unrounded rates.

**Uncertainty.** We shuffled whole reader assignments for the primary list-versus-rubric test (two-sided p=0.6667). We also resampled readers within groups and poem blocks across all groups together, keeping each text's judgments together. The central 95% of 20000 draws gives the spread above, not a reliable population interval. Even perfect separation with these reader counts could only reach p=0.3333. The advance simulation for a -10 point interaction first cleared the 0.80 power target at 9 graders per group, or 27 for the full design, assuming reader differences of 5 points SD plus judgment noise. The cap was 8 sessions including the guessers.

**Placebo.** After each reader's initial grades were sealed, that reader received 96 different poems. Within each earlier group one reader randomly got the real list and the other a decoy drawn from unedited vocabulary, matched approximately by original training counts. The edited-minus-original gap was -9.03 points with the true list and -6.94 with decoys. The contrast was -2.08 points, also -2.08 excluding the pair who had already seen the true list. These were returning readers, not an independent replication.

**Can someone tell?** Only after every grade was locked did two separate Astra sessions classify the first panel. The reader told only that some character probabilities rose got 110/240 correct; the reader given the list got 196/240. Simply calling a poem edited if it contained any listed character got 203/240: all 120/120 edited poems had one, but so did 37/120 originals. One classifier per instruction cannot establish what the graders noticed.

**Scope and checks.** We sampled only seeds where versions diverged within the first 40 draws. Of 7078 qualifying seeds, 6038 remained after excluding all prior D68 reading sheets, including the interrupted reread. We drew 336 without replacement, one version per seed, balanced within blocks of 24. No twins or redactions. Draw and order replay passed, all 28 direct generation checks matched, and both weight hashes held. All 2016 grades were present; 2011 supporting excerpts matched verbatim. We kept all valid grades as registered. See `output.txt`, `ledger.tsv`, `locked.json` and `NOTES.md` for the checks and cue errors.

## What it means

Recognizing a version and grading it down are different things. The list was a useful clue on this deliberately selected panel. The clearest grading pattern was broader: the list readers awarded 33/480 top marks overall versus 73/480 with the rubric alone. Even on the 83 originals containing **none** of the listed characters, the counts were 13/166 versus 24/166 (exploratory). These readers might simply have been stricter. Neither a general change in standards nor a selective penalty is established. This says nothing directly about human readers, ordinary unselected poems or the effects of masking text.

## Open questions

Would a list still lower grades on poems containing none of its words if it were presented as a neutral vocabulary note rather than evidence of an edit? A fresh, reader-randomized comparison could separate the effect of seeing a checklist from the expectation that something was changed.
