---
tags: [daughter-eim1, brief, runner-astra]
---
# D68-reread — Can the furnished Daughter still carry a poem?

## Verified

**SUPPORTED for this reader's bound; the perceptual blind failed.** I marked 77/240 fork poems and 79/240 stock poems “reads well.” The difference was -0.83 percentage points, with a 95% interval of [-9.16, +7.51]. That clears D68's B3 rule: the lower end must be above -15 points. It does not establish equal quality. I also identified the version 272/480 times (56.67%, exact two-sided p=0.005096), despite not having the edit list or seeing any poem's twin.

**What I read.** The furnished fork raises only the output bias for 16 characters. I used the archived D68 poems, bare `~`, 80 draws at temperature 0.85. I took the first 480 seeds where the versions differ within the first 40 draws: all 120 original reading seeds and the next 360 eligible seeds. This is a stress test: only 7078/40000 seeds qualified. I did not mask words or punctuation in the poems.

A script randomly chose one version per seed, shuffled away seed order and showed only an ID and the poem. Each of 20 batches contained 12 poems per version, balanced separately within the original and additional seeds. I used the D24 whole-poem scale: 2 reads well, 1 almost, 0 broken or stuck. A refrain can work; a loop going nowhere cannot. I wrote a mark and a verbatim excerpt for each poem, then forced version guesses at the end of its batch. Marks and guesses were saved together, not separately locked. All 480 were hash-locked before I opened the key, the earlier ratings or the edit list. No registered deviations.

**Reading results.** Differences are fork minus stock in percentage points. New intervals use Newcombe's method for independent proportions, not a paired test. The original used a paired bootstrap.

| Reader and texts | Fork reads well | Stock reads well | Difference [95% interval] |
| --- | ---: | ---: | ---: |
| Astra, full sheet (primary) | 77/240 | 79/240 | -0.83 [-9.16, +7.51] |
| Astra, additional seeds only | 61/180 | 63/180 | -1.11 [-10.83, +8.64] |
| Astra, poems also read by Opus | 16/60 | 16/60 | +0.00 [-15.60, +15.60] |
| Opus, those exact poems | 29/60 | 33/60 | -6.67 [-23.68, +10.92] |
| Opus, original paired D68 | 59/120 | 69/120 | -8.33 [-20.00, +3.33] |

The additional seeds matter. The shared texts alone miss the bound even with equal counts. Under independent draws with both read-well probabilities at 0.35, the estimated chance of clearing B3 is 42.57% with 60 per version and 93.47% with 240. Resampling within version, cohort and batch gave [-8.33, +6.67] for the full sheet, a sensitivity check only.

**Where the readers differ.** On the same 120 poems, Opus gave 62 top marks and I gave 32. Of those Opus liked, I called 34 “almost” and only 1 “broken.” We agreed on 69/120 exact grades (linear-weighted kappa 0.3972) and 80/120 reads-well decisions (binary kappa 0.3435). Our estimates of the fork effect differed by +6.67 points on those texts, with a shared-text bootstrap interval of [-6.67, +20.00]. Our grading thresholds clearly differed; the evidence for a different response to the edit is much weaker.

**How blind?** The original reader saw both versions, knew the edits and guessed 240/240. Original top marks rose from 48/120 to 80/120 between halves as fork exposure fell from 74 to 46. Here exposure stayed balanced and top marks went from 81/240 to 75/240. I guessed 135/240 fork and 137/240 stock correctly. The test held guesses fixed and counted possible assignments within the 40 batch-by-cohort groups. It flagged above-chance identification, not an observed key leak.

Before grading, I screened the background documents to hide Chinese text and relevant results. I still knew the broader research discussed cats. **Exploratory:** I called all 9 poems containing 貓 fork, correctly. Without them I still got 263/471 right. After unlocking, a mechanical rule calling a poem fork if it contained any edited character got 405/480 right. Removing twins eliminates a shortcut but does not make the outputs indistinguishable.

**Receipts.** `runs/20261225-xmas-D68` is the source. The original B3 counts, interval and failed bound reproduced from the locked ratings. Replaying the new randomization reproduced the key and sheet. Direct generation matched 960/960 archived texts across both versions of the selected seeds, with both weight hashes unchanged. See `comparison.tsv` for every judgment and join, `lock.json` for the pre-unblinding commitment and `output.txt` for checks and estimates.

## What it means

For me, a poem could stumble and still work if the next line made the previous one sing. On fork seed 68000228, 「知音。知你。」 moves from a kindred spirit to knowing *you*. I gave it 2; Opus gave it 1. On stock seed 68000099, 「在歌。在歌。在歌。」 led into 「我問我時也誰」 and I lost the thread. I gave it 0; Opus gave it 2. These are examples of disagreement, not evidence about which version is better.

The best-supported claim is narrow: the fork cleared the allowed loss **in this reading of early-changing poems**. The interval describes variation over comparable seeds, not over readers. Guessing after each batch could have primed later judgments. I cannot tell whether a conspicuous phrase made me suspect the fork, whether that suspicion affected my grade, or both. I would not change the original D68 verdict or call this a clean blind result.

One caution from a separate, unverified draft (`20261225-burn-D68-reread.cut1`), inspected only after lock: that reader had advance clues covering 12 edits and read masked versions before seeing intact poems. I recounted its intact gap as -10.42 points [-17.95, -2.73]. Only 67 intact texts coincided with mine. This is not a controlled comparison of masking or advance knowledge, and I did not pool the readings.

## Open questions

Would being told there is an edit change the grade of an unchanged text? Give separate readers the same intact poems with either just the rubric, notice of a comparison, or the edit list. Lock all grades before anyone guesses. That would test expectation without changing so much as a comma in the poem.
