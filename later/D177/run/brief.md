---
tags: [daughter-eim1, brief, runner-astra]
---
# D177 — A likely next character leaves less room for sound, but the last character also changes the signal

## Verified

A strong favorite for the next character left less room for sound to matter. But confidence alone didn’t explain why the effect was smaller at line ends. Even with the original probabilities held fixed, exchanging the characters just read reversed the difference in how the Daughter responded to sound.

### What changed on the page

We kept the writing fixed. At the last Chinese character of the previous line (the cue), we replaced only that occurrence’s input rhyme features, rows 96–114, with those of either of two donors from different rhyme classes. The character itself, its copy label and the output dictionary stayed put. We measured how much probability the model gave to other characters in each donor’s class under that donor’s features versus the opposite donor’s. “Lift” is the ratio of these pooled masses. Above one means a preference for the borrowed sound. We scored before the target appeared, without sampler temperature or masking.

We started 45056 fresh poems from `~` at temperature 0.85. We kept text through the first pair of completed lines in the same stanza or a cap of 80 draws. The second line needed at least two Chinese characters. In 29885 eligible test poems, lift was 1.0021958 at the last character versus 1.0050954 at the previous one. End/penultimate ratio: 0.9971151 [0.9964513, 0.9978047]. The drop is small; both positions still favored the borrowed sound.

### The preceding-token forecast replicated

We fitted only to 36084 nonfinal positions in 11198 separate poems. For each distance from the cue, we estimated both masses by token, adding the equivalent of 20 observations at the distance average. We then predicted the test gap without using test sound responses. Shares below are fractions of the observed log gap, not percentages of poems or variance explained.

- Distance plus the immediately preceding token predicted 57.26% [36.44%, 83.21%] of the gap. Distance plus the cue predicted -8.60%, slightly in the wrong direction. The advantage was 65.86% [45.86%, 92.68%] of the gap. The preceding token still left a residual log gap of -0.0012347 [-0.0020753, -0.0004140]. Using the model’s top probability in bins instead of token identity predicted 47.39%.
- We randomly assigned different test poems to supply ends and penultimates for matching. Of 14942 candidate ends, 6312 went unmatched: 2292 had no counterpart and 4020 ran out of available partners. Comparing those ends to their own penultimates gave a ratio of 0.9969683 [0.9956123, 0.9983235]. The preceding token predicted 62.26% [37.88%, 113.28%] versus 13.73% for the cue. Both registered forecast tests passed. This subset was held out of the exchange experiment below.

### What followed the baseline and what followed the change?

We paired 8630 ends with penultimates from other poems at the same exact distance, break sequence and cue, with 6 shared donor pairs per match. We deliberately allowed the preceding token to differ. Before normalization we added each character’s vocabulary mass to all copy mass pointing to that character. This let us move each donor’s change in log mass from one page to the other, even when the copy positions differed.

Here are the lifts with each combination. The baseline is the model’s unedited prediction; the change is what the sound swap did to the scores.

| Baseline | Change from end | Change from penultimate |
|---|---:|---:|
| End | 1.0029077 | 1.0052304 |
| Penultimate | 1.0058031 | 1.0058993 |

Using the end’s score change instead of the penultimate’s reduced log lift by much more on the end baseline than on the penultimate baseline: -0.0023133 versus -0.0000956. Averaging both orders of exchange splits that interaction equally.

- By line position: the baseline accounted for 59.56% [49.80%, 67.86%] of the matched log gap and the score change for 40.44% [32.14%, 50.20%]. The baseline included both concentration (34.88% of the gap) and which characters got the high ranks (24.68%). To separate them we moved the sorted probabilities while keeping each page’s character ranking, and vice versa.
- By confidence: the end had the higher top probability in only 61.28% of the 8619 non-tied pairs. Ordering those same pairs by confidence instead gave average peaks of 43.73% versus 21.47%. The more confident side had less lift, 1.0022914 versus 1.0064325. Baseline accounted for 69.37% [63.37%, 75.48%] of this gap, concentration alone for 62.18% [53.24%, 74.47%]. Here concentration clearly dominated.
- Changing the preceding character: in 8029 pairs with different Chinese characters immediately before the target, we exchanged just those characters, recomputed the donor effects and applied them to the original baselines. The end-minus-penultimate score contribution flipped from -0.0012501 to 0.0008530. The symmetric contribution of the predecessor was -0.0010516 [-0.0012991, -0.0007859]. This edit also changed what could be copied at that position.

The registered verdict for which component dominates at ends is **mixed**. Baseline minus score contribution was -0.0005696 [-0.0011538, 0.0000101]. A post hoc precision check with 40000 resamples just excluded zero instead [-0.001128433, -0.000009807]. That borderline difference doesn’t change the verdict. Neither comparison identifies concentration alone as the main explanation for ends.

Intervals are 95% from 2000 whole-poem resamples with independent refits, or whole matched pairs conditional on the pairing. The old D107 forecast shares replayed exactly at printed precision. Stock sampling, independent input patches and controls passed. Recombining each page with its own changes recovered all 207120 matched donor predictions to a maximum probability error of 1.7763568394002505e-15. Weights and registration hashes stayed unchanged. No registered deviations.

## What it means

A strong favorite leaves less room for a borrowed sound to move probability. The preceding character also changes the response itself. The two effects reinforce each other here: giving an end the other page’s sound response nearly restored its lift, but putting the end’s response on the other page barely mattered. These are exchanges at the output, not necessarily states the model would reach naturally.

The forecasts extend to unmatched ends; the mechanism split does not. We labeled positions from completed lines. This measures neither a decision to stop nor a rule for writing rhymes.

## Open questions

Did the preceding character change how the network read the cue, or did changing the character available to copy alter how the same scores became character probabilities? The predecessor exchange changed both together.
