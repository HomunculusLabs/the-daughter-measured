---
tags: [daughter-eim1, brief, runner-astra]
---
# D107 — Is the sound weaker because the line is ending?

## Verified

PARTIAL. The previous line’s sound had less influence on the last character than on the one before it. Distance alone predicted almost none of that drop. But on pages we could match at equal distance, the drop disappeared. Those pages were a minority, and even before matching their endings looked different.

We changed how the Daughter read the last Chinese character of a line. At that occurrence only, we gave it the rhyme features of either of two other characters, from different rhyme classes (input rows 96–114). The written character, what could be copied, the rest of the page and the output dictionary stayed fixed. “Lift” compares the pooled probability of other members of each donor’s class under its own features versus the opposite donor’s. A lift above one favors the borrowed sound. These are raw next-character probabilities, not counts of rhymes she wrote.

D15-repl replayed on its 8760 pages: final lift 1.002766, penultimate 1.004915, ratio 0.997862. We then sampled 45056 fresh poems from `~` at temperature 0.85, keeping just enough to find the first adjacent completed lines in a stanza, up to 80 draws. The second line needed at least two Chinese characters. We scored just before each target, counting punctuation in the token distance from the previous ending.

### Can distance predict the drop?

- On 29774 eligible test poems, lift was 1.0024295 at the end versus 1.0058075 one Chinese character earlier. Ratio 0.9966416 [0.9959537, 0.9973461]. The deficit held on both two-character and longer lines.
- Separately, we measured only inside lines on 11191 eligible fit poems. Nearby slots beat distant ones on average: lags 2–3 versus 5+ gave a lift ratio of 1.0011229 [1.0000334, 1.0021755]. But the curve did not simply fall. Lift was 1.0039641 at lag 2, 1.0059087 at lag 5 and 1.0007375 at 10+. Even the last two interior slots had no clear ordering: earlier/later 0.9995364 [0.9982744, 1.0008053].
- Applying the fitted probability masses to the test distances alone predicted an end/penultimate ratio of 1.0000312 [0.9997794, 1.0002776]. Predicted share of the observed log gap: -0.00929 [-0.08379, 0.06771]. The residual ratio was 0.9966104 [0.9958592, 0.9973790]. The small average fade is real by the registered test but at the wrong distances to explain this gap.

### Same distance, different poems

We split eligible test poems randomly into end and interior candidates. We required the same token lag, exact break sequence, previous line’s ending character, immediately preceding token and preceding Chinese character. An interior match had to be inside a longer completed line. Both pages received the same panel of 4 donor pairs.

- Before using any poem up, 6168/14887 end pages (41.43%) and 6439/14887 interior pages (43.25%) had a counterpart. Without reuse, 4076 pairs remained: 8152/29774 eligible poems (27.38%). Of these pairs, 83 had identical text up to the prediction despite distinct seeds.
- Final lift 1.0044193 versus interior 1.0037531. Ratio 1.0006637 [0.9999992, 1.0013345]. Exchanging labels within pairs gave two-sided p = 0.047800. The registered rule required both tests: the bootstrap just includes equality. No resolved direction, with the whole interval inside ±0.002 on the log scale. A post hoc precision check with 40000 paired resamples also included equality [0.9999969, 1.0013200].
- Positive control: replace the actual word and score that exact donor instead. Lift was 9.5022216 versus 6.8683039, ratio 1.3834888 [1.2201124, 1.5604202]. Exact repetition showed a clear end advantage; the sound-only swap did not.

Primary intervals are 95% from 2000 whole-poem bootstraps, refitting on independent resamples for prediction and keeping paired poems together for matching. Stock generation, the input patch, unchanged weights and registration passed their checks. No analytical deviations.

## What it means

The matched comparison does not show that fixing distance erased the deficit. In a post hoc check using the original test donors, the pages selected as ends already had a within-page ratio of 1.0009598 [0.9989498, 1.0029929]. The other test pages gave 0.9959737 [0.9952754, 0.9966877]. A conclusion about the matched minority cannot settle what happens elsewhere.

Another exploratory check points to the word just read. Adding the preceding token to the distance forecast predicted 0.5531720 of the log gap [0.3895151, 0.7682326]; adding the previous line’s ending instead predicted 0.0241141. This is a clue about context, not proof that the preceding word causes the difference. We labeled slots after seeing the finished lines. The model did not see a future break; this test cannot say when it decides to stop.

## Open questions

Does a predictable next word leave less probability for sound to move, or does the preceding token actually change the sound information reaching the output? Can that distinction explain the pages with no good match?
