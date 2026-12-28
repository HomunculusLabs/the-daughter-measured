---
tags: [daughter-eim1, brief, runner-astra]
---
# D141 — The first hint of 我 does more than the last

## Verified

SUPPORTED for 愛 (“love”). After 你愛 (“you love …”), changing just how the model reads the subject’s person tags or learned word vector usually makes 你 beat 我 as the next character. After 我愛 (“I love …”), the reverse edits almost never change the winner. The rest of the dictionary entry alone does not flip the mean preference.

**The winner is misleading.** A simple sum of cues with a head start for 你 gets those mean winners right. But it misses how much each cue is worth. Even before probabilities can hit a ceiling, adding the first hint of 我 moves the score more than removing the same hint from a complete 我.

I tried all eight combinations of 你 and 我 values for the person tags (rows 2/3), `input.word`, and the remaining projected descriptors. Only the subject’s input changed. The written character stayed fixed, including for the pointer that can copy characters from the page. I measured the next-character log odds of 你 over 我 in nats before sampling temperature, first with copying off. Positive favors 你.

On 256 matched backgrounds from D91, I appended a stanza mark, subject and 愛. Here is how much each cue moved the score, comparing opposite edits on the same page. The reverse column gives the size of the loss, not its negative.

| Subject cue | Add it to 你 as the only 我 cue | Remove it from 我 | Difference |
|---|---:|---:|---:|
| Person tags | +2.99798 | +1.84648 | +1.15150 |
| Learned word vector | +3.01659 | +1.84864 | +1.16795 |
| Remaining descriptors | +0.61440 | +0.28976 | +0.32463 |

The registered test averages the first two differences. A purely additive score gives zero, whatever the head start. The observed gap was +1.15972 [+1.13597, +1.18295]. Most came from the tags and word vector doing less together than their separate effects predict: their interaction averaged -0.99741, versus -0.15409 and -0.17054 for each with the remaining descriptors.

**Held-out test.** I took unprompted occurrences from D53’s stock poems, the first eligible occurrence per poem and 384 poems per subject and ending. The table gives the same first-minus-last gap, averaged within each group of histories. With copying on, the score includes the pointer. The groups can share poems.

| Actual text on the page | Vocabulary only | With copying |
|---|---:|---:|
| 你愛 | +1.12682 | +1.13141 |
| 我愛 | +1.12826 | +1.16989 |
| 你也愛 | +1.09085 | +1.05268 |
| 我也愛 | +1.15755 | +1.12539 |
| 你疼 | +0.11229 | +0.19908 |
| 我疼 | +0.07723 | +0.23924 |

For 你愛 and 我愛, the vocabulary intervals were [+1.10695, +1.14560] and [+1.10841, +1.14767]. All primary intervals cleared +0.25 nat (95%, 4000 paired whole-page resamples). Each single tag or word swap flipped the vocabulary winner on 364/384 natural 你愛 pages and 0/384 我愛 pages. With copying, the counts were 335/384 for each forward swap and 0/384 and 1/384 in reverse.

On the first 64 pages of each primary group, 0/63 random rotations matched the absolute gap in any group. These preserved component lengths, swap lengths and all eight summed input lengths. Equalizing each component’s endpoint lengths still gave +1.07070 on the constructed pages; fixing just the first attention normalization divisor gave +1.24737. The cached reader matched stock and full positional checks, D91’s mean probability differences reproduced 6/6, and the weights and preregistration hashes stayed unchanged. No deviations.

## What it means

The head start is real, too. On the constructed 愛 pages the mean score across the combinations was +1.50290 even though the fixed output bias alone favored 我 (-0.28024). Keeping only that page-specific intercept and the average effect of each cue, the fitted chance of 你 within the pair after 你愛 rose from 0.17491 to 0.79999 with 我’s tags. Without the intercept it reached only 0.41272. In reverse, the additive fit went from 0.99387 to 0.88964: little room to move near certainty. These are averages at temperature 0.85, without copying.

On the scale P(你) minus P(我), that additive fit reproduced +0.85119 of the observed +1.03441 directional gap when given the actual probability mass of the pair. This is a description fitted to all eight combinations, not an independent forecast. It got the mean winners right on natural 愛 too, but missed a near tie on natural 你也愛 with copying (unedited -0.01887, fitted +0.08365).

疼 (“cherish”) shows why the distinction matters. The mean winners followed the same pattern, but the directional gap failed the size test. The cues still interacted: on natural 你疼 pages the tag–word interaction was +0.22428 with 你’s remaining descriptors and -0.43579 with 我’s. They partly cancel. Only the pronunciation rows differ outside the person tags; this is not evidence of rhyme or grammatical understanding.

## Open questions

Where does the difference between 愛 and 疼 arise? Does the model already combine the cues differently while reading the subject, or does a later normalization or activation turn similar inputs into different returns? The crossed vectors are artificial, even when the surrounding text is natural.
