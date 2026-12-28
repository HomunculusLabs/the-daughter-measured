---
tags: [daughter-eim1, brief, runner-astra]
---
# D153 — A sound-alike can bring back the full stop

## Verified

SUPPORTED, 4/4. A character that sounded like the earlier cue made the model more likely to copy what came after that cue. When that was punctuation, the line was a little more likely to close. Blocking just that copy removed 86.629% of the measured closing effect, almost as much as turning copying off entirely.

The first matched pair illustrates the setup: `~盈盈。聲` and `~雨盈盈，`. In each prefix the cue is the character at the same position, 盈. It was followed by 。 on one page and another 盈 on the other. At just that occurrence we lent 盈 the rhyme features of 曾 or 酒 (input rows 96–114). Neither donor was inserted. For each version we scored the same candidate characters, then the chance of an immediate break after each candidate. The visible words, their copy labels and the output dictionary stayed unchanged during the sound swap.

A family consists of characters with the same strongest rhyme row. For each family, divide its probability under the matching donor by its probability under the opposite donor. The factors below are geometric means over both families and pages; 1 means no advantage. Divide the joint factor by the character-only factor to isolate the extra advantage in closing the line. Breaks are 。？！, newline or `~`. Brackets give paired 95% intervals.

| Test | Character and break | Character alone | Extra break factor |
| --- | ---: | ---: | ---: |
| Draft replay, 1024 pages | 1.018333 | 1.008232 | 1.010019 |
| Fresh, same rules, 1536 pages | 1.021189 | 1.010970 | 1.010107 |
| Fresh, unseen donors too | 1.021386 | 1.011209 | 1.010064 [1.008893, 1.011236] |

The unverified `20261225-burn-D15-repl.cut1` reported the last factor in an exploratory appendix. Regeneration matched all 1026 source texts and every tested slot, donor and family size. The draft excluded previously seen candidates and the donors themselves as answers, but allowed a donor already on the page. The strict fresh run redrew 52 such pairs. We generated from `~` for 80 steps at temperature 0.85. Each page supplied its first eligible pair of adjacent completed lines in a stanza.

### Hold the character choices still

On 1519 pages the earlier cue was immediately followed by a break, usually 。 (1467). The break factor was 1.010161. Fixing each family's member weights to the geometric mean of the two candidate distributions left 1.009721 [1.008740, 1.010703]. Even equal weights gave 1.007385.

Only on the step after the candidate, with the same fixed weights:

- Disable copying: 1.001286 [1.000563, 1.002010].
- Remove only the link to that earlier break and renormalize: 1.001294 [1.000567, 1.002022].
- Keep the link and all scores, but make it return the cue word instead of the sign: 0.997563 [0.996766, 0.998360].

The single cut and full mute removed 86.629% and 86.715% of the mean log effect. Neither removed all of it. Letting the candidate weights vary as in the draft gave 1.001580 and 1.001447 respectively. The fixed effect and single-link loss each beat all 199 within-page family-label shuffles (p=0.005 each). Sign-swap calibration detected a synthetic 1.01 multiplier in 500/500 trials, versus 15/500 without it.

### What if the earlier cue was inside a line?

We matched 1375/1519 pages to distinct fresh controls with the same cue character and copy distance, using common unseen candidates, donors and weights. Sound matching raised the raw score for copying the follower both at ends and inside lines (+0.08291574 and +0.09271378). The closure effects went opposite ways:

| Earlier follower | Intact | Its link removed | Only its copied value changed |
| --- | ---: | ---: | ---: |
| Break | 1.009633 | 1.001198 | 0.997460 as a word |
| Word | 0.999367 | 1.000451 | 1.004465 as the paired break |

The ratio of intact-to-cut effects, break versus word, was 1.009518 [1.008793, 1.010244]. Control prefixes were longer on average. Post hoc, the 504 pairs also matched on absolute position gave 1.009274 [1.008113, 1.010436]. These are different histories; the copied-value test changes no history at all.

Run receipts: `analyze.py` and `reader.py` produced `output.txt` and the per-page tables. `supplement.py` appended the marked post hoc checks. The first launch lacked NumPy; the run used PyTorch alone with no analytical change. Stock forward and intervention checks passed; registration and weights hashes stayed unchanged.

## What it means

The pointer looks back partly by the character just before a copyable symbol. A borrowed sound can make a different character resemble that earlier cue. The model can then repeat the punctuation without repeating the word. This explains most of the extra closing advantage, not the separate change in word choice. The factors are relative, not percentage-point changes in the chance of stopping.

We tested probabilities at positions identified after a poem was written, without showing the future break. We did not show that the model plans rhymes, or measure how often this mechanism produces one in free writing.

## Open questions

Does the cue's own sound have the same effect when it is paired with its real learned word vector? What carries the small positive effect left without copying?
