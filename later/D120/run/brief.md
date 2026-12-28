---
tags: [daughter-eim1, brief, runner-astra]
---
# D120 — Familiar sounds in words she hasn’t written

## Verified

PARTIAL, 2/3. L0H1, an attention head in the first layer, gives new characters a small advantage if their syllables end like ones already on the page. This holds even in the middle of lines. But the pronunciation information that the head carries forward from older characters did not stand out against matched controls.

### The original comparison repeats

Pair poems and stop each at the same place. Consider only Chinese characters written on neither page so far. The copy mechanism can’t supply any of them. Give each character its strongest syllable-final label from dictionary rows 96..114. Among those unseen choices, measure the probability of a label present only in this poem’s older text minus the probability of one present only in its partner’s. A label present in both or neither scores zero. Older means at least 4 positions behind the current input, not just the last word of a line.

D73’s archived whole-head loss reproduced at +0.48322 percentage points. On 1536 fresh poems in 768 disjoint pairs, the preference was +0.68116 points with the model intact and +0.15514 without L0H1. The paired loss was +0.52602 [+0.44304, +0.60969], above the 0.24-point bar. Deleting only the head’s older contributions cost +0.38005. These are conditional choices: the eligible characters held 27.77712% of total probability on average.

### Equal chances for similar candidates

For example, 夕 and 宵 have the same grammar and meaning tags and census counts of 12 and 11, but their strongest sound rows are 99 and 113. Would the change in their odds fit the page better with those labels assigned correctly or exchanged?

Before scoring, I paired 112 characters into 56 disjoint comparisons. Count plus one could differ by a factor of at most 1.5; at most one of the 96 tags could differ. If that extra tag appeared in either older history, I skipped that comparison. Both candidates had to be unseen on both pages. I gave each comparison the same weight and reset its stock odds to 50:50, then applied the measured change in those odds. This fixes the starting mass even when exchanging the labels. It is a different scale from the original test.

On fixed poems, I held L0H1’s attention weights constant and subtracted just the indicated part of its write, leaving later layers free to respond. For the sound-only cut, I projected pronunciation rows 96..127 through the input, value and output matrices using each source’s original full input RMS divisor. Tag controls removed a vector of exactly the same length at each query, after pooling the older writes. No change to the output dictionary.

Loss of matched preference, in percentage points. Interior includes line openings but not the last Chinese character. The p values compare to exchanging final labels within candidate pairs, not to resampling poems.

| Removed | Interior | Label p | Line end | Label p |
|---|---:|---:|---:|---:|
| Whole L0H1 | +0.15267 | 0.0002 | +0.15044 | 0.0005 |
| All older contributions | +0.11783 | 0.0002 | +0.11244 | 0.0004 |
| Older sound sheet | +0.01125 | 0.0900 | +0.01010 | 0.1174 |
| Older final rows alone | +0.00714 | 0.1577 | +0.00758 | 0.1530 |
| Equal-length full tag control | +0.01807 | 0.0002 | +0.01805 | 0.0002 |
| Mean of 24 equal-length tag subsets | +0.01090 | 0.0002 | +0.01157 | 0.0003 |

The interior whole-head loss was +0.15267 [+0.12572, +0.18036]. Excluding openers too gave +0.15129. Restricting to the 22 pairs with identical tags gave +0.13571 (p=0.0099). The matched whole-head difference, interior minus ending, was +0.00223 [-0.01564, +0.01939].

The sound-only loss was consistent across pages, +0.01125 [+0.00810, +0.01450], but missed the label test at 0.05. It beat 12/24 random tag subsets, short of the required 23/24. Its advantage over their mean was +0.00035 [-0.00283, +0.00358]. It lost to the full tag control by a signed difference of -0.00682 [-0.01052, -0.00301]. Keeping natural odds within the same pairs also missed the label test (+0.00964, p=0.0895).

### Scope and checks

- Bare `~`, 80 draws at 0.85, seeds 1202701000 through 1202702535. Both directions, 104448 predictions at input positions 12..79, before sampler temperature and masking. Separate cuts use 50414 non-final and 19680 final Chinese slots in completed lines. The last Chinese character before 。？！, newline or `~` counts as final; ignore spaces and Chinese commas. These slots come from the original text, not a regenerated continuation.
- Intervals: 95% from 2000 resamples of whole poem pairs. Label test: 9999 random assignments plus observed, one-sided, one swap decision per vocabulary pair shared across pages. With shuffled assignments the test fired 25/500 times; adding a known preference fired 500/500 times. The injected effect was +0.31613 points, much larger than the sound-only result.
- Stock, independent value-zero, fixed-attention and component checks passed. Matched write lengths agreed to 5.5511151e-17. The weights and preregistration hashes were unchanged. No deviations. `output.txt` contains all cuts; `matches.tsv`, `page_pairs.tsv` and `vocab_pairs.tsv` retain the comparisons and resampling totals.

## What it means

The head result and the sound-sheet result answer different questions. The head’s effect tracks the real sound labels better than exchanged labels. That does not tell us which part of the head supplied the information. In fact, removing a same-sized contribution from ordinary dictionary tags also moved choices toward or away from those labels.

The controls matter. On the original, unrestricted unseen choices inside lines, the sound cut cost +0.07110 points and beat 24/24 tag subsets. The matched candidates accounted for only 7.10359% of the unseen probability there, before reweighting. Matching changed which characters were tested as well as their weights. The weaker result on that panel does not rule out a stronger sound pathway elsewhere. Nor is this line rhyme: no previous line ending was singled out, and no decision to end a line was tested.

## Open questions

Does the advantage come from how the final state is read out through the output pronunciation table, rather than what the head took from the input pronunciation table? And which of the common choices left out by matching account for the stronger unrestricted result?