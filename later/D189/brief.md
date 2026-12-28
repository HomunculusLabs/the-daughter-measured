---
tags: [daughter-eim1, brief, runner-astra]
---
# D189 — Familiar syllable endings mostly win at the output

## Verified

PARTIAL/UNRESOLVED on erasure. When the Daughter chooses between characters she hasn't written yet, one attention head gives a small advantage to sounds already on the page. Most of that advantage shows up when the model scores the candidates using their syllable endings. Taking that part out leaves little on average, but the experiment can't establish that the remainder is negligible.

For example, 夕 and 宵 have identical meaning and grammar tags, similar counts (12 and 11), but different strongest syllable-final rows (99 and 113). If only one ending is more familiar on this page than on a comparison page, does information from earlier in the poem shift the odds toward the character with that ending? The test compares the actual labels with the same labels exchanged. It doesn't ask whether she rhymes at line ends.

### What changed the odds

I replayed 3072 fresh stock poems in 1536 disjoint pairs. I compared normal scoring with scoring after removing the contribution from at least 4 positions back in the first-layer head L0H1. No other attention weight was directly changed in that contrast, and the rest of the network ran again. The vocabulary panel was fixed in advance: 56 pairs from D120, including 22 with identical tags. Neither character could have appeared on either page yet, so copying cannot supply either one.

Each entry is a signed change in log odds, in millinats. Positive means the head's older contribution favors the ending more characteristic of this page. The p columns compare real labels with within-pair swaps, upper tail. The first four rows add to the total before rounding.

| Output contribution | All matched | p | Identical tags | p |
|---|---:|---:|---:|---:|
| Learned character vector | -0.40078 | 0.66520 | -1.20597 | 0.85605 |
| Meaning and grammar tags | +0.23328 | 0.26685 | 0.00000 | 1.00000 |
| Syllable finals | +3.07686 | 0.00005 | +3.13005 | 0.00010 |
| Other sound features | +0.64866 | 0.02895 | +0.80403 | 0.04665 |
| Total | +3.55802 | 0.00195 | +2.72811 | 0.05280 |
| Total without finals | +0.48115 | 0.30580 | -0.40194 | 0.62660 |

The output-final term accounts for 86.48% [76.70%, 99.08%] of the full panel's signed effect. It was positive for 46/52 informative pairs. On the identical-tag subset it was positive for 18/20 and larger than the net effect because the learned character vectors pulled the other way on average. The tag contribution was exactly zero in every identical-tag case.

### Did removing output finals erase the preference?

On D120's balanced scale, which starts each comparison at 50:50, the full-panel advantage fell from +0.08849 to +0.01202 percentage points. Using natural pair probabilities instead gave +0.07677 points, or +0.01105 with the final rows omitted from both readouts. These are changes within pairs, not increases in the chance of writing any particular character.

The registered erasure test required the remainder's entire 95% interval to fit between -20% and +20% of the original effect on both log-odds and balanced scales. Two things prevented a yes:

- On all matches the log-odds remainder was 13.52% [0.92%, 23.30%]; balanced, 13.59% [1.02%, 23.33%]. The poem-pair intervals excluded zero, but the remainder didn't beat exchanged labels. With openers also excluded, both intervals fit the band (upper limits 19.26% and 19.30%). That narrower check doesn't change the verdict.
- With identical tags the log-odds remainder was -14.73% [-40.31%, 2.61%]. Even the total before subtraction narrowly missed the 0.05 label cutoff despite a positive poem-pair interval [+2.15028, +3.32932]. A post-run count of all 1048576 informative assignments confirmed the miss: p=0.052327 for log odds and 0.052032 for balanced scores. The output-final term itself passed easily.

### Where the information comes from

Letting L0H1 weight earlier characters by position alone in both runs retained 64.95% [61.18%, 68.54%] of the full-panel log-odds effect. The total was +2.31111 (p=0.00605), including +1.99287 from output finals (p=0.00005); without those finals, +0.31824 (p=0.32750). On identical tags the corresponding total missed (p=0.08950) but the final term passed (p=0.00010).

Content-based routing helps. It added +1.24691 millinats over position alone. Even keeping the head's usual recent weights and total older attention unchanged, redistributing only the older attention by distance cost +1.14575 [+0.94281, +1.35457] (p=0.00020). Which older positions it selects matters, not just how much attention they receive.

Removing only the pronunciation features from this head's older values, using the original normalization divisor, left 89.58% [87.29%, 91.81%] of the full-panel effect. But that input route wasn't inert: its removal cost +0.53672 in the output-final term (p=0.00005), partly offset by -0.27070 in the learned character term. The net cost, +0.37080, missed the label test (p=0.13420). Even with both position-only routing and that direct sound input removed, output finals still contributed +1.61129 (p=0.00005).

### How to read the test

- Each poem started with `~`, then 80 draws at 0.85, seeds 1892701000 through 1892704071. At inputs 12..79 I kept a prediction only if the very next character in the original poem was a nonfinal Chinese character in a completed line. Openers counted, as did both directions of each poem pair. Candidate counts plus one differed by a factor of at most 1.5; at most one tag differed, and it had to be absent from both older histories. The 101818 slots supplied 3201391 eligible comparisons, including neutral ones. Before reweighting the panel covered only 7.13932% of the probability among Chinese characters unseen on both pages on average.
- For each candidate, subtract presence of its strongest final in the partner's older text from presence in this page's. Let x be the first candidate's result minus the second's. For each output block, dot the change in final normalized state with the difference between candidate vectors. Average each result times x. Bias cancels. The blocks use `output.word` and the full `output.meaning` projections of rows 0..95, 96..114 and 115..127, not just the winning row. Removing finals subtracts that block from each log-odds change before converting to balanced scores.
- Intervals use 4000 resamples of whole poem pairs. The separate label test used 19999 swaps of the panel plus observed, one decision per candidate pair shared over all occurrences; source labels stayed fixed. Small residuals are hard to detect: on shuffled full-panel residuals the test fired 22/500 times without a planted effect, 120/500 with 1 millinat added, and 500/500 with 4.
- Replayed D120's archived +0.11783 and +0.10292 balanced points before fresh sampling. The largest error in the additive identity was 1.072752998e-14; direct scoring without the final rows agreed within 1.075528555e-14. Stock and position-only forward checks passed. Weights and preregistration hashes were unchanged. No deviations from the registered tests.

## What it means

The strongest evidence is about how she scores a word, not how she first learned its sound. The output table turns a change in context into a preference for a familiar syllable ending. That works even when this head cannot choose positions by content or directly carry their pronunciation features in its older values. Other routes still see the original words. The result does not show that the head itself stores a list of sounds, that sound inputs are unnecessary everywhere, or that she plans rhyming lines.

## Open questions

When the direct sound features are gone, does the remaining contribution actually name the older sounds? If the head receives the other poem's older message at the same strength, does the preference follow the donor, or does a generic message let the rest of the network express a preference already present on the recipient page?
