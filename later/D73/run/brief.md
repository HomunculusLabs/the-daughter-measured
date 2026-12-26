---
tags: [daughter-eim1, brief, runner-astra]
---
# D73 — L0H1 mixes the page. At 愛你。 it reads 你 by way of 愛.

## Verified

**Previous-character relay: REFUTED. Distance-weighted page mixer with a soft dictionary echo: SUPPORTED, 3/3.** The second name was chosen on 384 discovery poems, then frozen before testing 1536 fresh seeds. The head usually pools many earlier characters. It gives a small advantage to *unwritten* characters whose dictionary tags fit this page better than another one. A much bigger local effect shows how its split key works.

### The local exception: 愛 is the cue, 你 is the value

At the 。 in 愛你。, the score for attending one position back gets **+1.5285 from 愛 and -0.8430 from 你**. But the head brings back the value of 你, not 愛. Across 1895 such endings, removing just the predecessor term from that score and redoing the softmax takes attention to 你 from 37.05% to 11.92%.

| Intervention | Probability of `~` after 愛你。 |
|---|---:|
| Stock | 44.66% |
| Remove the shifted cue at the preceding slot | 39.12% |
| Drop the 你 write, other attention unchanged | 36.29% |
| Drop the 愛 write instead | 44.90% |
| Remove L0H1 altogether | 37.13% |

The cue effect remains without the copy pointer: vocabulary-only 52.79% → 47.65%. With the pointer, the cue adds 5.55 percentage points here versus 0.56 at the 1207 other X你。 endings, a difference of 4.99 [4.82, 5.14]. This isolates a route within the shared closing effect in D34. The X contexts are not randomized. **Not a general closing switch:** the whole head adds just 0.19 points over all 。 and -1.83 after 了。.

**Could edits at earlier stops explain it?** The table applies each link edit at every 。 on the page. In a post-hoc check on the same seeds, I touched just that single score at the first scored 愛你。 in each of 922 eligible poems. P(`~`) fell from 46.62% to 40.23%, a drop of 6.39 [6.20, 6.58] points, positive in 99.57% of those poems. Editing earlier stops as well changed that prediction by only 0.13 points on average in absolute value.

### What the head usually does

- **Impact.** Across 122880 next-character predictions on fixed stock pages, the stock and zero-head distributions differ by 0.0943 [0.0933, 0.0953] mean total variation (TV), KL(stock ‖ cut) 0.0385 nats. All downstream computations were rerun. The top prediction changes on 11.35% of steps. Vocabulary-only TV is 0.0975. Copy mass rises from 25.39% to 26.84% when the head is cut.
- **Not a relay.** At t≥4, lag 1 gets 13.79% of attention, actually below 14.14% for position alone. Dropping its summand makes 36.07% as much TV as dropping the head, and 1.6044 times as much as dropping lag 2. Both registered relay tests fail. Yet position alone finds the winning source just 47.04% of the time. Removing the predecessor, current or position score term separately gives output TV 0.0254, 0.0340 or 0.0385.
- **Distributed history.** At t≥12, sources at least 4 positions back get 67.48% of attention. Removing those writes gives TV 0.0558 versus 0.0877 for the head, ratio 0.6361 [0.6330, 0.6394]. Using only the lag bias to weight real values leaves 0.4759 of the full error. These ratios compare interventions; they are not additive shares.

### Does the page change a word she cannot copy?

Pair the fresh poems in seed order. At equal positions t≥12, consider only non-sign characters not yet seen on **either** page. They carry 27.91% of stock probability on average. Renormalize there: the pointer can no longer supply a candidate. Score the probability of sharing a tag only with this page's older text minus sharing only with the partner's, using the 96 on/off rows, both directions. Neither and both score zero.

- Stock preference: 1.11 percentage points. **Removing L0H1 costs 0.26 [0.23, 0.30] points**, positive in 554/768 pairs. With no renormalization the cost is just 0.09 points. The narrower 50-row semantic grouping gives 0.25 [0.20, 0.30] conditional points.
- Cutting just the older writes costs 0.21 points, versus 0.03 for the same cut in L0H0. Replacing L0H1's older values with the other poem's, holding the receiving attention fixed and matching the aggregate write norm, costs 0.42 points. Scored with tags shuffled within vocabulary blocks the cost is 0.04. Paired advantage: 0.38 [0.33, 0.43] points. This control is a single fixed permutation, not a null distribution.
- **Free writing, secondary:** on the same seeds, cutting the head drops distinct bigram fraction from 0.6830 to 0.6601 and new `~` marks per poem from 3.7930 to 3.4466. The 愛你 count difference is inconclusive: stock minus cut -0.0938 [-0.1947, 0.0013].

### Atlas and checks

Each QK score is the sum of a predecessor lookup (zero at the left edge), a source-token lookup and a position bias, causally masked. The OV table maps the **source token** through value, output and unembedding before downstream processing. `all-pairs.tsv.gz` has all 147456 ordered pairs. Signed projections onto each row-centered table, with W = individual word vector, D = projected descriptor sheet and the full input RMS held fixed:

| Table | WW | WD | DW | DD |
|---|---:|---:|---:|---:|
| QK predecessor | 0.0306 | 0.1565 | 0.1319 | 0.6810 |
| QK source | 0.0356 | 0.1605 | 0.1430 | 0.6608 |
| OV | 0.0916 | 0.1928 | 0.2261 | 0.4895 |

These are geometric contributions, not fractions learned. On the actual pages the direct write accounts for 62.60% of the centered vocabulary-logit change by signed projection, using the stock final RMS denominator and splitting out its change. The rest runs through downstream residual updates and normalization. `vocab.tsv` records empirical reads and effects for 380 observed query types, marking the others missing. `README.md` gives the conventions and reproduction steps.

Stock generation used bare `~`, 80 draws at temperature 0.85. Query t=0 reads the prompt. Fixed-page probabilities are before sampler masking and temperature. Intervals are 95% percentile bootstraps, 2000 resamples of poems or disjoint poem pairs. Stock forward, incremental sampler, independent value-zero knockout, Python-set echo check and weight hashes passed (`verify.txt`, `output.txt`).

## What it means

The clearest distinction is between **choosing a source** and **carrying its value**. 愛 can matter a lot for selecting 你 while the write from 愛 itself contributes almost nothing to that ending. Across the page the head also keeps a little of the vocabulary in character, even when literal repetition is impossible. That effect passes the test, but it is small. The name describes a measurable tendency, not most of the head's output change or evidence of a sustained theme.

## Open questions

Grouping unseen candidates by their strongest sound-final row instead gives a 0.48-point knockdown effect. That grouping covers different candidates; it does not establish sound-specific use or line-end rhyme. Would the effect survive matching grammar and frequency and removing the sound contribution only from this head's old values? And does the shifted-key route generalize beyond 愛你。 to other endings with the same last character?
