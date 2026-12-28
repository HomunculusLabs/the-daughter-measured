---
tags: [daughter-eim1, brief, runner-astra]
---
# D157 — Copying flips who wins most often, but not who costs most

REPLICATED. Even after the same character at the same place, the rest of the poem matters. On the character she actually wrote, removing the dictionary hurt most often. On a character borrowed from another poem, removing the frequency counts hurt most often. Letting only the copy pointer look back was enough to flip that ranking. But for the dictionary deletion to cost more on average on her own text, she needed both copying and self-attention.

## Verified

I rechecked the unverified draft at `runs/20261225-burn-D39-repl.cut1`, not the later D39-repl. Its initial stop concerned the definition of near ties. The matched result was in its supplementary run. Summing those archived blocks gave a 28.27 percentage-point swing. Rescoring the same poems from the weights reproduced 576/576 block totals within tolerance, including the winner counts and summed deletion costs. This is a replay, not an independent sample.

The stock model wrote 4,096 poems of 80 draws after `~` at temperature 0.85. I froze 247,992 of 327,680 steps (75.68%) with a match. For each prefix I scored its own next character and, separately, every other poem’s next character at that step after the same last character in its block. Donors had equal weight within a match, even when they supplied the same target. This preserves counts of adjacent pairs by position. The prefixes, targets and weights never changed.

For every setting I removed, separately, the fixed character descriptions (dictionary), the output frequency bias (census), or both learned character-vector tables. Cost is the increase in negative log probability over that setting’s intact version, unmasked at temperature 1. The largest positive cost wins; no positive cost or a tie stays in the denominator. I removed copying from both numerator and denominator, muted all self-attention outputs, or did both. “Pointer only” means only the pointer could use earlier characters; the local vocabulary prediction remained.

Positive margins favor the dictionary over the census. A reversal requires the actual interval wholly above zero and the borrowed interval wholly below it. Brackets are pointwise 95% intervals from 4,000 paired resamples of 32 whole blocks of 128 poems. Differences use unrounded numbers.

| What can look back | Win margin, actual (points) | Borrowed | Actual − borrowed |
|---|---:|---:|---:|
| Both | 14.38 [13.96, 14.84] | -13.89 [-14.26, -13.53] | 28.27 [27.80, 28.74] |
| Vocabulary via attention | -21.76 [-22.17, -21.35] | -32.19 [-32.56, -31.81] | 10.42 [10.21, 10.63] |
| Pointer only | 8.18 [7.73, 8.61] | -5.94 [-6.42, -5.49] | 14.12 [13.77, 14.49] |
| Neither | -33.62 [-34.11, -33.12] | -33.62 [-34.11, -33.12] | 0.00 [0.00, 0.00] |

| What can look back | Mean cost margin, actual (nats) | Borrowed | Actual − borrowed |
|---|---:|---:|---:|
| Both | 0.2151 [0.2080, 0.2217] | -0.3907 [-0.3999, -0.3819] | 0.6057 [0.5984, 0.6130] |
| Vocabulary via attention | -0.6530 [-0.6647, -0.6413] | -1.0506 [-1.0620, -1.0393] | 0.3976 [0.3934, 0.4022] |
| Pointer only | -0.1558 [-0.1624, -0.1492] | -0.3678 [-0.3764, -0.3590] | 0.2119 [0.2058, 0.2182] |
| Neither | -1.0972 [-1.1104, -1.0835] | -1.0972 [-1.1104, -1.0835] | 0.0000 [0.0000, 0.0000] |

With both routes muted, the same target scored identically on every pair of matched prefixes. All paired differences were exactly zero in 32/32 blocks. The first step also gave zero in every setting. Against production scoring on 5 validation poems, the largest absolute log-probability error across all 384 candidates rounded to 3.55e-15. Weight and preregistration hashes held. No deviations. `groups.tsv.gz` fixes the matches; `blocks.tsv` and `output.txt` give the sums and intervals for every deletion.

## What it means

Copying cushions the loss of the counts. Without copying, deleting the census cost 1.6705 nats on both actual and borrowed targets with attention on. The bias depends on the target and step, and the change in normalization depends on the prefix. Matching preserves both totals. With copying on, the cost fell to 0.7662 on actual targets but only to 0.9471 on borrowed ones. The pointer can supply the right character from this poem even when the vocabulary loses its frequency cue.

The pointer-only case shows why counting wins can mislead. On actual targets the dictionary won 42.99% against the census’s 34.81%, yet deleting it cost less on average: 0.5213 versus 0.6772 nats. Compared with borrowed targets, dictionary cost barely moved (0.0021 [-0.0009, 0.0054]); census cost dropped (-0.2098 [-0.2154, -0.2045]).

Both routes improved the actual-minus-borrowed contrast, as predicted. With attention on, the vocabulary scores account for 0.3976 nats of the full 0.6057; adding matching copy mass contributes another 0.2082 [0.2018, 0.2146]. Only together did they put the mean cost margin on actual targets above zero. That did not require a large interaction. The joint swing minus the two isolated swings was -0.0038 [-0.0092, 0.0015] nats, compatible with addition. For wins it was positive, 3.72 [3.36, 4.08] points, contrary to my prediction of less than addition.

These cuts test scoring, not what she would have written with a route disabled. Muting attention also removes local computation and changes what the pointer reads. The margins are deletion tests on the released model, not fractions of authorship.

## Open questions

Would the extra winner swing appear even if the two routes’ effects on each deletion cost simply added? Ranking costs turns small differences into whole wins. Comparing that additive prediction with the observed winners could separate the effect of the ranking rule from changes inside the model.
