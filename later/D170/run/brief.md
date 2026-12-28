---
tags: [daughter-eim1, brief, runner-astra]
---
# D170 — The character before `~` brings the marks back together

## Verified

PARTIALLY SUPPORTED, 1/2. When the model reads a stanza mark in the middle of a poem, its final states usually point much the same way. Borrowing another poem’s history breaks that agreement. Borrowing a history that ends on the right character brings most of it back. Changing just that character also works for agreement, but pushes the spread of the whole page past the natural-row repair.

I generated 6144 fresh poems from `~` at temperature 0.85. Each of 48 blocks had 32 target poems and separate pools of 32 position-only donors and 64 predecessor-match donors. I kept the current character at its exact position, after an intact borrowed prefix, without accumulating edits. The opening prompts stayed in the histories but were excluded from every measurement. Each block contributed 2560 final states, positions 1..80.

Both comparisons used the same 5294/5639 internal marks (93.882%) with a distinct matched donor available at that position. Matching favored the usual transition: 。 preceded 94.125% of eligible marks versus 88.420% overall. With an intact match, earlier text still differed for 5271/5294. For the edit I took the position-only prefix and restored just its last character, rerunning the model. It already matched in 840 cases; 4454 changed.

**What came back.** Agreement is the mean squared cosine between distinct mark states after subtracting the entire cloud’s mean. Participation ratio (PR) measures how evenly variation spreads across directions; higher means more spread. I re-centered every cloud separately. After the position-only swap of all rows, each comparison changed only the eligible marks. The full repair put their natural states back, leaving every other row on its borrowed history.

| History at eligible marks | Agreement | Whole-cloud PR |
|---|---:|---:|
| Original poem, all rows natural | 0.8083495 | 16.955978 |
| Position only | 0.5410702 | 17.861910 |
| Intact prefix matching predecessor | 0.7875763 | 17.727544 |
| Last character restored by hand | 0.7522803 | 17.671824 |
| Full repair of eligible marks | 0.8088325 | 17.717245 |

Position alone cost 0.2672793 in agreement. PR rose 5.356854% relative to natural; the full repair closed 15.9778% of that rise. Below, agreement recovery measures the lost agreement regained. Patch recovery measures how much of the PR drop from position-only to full repair the intervention already achieved. I scaled PR changes by each block’s natural PR, then took ratios of block means. Brackets are marginal 95% intervals from 10000 paired whole-block bootstrap draws.

| Intervention | Agreement recovery, % | Patch recovery, % |
|---|---:|---:|
| Intact match | 92.228 [90.227, 94.261] | 92.937 [89.765, 96.038] |
| Last-character edit | 79.022 [77.468, 80.553] | 131.327 [125.913, 137.177] |
| Other donor pool, no matching | -1.242 [-3.716, 1.177] | -7.764 [-12.841, -2.916] |
| Edit using that random predecessor | 3.171 [1.588, 4.789] | 7.227 [2.742, 11.572] |

The registered range was 75% to 125% for both active intervals, with sham upper limits below 50%. Agreement passed. The edit’s entire PR interval exceeded the ceiling: putting back the true mark states after the edit would *raise* PR. Measuring the loss against agreement in the full repair rather than the all-natural cloud gave 92.062% and 78.880% recovery. Counting all internal marks, even the unmatched ones, their endpoints accounted for 13.7163% of the inverse-PR change and restoring them closed 16.2490% of the PR gap. The former splits mixed pairs evenly; it is not a patch effect.

**Position controls.** I trimmed each comparison separately to the same number of eligible occurrences at every position in each block. The last column is the signed PR drop on restoring the control token versus its paired `~` subset, as a percent of natural PR. A negative value means restoration widened the spread.

| Control | Matched per side | Control agreement recovered, intact / edit | PR drop, control / `~` |
|---|---:|---:|---:|
| Line break | 1440 | 93.533% / 78.488% | 0.039871 / 0.167578 |
| 我 | 3635 | 94.099% / 94.252% | 0.006036 / 0.507849 |
| 的 | 2051 | 93.729% / 98.139% | 0.053310 / 0.249706 |
| 。 | 4443 | 18.855% / 31.704% | -0.218458 / 0.682181 |

The line-break comparison is particularly close: its paired marks recovered 94.331% / 80.677% agreement. But the marks’ PR drop exceeded the line breaks’ by 0.127707 [0.096222, 0.158947] percentage points. The PR effect for 我 was too close to zero for a stable recovery fraction.

The cached sampler matched 9 stock replays and stock probabilities over 491520 steps. Endpoint checks included 520 literal hybrid prefixes. Numerical gates passed; weights and preregistration hashes were unchanged. No deviations from the registered tests. Pairings and block scores are in pairs.tsv.gz and blocks.tsv.

## What it means

The preceding character largely restores a common direction, not the exact state of each mark. Measured against each occurrence’s own original direction, the intact match removed only 56.535% of the cosine distance and the edit 50.271%. Nor is the shared direction unique to stanza marks: line breaks behaved much the same way.

**Why the overshoot?** A post hoc accounting on the same pages split the extra PR drop of 0.2681335 percentage points by which rows occurred in each pair. Pairs inside the mark panel opposed it (-0.1643141). Mixed pairs supplied 0.3533548; pairs entirely outside supplied 0.0790928 because re-centering and total energy changed. The marks could agree less with one another yet concentrate the page more.

The splice often put a full stop immediately after another separator. Of 4164 inserted stops, 1440 followed punctuation, a stanza mark, newline or space, versus 18 for the corresponding natural stops. Averaging over both orders of replacing the repaired rows with edited rows, that group contributed 0.3572035 points of extra narrowing and all other eligible rows offset it by -0.0890699. This split was not randomized. It flags an unnatural join, not proof that the separator caused the overshoot or that the model requires a particular length of history. See POSTHOC.md, explain.py and extra.tsv. Nothing here measures writing quality.

## Open questions

If the earlier text stays fixed and only the character just before `。~` varies between a separator and an ordinary character, does that reproduce the extra narrowing? Does it do the same before a line break?
