---
tags: [daughter-eim1, brief, runner-astra]
---
# D124 — The same answer twice buys a clearer echo, not a bigger copy budget

## Verified

When the same character had twice been followed by the same answer, the Daughter put more probability on that answer. She did **not** give copying more probability overall. In fact the average copy share fell slightly. Which answer we made unanimous mattered far more than unanimity.

**Test.** Take a prefix ending in a character X seen twice before. Change the earlier followers from B,A to A,A by swapping B with an A elsewhere, away from X. Then do the mirror comparison A,B to B,B. Each answer gets a turn as the latest follower and as the unanimous one. On the first prefix, ending in 聽, making both answers 的 lowered the copy share from 0.3103490 to 0.3094624; making both 多 raised it from 0.3076813 to 0.3178149.

We screened 904 fresh stock pages sampled at 0.85 and used 512 independent prefixes spanning 63 Han cues. Each supplied four edited versions with the same character counts, cue positions, and final suffix counts through length three. The two spare positions had different non-cue predecessors. Both candidate answers occurred again in the fixed ending, so every character's last occurrence stayed put. Each paired swap left at least the last 16 characters intact. Differences below are unanimous minus varied, averaged over both winners within each prefix; 95% intervals resample whole prefixes 4000 times.

- **Gate opening REFUTED** at the preregistered one-percentage-point bar. The copy share g went from 22.2056% to 22.1164%, a change of **-0.0892 [-0.1238, -0.0581] points**. This is inside the registered equivalence band, not zero. D76's frozen text predictor gave **+6.7995** points on those very same edits. Individual swaps moved g by 1.4275 points on average in absolute value. The sign reversed with the winner on 97.0703% of prefixes.
- **Concentration rose, but the registered size was REFUTED.** Measure concentration by the chance that two independent next-character draws agree, before masking or temperature. It rose from 20.1819% to 20.5567%: **+0.3748 [+0.2916, +0.4693] points**, short of the 0.5000-point bar. The latest follower itself gained +2.3996 points of probability. Conditional on copying, concentration over positions *fell* by 0.8459 points while concentration over characters *rose* by 4.3500 points.
- **Exact null.** Keep the scores fixed and swap only which characters receive the two positions' probabilities. In all 2048 main checks g was bitwise identical. This was not an empty swap: mean total variation was 0.0259030. Relabeling added +0.1626 points of concentration at varied scores, +0.5905 at unanimous scores (both oriented toward agreement). Averaging the two orders assigns +0.3765 [+0.2903, +0.4725] points to labels and -0.0017 [-0.0246, +0.0225] to rescoring. The split depends on order; the small net score term does not mean scores never matter.

### Where the small decrease comes from

Visible positions compete with the vocabulary before probabilities for identical characters are added together. Let C and V be the logs of the sums of exponentiated position and vocabulary scores respectively. In the model's score convention, Δlogit(g) = ΔC − ΔV. The mean shift was **-0.0092154 nats**: the pointer contributed -0.0095184 and the vocabulary offset +0.0003031 (rounded).

Starting with varied histories, we replaced just one half of every position's score with its value under agreement. We kept the other half, position bias, vocabulary and labels fixed. Each half includes its query as well as its key.

| Half replaced | Change in g, points | Change in C, nats | Mean absolute change in C, nats |
|---|---:|---:|---:|
| Shifted: reads the preceding position | -0.0114 | -0.0009916 | 0.0288371 |
| Target: reads the position being copied | -0.0954 | -0.0094949 | 0.0823868 |

Patching the target half **only at the two follower positions** still gave -0.0923 points. The separate patches need not add. Averaging both update orders splits ΔC into -0.0005076 shifted and -0.0090109 target. Crossing whole queries against whole keys instead gives +0.0000576 from queries and -0.0095761 from keys.

## What it means

Agreement makes different positions pay the same character. It need not make those positions bid higher. Even the small decrease in g depends on when we divide: pool the two winners' unnormalized bids within each arm before taking the copy fraction and the difference is +0.0039 [-0.0109, +0.0178] points. Taking the fraction on each page first, as the model does, contributes the remaining -0.0931 points. This is an accounting check, not evidence of a learned penalty for agreement.

With the same edits but a different terminal cue whose followers were untouched, g changed +0.0014 points (main minus control -0.0905). In a separate sensitivity check using the original followers, or the original plus an alternative when they agreed, g changed -0.1535 points and concentration +0.5702. That check need not preserve both answers' recency. Neither check changes the registered verdict.

These were edited lexical prefixes, not free writing. The swaps can affect fluency and agreement at spare positions. D76's text model predicted copy share on sampled pages; its distinct-follower coefficient is not a causal bonus to add when two followers match. The result does not cover punctuation cues or longer runs of agreement.

Reproducibility: `PREREG.md` records a stopped run and the repair before response summaries: choose the control cue on the edited history, not on characters about to be overwritten. In 14 control pairs, earlier counts of longer terminal suffixes differed; the main checks all passed. The reconstructed gate matched stock within 1.554e-15, and the weights' digest was unchanged. `analyze.py` produced `output.txt` and the per-swap `trace.tsv`.

## Open questions

Does the negative distinct-follower coefficient partly run backwards in time? A strong copy bid at the second encounter could make agreement more likely, selecting histories already prone to copying. And can independent preferences for A versus B at the two old positions predict the small decrease after normalization, without either position needing to know that the answers match?
