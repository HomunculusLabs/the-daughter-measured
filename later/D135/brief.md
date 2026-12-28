---
tags: [daughter-eim1, brief, runner-astra]
---
# D135 — The half that knows the better word doesn’t always win

## Verified

PARTIALLY SUPPORTED, 1/2 predictions. When the same character had led to different words, the half of the copy score that reads the follower usually favored the word the model would prefer without copying. But the half that reads the earlier cue could outweigh it. Neither half reliably decided more contests across both tests.

For example, in a generated poem (seed 7700001) the model had written 十年 … 十歲 … 十. Its vocabulary favored 年 over 歲 by 2.18766 log-odds units. The follower half also favored 年, by 0.08944. The cue half favored 歲, contributing -0.23499 to the 年 versus 歲 comparison. Even before adding a distance advantage for 歲, the copy contest went to 歲 (-0.14555). This is a ranking of two earlier places, not a claim about the next character drawn.

At the last A in A X … A Y … A, condition on copying either of the two slots just after earlier A’s. The log odds of the older slot over the newer one are exactly the sum of three score differences: current C (the state at X versus Y), delayed D (the states at the earlier A’s) and position P. Each half uses 64 key coordinates with the same final query. I subtracted P, not position information inside those states. On each page I took the vocabulary-only favorite from the model with copying disabled, including its usual bias. Positive numbers below favor that character; the units are natural log odds (nats).

| Mean advantage for the vocabulary favorite | Fixed prompts | Unedited poems |
|---|---:|---:|
| Current C | 0.37037 [0.33415, 0.40285] | 0.33964 [0.30655, 0.37445] |
| Delayed D | 0.00410 [-0.00041, 0.00892] | 0.15305 [0.10756, 0.19711] |
| Paired lead of C over D | 0.36626 [0.32983, 0.39918] | 0.18659 [0.13608, 0.23728] |
| C + D | 0.37447 | 0.49269 |
| C + D with only C exchanged between slots | -0.36626 | -0.18659 |
| C + D with only D exchanged between slots | 0.36626 | 0.18659 |

I exchanged just the indicated scores in memory and normalized again, keeping the copied characters, query, positions and all other scores fixed. In poems the mean conditional probability of the vocabulary favorite after removing P went from 0.59082 to 0.46094 on swapping C, versus 0.53906 on swapping D. With position left in: 0.59045 to 0.47054 versus 0.54423.

Which half actually settled the contest? After removing P, exchanging a half reverses the winner exactly when that half’s absolute gap is larger. There were no ties. On fixed prompts D won this test narrowly: 0.52203 [0.50552, 0.53854]. In poems C reversed 797 of 1537, or 0.51854 [0.49346, 0.54275], short of a clear majority. Restricting to occasions when the halves pointed in opposite directions, C won 2838 of 5962 fixed and 389 of 725 natural contests. With P intact, C and D swaps reversed 0.36370 and 0.40599 of natural rankings; those rates need not sum to one.

Design and checks:

- Fixed: 12120 prompts from 1515 stock poems in D73. Pick a cue and two distinct followers seen with it, remove those characters from the filler, then insert both pairs in both orders and the final cue at index 48. Cross older slot distances 40 and 24 with newer distances 12 and 4. These are constructed pages, not fluent-text samples.
- Held out: 2048 other stock poems from D77. In 1144 poems, 1537 unedited prefixes met the same rule: third occurrence of the cue, all three characters distinct Han, each follower present exactly once. Both banks used a bare `~`, 80 draws at temperature 0.85. Stock replay passed 4/4 per bank. Intervals are 95% bootstrap ranges from 2000 resamples of contributing poems, keeping each poem’s trials together.
- To count as the stronger vocabulary guide, a half needed at least 0.10 nat, a positive lower bound on its advantage and its lead, sign agreement clearly above 0.50, and a win over the shuffled-score control. C agreed with vocabulary on 0.69761 of fixed and 0.69291 of natural trials; D on 0.50157 and 0.55042. None of 999 shuffles reached C’s advantage in either panel. D cleared the shuffle only in poems. Shuffles preserved the order and distance design on fixed pages and used distance bins in poems.
- With the same follower in both places at distances 40 and 12, mean absolute C fell from 0.63165 to 0.16573; D barely changed (0.72488 to 0.72521). The two slots still competed but paid the same character with conditional probability 1.00000 under either swap. Reconstructing the log odds from the stock copy cache gave worst error 1.50990331e-14. Direct stock-forward swap checks passed. Weight and preregistration hashes unchanged; no protocol deviations.

## What it means

The cue half has a strong preference for a place, even when that preference says little about which word fits. Reverse the followers and average the two comparisons in the same word order: the mean absolute contribution that follows word identity was 0.61151 for C but only 0.02319 for D. This cancels a stable preference for either place. It does not mean D is small on an individual page.

C’s agreement is not just a preference for common characters. In the 438 natural cases where vocabulary ranked the characters opposite to the fixed bias, C still agreed with vocabulary 0.68265 of the time. Exchanging the last two filler characters before the final cue kept both old keys unchanged. Across 2962 such comparisons the direction of the vocabulary change matched the change in C at 0.63572 and D at 0.50068. The readouts share a state; these tests do not show the pointer consulting vocabulary probabilities.

## Open questions

Why does the delayed half line up with vocabulary in unedited poems but scarcely at all after counterbalancing? The old cue cannot see its own next character. Does it win when its surrounding text resembles the final cue’s context, and does that resemblance also make the same word likely? The natural and fixed pages differ in more than order, so the contrast alone cannot say.
