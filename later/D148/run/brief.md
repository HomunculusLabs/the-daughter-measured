---
tags: [daughter-eim1, brief, runner-astra]
brief_id: D148
date: 2026-12-27
run: 20261227-burn-D148
---
# D148 — What the card misses in 告訴 (“tell”)

## Verified

**Yes for 告訴, not as often as predicted elsewhere.** When the model imitates 告, it too seldom follows it with 訴. When it imitates 訴, it too seldom puts it after 告. That same link accounts for **91.26% of the reading error and 79.89% of the placement error**. The characters’ own vectors also help each other. But only 7/34 other words lost most of both sides to a single link. Preregistered verdict: **PARTIALLY SUPPORTED, 2/3**.

### What counts as a missing link?

Each character has a supplied description, or “card”, and its own vectors for reading and writing. Following D97, I copied one character’s full card at a time onto 貓 (“cat”), which has a training count of 0. 貓 kept its own vectors and frequency bias. The error is how different this imitation remains from the real character, not a mistake against a human answer key.

- **Read 告.** On 2,297 fresh prefixes containing neither 告 nor 貓, append the real 告 or its imitation. Excluding those two symbols as next choices, the mean chance of 訴 was 53.71% vs 3.25%. Asking only “訴 or not?” retained 1.4160 of 1.5516 nats of error: 91.26% [90.96, 91.54].
- **Place 訴.** Across 979,187 places before either 訴 or 貓 had appeared, normalize each candidate’s probabilities over places. Of the real 訴’s mass, 51.45% fell just after 告, versus 0.44% for the imitation. Only 84 places ended in 告. Grouping places by that fact alone retained 2.1047 of 2.6346 nats: 79.89% [75.79, 82.80]. This is **where**, not how often, it would write the character.

Both tests measure KL divergence from the stock distribution to the imitation. The binary comparison is an exact part of that divergence; the remainder distinguishes outcomes within the groups. Reading averages over inserted cues; placement weights natural places. Their nats do not add. The joint score takes the smaller share, or zero if the imitation doesn’t undershoot on both sides. For 告訴 even its lower interval limit clears half.

### Did it generalize?

I selected conventional two-character words from a frozen list using 4000 separate discovery poems, not the errors. Each got a different syntactic neighbor pair of similar bigram frequency, such as 名字 vs 的名. 告訴 was set aside. Tests used 12,288 new stock poems, each a bare `~` plus 80 draws at temperature 0.85, copying on and ＊ blocked. Intervals are 95% ranges from 2,000 paired resamples of 96 poem blocks; they describe new seeds for this fixed list, not new words.

- The average joint score was **27.76% vs 2.76%** for the matched pairs, a gap of 25.00 percentage points [24.78, 25.21]. Reassigning the same right characters to different left ones almost erased it (mean fraction 0.000004). That second control preserves the character inventory, not bigram frequency.
- Each side separately had a majority miss for 13/34 words. Only **名字, 聽見, 知道, 記得, 時候, 人間, 喜歡** passed on both sides, versus 0/34 matched pairs. The registered minimum was 12 words. The mean contrasts passed; the breadth prediction failed. Post hoc, those seven frequent types accounted for 26,155/39,616 observed panel occurrences (66.02%). That is a count of occurrences of those types, not a new pass criterion.
- Bigram counts matched within a factor of 1.1880 in discovery, but only 4 of 34 matches also put both individual character counts within a factor of 2. Their joint-score gap was smaller, 10.35 points. These are word and syntax lists, not verified parses. The original case match 只要 can itself be a word. A supplement specified after seeing the matches but before inspecting fresh outcomes found a joint score of 0.60% for the alternative 念君 (“think of you”), and 26.83% vs 2.61% across the stricter syntax subset of 11 matches.

### Do the two vectors work together?

In a separate test I kept the real IDs, cards and biases fixed. On the 74 natural first 告 positions with no earlier 訴 or 貓, I replaced just 告’s input vector and 訴’s output vector by 貓’s corresponding vectors, then restored them separately and together. I did not select for 訴 actually coming next.

| Own vectors restored | Mean chance of 訴 next |
|---|---:|
| Neither | 0.0237% |
| 告 input only | 0.3716% |
| 訴 output only | 4.4869% |
| Both (stock) | 58.7164% |

The separate gains in mean log odds were +2.8218 and +4.8443 nats. Restoring both gained +8.8890, **an extra +1.2229** [1.1451, 1.3052]. This compares effects within each prefix, not logits of the displayed averages. The interaction stayed positive with zero vectors as the alternative baseline (+1.2942).

Across words the mean interaction was +0.5427 nats vs +0.1527 for matched syntax, a difference of 0.3900 [0.3873, 0.3926]. It was positive for 34/34 words **and 27/34 controls**. The size, not merely the sign, distinguishes the groups. On the four closer character-frequency matches the difference was 0.5269 nats.

Checks: reproduced D97’s original 告 and 訴 residuals, matched stock generation on 6/6 fresh and 3/3 discovery seeds, and checked the fast edits against full in-memory models. A separate dense calculation reproduced the case. The stock tensors, bias, projections and weight file matched after the run. No training. `selection.tsv` and `edges.tsv` give every match and result. Reproduction order under the campaign wrapper: `analyze.py`, `sensitivity.py`, `presentation.py`; the latter two append to `output.txt`.

## What it means

A pair can depend strongly on both vectors without dominating both characters’ jobs. Take **女兒 (“daughter”)**. The transition to 兒 explains 97.17% of the error after 女, but just 3.07% of the error in placing 兒. Yet restoring the two vectors gives an extra +1.4694 nats. 女 strongly calls for 兒; 兒 has plenty of other places to go.

Because 訴 was unavailable to copy in the patch test, the extra log odds measure how well the change in the final state from restoring 告 lines up with the change in 訴’s readout. This tests the released vectors in their network. It does not locate a dedicated compound entry, isolate the contribution of the layers, or establish a unique split between cards and learned vectors. The model wrote the test poems itself.

## Open questions

- Is the extra support for a pair already present before the attention and feed-forward layers, or do the layers build it?
- For 女兒, do affectionate names such as 月兒 and 花兒 account for the placement error left over on 兒, or does it spread across unrelated contexts?
