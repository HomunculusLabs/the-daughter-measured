---
tags: [daughter-eim1, brief, runner-astra]
---
# D193 — The pages most likely to repeat already favor copying

## Verified

The Daughter can look more willing to copy after giving the same answer twice, even if we never let her give the second answer. Weighting passages by how likely she was to repeat picked out ones with a higher later copy share. But the vocabulary alone picked out much the same advantage.

**Selection accounts for most, not all, of the constructed gap.** Of **+1.4382** percentage points, **+0.8645** came from which passages were likely to match and **+0.5737** from changing the answer on those passages. Selection alone approximates the gap within the registered one-point tolerance (SUPPORTED). Whether targeted copying itself produces a material selection advantage is **UNRESOLVED**.

### How to see the advantage before the draw

Stop the stock sampler when a Chinese character X appears for the second time. A is the character that followed X the first time. For example, the first retained passage had 我不 earlier and ended 又是我. We computed the exact chance of 不 next, but never sampled it. Instead we tried both 不 and an alternative, 的. After either answer we added the same bridge, 清霜照舊橋寒燈隨舟遠, then 我 again. The bridge shares no character with the prefix or either answer.

At that last 我, the share of raw probability assigned to copying from visible positions (g) was 15.7830% after 不 versus 20.3745% after 的. For every passage we averaged its two scores equally. That **same average** went into both groups: weighted by the earlier match probability in one, by its complement in the other. So any difference here is selection, not a response to the draw. The alternative B came from the vocabulary after `~X`, excluding A, X, the bridge and non-Han characters. There was no wait for a naturally sampled third hit.

| Earlier rule only | Chance of matching A | Later g, match weights | Later g, mismatch weights | Selection gap, points (95% interval) |
|---|---:|---:|---:|---:|
| Stock | 22.4965% | 18.1693% | 17.3049% | +0.8645 [+0.6633, +1.0313] |
| Vocabulary alone | 14.6212% | 18.2060% | 17.3904% | +0.8156 [+0.5559, +1.0361] |
| Same copy budget, shuffled labels | 13.2813% | 18.1217% | 17.4186% | +0.7031 [+0.4977, +0.8996] |

Match probabilities include the unknown-character mask and temperature 0.85 **after** combining contributions to each character. For the shuffle we randomly ordered each page’s slot labels and averaged the draw probabilities over every cyclic shift of that order, not over all permutations. Every label visited every slot; bids stayed fixed. The later probe always used stock weights.

We screened 7857 fresh seeds, stopped on 6144, and kept 3944 distinct prefixes in 104 groups of at least 12 with identical X and identical first gap (6 to 20 positions). The next gap was always 12. We averaged group contrasts by group size. Intervals resampled whole seeds within groups 3000 times. Permuting the future scores within groups gave one-sided p=0.00050 for the stock gap. Without grouping it was +3.4559 points. Only 12 cues had enough support; 我 and 你 supplied 1440 and 831 prefixes.

### What actually changing the answer did

On the same prefix with its original first answer, forcing AA instead of AB raised g by +0.3387 points on average. Reversing which answer came first, BB instead of BA, gave -0.3169. The sign flipped on 96.9067% of prefixes. Giving both answers equal turns left **+0.0109 [+0.0051, +0.0168]** points. That small mean hides real individual changes: the mean absolute AA versus AB difference was 1.9571 points.

The constructed comparison uses AA under match weights and AB under mismatch weights. Its gap was +1.4382 [+1.2072, +1.6238] points. Subtracting the selection gap leaves the average of the AA-minus-AB effects under the two sets of weights: **+0.5737 [+0.4826, +0.6588]**. This is not the simple unweighted mean. Both this residual and the balanced effect fit inside the one-point band; neither is zero.

## What it means

Copying substantially increased the chance of repeating (+7.8753 points over vocabulary alone). It did much less to change **which passages** a repeat would pick out. Stock selection beat shuffled labels by +0.1614 [+0.0505, +0.2574] points but beat vocabulary alone by only +0.0488 [-0.0756, +0.1919]. The stock gap itself also straddled the one-point threshold.

There is a trace of the original slot. Match weighting favored pages where the position holding A already had +4.5904 points more probability at the second X. Holding the stock match-rate denominator fixed, swapping that slot’s label with a uniformly chosen visible slot cost +0.3099 points of the selection gap. At the later probe, removing just that slot from competition and renormalizing left +0.3604 points; removing just the newer follower instead left +0.8178. Reversing the bridge halves retained +0.8331. Probing a previously absent cue instead gave -0.0118. These are diagnostics, not independent pieces to add together.

**First-answer identity matters to the interpretation.** Only 2123 prefixes supported finer matching on A. On those exact same prefixes, selection was +0.2898 points matching X and gap, and -0.0451 matching A too. The same-subset comparison is post hoc and descriptive. The narrower sample already had a smaller gap; it cannot settle what happens for rare answers.

This tests a fixed bridge and one proposed Han alternative per page, not the full range of natural mismatches or continuations. D76’s predictive rule assigned +6.7995 points to one versus two distinct followers before clipping. This experiment does not decompose that coefficient. Like D124, it distinguishes predicting agreement from making agreement happen.

Reproduction: run `analyze.py`, then `conditioning.py` for the labeled same-subset check. `PREREG.md` records a missing NumPy import fixed before model load; `POSTHOC.md` records the extra comparison. Gate reconstruction matched stock within 1.887e-15. Weight and registration hashes were unchanged during the successful run. Per-prefix probabilities and probe scores are in `trace.tsv`.

## Open questions

Does the first answer itself make both an early repeat and a high later copy share more likely, or does it mark the surrounding language? Exchange first answers between otherwise matched histories, then test both histories with the same later answers, neither of them a match.
