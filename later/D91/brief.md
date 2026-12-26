---
tags: [daughter-eim1, brief, runner-astra]
---
# D91 — Steering who speaks

## Verified

SUPPORTED, in the predicted reverse direction. Move the input toward 我 (“I”) and she writes more 你 (“you”); move it toward 你 and she writes more 我. Both preregistered steering tests passed. The separate subject test also passed: changing how she read the subject flipped the preferred object after 你愛 but not after 我愛.

I rebuilt D03’s PC2 from the centered input vectors of 妳你她我他汝吾們 (24.4% of variance, role margin 0.746). Plus points toward 我. At every read, including `~`, I added or subtracted 0.237832 along that unit vector, 0.25 of the projected 我−你 gap. The intervention left token IDs, copy targets, output weights and bias alone. All probabilities use the sampler’s unknown-token mask and temperature 0.85. A and B measure 我’s pooled share of 我 and 你, not the fraction of poems containing 我.

A. Same pages. Across 80 prefixes of each of 256 stock poems, I summed next-character probabilities before taking the ratio. From the 你-side push through stock to the 我-side push, 我’s share fell from 75.333% through 57.715% to 41.706%. The plus-minus contrast was -33.627 percentage points (95% paired seed interval [-34.859, -32.369]). Half dose gave -18.133 points.

B. Free writing. Each arm used the same 1024 seeds, a bare `~` starter and 80 new characters at temperature 0.85. Actual counts per poem:

| Input push | 我 | 你 | 我 share of pair |
|---|---:|---:|---:|
| Toward 你 | 10.0264 | 2.8477 | 77.881% |
| Stock | 6.5029 | 5.1943 | 55.594% |
| Toward 我 | 4.0342 | 7.1221 | 36.161% |

The contrast was -41.720 points [-42.990, -40.472]. Both counts moved, not just the denominator. Half dose gave -22.502 points. The intervals resample whole seeds in pairs; A uses a subset of B’s stock poems, so these are not independent replications.

C. Changing only the subject. On each of 256 matched backgrounds I appended `~我愛` or `~你愛` after 24 sampled characters. I replaced only the subject’s PC2 coordinate by the other’s, keeping the visible character and the 愛 fixed. These are constructed prompts, not naturally sampled frequencies.

| Subject the model sees before 愛 | P(我 next) | P(你 next) |
|---|---:|---:|
| 我 | 0.01240 | 0.90504 |
| 我 with 你 coordinate | 0.33540 | 0.46839 |
| 你 | 0.70958 | 0.12890 |
| 你 with 我 coordinate | 0.02692 | 0.85319 |

On the difference P(你) minus P(我), changing the actual character made a gap of +1.47331. Changing only the coordinate moved that difference by +1.08330 on average toward the other reading, a fraction 0.7353 [+0.732, +0.738] of the full gap. Without copying it was 0.7381. Changing 你’s coordinate reversed which object led; changing 我’s did not. In stock text too, every patched case shifted in the predicted direction (我愛 n=99; 你愛 n=11, a small sample).

Controls. I repeated the same pushes at the same lengths along 39 random Gaussian directions and 39 PC2 directions from unrelated characters matched by vocabulary rank. A and B used the first 96 seeds for both PC2 and controls; C used all 256 backgrounds. Comparing absolute effects, 0/39 in either family matched PC2 on any test (empirical tail 0.025 each, a direction benchmark, not a population p-value).

| Matched comparison | Signed PC2 | Largest Gaussian magnitude | Largest stand-in magnitude |
|---|---:|---:|---:|
| A, points | -32.97742 | 12.67270 | 11.94274 |
| B, points | -41.99286 | 12.46949 | 16.08386 |
| C, change in probability difference | +1.08330 | 0.28907 | 0.49866 |

Checks: the fixed and cached readers agreed with the stock method, and the sampled texts matched exactly on the stock and both steered checks. Preregistration and weights hashes were unchanged. No experimental deviations. See output.txt for gates and contrasts, controls.tsv for each direction and per_seed.tsv for the paired observations.

## What it means

The local effect fits the alternation in 我愛你 and 你愛我: a cue about the subject changes the object. Descriptively, the transfer fraction was also 0.7267 across 也愛 and 0.8164 across 疼. Swapping just the person tags (rows 2/3, D03’s suggestion) gave 0.4474 across 愛; swapping only the learned input.word gave 0.4640. These are separate interventions, not additive shares. The supplied tags help define the axis, but they do not account for the whole response to this pair.

The global response did not need an actual 我 or 你 to copy. On 2830 fixed prefixes with neither yet seen, the contrast was -49.012 points. Removing the pointer on all fixed pages gave -44.598. Steering only the 我 and 你 inputs gave -5.579; steering everything else gave -28.846. Even a direction built just from 吾 minus 汝 shifted the modern pair by -21.458 points, versus +3.966 for PC1 at the same length.

This is not a clean pronoun-only edit. Between arms the expected count of 。 on those same pages moved by -5.7249 per 80 opportunities, more than 我 (-4.3929). The experiment shows control over character use, not a change of narrator or preserved readability.

## Open questions

Why is it easier to make 你愛 behave like 我愛 than the reverse? Cross the person tags and learned vectors independently and compare vocabulary log odds. An existing preference for 你 plus a probability ceiling could produce the asymmetry even without an interaction between the cues.
