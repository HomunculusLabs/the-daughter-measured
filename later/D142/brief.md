---
tags: [daughter-eim1, brief, runner-astra]
---
# D142 — Does changing the line breaks amplify the old voice?

## Verified

REFUTED at the registered 20% threshold. Giving the old and modern writers exactly the same punctuation and breaks did not measurably narrow their vocabulary gap. The layout itself did matter: under the same rewriting rules, an old layout nudged either writer toward older diction. But even asking each writer to refill its own layout changed the gap.

The test measures marker use, not poetic quality. I compared the ratio of old markers (何亦未之與此若猶而兮於者) to modern ones (那呢啊就沒吧個很啦哪怎嘛) under old steering versus modern steering. A large multiplier can come from both more old words and fewer modern ones. In free writing the old setting gave 35.119 old and 1.498 modern markers per 1000 draws in expectation; the modern setting gave 1.064 and 16.970.

I recovered D92’s 16.847× contrast on identical stock prefixes and 445.245× from its archived poems. For the new test, I shifted the input vector along the leading direction (PC1) of the centered pronouns 妳你她我他汝吾們: -0.20 for old (O), +0.20 for modern (M), no shift for stock (B). I changed what the model reads, not its output scores. Each setting got 1024 paired runs of 64 draws from `~` at temperature 0.85. With all inputs shifted, new `~` marks averaged 4.603 under O and 1.434 under M.

For replay, each run supplied layouts from all-site O, stock B and all-site M. Every writer got each layout. Every punctuation mark, space, newline and stanza mark was compulsory at its original position. At other positions the model drew a fresh Han character from its own probabilities restricted to Han. There were 0/1638400 layout mismatches. Reusing the original word randomness instead reproduced 28/28 same-writer checks. A separate check against ordinary model predictions reproduced 55296 sampled slots without a mismatch. Weight SHA256 unchanged.

Old:modern contrast, using summed next-draw probabilities along each path. The matched column is the geometric mean of the three within-layout contrasts.

| Inputs shifted | Same stock prefixes | Free | Both on O layout | Both on B | Both on M | Matched |
|---|---:|---:|---:|---:|---:|---:|
| Signs only, including starter | 2.101× | 7.250× | 7.552× | 6.261× | 5.318× | 6.312× |
| Han only | 9.865× | 96.080× | 54.174× | 83.370× | 100.955× | 76.968× |
| All sites | 18.711× | 373.844× | 342.691× | 423.332× | 477.735× | 410.762× |

All-site results, in natural log units so differences add. Intervals are paired 95% bootstraps of whole runs, 3000 resamples.

- Free minus fixed was +2.9947 [+2.8267, +3.1512]. Free minus matched was -0.0942 [-0.2762, +0.0848], consistent with no attenuation. Actual sampled counts with D92’s +0.5 correction also gave no clear reduction: 292.416× free versus 486.064× matched. Excluding the old markers with dictionary tag 85 gave 158.700× versus 166.778× by probability.
- Hold the writer fixed and switch from M to O layout: +0.1876 for the old writer, +0.5198 for the modern writer. Their mean was +0.3537 [+0.2354, +0.4703], or 1.424×. Relative to the free-minus-fixed excess this was 11.8098% [7.8975%, 15.7823%], below the 20% bar. The noisier sampled-count estimate was 1.301× [0.993, 1.722]. The unsteered writer also shifted, by 2.075× [1.579, 2.657] by probability.
- With fresh words on each writer’s own layout, the contrast was 576.291×. Free minus that replay was -0.4328 [-0.6506, -0.2160]. This offset the positive layout effect; including stock layouts in the average contributed a further -0.0151. Even B on B raised modern marker mass by +2.2775 per 1000 relative to free B.

Controls. I adjusted 19 random directions separately by sign and input group to match PC1’s mean change in next-token probabilities (total variation from stock). On 96 fresh pages, 11/114 settings missed the 5% tolerance after calibration on 32 archived pages. All were retained. None reached PC1’s absolute all-site free or matched-layout contrast, but 6/19 reached its absolute attenuation and 1/19 its donor effect on this smaller panel. The registered specificity check did not pass.

Post hoc, matching directly on those 96 pages put 114/114 settings within 0.1% of target. The corresponding counts were 0/19 free, 0/19 matched, 7/19 attenuation and 1/19 donor effect. That is a sensitivity check, not a fresh test. PC1 stood out for moving the vocabulary, much less for the effect of matching layouts.

Sense. Two isolated Astra sessions rated 672 shuffled, label-hidden openings from disjoint runs, through at most the first 3 closed clauses. The primary test was a recoverable gist, even if awkward. Stock beat scrambled stock 96/96 to 35/96, passing calibration. In O, B, M order:

| Setting | Gist or better | Fully intelligible |
|---|---|---|
| Free | 81/96, 96/96, 90/96 | 24/96, 32/96, 29/96 |
| Refill B layout | 74/96, 83/96, 86/96 | 9/96, 12/96, 17/96 |

For gist, even stock lost ground refilling its own layout (-0.1354 [-0.2083, -0.0729]). Against free B, the differences were -0.1562 [-0.2188, -0.1039] for free O and -0.0625 [-0.1146, -0.0208] for free M. Only M cleared the -0.15 margin versus stock in both settings and versus its own free writing. Intervals resample blocks within reader. These are same-engine judgments on short openings, not human or whole-poem judgments; style may reveal the setting.

## What it means

She does not need different line lengths to sustain different diction. Moving only the signs still changes which words come next, even when she cannot move a single sign. Moving only Han has a much larger effect and does show a small reduction under matching (+0.2218 [+0.0695, +0.3753] log units). The parts do not add: all minus Han minus signs in free writing was -0.6224 [-0.8310, -0.4182].

The key caveat is that forcing the next slot is not sampling a whole poem conditional on its future layout. A line can now have to continue after the words would naturally have ended it. Matching is a test of what survives that constraint, not a clean estimate of how much natural steering runs through line breaks alone. It also changes punctuation and spacing together.

## Open questions

When a fixed layout requires another word where she would prefer to stop, does she fill the gap with particles such as 呢 or 吧? That could help explain why even unsteered replay adds modern markers and loses sense. The present comparison does not identify those slots.
