---
tags: [daughter-eim1, brief, runner-astra]
---
# D175 — What a number changes in 一輪月

## Verified

The number’s dictionary mark helps distinguish 輪月 from mismatched pairs. Most of the gain comes from what the model predicts after other counters, where 月 loses ground. Removing the unit mark from 月 barely dents the effect. And the familiar 一輪月 (“a round moon”) is a poor example of the gain: it comes mainly from 三 and 四.

I gave the model 160 fresh poem openings. On each I supplied a numeral (一兩三四), then a counter such as 輪, and asked how it would score the next character. I switched the quantity mark (input row 58) on the numeral and the unit mark (output row 59) on 月 independently. The counter itself never changed within a comparison. “Off” means the average unmarked value. Scoring used temperature 0.85, no copying and no unknown character. The openings themselves came from the stock sampler.

**The swap result replicated.** For example, compare 輪月 plus 朵花 with 輪花 plus 朵月. The margin is the sum of the keyed log probabilities minus the sum for the exchanged endings, in nats. I repeated this for 輪月 against 個人 朵花 盞燈 滴淚 片葉 句話 杯酒 雙手. This tests relative fit, not whether the model would choose the counter or write the phrase on its own.

Restoring 58 improved 8/8 of these margins on average over numerals and openings. The mean gain was +0.592220 [ +0.564518, +0.619773 ], versus +0.603443 on the original D106 openings. Across the entire key the change in the average correct-vs-other noun gap was only +0.006656 [ -0.000582, +0.014067 ]. On the 125 fresh openings without 月, 輪 or 人, the 輪月 gain was +0.603037.

| Output mark on 月 | Margin with 58 off | Margin with 58 on | Gain |
|---|---:|---:|---:|
| Intact | +4.430582 | +5.022801 | +0.592220 |
| Off | +4.200710 | +4.744133 | +0.543424 |

Only +0.048796 [ +0.045433, +0.052272 ] of the gain required both marks, a fraction of 0.082395. A majority explanation by 月’s unit mark is **refuted**. This difference is small because the marks interact both after 輪 (+0.062609) and after other counters (+0.013813 on average). Any bonus identical across counters cancels in a swap.

**Where the gain comes from.** These are signed contributions to the margin, using changes in log probability. The exchanged endings enter with a minus sign.

| What changed when 58 returned | Contribution |
|---|---:|
| 月 more likely on the log scale after 輪 | +0.261368 |
| Rival nouns also more likely on average after 輪 | -0.115220 |
| 月 less likely on average after the other counters | +0.313101 |
| Those counters’ own nouns more likely on average | +0.132971 |

The 輪月 cell alone accounts for 0.441336 of the gain on this scale. After subtracting the rise in competitors, the net advantage at 輪 is +0.146148; the other counters supply +0.446072. That split holds even before probability normalization, unlike the single-cell share. The rival nouns nearly cancel across the two sides (+0.017751 net). The mean probability of 月 after 輪 went from 0.186579 to 0.195193, a change of +0.008614 [ -0.000047, +0.017666 ]. The clear log-margin gain is not a clear increase in that arithmetic mean.

**Is this a general invitation to write another unit?** Not at the registered bar. I paired 月人年時歲日天夜 with 花君兒歌字青衣梨, unmarked alternatives roughly matched by frequency and kind. After counters other than 輪, restoring 58 raised average paired log odds by +0.031843. Just 5/8 counters and 4/8 targets had positive means. The part lost when each target’s own output 59 was muted was +0.018493 [ +0.013892, +0.022967 ]. Both effects fell short of 0.10. Alternative matches based on frequency, tag count and vector length raised the first estimate to +0.120996, but the interaction is independent of the foil. Even replacing the counters with unrelated characters gave a larger mean interaction (+0.046224 versus +0.025752 across all counters).

**A preference specific to 輪 relative to other counters survived.** I compared 月 to the same marked alternatives 人年時歲日天夜 everywhere. Restoring 58 favored 月 over their average by only +0.057154 at 輪, but disfavored it at every other counter. The difference between 輪 and the others was +0.404158 [ +0.386477, +0.421801 ]. 月 beat 7/7 alternatives on this contrast, including 人 by +0.794475 and 年 by +0.189348. With each candidate’s own 59 removed from its score, the difference was still +0.423054. Against the unmarked panel it was +0.436616 with the normal readout.

The swap gain by numeral was 一 -0.002977, 兩 +0.068768, 三 +1.358521, 四 +0.944567. The unedited nonnumeric starters 春秋冬夏風雨雪夢 already gave a positive margin (+3.235156). Adding only the numerals’ mean quantity mark to those starters raised it by +0.611127. The effect transfers without changing them into numerals.

Checks: D106’s original gains reproduced (+0.014056 and +0.603443). The largest probability discrepancy in 360 reference checks was 6.10623e-16. The weight and registration hashes held. Intervals are central 95% from 3000 paired resamples of whole openings within length groups, not independent trials on words. Before loading the model I corrected a synthetic check’s expected value: deleting the mark on 月 leaves it on 人. The registration records the correction; no decision rule changed.

## What it means

Even with no starter inserted before the counter, the mean 輪月 swap margin was +4.125979. The quantity mark sharpens an existing preference. There is a small shared unit signal, but it cannot explain most of this contrast. Nor is this proof of a stored phrase or that the model distinguishes “moon” from “month.” In particular, it would be misleading to say that adding the quantity mark reliably boosts 一輪月.

## Open questions

Why do 三 and 四 account for so much of the gain? And is 輪 favoring a broader set of light-related characters? Across the whole Han vocabulary, 亮 led the 輪-minus-other-counters contrast at +0.774292, ahead of 月 at +0.574468. That ranking is a lead, not a test of a light category.
