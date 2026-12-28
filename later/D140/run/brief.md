---
tags: [daughter-eim1, brief, runner-astra]
---
# D140 — Two Moons: what comes back with 歸來?

## Verified

The ending does cue the next opening. It does not explain most of the model’s preference for Hooke’s winter verse. Break the echo in the text and the original line order still wins. Give the model newly written couplets and the echo helps there too.

**The lyric: majority explanation REFUTED.** In the winter section of Hooke and Averroes’s Two Moons (D65, U160b), a line ends 歸來 (“return”) and the next begins 歸來. I fixed the first and last lines and tried every order of the internal lines. Each order preserves every adjacent character pair, including across the line breaks. The original ranked 1/120 overall, 1/24 among orders keeping the join, and beat all 96 orders separating it. D90 selected this winner; those ranks are descriptions, not fresh evidence of training.

I scored the actual next character after each prefix, starting at `~`. The 5 unknowns entered as ＊; only the 35 known Chinese characters scored. Gains below are sums of log probabilities in nats, higher is better. The original beat the all-order mean by +3.69565, or +0.10559 per character, reproducing D90. That win splits into:

- +1.81928 from comparing the joined mean with the all-order mean (49.23%). This includes everything else that changes when that line goes last among the movable lines. Only +0.96282 (26.05% of the win) lands on the reopening 歸來 itself. Neither share reaches the registered half.
- +1.87638 still favoring the original over the joined mean. First appearances contribute +1.79460 of that. For example, the line beginning 霜雪 contributes +0.64460, the entire final line just +0.02947.

Against the all-order mean, the original gained +2.53164 on 32 first appearances (68.50%) and +1.16402 on 3 repeats (月, 歸, 來). With direct copying switched off and the same text supplied, the gains were +2.75270 and +0.83894. Even omitting the reopening pair from the score leaves the original 1/120 in both settings. Replacing either end of the join, but not both, with each of 12 other pairs also left the original order first in 24/24 variants in both settings.

**The local effect is mostly starting the word, not finishing it.** Compare joined directly to separated orders now, not to the pooled mean. The average probability of 歸 rose from 0.5596% to 1.5104%; given 歸, 來 rose from 60.7116% to 67.3826%. The log gains were +1.09866 and +0.10487, contrary to my prediction that completion would matter more. Of +1.20353 on the pair, +0.81458 remained without copying. Some of this is context: even replacing the closing pair while retaining the 歸來 opener gave +0.50610 on average with copying.

**Fresh couplets: generic preference SUPPORTED.** Example: 誰在橋頭看明月 / 明月照我舊時衣. I moved the line ending 明月 next to the opener or put up to 4 lines between them. Then I repeated the comparison with 星光 at either end or both. Each move preserves bigrams within that wording. Subtracting the crossed, unlinked cases balances which words occur where. I used 96 fresh linked couplets in 48 such blocks, each on 3 backgrounds, excluding the separate 歸來/遠去 example. These are synthetic nonmember probes written after release, not a guarantee that no phrase occurred before.

- Moving closer gained +1.38953 on linked openers vs +0.22254 unlinked. The difference was +1.16699 nats per pair [+0.97384, +1.37085], above the 0.10 bar and positive in 47/48 blocks. Starting and completing contributed +0.57383 and +0.59316. The remaining characters contributed -0.12967, leaving +1.03733 for the final line. Intervals are 95% bootstraps of whole blocks, not separate votes for each ordering.
- Without the copy pointer the difference was +0.26685. Direct copying accounted for 77.13% of the stock difference. Giving only the earlier ending’s copy slots their near-distance bonus even when far away left -0.04028 [-0.23932, +0.16296]. That changes competition for probability too; it is not the same intervention as removing the pointer.
- On the first background alone, the difference was +1.14891. It persisted when even unlinked openers had a distant matching pair to copy (+1.44043), and when 又 replaced all breaks (+1.08331; newline minus 又 +0.06560 [-0.05115, +0.18370]).

All 9340 pages passed raw and encoded bigram checks. Direct prefix and pointer-off checks passed, as did the one-character baseline and planted bonus controls. Weights and preregistration hashes were unchanged. No deviations.

## What it means

The model favors a nearby echo, even without a literal line break. That is not evidence of a special poetic rule. On the lyric, crossing 歸來 with the replacements as in the fresh test gives a similar net pair effect (+1.22742 stock, +0.28886 without copying). The smaller copy contribution to the raw 歸來 comparison should not be mistaken for a unique lyric mechanism. What remains striking about this selected verse is how well the earlier lines do in order, even on characters the model cannot copy. Nothing here establishes whether it saw the lyric in training.

## Open questions

Why does the rest of the new line pay a small cost after the echo? Does the pointer try to repeat the break that followed the earlier pair, just when the new line needs a different continuation? And what makes the line beginning 霜雪 fit its particular place even with the join fixed?
