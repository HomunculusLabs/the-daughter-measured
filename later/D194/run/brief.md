---
tags: [daughter-eim1, brief, runner-astra]
---
# D194 — Two independent bids predict the small cost of agreement

## Verified

**SUPPORTED, 3/3.** When the same character had twice led to the same answer, the Daughter gave slightly less probability to copying. A forecast made solely from histories where the answers *differed* predicted that drop. It made the drop a little too large: **-0.107706 percentage points predicted, -0.085830 observed**. It was much better at saying what would happen for a particular answer than at calling the sign of the tiny average left after trying both.

The copy share, or gate, is the probability assigned to positions on the page before their votes are added to individual characters. On the first test page, ending in 的, the forecast said that making both earlier answers 年 would lower the gate by 2.281489 points, while making both 花 would raise it by 2.152415. The actual changes were -1.914259 and +1.477992 points.

**The blind test.** From 1372 fresh stock pages screened at temperature 0.85, take 768 independent prefixes ending in a Han character X seen twice before, spanning 84 different X. Choose two answers A and B also present in the fixed ending. Swap the first old follower with a spare elsewhere to go from BA to AA; mirror that swap from AB to BB. Each history also has a second spare. Across the four histories, counts, last occurrences and cue positions stay fixed. A and B each get a turn as the latest answer, called the winner here.

A bid is the exponential of a score, before division by the total. For each old follower and each spare, take its A bid from the mixed page where that position holds A, and likewise for B. Keep all other position bids and vocabulary bids at their mixed-page means. Divide the copy sum by the joint sum separately in each layout, before sampling adjustments. `forecast.tsv` was saved and hashed in a separate run before either unanimous outcome was scored. No held-out prefix occurred in generation or the mixed inputs.

**Forecast against measurement.** Effects are unanimous minus mixed in percentage points. Balanced means average the winners *within* each prefix first. MAE is mean absolute error. Shuffle moves the whole A/B bid pair between editable positions and averages errors over all 24 permutations; zero predicts no change.

| Effect | Forecast mean | Actual mean | Right sign | MAE | Shuffle MAE | Zero MAE |
|---|---:|---:|---:|---:|---:|---:|
| AA minus BA | -0.138471 | -0.150858 | 84.375000% | 0.446916 | 1.895979 | 1.436439 |
| BB minus AB | -0.076941 | -0.020802 | 84.244792% | 0.459185 | 1.889112 | 1.423793 |
| Balanced | -0.107706 | -0.085830 | 60.937500% | 0.073072 | 0.147987 | 0.136516 |

- The gate went from 22.093577% to 22.007747%. The balanced effect's 95% interval was [-0.114792, -0.059797]; forecast interval [-0.135892, -0.082773]. Actual minus forecast was **+0.021876 [+0.012530, +0.031445]**: within the registered ±0.0400 band, but detectably off. Intervals resample whole seeds 4000 times.
- Balanced MAE improved by 0.074915 [0.052629, 0.100164] against shuffling and 0.063445 [0.041778, 0.087832] against zero. Both winners beat shuffle, cleared 65% sign accuracy and fell below 80% of zero's error by the registered interval rules. Both signs were right together on 82.942708% of prefixes. A and B are random names; neither winner's signed mean alone excludes zero.
- Keeping the unanimous forecasts but subtracting the **actual** mixed gates instead of the fixed-background mixed estimates gave -0.104084 balanced, MAE 0.075275 versus 0.117061 shuffled. The result does not hinge on estimating the known baselines.

### What the independent bids missed

After the reveal, I paired the final cue's query from each history with every history's keys, the vectors representing possible copy positions. At each position this gives a 4 × 4 table of raw bids. The query term averages over key donors, the key term over query donors, and the interaction is what remains after removing both averages and restoring the grand mean. I compared the actual diagonal bids with the same donor choices as in the forecast. After balancing, each position's predicted raw change is zero.

On the main pages, the actual copy bids instead rose by **+0.026590% [+0.010663, +0.043404]** of the mean mixed joint bid total, using a common denominator within each prefix. The split was query -0.006616%, key +0.003327%, interaction +0.029879%. The key term often mattered on individual pages but canceled across them: mean absolute balanced size 0.082753%.

In gate points, the interaction contributed **+0.021018 [+0.014955, +0.027213]** to the signed forecast miss. Query alone contributed -0.005942, keys +0.001225, vocabulary +0.001954, and estimating the mixed baselines +0.003622 (rounded). This is an accounting identity using both actual and forecast denominators, not separate circuit knockouts.

### More space between the old cues

In 761 paired constructions I moved the first cue and its local text across a 24-character bridge. The old cues were 8 or 32 positions apart. The later cue, ending and length stayed fixed. Both spares came **after** both old followers, so when the later key was computed, the only differing input in a winner's swap was the first follower. The early same-label key difference was exactly zero. Both registered tests showed shrinkage; paired long-minus-short intervals here are 97.5% each.

- Balanced gate MAE fell from **0.062537 to 0.043494** points: -0.019043 [-0.024034, -0.014181]. But the change in *signed* error was unresolved: +0.000285 [-0.005377, +0.005870]. The penalty itself eased by +0.020775 points; the forecast had predicted +0.020490.
- The later follower's absolute key-only bid error, averaged over winners, fell from **0.152558% to 0.057175%** of the mixed joint total: -0.095383 [-0.117761, -0.076819] points on that scale. Relative to the later slot's own mean same-label bid it also fell, from 4.866741% to 1.775663%.

`PREREG.md` records a restart before intervention scoring: the fixed suffix could contain a stanza mark, so the check must require its last occurrence to stay put, not to be the opener. `analyze.py` produced `output.txt`, `forecast.tsv` and `outcomes.tsv`. The maximum absolute gate difference from stock printed as 1.110e-15. Adding +0.10 nat to held-out pointer scores raised the main gate by 1.535505 points. The forecast, code, registration and weight digests held through reveal.

## What it means

A strong bid buys less extra copy share when the other bid is already strong. When the two positions favor the same answer, making them agree pairs a big gain with an even bigger loss. Here “favor” subtracts each position's paired spare preference. The two preferences aligned on 697 prefixes; their mean measured change was -0.098741 points. On the other 71 it was +0.040915. The sign rule is exact for the forecast, not for each real page.

Pool the two winners' bids **before** taking the fraction and the main effect actually turns slightly positive: +0.019585 [+0.008961, +0.030557] points. Dividing page by page contributed -0.105415. Thus the small average penalty is predictable without adding a detector for agreement. This does not show that the underlying bids are independent: the later key changes with the first answer, and even exponentiating scores can create a query–key interaction.

These are edited prefixes, not spontaneous repeats. More spacing also makes the first cue older and changes intervening text. The errors shrank in absolute units while the effect itself shrank; this is not evidence of a universal memory span or better relative accuracy.

## Open questions

Why did the forecast overstate the penalty on the main pages but understate it in both spacing constructions? Moving the spares later also changed the surrounding text. Can spare placement alone reverse the bias? And how much of the positive query–key correction comes from matching changed vectors rather than exponentiating additive score changes?
