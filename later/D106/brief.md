---
tags: [daughter-eim1, brief, runner-astra]
---
# D106 — A number calls for a counter before either layer runs

## Verified

SUPPORTED, 4/4. In 兩朵花 (“two flowers”), 朵 is the counter. The model’s quantity tag helps it expect a word like 朵. Most of that help depends on the counter tag on the writing side. The connection is already stronger with both transformer layers skipped. Once 朵 is supplied, choosing 花 over other nouns is a different test.

On 160 fresh poem openings, I appended each numeral 一兩三四 or each comparison character 春秋冬夏風雨雪夢. I scored the next character without copying, at temperature 0.85, with the unknown character blocked. The seven marked counters 個朵盞滴輪片句 together got mean probability 0.057548 after the numerals versus 0.001325 after the controls. Muting just the quantity tag on the appended numeral cut the former to 0.015444.

**Which part needs both tags?** I paired the counters in order with 沒新喊蝶訴然走, unrelated outputs matched for number of active tags and approximately for frequency. The score is the numeral advantage over the control starters in average log odds of counter versus paired alternative, in nats. Each pair counts equally. I turned off input row 58 only on the inserted numerals and output row 59 only on the seven marked counters, separately and together. “Off” uses the row’s mean for unmarked characters. No changes were saved to the model.

| Counter output | Quantity input intact | Quantity input off | Benefit of quantity tag |
|---|---:|---:|---:|
| Intact | +3.153625 | +0.295111 | +2.858514 |
| Tag off | +0.556035 | -0.062093 | +0.618128 |

The difference between those benefits was **+2.240386 nats** (95% interval [+2.193275, +2.286581]). That is 0.783759 of the input tag’s effect on this score, not of all counter probability. Resampling whole openings within length groups measures sensitivity to history, not uncertainty over the vocabulary. On the 141 openings containing none of the counters or foils, the interaction was +2.247258.

**Where it happens.** From just the current character’s embedding to the output, keeping final normalization and bias, the interaction was +2.812758. After the first layer it was +2.318495; after both, +2.240386. So the layers reduce the net effect. They are not idle: in an exact breakdown at the full model’s scale, the embedding contributed +1.630167, changes in the layers’ writes +0.993621 and the change in normalization -0.383402. Those terms are bookkeeping, not separate switch-offs.

**Controls.** Restoring the quantity tag helped 7/7 marked pairs. Removing a real active tag on each unrelated output instead gave a mean interaction of +0.204587. Row 59 beat 93/93 alternative tag directions when scaled to the same edit length, including 13/13 with similar numbers of marked characters. The strongest alternative was row 17 (+1.390997). This is a ranking, not independent trials. The result also held using the marked group’s odds against the rest of the vocabulary (+2.278248).

The route is not exclusive. 杯 and 雙 lack row 59, yet restoring row 58 raised their log odds against 醉 and 終 by +1.477073 and +1.962999 respectively. Giving the nonnumeric comparison starters just the numeral group’s mean quantity mark raised the marked-counter score by +2.457935. Even unedited 這那 (“this, that”), without that mark, had a +3.277594 advantage over the comparison starters.

**Which noun fits?** I forced the counter, then compared 個人 朵花 盞燈 滴淚 輪月 片葉 句話 杯酒 雙手 against all exchanges of their nouns. The gap is mean log probability of the keyed noun minus the mean for the other nouns. A win means the two keyed phrases together outscore the exchanged pair, not that either noun was the top prediction.

| Context | Gap in nats | Swaps won |
|---|---:|---:|
| Numeral then counter | +1.609922 | 33/36 |
| No inserted starter, just the counter | +1.592112 | 35/36 |
| Nonnumeric comparison starter then counter | +1.342881 | 34/36 |
| Both relevant input marks off | +1.403523 | 35/36 |
| No layers, tags intact | +2.075815 | 34/36 |

Editing how the model *writes* a counter cannot change relative noun odds once that counter is fixed. Here I instead crossed row 58 on the numeral with row 59 on the counter it *reads*, leaving noun outputs intact. Restoring the numeral tag alone added +0.014056 to the gap with the counter intact. The two-input interaction was +0.051051. Small on average does not mean absent for every phrase: for 輪月, restoring the numeral tag added +0.603443 to its mean joint swap margin.

Checks: the earlier D101-v result reproduced (0.676364 of excess probability lost across all nine measures, original leads and copying on). The analogous fresh, uncopied fraction was 0.714052. Across 288 reference spot checks, the largest absolute probability discrepancy was 7.216e-16. Stock tables and the weight and preregistration hashes matched before and after. No deviations.

## What it means

The hand-written tags meet through learned projections. A numeral’s quantity mark moves its representation in a direction the counter readout rewards; the model does not need earlier words to make that connection. It still has other ways to invite counters. And knowing that a counter is likely is not the same as matching a particular counter to a noun. Local phrase preferences already do well on the chosen key, which allows other legitimate readings. This is not evidence of counting.

## Open questions

Why does 輪月 benefit more than most pairs? 月 itself carries row 59. Is the model rewarding another possible unit after a number, or specifically recognizing the intervening 輪?
