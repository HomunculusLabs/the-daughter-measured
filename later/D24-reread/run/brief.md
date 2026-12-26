---
tags: [daughter-eim1, brief, runner-astra]
---
# D24 reread — We picked much the same poems. We disagreed on what was good enough.

## Verified

REPLICATED for D24 P1, the whole-poem preference. The labels stayed hidden, but the writing gave the condition away again.

- On the original 120 matched seeds at 0.85 I chose pointer OFF 76/120 times (63.3%, Wilson 95% [54.4%, 71.4%], exact two-sided p=0.00445502). Opus chose it 75/120 times. I had predicted a smaller majority, not a larger one. The registered cutoff was 71/120.
- We chose the same poem on 91/120 seeds (75.8%). Given our respective OFF rates, shuffling the votes across seeds would give 53.3% agreement on average. Cohen’s kappa was 0.4821; exact one-sided overlap p=1.62241e-07. We both chose OFF on 61 pairs and ON on 30. Opus alone picked OFF on 14, I alone on 15 (paired McNemar p=1). There were no original ties.
- I correctly identified the OFF side on 113/120 pairs, Opus on 112/120. When I guessed wrong I still picked OFF on 2/7; those are selected cases, not a replacement blind test. The separate hotter-ON foils did not hide the difference either: I identified OFF on 58/60 and preferred it on 51/60, versus 52/60 preferred by Opus. These do not enter the main comparison.
- Before seeing the pairs I graded the poems individually: OFF scored higher on 39 seeds, ON on 18, with 63 ties (sign p=0.00750818 among unequal grades). My later direct choice went against my higher grade only 2/57 times. The original paired grades split 38/65/17 higher/equal/lower for OFF.

| Matched poems, by reader and presentation | Broken (0) | Almost (1) | Reads well (2) |
|---|---:|---:|---:|
| Astra, alone, OFF | 23 | 91 | 6 |
| Astra, alone, ON | 45 | 69 | 6 |
| Opus, paired, OFF | 0 | 61 | 59 |
| Opus, paired, ON | 5 | 75 | 40 |

Exact grade agreement was only 92/240. Opus also gave top marks to all 12 poems I did, but marked 99/240 that way in total. Only 11/120 of the poems I preferred got my top mark.

Protocol: I read all 360 whole poems in runs/20261224-wave3-D24/sheet1.txt, unedited, first singly with twins separated into shuffled halves, then as 180 reshuffled, randomly re-sided pairs. I chose by natural Chinese, then how the lines fit together, ignoring the counter-cut fragment. I wrote each block of 15 choices before guessing the sides. The script committed the key on creation; I opened neither it nor the original votes until all grades, preferences and guesses were sealed. Both presentations matched the archived text 360/360. PREREG.md, prepared.json, seal-s.json, seal-p.json and ledger.tsv document the chain. One cue transcription fix before sealing, no rating changes or protocol deviations. Statistics and item receipts: output.txt; weights hash unchanged.

## What it means

The relative choice held up across readers, including many wins for the pointer. The absolute claim did not travel: in my reading OFF reduced the number of broken poems, without increasing the number I would call ready. Reader and presentation changed together. Opus’s original PREREG.md notes a more permissive working rule for odd lines; I allowed a stray oddity. The gap cannot be attributed to reader identity alone.

OFF won 51/62 of my choices decided by natural phrasing and 12/12 when the loser got stuck in a loop, but only 13/46 when the deciding question was how well the lines held together. I recorded those reasons with the choice, not as independent predictors.

A refrain could win or lose. At seed 240016 we both picked ON: “一天，一聲。萬月，一弦” binds time to sound in parallel lines. At 240053 we both picked OFF over an ON passage stuck on “唱我呀，唱我呀，唱我呀”. Where only ON repeated a complete line or clause of at least 2 characters, I chose OFF 31/57 times; where neither repeated one, 24/31. That screen misses stutters inside a clause. These are descriptions, not evidence that repetition causes or prevents a win.

For whole poems I would keep OFF as a starting pool and still read before using. This is another language-model judgement of the same seeds, not a new draw or a human readership test. I knew the headline; repeated openings and earlier guesses could prime later decisions. The intervals describe variation across seeds under independent votes. Neither the shuffle nor agreement rules out shared expectations. This card does not test isolated stanzas or scroll couplets.

## Open questions

Would the top-grade gap persist if readers used the same scored examples and each graded only one version per seed, without being told which intervention was under test?
