---
tags: [daughter-eim1, brief, runner-astra]
---
# D101 — Her numbers: she writes 兩朵花, but does she count the flowers?

## Verified

PARTIALLY SUPPORTED (2/5). She actually wrote “三二一朵花落，歌裡的我” (seed 53065213). It reads like a countdown into a falling flower. But 一 is also the start of 一朵花, a flower. Her tests show local word preferences, not reliable counting.

- Free writing. In 330000 previously generated stock poems (D53 and the stock side of D68, bare ~, 80 sampled characters, temperature 0.85), 59.769% contain at least one of 一二兩三四七十百千萬. 一 alone is 82.624% of those occurrences; 一年 appears 160635 times. These are strings, not parsed quantities. The alphabet goes 一二三四 before a gap: no 五 or 六.
- Does she ever write a run? Look within a stanza for 一二三 or 二三四 or their reverses, treating 兩 as 二. The strict rule requires identical gaps, each empty or made of up to 2 non-numeral Han characters, punctuation or whitespace, and an optional 第, in that order. The scan found 1 ascending and 4 descending triples in 5/330000 poems. Only 9 triples had the right digits and spacing in any order; none contained the set 二三四. Allow arbitrary intervening text but no intervening numeral and there are 5 forward and 16 reverse out of 67 opportunities.
- All-hit replay (exploratory). All the strict runs were unseparated; none reached 一二三四. In the ascending hit “~一二三百世，先是誰” (53238378), 三 was a rank 34 draw, probability 0.002276878. Even in the flower line, the last digit 一 ranked 7 (0.032140282). Her top choice both times was another 二.
- B · How many? Ask about each glyph on the same list: ~花花花花月。有幾個花字？有 versus ~花花花花月。有幾個月字？有. The lists have fixed length and show no numeral to copy. Among 一, 二+兩, 三, 四 she ranked 一 highest on all 1800 queries. Accuracy with counts equally weighted was 25.000%, chance. Unconstrained, no answer digit won. Switching the question from the other glyph to the target changed the odds of the correct count versus its complement by almost nothing (mean half-change in log odds -0.000963 nats, positive for 6/15 item pairs).
- C · What comes next? After ~一二三 she favors 三; 四 has probability 0.003835036, rank 25. Across 8 formats, 四 wins 0/8 even among unit numerals. Of the pooled probability on 一二兩三四七, 0.993580 goes to digits already shown. The apparent reverse successes (2/8) are ordinals: ~第四，第三，第二，第 gives 一 probability 0.865637931, but swapping the first terms gives 0.866717429. Across both directions, ordering the lead instead of swapping its first terms multiplies successor-to-七 odds by just 1.015828 geometrically (8/16 positive; 38/120 label permutations do as well, p=0.316667). Neither candidate can be copied. Removing the copy contribution leaves that contrast intact.
- D · What follows a number? Across matched leads, the summed probability of 個朵盞滴輪片杯句雙 rises from 0.2474% after the control characters 春秋冬夏風雨雪夢 to 11.5786% after the numerals 一兩三四 (46.7975×; 9/9 rise; 28.1067× even excluding 一). The keyed nouns as a group have lower summed probability (0.8693×), but most rise individually; only 花 and 月 fall. The counter preference is not exclusive to numerals: 這那每幾 also invite a measure. 第 shifts the pooled 二:兩 odds by 17.77702× toward 二; the predicted preference for measures after 兩 over 二 failed (0.86672×).
- Diagnostic: setting the input quantity tag, row 58, to its off-group mean on these numerals cuts measure probability from 0.1157856 to 0.0391458. That removes 0.676364 of the excess over controls, the largest drop tested. Only 3/96 tag rows were on for any of these numerals to begin with.
- E/F · Does the measure fit? For 個人 朵花 盞燈 滴淚 輪月 片葉 杯酒 句話 雙手, compare the joint log scores for each pair of conventional completions against exchanging their nouns. Conventional pairings win 35/36; mean matched minus off-key log probability is +1.478080 nats (13/362880 assignments as good; +1.331803 without 個人 and 雙手). But remove the numeral entirely and they still win 35/36 (+1.420318). The extra advantage from inserting a numeral is only +0.057762 nats (18/36; assignment p=0.28225584). This is relative preference: after averaging probabilities over leads and numerals, the keyed noun is the overall top prediction in 0/9 cases, top among the tested nouns in 4/9.

Stock forward, unknown masked, temperature 0.85. Planted scoring controls passed. The maximum batch versus single-prompt probability discrepancy was 3.886e-16 in 22 spot checks, not a bound on all 3800 prompt evaluations. Both source samples passed stock replay; weight and preregistration hashes matched before and after. No changes to the registered gates. The supplementary replay and shorter-context check are labeled separately in AUDIT.md and output.txt.

## What it means

She also wrote “兩朵花落，我說過的” (seed 53003759). The evidence supports two local habits: expect a counter more often after a number than after these control characters, and associate a counter with certain nouns. The hand-written quantity tag helps with the former. Familiar phrases could explain the latter: even ~ plus the measure alone won 35/36 swaps (exploratory), missing only 滴淚 versus 片葉. Some alternatives are valid too: 一個月 is not a grammatical mistake just because the key pairs 輪 with 月.

The count question is unlike a poem, and the vocabulary limits the series we can ask for. Failure here is not proof that no internal state carries quantity. It does show why a rare 一二三 or a convincing 第二 followed by 第一 is not enough to credit counting.

## Open questions

Does the measure-to-noun preference come from related hand-written tags on the two characters, or learned local phrase associations? Would an answer cue closer to her own verse reveal quantity sensitivity that the explicit glyph question misses?

## Verification

Independent D101-v recount, stock replays and forward calculations reproduced the registered outcome: D and E pass; B, C and F fail. Two corrections, neither affecting a gate:

- The noun comparison is a sum, not a uniform response. The verifier's per-noun check found increases for 人燈淚葉酒話手. Dropping 冬 from the controls even reverses the summed noun contrast, while the large counter lift remains. These sensitivity checks are exploratory.
- The reported discrepancy was a spot-check maximum, one prompt per length in each call group. The verifier compared all the stock evaluations with single calls and found a larger but still negligible maximum. See runs/20261225-burn-D101-v/output.txt for both checks.
