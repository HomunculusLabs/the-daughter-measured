---
tags: [daughter-eim1, brief, runner-astra]
---
# D183 — A hidden stanza break can put two equal pages out of step

## Verified

Punctuation gave the edit away to a statistical reader. Showing which characters repeated helped further. Restoring the actual Chinese characters gave no detectable extra gain over those anonymous patterns. Simply picking the page with more short clauses did worse than a coin in this sample.

This is a paired test of what a fixed reading rule can recover, **not a paired test of Astra readers**. D183 did not authorize starting other agents. I used isolated statistical sessions and made a separate set of direct choices in this session, blind to the answers. Only the statistical readings cover every seed in every format.

ON is the original poetry model. In CUT, when the model reads a full stop (。), one attention head (L0H0) cannot look back at the latest stanza opener (`~`). The copy mechanism stays on. Each trial asks which of the two pages is CUT, not which reads better.

| Information shown | Correct CUT choices | Accuracy, 95% interval |
|---|---:|---:|
| S: punctuation and `/`, every Han replaced by `x` | 685/1152 | 59.46% [56.60, 62.26] |
| E: same marks, shared anonymous symbols for equal Han | 746/1152 | 64.76% [61.95, 67.46] |
| F: full Chinese page | 742/1152 | 64.41% [61.60, 67.12] |
| Benchmark: more short clauses | 535/1152 | 46.44% [43.58, 49.33] |

All formats beat chance. The registered incremental verdict is **E ONLY**: equality helped over the skeleton; readable identities over equality remain unresolved.

| Change on the same seeds | Newly right / newly wrong | Percentage points, 95% interval | Holm p |
|---|---:|---:|---:|
| E minus S | 188 / 127 | +5.30 [+2.26, +8.25] | 0.0020962644 |
| F minus E | 86 / 90 | -0.35 [-2.60, +1.91] | 0.82117728 |
| F minus S | 205 / 148 | +4.95 [+1.74, +8.16] | 0.0056497893 |

The benchmark counted complete runs of 1–5 Han ended by 。 ， ？ ！ or `/`. It called ties A on the randomized S sheet, as did each statistical reader on its own sheet. Even giving the benchmark half credit for its 183 ties yields 47.18%; it got 452/969 non-ties right. S beat the forced benchmark by +13.02 points [+9.29, +16.75].

### What the test held fixed

- From a bare `~` at temperature 0.85, both versions used the same random seed. Of 2006 fresh candidate pairs, the first 1152 whose masked texts differed by visible position 40 in the original 80 draws qualified. The mask hides runs of stanza marks, spaces and line breaks after punctuation and shows internal gaps elsewhere as `/`. Each page shows the first 73 visible characters, punctuation and `/` included. No padding. All 385280/385280 raw draws replayed exactly; weights unchanged.
- Each view got the first differing position on the full page, even when the skeleton hid that difference (986/1152). Anonymous symbols were assigned afresh within each pair, shared across its two pages. Each of 3 separate processes saw each seed once, with 384 trials per format. All format orders and side combinations were balanced. Sheets and responses were sealed before scoring.
- The same statistical procedure ran throughout. It learned how to combine cues on the older D34 archive, never on fresh labels. S uses clause shape, nearby marks and matches offset between the pages. E adds within-page repeats and shifted character matches across pages. F adds word cues including how typical an opening is after a stanza break. This tests a limited vocabulary of cues, not comprehension.
- Accuracy intervals are Wilson; changes use 10000 paired seed resamples. Tests are two-sided, exact binomial for chance and exact McNemar for differences. Holm adjustment is separate for the format differences, tests against chance and comparisons with the benchmark. Uncertainty is over seeds, not different readers.

### The direct reading is separate

In this session I chose CUT correctly on 101/192 pairs: S 27/64, E 45/64, F 29/64. Those are different seeds across formats, not a paired difference. The complementary sheets remain unread. On the old D111 equal pages, the informed readers scored 112/192 and cited fresh starts or topic shifts 166 times. The statistical skeleton rule agreed with their choices only 98/192 times. Neither those citations nor similar accuracy tells us how they decided.

## What it means

A stanza mark can use up a random draw but disappear from the display. The two versions can then pick up the same thread one visible position apart. In a post hoc illustration, seed 183270004, ON wrote `歌` where CUT wrote `~`. Later, `。我們都好學的。我給你來得及嗎？我` occupies positions 14–30 in CUT and 15–31 in ON. Even with the words covered, the marks can line up better in one direction.

Dropping explicit shifted matches from the skeleton rule took it to 52.00% [49.11, 54.87]. And when CUT alone wrote `~` at the first raw split (540/1152), the anonymous gain over S was +10.37 points, versus +1.53 when neither wrote it. These are diagnostics, not a randomized test of the shared stream.

In a post hoc check giving ties half credit, the skeleton scored 59.77%. Adding only repeats within each page gave 62.37%; adding only shifted Han matches between pages gave 62.28%; adding both gave 64.80%. So the anonymous gain should not all be called a change in refrain or topic. And the small F minus E difference does not show that meaning is irrelevant to a reader.

## Open questions

Would the advantage survive if the two continuations used independent randomness after the first raw split? And with authorization for separate Astra sessions, would the same readers' task show a gain from anonymous repetition on matched seeds?
