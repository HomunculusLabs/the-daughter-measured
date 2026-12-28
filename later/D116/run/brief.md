---
tags: [daughter-eim1, brief, runner-astra]
---
# D116 — The women’s row and 女 pick out the same shortfalls

NON-IDENTIFIABLE here. The characters that could tell the labels apart are 兒童 (row only) and 如好 (radical only). None has a shortfall. Every shortfall credited to either label belongs to both.

## Verified

Row 7 is a tag for women and children in the model’s dictionary. 女 is a radical used to index written characters. A shortfall means the count recovered from the model’s fixed bias is unusually low for the character’s place in the vocabulary. It is not a count of deleted passages. I used D66-repl’s yes/no calls, testing which characters fall short together, not whether one rises as another falls.

Before scoring, I assigned the first Unicode 16.0.0 Unihan kRSUnicode radical independently of the model’s tags. The cross-tab covers all 384 symbols, 120 Han radicals and 96 tags; 8 non-Han symbols have no radical. Of 376 Han, 371 had narrow enough place estimates to judge. The stock reconstruction matched D66-repl; 29 were short. Weights and registration hashes stayed unchanged.

- Row 7 and 女: 6/7 short — 妳她姊妹女姐. The exception is 娘.
- Row alone: 0/2 (兒童). Radical alone: 0/2 (如好). Neither: 23/360.
- Each list separately: 6/9 versus 23/362 outside. All 15 pairs of short characters in either list are the same pairs.

**How much could the test tell?** Holding shortfall totals fixed within eighths of vocabulary order leaves just 妳 versus 如 and 她 versus 好 to test the row inside 女. In reverse, only 妳 versus 兒 compares radicals inside the row. Exhausting all 512 possible shortfall patterns per list, the smallest one-sided exact p was 1/4 and 1/2 respectively. Neither test can reach even 0.05, much less its 0.025 cutoff.

I also reset the 11 focal counts to their rounded place estimates. Using either the row or the radical as the sole selection rule, I halved the counts of six list members at a time, trying every subset and refitting each time. In each arm the fit caught 504/504 planted shortfalls. Both labels passed separately against order in 84/84 trials at 0.05, even the label that did not select the cuts. Each focused test passed 0/84. A post-run check found the observed six-character pattern among the plants in both arms.

**Observed tests.** Against order alone, row p = 0.000036635676 and radical p = 0.000026636551. Conditioning on each other gave exactly the floors above. Requiring a shortfall to survive doubled variance, or judging it by nearby counts instead, dropped 女 without changing the conditional p values. Even ignoring order bands, each original conditional p was 1/12; the best possible with different shortfall totals was 1/36.

**Other radicals: NO DETECTION.** Within each eighth I grouped row 7 first, then repeatedly grouped the remaining characters sharing the most common tag. Singletons stayed fixed. After correction, 0/66 radicals passed (女 p = 9/16 before correction). Only 14 of 66 could pass with perfect separation, and only 1/66 could pass with observed group totals. All 3 same-radical shortfall pairs within groups came from 姊妹女, forced by those totals. Checking overlapping rows separately gave 0/169 corrected hits.

## What it means

The fit can spot a shortage without identifying what the affected characters have in common. The slightly smaller p for 女 does not favor a spelling-based explanation. A broader check comparing 女 both inside and outside the row did catch 65/84 radical-only plants versus 0/84 row-only plants, but the observed p was 0.533102766798. That check controls row membership, not every tag.

These tests assume shortfalls can be reassigned within comparable groups. Related words may come from the same passage. This is the same selected alphabet, not independent evidence of why the counts differ.

## Open questions

Would an independently counted, wider vocabulary give enough similarly common characters with just one label to separate subject matter from spelling? More shuffles of this vocabulary cannot supply the missing comparisons.

Run tables: assignment.tsv and cross_all.tsv precede scoring; vocabulary.tsv, plants.tsv, groups.tsv, radicals.tsv and cells.tsv give the character and test details. No change to the registered tests.
