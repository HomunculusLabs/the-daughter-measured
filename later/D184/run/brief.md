---
tags: [daughter-eim1, brief, runner-astra]
---
# D184 — The pointer brings 月 back; the vocabulary finishes 月兒

## Verified

SUPPORTED: the model usually needs copying to **restart** this line, not to finish the word. After two 月兒 lines in a stanza, it can still write 兒 from its vocabulary. But take away just the option of copying 月 at the next possible line starts and most third 月兒 lines disappear. The cost is losing other lines beginning with 月 too.

### Free writing

The Daughter can propose a character from its vocabulary or point to a character already on the page. The D114 pair gate removes only copy contributions that would complete a word-character pair already seen twice in this stanza. It never bans a vocabulary choice. This blocks copying 兒 after 月, but not copying 月 after punctuation.

Each setting used the same 16384 fresh seeds, starting at `~` with 80 draws at temperature 0.85. A line must end at 。 ， ？ ！, a space, a newline or `~`; only `~` resets the stanza. Count a poem once if any stanza has at least three complete 月兒 lines, adjacent or not.

| Setting | Poems with a triple | Among the 541 seeds exposed to the extra gate |
|---|---:|---:|
| Stock | 197 | 183 |
| Pair gate | 175 | 175 |
| Pair gate + remove copied 月 at eligible starts | 17 | 17 |
| Pair gate + same-mass random deletion | 118 | 118 |

At every boundary after exactly two such lines, with room for a third, the extra gate removes copies of 月 before seeing what comes next. It stops after the third line or a reset. The random control instead removes an equally large stretch of word-copy probability, starting at random and wrapping around, splitting edge slots as needed. Neither changes the vocabulary scores. The exposed set is defined by the pair-gated poems, not stock.

The pair gate kept 88.83% of stock incidence (ratio 0.88832 [0.80612, 0.97790]); 146/197 stock-positive seeds stayed positive. The opening cut then reduced gated incidence by 90.29% (fraction lost 0.90286 [0.85635, 0.94479]), versus 32.57% for random deletion. The difference was 0.57714 [0.49689, 0.66071] of gated incidence. All 101 discordant seeds had a triple under random deletion only. The specificity test passed even though random deletion hit 月 itself with 49.62% of its removed mass on fixed gated pages. The mass match is per prefix, before temperature: total extra mass removed on the separate free paths was 220.436579 targeted versus 217.756917 random.

### Same pages, one decision at a time

I kept all 2313 eligible boundaries in the pair-gated poems, including those where she actually chose something else. At each, I scored 月, appended 月 to score 兒, then appended 兒 to score any line break. These are sampling probabilities. Later columns weight each page by its probability of reaching that step; the last column averages the products on individual pages.

| Rule on those pages | Start 月 | 兒 given 月 | Break given 月兒 | Complete line per boundary |
|---|---:|---:|---:|---:|
| Stock | 13.38% | 83.92% | 93.68% | 10.52% |
| Pair gate | 13.38% | 61.69% | 93.71% | 7.73% |
| Vocabulary only throughout | 2.47% | 72.50% | 68.22% | 1.22% |

Changing only the opening decision under the pair gate took the whole-line chance from 7.73% to 0.88% when deleting copies of 月, 1.45% when deleting all copies, or 4.89% with random deletion. The first two lost 88.63% and 81.27% respectively, clearing the registered 0.50 loss with lower bounds above 0.35. The targeted cut leaves competing copies in play. Its loss was also large on stock-written pages (88.22%).

At completion, copied 兒 contributed zero on every gated probe. Removing the remaining copies only there actually **raised** whole-line probability to 9.16% by removing competitors. Copying helped again at the end: turning it off only for the break decision lowered the chance to 5.61%, a 27.40% relative loss. These separate effects are not additive.

Before masking and temperature, copying supplied 87.83% of the aggregated opening mass for 月. Of that copy mass, 98.29% came from earlier line starts, and 69.28% specifically from the two 月兒 starts in this stanza. In the actual gated draws the 2313 boundaries yielded 316 月 starts, 195 月兒 prefixes and 181 closed third lines. Those were in 175 poems. A per-boundary chance is not a poem rate: the gated paths offered more chances than stock's 1911.

### What else was lost?

The registered preservation test allowed fewer than 10 losses per 10000 poems, checking both the net change and an upper bound on gross losses. Counts below compare the pair gate with the additional targeted opening cut.

| Event anywhere in a poem | Before → after | Lost / newly gained seeds | Preservation |
|---|---:|---:|---|
| Another line beginning with 月, excluding 月兒 | 4409 → 4359 | 50 / 0 | Miss |
| 月兒 returns across stanzas | 393 → 388 | 19 / 14 | Miss |
| Any exact line of at least three characters returns across stanzas | 2816 → 2826 | 9 / 19 | Pass |

Among exposed seeds, other 月-starting lines fell from 751 to 523 occurrences. Counting distinct lines once per seed, 130 were lost and 8 gained. For 月兒 returns the net change was small, -3.05176 per 10000, but the gross loss upper bound was 16.87035. Even the longer returns lost 12 particular seed–line matches. Preserving incidence does not preserve every refrain.

## What it means

The model can rebuild a line without copying it end to end. It copies a familiar start, completes a likely word from vocabulary and often copies a break. The opening gate is effective precisely where it is blunt: it cannot yet know whether 月 will become 月兒 or something else.

Whether 月兒 is exceptional remains OPEN. In 4096 separate stock poems, none of 166 eligible alternatives matched both its line frequency within a factor of 2 and its vocabulary completion probability within 0.15. The nearest lines, 月影, 我也 and 一年, also lost triples when their own openings were targeted (26 → 4, 30 → 8, 60 → 5). 月影 had similar restart odds but much weaker gated completion: 15.06% versus 61.69%. The registered local completion match covered only 435 of 2313 opportunities, below the 50% minimum.

Exploratory only: a weighted mixture of 愛你, 月影 and 知音 matched both calibration means. On first opportunities only, the opening cut lost 88.69% of the mixture's whole-line probability versus 86.77% for 月兒. Across 108 feasible mixtures the loss ranged from 69.40% to 93.96%. Matching averages cannot replace similar individual lines.

Checks: 95% pointwise intervals from 4000 paired seed resamples. Stock replay matched 8/8 seeds; full forward checks covered active edits. A second parser checked 65536 poem records. Weight hashes were unchanged. No changes to the registered decisions. Run generate.py, analyze.py, then supplement.py via the campaign wrapper; output.txt records the tests, pages.tsv the fixed probes and free.tsv the paired counts. EXPLORATORY.md separates the extra comparisons.

## Open questions

Does seeing 月兒 twice actually teach the vocabulary branch to prefer 兒 on this page, or do those repeats select pages where 兒 was already likely? Could removing copy help only for the break after 月兒 stop loops without sacrificing unrelated 月 openings, or would it merely make longer lines?
