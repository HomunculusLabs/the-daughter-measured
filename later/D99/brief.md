---
tags: [daughter-eim1, brief, runner-astra]
---
# D99 — She places the particle. Does she pick it for the question?

## Verified

PARTIAL on placement (2/3 domains, 5/6 rows). The stock model preferred the expected Mandarin order in 171/192 pairs. But resetting her to just `~` and the preceding character at every step got 173/192. With equal weight for order, particles and measures: 87.50% full, 90.62% last character, 92.53% last two, 50.00% chance. The bias-only unigram tied throughout. The local comparisons use her own odds, not a separate model fitted to the answer key.

Every pair reverses adjacent characters, e.g. 我聽了歌。vs 我了聽歌。or 還有一朵花。vs 還有朵一花。 I summed raw next-character log probabilities after `~` through the final mark. All strings are in vocabulary, with no repeated characters within a string. Counts are wins, not independently sampled observations. Each row crosses 8 lexical blocks with 4 variants. The row bar was 75.00% and a majority in at least 7/8 blocks.

| Expected reading | Full line | Last character only |
|---|---:|---:|
| 會 + verb + object | 16/32 | 16/32 |
| 把 + object + verb | 30/32 | 32/32 |
| Verbal 了 | 32/32 | 29/32 |
| Final 嗎 | 32/32 | 32/32 |
| Possessive 的 | 32/32 | 32/32 |
| Numeral before measure | 29/32 | 32/32 |

Order required both directions. I predicted 會 would do better than 把; it was the reverse. She preferred 我會信寄給你。 to 我會寄信給你。 (“I'll send you a letter”), but correctly preferred 我把信寄給你。 to 我把寄信給你。 Only 14/32 matched items went the expected way in both frames. Scoring through the swap gives 31/32 wins under 會; the shared continuation reverses 15 of those wins. The particle wins (96/96) all survive dropping punctuation. The numeral misses all involve 滴水.

### Beyond adjacent characters

The harder tests pair opposite choices across contexts, so an adjacent-character lookup must tie. Positive means the cue moved relative scores the expected way, not necessarily that both choices won. I averaged variants inside each lexical block. The bar was at least 7/8 positive blocks, median at least 0.10 nats, and a one-sided whole-block sign-flip fraction at most 0.016667. I predicted none would pass; 1/3 did.

- Question particle: 8/8 positive, mean +0.2654 nats, median +0.2284, flip 0.003906. Replacing a pronoun with 誰 (“who”) before the same 在 + verb + object raised the relative odds of 呢 over 嗎 on 27/32 comparisons. The last three characters are identical. Removing copy changes the interaction by at most 8.882e-16. Both expected endings actually won in just 10/32.
- Word order: when scoring only completion of the swapped pair, the 會 / 把 interaction went the expected way in 5/8 blocks (mean -0.1656, flip 0.625000). The full quartet advantage comes at the first choice (+3.8539), not completion.
- Measure selection across a modifier: 6/8, mean +0.7462, flip 0.027344; suggestive, below the registered standard. Only 4/32 got both nouns right. Without the modifier, 8/8 positive even for the adjacent lookup. For 一朵 vs 一杯 she prefers 花 and 酒 respectively; after 一朵紅 vs 一杯紅 she favors 花 both times. The two negative blocks both use 片; excluding them would be post hoc.

### Specificity check — exploratory

The only passing contrast also passes **without a question word**. In the same items, compare the log odds of 呢 versus 嗎 by subject. Relative to 你/妳 (“you”), 誰 raises them by +0.4735 nats. But simply switching from 你/妳 to 她/他 (“she/he”) gives +0.4161, positive in 8/8 blocks. Against 她/他 alone, 誰 gives just +0.0574, positive in 5/8. This split was chosen after seeing the scores, not an independent replication.

PREREG.md records the original rules; POSTHOC.md dates the extra summaries. Both runs produced byte-identical placement.tsv and crossed.tsv. The stock batched and single-prefix checks agreed within tolerance across 2009/2009 contexts; checkpoint and preregistration hashes unchanged. See analyze.py, output.txt and verify.txt.

## What it means

The last-character rule does at least as well overall without making exactly the same choices. These swaps don't distinguish familiar local combinations from grammatical rules. The ending scores do show sensitivity to an earlier subject. They don't isolate question type: the model could be reacting to whom a line addresses. Neither particle is categorically illegal in all other readings.

These are authored prompts with conventional written readings, not independently validated judgments, known unseen text or a sample of free verse. Poetry admits ellipsis and inversion. The sign flips compare arbitrary orientations of these blocks, not a population of Mandarin sentences. Even with independent blocks and 0.8 sign reliability the sign requirement alone passes only 50.33% of the time. Failing does not show absence of an ability.

## Open questions

If the subject stays fixed, does changing 今天 (“today”) to 哪天 (“which day”) move the ending on fresh, independently judged frames? Would the 會 result hold without a following 給 phrase?
