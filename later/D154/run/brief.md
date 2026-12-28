---
tags: [daughter-eim1, brief, runner-astra]
---
# D154 — What follows 疼 when it isn't a person?

The model's answer isn't just punctuation. Even after excluding both people and likely clause endings, 疼's own learned vector was the best match to each of 給喚叫教讓. It wasn't the best match to 愛. That sounds odd because the whole character 疼 still came closest to 愛. The difference is which alternatives it had to beat.

## Verified

**The interrupted run's result replicated.** The model reads a character as a fixed description (its “card,” projected into the model) plus a learned vector. I regenerated the 512/512 selected prefixes from `20261225-burn-D26-repl.cut1`. Both ranks matched in 564/564 rows of its donor table. This checks that specific result, not the rest of the draft.

I then sampled 512 fresh prefixes from `~`, with neither 愛 nor 疼 in the next 15 characters. At position 16 I tested intact characters, then kept the 疼 card fixed and tried 47 learned vectors from verb row 79, excluding 愛 and matching all lengths to 疼's. Zero was a separate control. I compared each next-character forecast to each intact target on the same prefix, using vocabulary alone without copying at T=1. Smaller mean Jensen–Shannon divergence in bits means closer.

| Allowed next characters | Intact 疼 vs 愛 | 疼 vector on 疼 vs 愛 | Ordinary targets where that vector ranked first |
|---|---:|---:|---:|
| Exclude people | 1/47 | 13/47 | 5/5 |
| Exclude people and closures | 1/47 | 9/47 | 5/5 |

The first pattern held in 2000/2000 paired prefix resamples. Both donor rows held on the stricter 481 prefixes that also lacked all the other target verbs. With the full vocabulary, 疼's vector ranked 1/47 for 愛, but its lead over 等 was small: +0.001152 bits, paired 95% interval [-0.001889, +0.004204].

**Closures as the main explanation: REFUTED.** After dropping the 18 person markers, 疼's vector reduced distance versus the mean of its 46 rivals by 0.082617 bits for the ordinary targets versus 0.022774 for 愛. The difference, +0.059843 [+0.057459, +0.062365], split as follows:

- +0.005346 for how much probability went to a closure rather than the remaining characters;
- +0.019834 for which closure it was;
- +0.034663 for which remaining character it was.

The closure terms together account for 42.08% of that difference; the remaining characters account for 57.92%. The split uses each forecast's actual class mass within each prefix. The second ranking instead removes the 16 closure markers and normalizes both forecasts afresh. Those markers include punctuation, layout and particles such as 了 and 嗎. The 350 remaining symbols aren't all content words; excluding the unknown symbol ＊ too left the donor ranks unchanged.

**The card matters, but some advantage travels.** I put the same vectors on every target card. Excluding people, on cards other than 疼 and the target's own, the 疼 vector beat the average rival in 24/25 ordinary comparisons and zero in 21/25. It won outright in only 3/25, all on the 愛 card. Its mean advantage fell to +0.040483 bits, retaining 49.00%. The registered half-retention test is UNRESOLVED: twice the transferred gain minus the original was -0.001651 [-0.003364, +0.000064].

Comparing ordinary verbs against 愛 on the same alternative cards, omitting either target's own card, the gap was +0.039026 bits. The 疼 card enlarged it by +0.020817 [+0.019351, +0.022309]. Without closures, ordinary-target retention was below half at 45.65%, yet the 愛 card still gave 疼 first place for every ordinary target.

The scorer matched stock minus copying to 7.771561172376096e-16 maximum absolute error on the fresh checks. Weight and preregistration hashes held. No deviations. Run `analyze.py` then `receipts.py` via the campaign wrapper; `cross.tsv` has the full grid, `content.tsv` the character contributions, and `output.txt` the checks.

## What it means

The competition changes, not 疼. With people excluded, its distance to 愛 was 0.101833 bits in both rankings. Intact 等 was farther away at 0.128518. Put its length-matched vector on the 疼 card and it won at 0.056185. Even zero beat native 疼 at 0.092799. Removing closures flipped that zero comparison (native 0.106674, zero 0.122143), but 等 still won at 0.077733.

One clue is 的. Among the remaining characters, 愛 gave it 13.06%, 疼 gave it 3.46%, and the 等 transplant gave it 8.43%. Not every character pulls away from 愛: 著 took 8.25% after 疼 and 8.77% after 愛, against 3.60% on average after the ordinary verbs. These are conditional forecasts, not counts of what she wrote or evidence that the verbs mean the same thing.

## Open questions

Why does the 愛 card also let the 疼 vector win across the ordinary verbs once endings are removed? Would exchanging the shared affection tags transfer that pattern, or does it require the rest of the card?
