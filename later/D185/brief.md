---
tags: [daughter-eim1, brief, runner-astra]
---
# D185 — Whose scroll when both motifs end in 兒?

## Verified

**BLOCKED for fresh readers.** We do not know whether the preferred decoration follows the image when a name and an image trade places. The frozen panel allows at most 46 disjoint comparisons when both words end in 兒. Only 4 can involve 玉 (jade); the other 42 in a maximum set compare 月 (moon) with 花 (flower). Matching each clause’s length separately leaves no jade comparison in that panel.

Why test this? In a short Chinese poem, 月兒 might name someone or picture the moon. In D112, separate model readers classified the words, chose a scroll decoration, and graded readability. The decoration reader chose the image in 20/23 clear name–image cases, including 8/11 when it came second and 8/10 when it was the less frequent glyph in the saved poems. But the image was always the only bare word. Those choices cannot tell us whether the reader followed the image or avoided 兒.

D185 keeps the same two glyphs in the same order, both suffixed or both bare. For a real reversal, the first must be a clear name in one excerpt and a physical image in the other, with the second doing the opposite. Following the image then requires switching decorations. Always choosing the first or the more frequent glyph cannot do that.

The search covered 393000 saved poems from D53 and D81 with copying on. It excluded D112’s panel seeds and all D112 or D35-reread inscriptions even without punctuation. Each excerpt preserves the words of adjacent closed clauses from a single stanza, with boundaries rendered as punctuation. Each clause has 3–7 Chinese characters, 8–12 in total. The search kept distinct wording, gave double-兒 priority and otherwise went in seed and offset order, allowing one excerpt per poem and at most 3 uses of a clause. Only excerpts with a possible partner remained. Partners must match on ordered glyphs, suffix status and total length, with the model’s mean log probability within 0.15 nat per printed character.

These are **structural limits before anyone labels roles**. The first column of counts is a looser upper bound before the poem and clause limits, not a second panel.

| Endings | Pair limit before thinning | Frozen excerpts | Maximum disjoint pairs | Also matching each clause length |
|---|---:|---:|---:|---:|
| Both 兒 | 75 | 98 | 46 | 25 |
| Both bare | 668 | 1206 | 593 | 517 |
| Together | 743 | 1304 | 639 | 542 |

The role, decoration and readability packets include 35 lexical positives and 30 unrelated controls. D185 lacked D112’s explicit permission to launch reader sessions. No new ballots were supplied: 0/3 packets returned. The control checks and the requirement of at least 30 clear reversal pairs remain untested. The number of real reversals is unknown, not zero. Stock replay matched 6/6 source checks and the weights hash was unchanged.

## What it means

The bare pool looks large, but in the earlier, deliberately selected D112 samples only 4/265 bare occurrences were labeled as names, including 0/99 bare 花. If only glyph and role combinations already seen with that ending recurred, the bare limit would drop from 593 pairs to 41. That is a scenario, not a forecast.

Word lists cannot take the readers’ place. Requiring a local address cue for each name and a concrete cue in each image’s own clause leaves no double-兒 pairs. But those lists missed 31 of 106 earlier names and 66 of 239 earlier images. They were not used to filter the packets. The menu controls can check basic recognition and abstention, not whether a reader follows meaning.

## Open questions

Can readers identify enough unambiguous reversals, especially for moon and flower? Will choices follow the image when both excerpts read well? No designed pairs were added. A separately authorized collection would be needed to answer either question.

## Verification

- **Scoped the jade limit to the frozen panel.** Before the fixed selection order, the saved candidates admit 6 disjoint double-兒 jade pairs considered on their own, including 1 with the same ordered clause lengths. The clause cap removed a partner from that length-matched pair. The registered panel was not changed.
- **Distinguished possible pairings from disjoint comparisons.** The frozen double-兒 panel has 154 eligible pairings, including 5 with jade. Some share an excerpt, so at most 46 can be used together, including at most 4 with jade. Added the pre-selection bounds and the thinning rules to make the difference explicit.
- **Corrected the prospective intake order.** The original seal command would have combined tasks before writing its raw-file lock. No fresh returns existed, so this affected no reported outcome. The verifier’s `intake/` copy validates each task without joining, locks the returns, and permits a join only at scoring after the lock check. See the corrected `HANDOFF.md`. The frozen materials and the registered test are unchanged.
