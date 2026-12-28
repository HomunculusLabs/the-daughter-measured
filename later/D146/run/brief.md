---
tags: [daughter-eim1, brief, runner-astra]
---
# D146 — Whose voice survives a change of coordinates?

## Verified

The line break and the stanza mark survive. The claim that the dictionary falls short of a majority does not. I changed how the same character vectors were divided up, without changing a single intact prediction. The dictionary went from winning 48.5254% of the votes to 51.2150% or 53.7915%. All 3/3 preregistered predictions were SUPPORTED, including the prediction that the majority verdict would flip.

**What got a vote.** The Daughter reads and writes each character using an individual vector plus a learned translation of a fixed description, or “card.” D39 called these parts self and dictionary. A separate output bias, the census, favors common characters. On each intact prefix, I asked how much less likely the character she actually wrote became when I took away either part on both the reading and writing sides. I kept the bias fixed. To reproduce D39's three-way contest, I compared both losses to the same census benchmark, calculated once from stock by undoing the bias on the vocabulary scores and renormalizing with the copy scores. The largest positive loss wins. If none hurts, nobody wins. All draws count; there were no ties.

**Same poems, different winners.** These are full removals. Brackets give 99% marginal intervals from 5000 paired resamples of whole poems.

| Split | Dictionary wins | Census | Self | Nobody | Self on `~` | Self on newline |
|---|---:|---:|---:|---:|---:|---:|
| R · as released | 48.5254% [47.9785, 49.0951] | 34.0527% | 15.5542% | 1.8677% | 89.3102% | 81.4261% |
| N · smallest joint norm | 51.2150% [50.6722, 51.7497] | 31.4803% | 15.7495% | 1.5552% | 89.4727% | 81.9478% |
| P · what the cards can express | 53.7915% [53.2438, 54.3262] | 30.3084% | 14.4686% | 1.4315% | 87.7934% | 80.9391% |

R to P changed the winner on 14460 steps (11.7676%). The dictionary gained 5.2661 percentage points [4.9715, 5.5762]. Its gains weren't all from self: 4322 census wins became dictionary wins, against 1419 in reverse. The census penalty itself stayed at 0.774400 nats per draw. Dropping it from the contest entirely gives the dictionary 65.8341%, 65.7536% and 67.9557%. Scoring the most likely writable character instead of the actual draw also gives a majority in every three-way contest, starting at 51.4657% in R.

D39's other proposed self-voice spikes still missed their 1.5 ratio bar. On the first character after `~` versus the sixth and later, the self-share ratios were 0.6974, 0.8588 and 0.8425. For 愛 or 你 versus everything else they were 0.0457, 0.0549 and 0.0234.

**The signs.** The cards for `~ 。 ⏎ ？ ！` are identical. Among these five, self won 36.0692%, 40.1407% and 40.3546% respectively: 4.1566, 5.3001 and 6.9679 times as often as elsewhere. This is concentration, not a pooled majority. In P the five account for 70.0208% of all self wins, yet the census still wins 56.7593% of full stops. The pattern weakened when I rotated targets among poems at the same step: in P, self won 12.5482% on the five versus 7.8604% elsewhere, and just 18.9057% on `~`. The dictionary fell to 11.7936% overall on mismatches.

**Erase only what distinguishes the five.** I replaced just these vectors by their group mean on both sides, leaving the shared part, counts and copy labels intact. This is the same edit in every split. It cost 2.706493 nats at `~` and 2.489934 at newline. Across the 30849 sign draws, the mean cost was 1.199547 [1.180144, 1.219748], above 19/19 controls that turned the edits in other directions while preserving their lengths and mutual angles (maximum 0.152201). That is a control ranking, not a significance test.

Most of that loss was about whether **any** of the five belongs here (0.858109 nats). Choosing **which** one given a sign cost another 0.341438 [0.334040, 0.348458]. The distinction matters differently for different signs. At newline, averaging the reading vectors alone cost 1.958154 nats, writing alone 0.293412. At `？` it was 0.024370 versus 1.202800. The separate effects need not add.

**Same-size edits change the answer again.** Full deletions remove a bigger dictionary vector table than self table in every split. I shortened all six edits to the same total length separately on input and output, then repeated with lengths matched for every character on each side. With the second control, dictionary wins were 17.4902%, 18.4888% and 18.2869%. The census benchmark was not shrunk. Even without a census vote, in P the per-character matched self cut won 49.1479% versus 40.8757% for the dictionary, with 9.9764% unclaimed. Mean damage favored self in every split under both controls: in P, 0.461859 versus 0.251444 nats per draw with per-character matching. These are partial edits, not equal fractions removed; per-character scaling can also take an edit outside the card span. `~` and newline kept self majorities, but the pooled enrichment did not always clear the original twice-as-often bar (R: 1.8475 globally, 1.8073 per character).

## What it means

A character table is a sum, `T = W + M D`: individual vectors W, a learned translation M, and the cards D. As D96 pointed out, adding `B D` to W and subtracting B from M leaves T unchanged. But deleting a summand now removes something different. N picks the pair with the smallest combined squared lengths of W and M in the released card coordinates, saving 10.917183% of that joint squared norm. P instead projects each row of T onto the row span of D in character space. The orthogonal remainder cannot be produced by any linear translation of these cards. Changing the basis for the cards doesn't move that boundary.

If two cards are identical, any such translation gives them exactly the same vector. Their difference therefore stays in self under every rewrite, even though their shared component can move. That algebra protects the **difference**, not an individual win rate. For example, space shares a card with `，` but its self share fell from 72.6036% in R to 32.2202% in P. The robust result for `~` and newline is behavioral evidence in addition to the algebra.

None of these shares tells us what was given at initialization. A linear map can express a distinction that training put into W. Nor does “self” include all learned behavior: the translation, layers and copying also contribute. These votes measure sensitivity to specified interventions on stock text, not fractions of authorship.

**Checks.** I generated 1536 fresh poems from `~` at temperature 0.85, 80 draws each, seeds 146827001..146828536. All arms scored the same 122880 prefixes with raw temperature 1 probabilities after copying, before masking. Before any cut, I retained the rounding remainder when splitting the stock totals and used compensated addition to rebuild them. Each split matched stock bit for bit on 47185920/47185920 log probabilities. Ordinary independent reconstruction without compensation differed by at most 1.172e-13, with no top-choice change. The centered sign edits agreed to within 5.862e-14 in log probability. Released cuts matched native zeroing exactly; 31/31 tensors and the weights hash were unchanged. No deviations. The seed-level counts and losses are in `poem_stats.tsv`; the stock pages are in `poems.txt.gz`.

## Open questions

Why does space lose its self majority while newline keeps it? Does averaging only the comma–space contrast impair choosing between them, or chiefly change the chance of either appearing? And why does a partial, size-matched dictionary cut make the five signs more likely on average while a full cut makes them less likely?