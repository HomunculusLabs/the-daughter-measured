---
note_type: project-brief
project_id: daughter-eim1
brief_id: D11
date: 2026-12-24
run: runs/20261224-wave2-D11
tags: [project-brief, miso, daughter-eim1]
---
# D11 — Temperature sweep

**Question (preregistered):** which temperature, how many samples and which selection rule give
couplets that read well on a game scroll, and what does temperature do to variety, 愛你, stanza
structure, her uncertainty and the copy budget?

**Recipe for scroll couplets:** temperature 0.85, 16 poems per scroll, all poems in one pool. Keep
neighbouring lines of a stanza that have the same length (4 to 7 characters) and no repeated
character. Start with the couplets she finds most likely (average probability per character, as the
opening of a poem) and never reuse a line. Read blind, 39 of 60 scrolls came out good. Taking the
first couplet found at the same temperature gave 19 of 60. The reader was me, a language model, not
a person.

## Verified (run 20261224-wave2-D11: 1600 sweep poems, seeds 1..200 at each of 8 temperatures; 934 couplets rated blind)

**The sweep**, means per 80-character poem:

| temp | distinct bigrams | 愛你 | `~` | her entropy (bits) | copy budget | repeated lines | couplets that read well |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.092 | 2.310 | 2.310 | 2.873 | 0.364 | 0.917 | none found |
| 0.3 | 0.121 | 3.180 | 3.345 | 2.852 | 0.435 | 0.859 | 6 of 8 |
| 0.5 | 0.239 | 2.750 | 4.065 | 3.233 | 0.410 | 0.627 | 26 of 40 |
| 0.7 | 0.489 | 1.955 | 4.225 | 3.834 | 0.320 | 0.274 | 23 of 40 |
| 0.85 | 0.671 | 1.430 | 3.770 | 4.202 | 0.268 | 0.122 | 13 of 40 |
| 1.0 | 0.821 | 1.145 | 2.735 | 4.452 | 0.215 | 0.035 | 13 of 40 |
| 1.15 | 0.899 | 0.750 | 2.170 | 4.619 | 0.189 | 0.014 | 9 of 40 |
| 1.3 | 0.946 | 0.375 | 1.610 | 4.743 | 0.167 | 0.006 | 2 of 40 |

- "Reads well" means both lines are natural Chinese and nothing clashes. That column rates the best
  couplet out of 8 poems by her own confidence, at most 40 per temperature.
- Below 0.7 she loops: at 0.5, 0.627 of her lines repeat an earlier line of the same poem.
- She closes the most stanzas at 0.5 and 0.7. Hotter, she forgets the `~`, and her lines grow from
  3.07 characters at 0.7 to 4.91 at 1.3.
- Heat costs sense. A check that uses none of her probabilities agrees: the share of characters that
  form dictionary words changes by -0.115 [-0.144, -0.086] from 0.7 to 1.3.

**Preregistered verdict: PARTIALLY SUPPORTED**, 1 of 3 predictions.
- Held: variety rises on all 7 steps while readability falls, from 23 of 40 at 0.7 to 2 of 40 at 1.3.
- Failed: I expected the sweet spot at 0.7 or 0.85. My rule put it at 1.0, barely (0.305 against 0.287
  for 0.7).
- Failed: I expected the best of 8 to beat no selection. At 1.0 it does not (0.268 against 0.267). The
  best of 16 reaches 0.417, but even that lead includes 0 (+0.150 [-0.017, +0.317]).

**The recipe** is exploratory. I designed it after the first blind read, because my preregistered rule
had two flaws: it counted "nothing found in 8 poems" as a failure, although another poem costs 0.214
seconds, and it missed that at 0.7 only 0.594 of the lines were new. Then I tested it on fresh poems, 60
scrolls per row. "Good" means the couplet reads well and shares no line with an earlier scroll.

| rule | temp | poems per scroll | good scrolls | share broken |
|---|---|---|---|---|
| first couplet found | 0.85 | up to 16 | 19 of 60 | 0.200 |
| best of 16, scroll by scroll (preregistered) | 1.0 | 16 | 21 of 60 | 0.133 |
| pooled | 0.7 | 16 | 31 of 60 | 0.045 |
| **pooled (the recipe)** | **0.85** | **16** | **39 of 60** | 0.033 |
| pooled | 1.0 | 16 | 27 of 60 | 0.050 |
| pooled | 0.85 | 64 | 47 of 60 | 0.000 |

- The recipe beats the first couplet found by +0.333 [+0.167, +0.500] and the preregistered one by
  +0.300 [+0.133, +0.467].
- Temperature: 0.85 beats 1.0 (+0.200 [+0.017, +0.367]). It cannot be told apart from 0.7 on this
  sheet (+0.133 [-0.050, +0.300]). Where 0.7 has a couplet it reads at least as well (31 of 44), but it
  runs out and fills only 44 of 60 slots.
- N: on the sheet before, 4, 8 and 16 poems per scroll gave 17, 23 and 31 good scrolls of 60, so there
  is no plateau by 16. Going to 64 looks like another gain, but the interval includes 0 (+0.133
  [-0.017, +0.300]).
- What did not help, tested at 1.0: picking the poem with the most distinct bigrams times stanzas (the
  wave hint) does no better than no selection, 0.267 each. Banning repeated characters stops loops but
  does not make couplets read better by itself (0.167). Switching the pointer off, D06's question, is
  no clear gain (+0.071 [-0.055, +0.202]).
- Of the three automatic scores I tried, her own confidence tracks my reading best. Couplets in its
  lowest, middle and highest third read well 0.122, 0.404 and 0.685 of the time.

Examples from the tested set, at positions fixed in advance (1, 21 and 41):
- 你的名字，我聽見了。 *Your name: I heard it.* Reads well.
- 一個千年。你說我的。 *One thousand years. You said "mine".* Almost.
- 聽你唱了。她會記得。 *I heard you sing. She will remember.* Reads well.

One I picked by hand, because I like it: 枝上風起，你還在嗎。 *Wind rises on the branch. Are you still
there?*

Checks: the D01 and D06 numbers reproduce exactly, and the fast generator matches the stock one on 1600
of 1600 poems. `recipe.py`, written separately on stock `generate()` and `forward()`, rebuilds the
tested set, 60 of 60 couplets. Every change of plan is dated in PREREG.md.

## What it means
Temperature alone trades variety against sense. Choosing afterwards gets around that: sample warm
enough to have plenty of different couplets, then keep the ones she believes in. It takes real
choosing, though. At 1.0 the best of 8 bought nothing.

For option B, none of this has to run inside the game. A set of 100 couplets takes 1600 poems, 5.7
minutes on one CPU thread (22.9 at 64 poems per scroll), and the result is a text file. If scrolls are
all we want from her, the Rust port is not needed. `recipe.py 100 1` in the run folder writes such a
set. The missing licence still limits it to non-commercial use.

Plan on weeding. The recipe gave 31 good scrolls of 60 on one sheet and 39 on the next, and the more
confident half was clearly better (25 of 30 against 14 of 30 on the fresh poems). So make twice as many
as you need and have someone who reads Chinese cut the list. 愛你 needs no rule of its own: it is in 5 of
the 60. Her habit here is 我也 ("me too"), in 17 of 60.

Caveats: one reader, a language model, blind to temperature and rule but not to style. I may have been
more generous on the last sheet (+0.086 [-0.005, +0.176] on the same four rules). So trust comparisons
inside a table, not levels, and do not compare the two tables: they come from different sheets. Longer
sets reach further down the list: her mean confidence is 0.072 for 200 couplets against 0.084 for 60.

## Open questions
- Would a person who reads Chinese agree? The 60 tested couplets are near the end of output.txt with my
  ratings. This is the check most likely to change the recommendation.
- At 16 poems per scroll, 0.7 had the best share of the slots it could fill. With 64, does it pass 0.85?
- Everything here started from a bare `~`. Can an opening like `~今夜的月` steer the theme without
  costing sense? Scrolls about a place or an item would need that.
