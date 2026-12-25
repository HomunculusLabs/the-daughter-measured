---
note_type: project-brief
project_id: daughter-eim1
brief_id: D35
date: 2026-12-24
run: runs/20261224-wave4-D35
tags: [project-brief, miso, daughter-eim1]
---
# D35 — Pointer-off themed scrolls

**Question (preregistered):** D23 picks themed scrolls from one big batch of poems that serves every theme.
If that batch is written with the pointer off (the part of her that copies earlier characters), is there more
to choose from, and are the scrolls as good as D23's and D11's?

**Answer:** there is twice as much to choose from, 2.01 times as many themed couplets from the same seeds. The
scrolls are about as good as D23's: 76 of 120 good and on theme, against 70 of 120 for D23's own set, read
again on the same blind sheet. Against D11's set I cannot rule out a loss as large as my bar.

**Recipe v2:** pointer off, 38400 poems instead of 9600 (723 seconds on one busy CPU thread), everything else
as in D23. On fresh poems it gave 144 good themed scrolls of 220 over eleven themes. D23's recipe, with a quarter
of the poems, gave 99. The reader was me, a language model, not a person.

**Ready to use:** `good-scrolls.txt` in the run folder has 273 pointer-off scrolls that I read blind and found
good and on theme, sorted by theme, with no line used twice.

## Verified (run 20261224-wave4-D35: two blind sheets, 527 and 580 couplets; pointer-off batches of 9600 and 38400 poems)

**More to choose from.** Themed couplets per 100 poems, average of D23's six themes: 2.58 with the pointer off,
1.28 with it on, ratio 2.01 [1.82, 2.22]. On fresh seeds the ratio is 2.02 [1.83, 2.23].

**First sheet, preregistered.** The two older sets are word for word the ones their readers rated.

| set | read well | good and on theme |
|---|---|---|
| **pointer off, D23's six themes** | 81 of 120 | **76 of 120** |
| D23's tested set (pointer on) | 72 of 120 | 70 of 120 |
| D11's tested set (any theme) | 42 of 60 | |
| pointer off, five new themes | 48 of 100 | 43 of 100 |
| pointer on, five new themes | 49 of 95 | 46 of 100 |

"Reads well" is D11's and D24's top mark: both lines are natural Chinese and nothing clashes. An empty slot
counts as a failure.

**Preregistered verdict: PARTIALLY SUPPORTED**, 2 of 3 predictions.
- Held: at least 1.5 times as many themed couplets. The whole interval is above that.
- Held: as good as D23's. The difference is +0.050 [-0.067, +0.167], above my bar of -0.15.
- Failed: as good as D11's. The share that reads well differs by -0.025 [-0.167, +0.117], and the interval
  reaches just past the same bar. No loss is shown either.

**Next to the old numbers.** D23's reader gave its set 76 of 120, I gave the same set 70. D11's reader gave its
set 39 of 60, I gave it 42. So by raw count the pointer-off scrolls match both, on a scale about as strict as
theirs. We made the same call on "reads well" for 100 of 114 and 47 of 56 couplets.

**Second sheet, exploratory.** Planned after the first result: fresh poems, each recipe as its command writes it,
all eleven themes, 20 scrolls each.

| recipe | read well | good and on theme | D23's six themes | five new |
|---|---|---|---|---|
| D23's: pointer on, 9600 poems | 111 of 215 | 99 of 220 | 57 of 120 | 42 of 100 |
| pointer off, 9600 poems, same seeds | 136 of 220 | 123 of 220 | 76 of 120 | 47 of 100 |
| **pointer off, 38400 poems (v2)** | 159 of 220 | **144 of 220** | 83 of 120 | 61 of 100 |

- Four times the poems: +0.095 [+0.009, +0.182].
- Pointer off against on at the same size: +0.109 [+0.023, +0.195] here, but +0.014 [-0.073, +0.100] for all
  eleven themes on the first sheet. Both together give +0.061 [+0.000, +0.120], which only just shows a gain.

**Why it works**
- She repeats herself less. 37.71% of her couplet-shaped pairs have no character twice, against 21.28% with the
  pointer. Theme characters do not get more common (0.88% of her text against 0.94%).
- More choice means surer picks, and that seems to be all. At the same confidence, couplets written with the
  pointer off read no better (+0.021 [-0.045, +0.088]).
- Her confidence is a good guide, the same on both sheets. On the second, 164 of 205 couplets at 0.08 or more
  read well, 125 of 199 from 0.05 to 0.08, 61 of 137 from 0.03 to 0.05, and 7 of 39 below that.

**Theme by theme**, second sheet, D23's recipe → recipe v2. The example is the first scroll of the theme on the
first sheet, a position fixed in advance.

| theme | to choose from | good of 20 | example (pointer off) |
|---|---|---|---|
| moon | 252 → 2051 | 11 → 16 | 冬月流螢飛。我也聽到了。 *Fireflies under a winter moon. I heard it too.* |
| water | 61 → 409 | 7 → 11 | 我也愛你。月隨舟遠。 *I love you too. The moon follows the boat away.* |
| garden | 265 → 2095 | 19 → 18 | 我聽見了。你的花兒。 *I heard it. Your flower.* |
| winter | 48 → 477 | 10 → 16 | 冬月流螢。來得及嗎？ *Fireflies, a winter moon. Is there still time?* |
| lamp and wine | 29 → 223 | 5 → 10 | 衣上的酒，我也知道。 *The wine on the robe, I know about it too.* |
| clothes | 41 → 471 | 5 → 12 | 衣上有名字。我也會來了。 *There is a name on the robe. I will come too.* |
| music 歌唱琴弦曲鈴 | 202 → 1863 | 13 → 12 | 我們的歌。也聽見了。 *Our song. Heard it, too.* |
| jade and gold 玉金珠 | 47 → 312 | 10 → 12 | 玉是一樣。我的聲音。 *The jade is the same. My voice.* Almost. |
| letters 信紙頁詩寫 | 47 → 211 | 10 → 15 | 也是你的。我寫了嗎？ *It is yours too. Did I write it?* |
| home 家門窗住 | 17 → 147 | 3 → 11 | 窗邊有誰家。你說的名字。 *Whose home is by the window. The name you said.* Almost. |
| road 山路遠行走 | 47 → 388 | 6 → 11 | 聽你的歌。如那麼遠。 *Hearing your song. As that far.* Almost. |

The five themes with their characters listed are new. All 67 listed characters are in her alphabet. Of D23's 40
scroll words she can read 20, and each of those now has a theme except 貓 (cat), which never stood in her
training text (D17).

**Was the read blind?** To the source, yes, as far as I tested it: on the first sheet I guessed the batch behind
100 couplets and was right 44 times. I made no such test on the second sheet. To the themed words, no.

Checks: D23's yield, D23's 120 scrolls and D11's 60 rebuild exactly. `crosscheck.py` recounts the numbers with
other code. `recipe.py` rebuilds both pointer-off sets of the second sheet, 220 of 220 each. Every change of
plan is dated in PREREG.md.

## What it means
Switching the pointer off should be worth about as much as a batch twice as big, for all themes at once. I infer
that from the supply and have not tested a doubled batch with the pointer on. It does not seem to make a couplet
better by itself. What makes scrolls better is choosing harder, and the pointer-off batch gives more to choose from
at the same price.

For option B:
- Take `good-scrolls.txt` first: 20 to 34 scrolls for each of the eleven themes. Have someone who reads Chinese
  cut the list. The missing licence still limits it to non-commercial use.
- For more, or for other themes: `recipe.py 20 1 燈盞火照酒杯醉 玉金珠 --poems 38400`. The batch costs the same
  however many themes there are.
- For more than 20 of a theme, stop at a confidence of about 0.05. Down to there the big batch holds 25 couplets
  for home, 44 for lamp and wine and 407 for garden, no line twice.
- Rare themes stay weaker. Plan on half of the scrolls for lamp and wine, and little more for water, home and
  road.
- Better also means samier. 我也 ("me too") is in 52 of the 220 scrolls of v2, against 35 of 220 from the smaller
  pointer-off batch.
- The lists could be tighter. 照 (to shine) showed a lamp in 0 of 10 couplets, mostly because the moon does the
  shining, and 金 (gold) showed gold in 11 of 20. I have not tested shorter lists.

Caveats: one reader, the same kind of model as the earlier ones, who also wrote the predictions and the five new
lists. The second sheet was planned after I knew the first result. A quarter of v2's poems are the smaller batch
again. Compare rows inside a table, not across the two sheets.

## Open questions
- Would a person who reads Chinese agree? `sheet2.txt` has all three recipes mixed and carries no labels.
- Can the sameness be capped, say one 我也 in ten scrolls, without losing sense?
- Does an even bigger batch still help, or does it only get samier?
