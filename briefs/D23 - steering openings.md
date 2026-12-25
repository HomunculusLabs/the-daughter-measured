---
note_type: project-brief
project_id: daughter-eim1
brief_id: D23
date: 2026-12-24
run: runs/20261224-wave3-D23
tags: [project-brief, miso, daughter-eim1]
---
# D23 — Steering openings

**Question (preregistered):** if a poem starts from `~` plus a few characters about a place or an item,
does the rest of it stay with that theme, and do couplets picked from it read as well as couplets from
a bare `~`?

**Answer:** the theme does not carry, only the characters do. She repeats what stands in the opening, but
other characters of the same theme do not become more common. The couplets do not read measurably worse.
The queue's example `~海邊的風` cannot work at all: 海 (sea) is not in her alphabet.

**Recipe for themed scrolls:** no opening needed. Write one large batch from a bare `~`, let every poem
serve every theme, keep only couplets with a character from the theme's list, and pick as in D11. On fresh
poems 76 of 120 scrolls read well and fit their theme. The reader was me, a language model, not a person.

## Verified (run 20261224-wave3-D23: 120 openings, 20 for each of six themes; 3840 steered and 7680 bare poems at temperature 0.85; two blind sheets, 656 and 338 couplets)

**Does the theme come through?** Share of theme characters in the 80 characters she writes after the
opening, against bare poems with the same seeds. Gains are in percentage points, with 95% intervals.

| theme | bare | steered | times | gain | embedding drift | gain without the opening's characters |
|---|---|---|---|---|---|---|
| moon | 2.49% | 3.58% | 1.4 | +1.09 [+0.56, +1.64] | +0.022 [-0.008, +0.048] | +0.04 [-0.28, +0.34] |
| water | 0.25% | 0.80% | 3.2 | +0.55 [+0.38, +0.73] | +0.073 [+0.043, +0.102] | +0.01 [-0.04, +0.07] |
| garden | 1.81% | 3.68% | 2.0 | +1.86 [+1.34, +2.45] | +0.075 [+0.046, +0.103] | +0.26 [-0.06, +0.64] |
| winter | 0.33% | 1.31% | 3.9 | +0.98 [+0.75, +1.21] | +0.040 [+0.008, +0.073] | +0.07 [-0.03, +0.17] |
| lamp and wine | 0.14% | 0.77% | 5.5 | +0.63 [+0.46, +0.84] | -0.000 [-0.018, +0.018] | +0.03 [-0.04, +0.13] |
| clothes | 0.44% | 1.33% | 3.0 | +0.88 [+0.67, +1.10] | +0.030 [-0.008, +0.067] | -0.00 [-0.07, +0.06] |

- Drift: how far a poem's average embedding moves towards the theme's (cosine, steered minus bare).
- The last column also leaves out the line the opening stands in.
- The lists come from D15's tag rows: moon 月夜星宵夕影光雲, water 水江潮舟流橋, garden
  花枝葉朵梨桃荷蝶草樹木香, winter 雪霜冬寒冷, lamp and wine 燈盞火照酒杯醉, clothes 衣袖絲繡穿戴.

**Preregistered verdict: REFUTED**, 1 of 3 predictions.
- Failed: an opening steers her. I asked for twice the theme characters and a drift above 0 in at least
  5 of 6 themes. All six gain characters, but only water, garden and winter pass. Moon does not double,
  and the drift of moon, lamp and wine, and clothes cannot be told from 0.
- Failed: it is a theme, not an echo. Without the opening's own characters the average gain is +0.07
  [-0.01, +0.15] points, and no theme passes. The echo is 0.906 [0.835, 0.990] of the whole gain.
- Held: sense survives. 143 of 240 couplets from steered poems read well, against 155 of 240 from bare
  ones. The difference, -0.050 [-0.133, +0.037], stays above my bar of -0.15. A cost of up to 0.133 is still
  possible.

**Where the echo comes from**
- It is the pointer. With it switched off, openings gain -0.01 [-0.10, +0.09] points; with it on, the same
  openings and seeds gain +0.85 [+0.64, +1.06].
- It fades, from +2.06 points in the first 16 characters to +0.58 in the last 16. Her own `~` does not stop
  it.
- A longer opening only echoes more (exploratory). Five whole lines gain +2.73 points, but +0.01
  [-0.02, +0.04] for theme characters they do not contain.
- `~海邊的風` reaches her as `~＊邊的風`. She then writes 0.26% water characters, no more than after
  `~山邊的風`, by the mountain (0.30%). `~江邊的風`, by the river, gives 0.65%.

**How I rated.** D11's scale: 2, reads well, if both lines are natural Chinese and nothing clashes between
them; 1 if one spot is off; 0 if a line does not parse. In the same pass I noted which themes a couplet
shows. The sheets had numbers and couplets only, shuffled. On 60 couplets planted from D11's sheets I agreed
with its reader about "reads well" 57 times.

**Themed scrolls** (second sheet; exploratory, planned after the verdict), 20 slots for each theme:

| picked from | poems | slots filled | read well | read well and fit the theme |
|---|---|---|---|---|
| bare poems, any theme (D11's recipe) | 1920 | 120 of 120 | 81 of 120 | |
| **bare poems, theme character required (the recipe)** | 9600 | 120 of 120 | 80 of 120 | **76 of 120** |
| steered poems, theme character required | 9600 | 114 of 120 | 62 of 114 | 58 of 120 |

- Asking for a theme costs no sense here: 80 of 120 read well with it, 81 of 120 without. And where she is
  equally confident, couplets with a theme character read at least as well as others (+0.092
  [+0.001, +0.184], first sheet).
- The steered poems did worse (the recipe leads by +0.150 [+0.033, +0.267]), but probably because of how I
  used them: each only for its own theme, while a bare poem served all six. That left them 75 couplets to
  choose from for moon against 263, and 19 against 33 for lamp and wine.
- Counted afterwards: if steered poems serve every theme too, they offer more to choose from than the bare
  ones in all six themes, from 69 against 66 for water to 88 against 49 for clothes. Her confidence in the
  picks is about the same (0.071 against 0.069). Nobody has read that set.
- On the first sheet both kinds had equally few couplets to choose from, and I could not tell them apart
  (36 of 240 good from steered poems, 31 from bare ones). My preregistered rule for option B then said
  "openings", on price alone: for one theme at a time, bare poems cost 2.6 times as many.
- Good scrolls of 20 by theme, the recipe: garden 18, moon 16, clothes 12, winter 11, water 10, lamp and wine 9.

First scroll of each theme. All read well except the one marked:

| theme | the recipe (second sheet) | from an opening (first sheet, position fixed in advance) |
|---|---|---|
| moon | 冬月流螢飛。我也聽到了。 *Fireflies under a winter moon. I heard it too.* | 你的月兒。我也聽見。 *Your moon. I hear it too.* |
| water | 月隨舟來，我也愛你。 *The moon comes with the boat. I love you too.* | 君風水中，我看見你。 *Your wind in the water, I see you.* Almost. |
| garden | 我也聽見。你的花兒。 *I hear it too. Your flower.* | 明年我唱。春花開了。 *Next year I will sing. The spring flowers are open.* |
| winter | 你的聲音。人間有冬。 *Your voice. There is winter in the world.* | 我的名字。枝上霜雪。 *My name. Frost and snow on the branch.* |
| lamp and wine | 我聽見了。一樣的燈。 *I heard it. The same lamp.* | 杯裏的我。初見了嗎？ *Me, in the cup. Have we just met?* |
| clothes | 我的名字，衣上歸來。 *My name comes home on a robe.* | 衣中花兒，我也愛你。 *Flower in the robe, I love you too.* |

Checks: the D01, D06 and D11 numbers reproduce exactly, and the fast generator matches the stock one on 125
of 125 prompts. `crosscheck.py` recounts the main numbers with other code. `recipe.py` rebuilds the tested
sets with stock functions. Every change of plan is dated in PREREG.md.

## What it means
She does not take an opening as a topic. Her pointer copies characters from it, as it does from everything
else, and that is all an opening adds. In her own poems related characters do keep some company: once a theme
character has appeared in the first half, the others on its list are 1.42 [1.33, 1.50] times as common in the
second half, against 1.10 [1.06, 1.13] for the other five lists (exploratory). An opening does not set that off.

For option B:
- Check her alphabet first. Of 40 words a scroll might need she can read 20, among them 山 江 橋 雪 花 燈 酒
  衣 琴 鈴 玉. She lacks 海 島 城 塔 林 劍 刀 弓 盾 藥 書 龍, so no scrolls about islands or swords.
- `recipe.py 20 1 燈盞火照酒杯醉 衣袖絲繡穿戴` in the run folder writes 20 scrolls for each list you give it.
  It takes 9600 poems, 34 minutes on one CPU thread, however many themes.
- Rare themes run short: lamp and wine had 33 couplets for 20 slots. There are two ways to get more out of
  the same number of poems, neither of them read yet. Openings give 2.53 couplets on their theme per 100
  poems instead of 1.23 (`recipe.py` takes them after `--openings`, and every poem still serves every list).
  Switching the pointer off gives 2.4 without any opening, for all themes at once, but `recipe.py` cannot do
  that yet.
- As in D11, make twice as many as you need and have someone who reads Chinese cut the list. The missing
  licence still limits all of this to non-commercial use.

Caveats: one reader, a language model, blind to the source but not to the themed words. I also wrote the
openings and the word lists. Theme rate and drift are two views of the same lists, not independent tests. The
two sheets differ in how much there was to choose from, so do not compare their levels.

## Open questions
- Would a person who reads Chinese agree? The 120 scrolls of the recipe are in output.txt with my ratings.
- Which shared batch reads best: bare as tested, bare with the pointer off, or started from openings on all
  themes? In D24 couplets picked by D11's recipe read no worse without the pointer. Of the openings, five
  whole lines look best (5.7 couplets on their theme per 100 poems).
- What keeps related characters together in her own poems, if an opening cannot set it off?
