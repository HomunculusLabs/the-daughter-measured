# PREREG — D35: themed scrolls from one batch written without the pointer

Run: 20261224-wave4-D35 (wave-4 worker, CPU, 1 thread, nice 15). Written 2026-12-24 11:59 EST, before any
D35 model code was written or run. Only themes.py existed: it checks the word lists against her alphabet and
touches no model.
Weights sha256: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`
Queue item (verbatim): "D35 — Themed scrolls from a bare pointer-off batch (D23 + D24 leads): a bare ~ with
the pointer off yields 2.4 themed couplets per 100 poems vs 1.2, all themes at once; D24 found recipe couplets
read no worse pointer-off. Generate the shared batch, extract themed scrolls for ≥6 themes, blind-read, compare
against D11/D23 — the option-B scroll recipe v2."

## Question
D23's recipe for themed scrolls writes one big batch from a bare `~` and keeps the couplets that show a word of
the theme. If that batch is written with the pointer off, are there more couplets to choose from, and are the
scrolls picked from it as good as D23's and D11's?

## Already known (not predictions)
- D23: 2.4 themed couplets per 100 poems with the pointer off, on only 960 poems; 1.23 with it on, 7,680
  poems. Clean couplets of any kind 35.7 against 20.5. Its recipe (9,600 poems, pointer on, 20 scrolls for each
  of six themes) gave 76 good themed scrolls of 120; 80 of the 120 read well. Rare themes ran short: 33 couplets
  to choose from for the 20 lamp-and-wine slots.
- D24: D11's recipe without themes, 1,920 poems: 63 of 120 read well with the pointer off, 54 of 120 with it on
  (+0.075 [-0.050, +0.200]). 741 against 381 couplets to choose from.
- D11: its tested book, 60 scrolls, 39 read well.
- **The level belongs to the reader and the sheet.** The same recipe, pointer on, scored 39 of 60 on D11's
  sheet and 54 of 120 on D24's. So 39 of 60 and 76 of 120 cannot serve as bars for a new sheet. D11's 60 and
  D23's 120 scrolls therefore go onto my sheet, word for word, and are read again among the new ones.
- D17: 貓 (cat) never occurs in her training text.
- I have read the briefs D11, D15, D23 and D24, and with them about twenty example couplets with their
  ratings. I have not seen the lists of picks in any output.txt, any other reader's sheet or ratings, or any
  couplet for the five new themes.

## Batches
| batch | pointer | poems | source |
|---|---|---|---|
| OFF | off (D06's cut) | 9,600 | written in this run |
| ON | on | 9,600 | D23's saved batch (poems2.json.gz, "bare"), spot-checked here |

Both: prompt `~`, temperature 0.85, 80 characters (D11's settings), seeds 260000..269599. Same seeds, so the
pointer is the only difference.

## Themes (themes.py, sha256 `c91b6b825a9410f5d368872cf8ef74f5e20ece30e867ddd9938ff996d5c54140`)
All 67 listed characters are among her 384. Of D23's 40 scroll words she can read 20, and every one of them
except 貓 now has a theme.
- **D23's six, unchanged:** moon, water, garden, winter, lamp and wine, clothes.
- **Five new:** music 歌唱琴弦曲鈴, jade and gold 玉金珠, letters 信紙頁詩寫, home 家門窗住, road 山路遠行走.
  Share of her training text: music 1.62%, road 0.23%, jade and gold 0.20%, letters 0.18%, home 0.12%. Home is
  rarer than anything D23 tried.

## Scrolls
D23's rule, word for word: two neighbouring lines of one stanza, same length, 4 to 7 characters, no character
twice, at least one character of the theme's list (not inside an excepted word). The themes take turns with the
couplet the intact model is surest of (D11's confidence), and no line is used twice. 20 slots per theme.
D23 also barred the lines of its own openings. Both batches keep that bar here, and the script prints how many
picks it changes.

| arm | from | slots |
|---|---|---|
| OFF6 | OFF, D23's six themes | 120 |
| ON6 | D23's tested set, word for word (its reader: 76 good) | 120 |
| OFF5, ON5 | each batch, the five new themes, from the lines its six left over | 100 each |
| HALF6 | the first 4,800 OFF poems, D23's six themes | 120 |
| BOOK | D11's tested book, word for word (its reader: 39 read well), no theme | 60 |

A **good themed scroll** is D23's: rated 2, and the reader, blind, finds that it fits the slot's theme. An empty
slot is a failure.

## Predictions
- **P1, yield.** Themed couplets per 100 poems, average of D23's six themes: OFF has at least 1.5 times as many
  as ON on the same seeds. The 95% interval of the ratio has to stay above 1.5.
- **P2, as good as D23's.** Good themed scrolls, OFF6 minus ON6, both read by me on one sheet: the 95% interval
  stays above -0.15, the smallest difference this lane treats as worth having (D11, D23, D24).
- **P3, as good as D11's.** Share that reads well, OFF6 minus BOOK, same sheet: the 95% interval stays above
  -0.15. This asks what a theme costs against D11's scrolls, which could be about anything.

My odds: P1 90%, P2 90%, P3 70%. Point guesses, no verdict weight:

| | guess |
|---|---|
| themed couplets per 100 poems, OFF / ON / ratio | 2.2 / 1.2 / 1.8 |
| lamp and wine, couplets to choose from | 60 (D23: 33) |
| good themed scrolls OFF6 / ON6 / HALF6, of 120 | 84 / 76 / 76 |
| reads well OFF6 / BOOK | 0.72 / 0.68 |
| good themed scrolls OFF5 / ON5, of 100 | 58 / 48 |
| source guessed right (S6) | 0.52 |
| same call on "reads well" as the earlier readers | 0.90 |

## Verdict rules, checked in this order
1. REFUTED: the interval of P1's ratio reaches down to 1 (no more to choose from), or P2's interval lies
   entirely below 0 (clearly worse scrolls than D23's).
2. SUPPORTED: P1, P2 and P3 all hold.
3. PARTIALLY SUPPORTED: anything else.
"No difference found" is a valid result and will be said in those words.

## Rule for option B, fixed now
- Pointer off replaces D23's recipe if P1 holds and P2's interval is not entirely below 0.
- The brief says "better scrolls" only if good themed scrolls over all eleven themes (OFF6 + OFF5 minus
  ON6 + ON5) have their interval above 0. Otherwise it says that this read cannot tell them apart.
- A theme with fewer than 10 good scrolls of 20 is named as weak.

## Blind read
- One sheet with the couplets of all arms, identical texts merged, shuffled: a number and a couplet, nothing
  else. The key is never written down; it is recomputed from the seeds.
- Until the ratings are in, the script prints gates and sizes only. No yield, no couplet with its source.
- The reader is the worker writing this (an Opus 5.6 subagent), not a person. No second reader is allowed here.
- **Rubric: D24's**, which is D11's scale word for word:
  - 2, ready: both lines are natural Chinese that a reader would accept in a simple modern or classical love
    poem, and nothing clashes when they are read together. They need not be clever.
  - 1, almost: understandable, but one spot is off: an odd collocation, a missing word, a fragment, or two fine
    lines that do not belong together.
  - 0, broken: at least one line does not parse or means nothing.
- Conventions the lane settled on, taken over before reading:
  - 你的名字 / 我的名字 belongs when the other line can be about a name (known, heard, remembered, lasting; asked
    for, dreamt, sung, owned), or is an image it can stand for. Otherwise 1.
  - 我愛你的 is natural speech. 你的時候 / 我的時候 is a fragment, at most 1. Odd numbers and counters are 1.
- **Theme letters**, same pass, D23's rule: every theme the couplet would fit as scroll text because it shows at
  least one image from it in its real sense. m moon and night, w water, g garden, c cold and winter, l lamp and
  wine, s clothes, u music and singing, j jade, gold and pearls, t letters, paper and writing, h house, door and
  window, living somewhere, r mountain, road, walking, being far away. `-` for none.
  - Tonight, last night and tomorrow evening count as night. 光 or 雲 alone is not a moon and night couplet. 冬月
    counts for both. A word used only in a comparison gets no letter.
- Read in parts; each part is rated and saved before the next is opened. Number, rating, first two characters,
  letters go to ratings.txt; the script aborts on a mismatch. Hashes of sheet and ratings are logged below before
  unblinding. No rating changes after that.
- Couplets that stand in the briefs D11, D23 or D24 are ones whose source I may know. They stay in their arms.
  P2 and P3 are printed once more without them, and they do not count for agreement with earlier readers.

## Secondary (no verdict weight)
- S1. OFF minus ON for the five new themes alone, and for all eleven (220 slots per arm).
- S2. Raw counts next to the earlier readers': D23's 76 of 120 and D11's 39 of 60. Agreement with those readers
  on the couplets they rated.
- S3. Supply: couplets to choose from, empty slots and good scrolls for every theme.
- S4. Why: mean confidence of the picks, and good scrolls in rounds 1 to 10 against 11 to 20.
- S5. Half the price: HALF6 minus ON6.
- S6. Was I blind? After the ratings are locked, 50 couplets that only OFF has and 50 that only ON has, shuffled;
  I guess the batch. Right guesses against 0.5.
- S7. What raises the yield: clean couplets of any kind, share of them with a theme character, theme characters
  in the text, lines of 4 to 7 characters.
- S8. Sameness: how many scrolls of OFF6 and ON6 lean on her habits (我也, 名字, 聽見 or 聽到, 愛你).
- The brief's examples are slot 1 of OFF6 and OFF5 for each theme, good or bad.

## Statistics
D23's: shares of slots by bootstrap inside each theme, Wilson intervals for single shares; the yield ratio by
resampling seeds, both batches together. 10,000 resamples, seed 0.

## Gates (abort on failure)
- The batched generator equals stock `generate()`, pointer on (8 seeds), and D06's second route through stock
  forward, pointer off (24 seeds). D06's anchors come back for seeds 1..20: 0.693 4.295 3.700 0.950 with the
  pointer, 0.832 4.647 3.750 1.000 without.
- D23's number itself: its 960 pointer-off poems, written again, give 2.4 themed and 35.7 clean couplets per 100.
- 128 poems of D23's saved batch are identical when written again. From that batch my picker rebuilds its tested
  set, 120 of 120 in order. From D11's seeds it rebuilds D11's book, 60 of 60 in order.
- Weights hash the same before and after.

## Compute
About 11,900 poems, one process, one thread. Minutes, not hours; the box is busy (load 30 on 16 cores).

## Known limits, stated up front
- One reader, a language model of the same kind as the earlier ones, who also wrote the predictions and picked
  the five new lists. Blind to the source, not to the themed words.
- 120 slots per arm resolve a difference of about 0.12. Smaller ones will not show.
- One batch per condition. A different batch would give other scrolls.

Every number in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 12:07 EST, before the sheet was opened. The header first said 12:01, a guess made while typing; the file
  was saved at 11:59 and now says so. All gates passed on the first run (output-stage1.txt). The report code ran once
  on random ratings with its output thrown away unread (`--dry`; I looked for an end, a traceback and `nan`), so that no
  bug would force changes after unblinding. Code frozen for the read:
  - analyze.py `c0bb69b24bb73cf5efa5f9f4cb2da399143b2b925099c8432f36f82fdbf0b80b`
  - sheet.txt `7ba177ff53ef324484c587d9f19768ca7dd898c2cc33c60e7995442e57790716`, 527 couplets
  - poems-off.json.gz `5b668b09ceb61c1de2910311d44b65f999c3900a32a0298132ab6d91b13e7ceb`
- 2026-12-24 12:12 EST, blind read finished, before unblinding: 527 couplets in five parts, each rated and saved before
  the next was opened. analyze.py and sheet.txt still have the hashes above.
  - ratings.txt `91b128ef50c96d6b1b242a1c55dff9a03b622dce0d1cb0d0082746fe76df5846` (ratings-1.txt to ratings-5.txt joined)
  - Conventions I settled on while reading, applied to every item:
    - 唱你 / 唱我 ("sing you", "sing me") is an odd collocation, so 1. 唱我的名字 is fine. 月的時候 and 花的時候 lack a
      verb, so 1, like 你的時候.
    - 一杯二月, 一盞風聲 ("a cup of February", "a lampful of wind") are read as poetic measures, not as odd counters.
    - A plain line such as 我也知道 belongs next to an image unless the two clash.
    - Letters: "X is Y" gets the letter (我是花兒), "X is like Y" does not (月如鈴). 誰家 is a household, 漢家 is not. 玉 as a
      thing or a name counts for jade, 玉 as an adjective for hair or the moon does not. 遠 counts for the road when it is
      about place, not about time. A shining moon (照) is no lamp.
- 2026-12-24 12:14 EST, guesses made, still before unblinding (S6). 50 off, 50 on. I went by style, not by quality, because
  guessing "good, so pointer off" would only repeat my ratings: her habit words (我也, 月兒, 冬月) made me say "on", unusual
  words "off".
  - guess-sheet.txt `1bf9c419d7bb1aca44b975307cc69dbeb9b9c7f7e4d0b1e2b2fb67747dab191c`
  - guess.txt `69a8c5e83cab4e33639b07200c570e1cc921ba18c84bd9ee7a148c0b92df33f6`
- 2026-12-24 12:17 EST, after unblinding. output-stage3.txt is the output of the frozen code and holds the preregistered result:
  **PARTIALLY SUPPORTED**, 2 of 3. P1 held (2.01 times as many themed couplets), P2 held (76 of 120 good against 70 of 120),
  P3 failed (81 of 120 read well against 42 of 60; the interval reaches -0.167, past the bar of -0.15). None of that
  changes any more. analyze-prereg.py is a copy of the frozen script. I have read the tables and the eleven slot-1 examples, not
  the lists of picks, so a second blind read is still possible.
  - **Found on the way:** D23's bar is not a detail. It covers every line that one of its 9,600 poems with an opening began with that
    opening (~月 followed by 兒來了 bars 月兒來了), and it changes 44 of D23's 120 tested picks and 30 of my 120. D23's
    recipe.py has no such bar. So the set that was read is not the set the command writes, for D23 and for me.
  - Twice as many couplets to choose from did not clearly buy better scrolls (+0.014 [-0.073, +0.100] over eleven themes),
    and six of eleven themes are weak. A batch takes under three minutes, so size is cheap to try.
  Planned now, exploratory, before any of it is run: **a second blind read of the recipes as shipped**, on fresh poems.
  - No bar, all eleven themes in turn in one go, 20 slots each, 220 per arm. Seeds from 300000 on, used by nobody so far.
    R1: pointer on, 9,600 poems (D23's command). R2: pointer off, 9,600 poems, same seeds. R3: pointer off, 38,400 poems (R2's and
    28,800 more).
  - One shuffled sheet (sheet2.txt), same rubric, letters and conventions, read in parts, hash logged before unblinding.
    Couplets that were on the first sheet are rated again; how often I give the same mark shows how steady I am.
  - Reported: good themed scrolls R2 minus R1, alone and together with sheet 1; R3 minus R2; every theme.
  - Rule: the brief recommends the big batch if R3 minus R2 has its interval above 0. Otherwise it gives both numbers and says
    that the gain is not shown. The number quoted for the recipe comes from this sheet.
  - My guess: R1 0.54, R2 0.56, R3 0.64.
  - Print only: how many lines the bar covers; share of good couplets by her confidence (D23's classes); for every listed
    character how often I found its theme in the couplet (are the five new lists any good?).
- 2026-12-24 12:21 EST, while the fresh poems are being written. **Correction to the entry above: I misread my own number.** The 44
  and 30 count slots that hold another couplet. One couplet taken out moves everything below it up by a slot. The bar covers
  2,154 lines but only 3 of the 1,686 pointer-off couplets to choose from and 4 of the 891 others contain one (E0). So it hardly
  matters, and D23's tested set is, but for a few couplets, what its command writes. analyze.py will also print how many
  couplets differ as a set. The second read stays as planned, for its other two reasons: a fresh test of pointer on against off, and
  the size of the batch. No sheet 2 exists yet.
- 2026-12-24 12:39 EST, before sheet 2 was opened. 48,000 fresh poems written. The preregistered part of the output is identical to
  output-stage3.txt. Both reports ran to their end on random ratings, output unread. Frozen for the second read:
  - analyze.py `9f8c5fe9f0049dbf55d34022fc3fb7b564df9256e29225fa1fc096951e282e80`
  - sheet2.txt `b37282c0079cc96e18a902d0c25337d333467a23a76a9761f3b9059a410bd8e9`, 580 couplets
- 2026-12-24 12:42 EST, second blind read finished, before unblinding: 580 couplets in five parts, same rubric and conventions as on
  sheet 1. analyze.py and sheet2.txt still have the hashes above.
  - ratings2.txt `f071cb30db8197f28376355ee8451ada682ba126255d5dcabd3d8b69f9a5e929` (ratings2-1.txt to ratings2-5.txt joined)
  - Said now, so nobody finds it later: the sheets differ in what is on them, so shares are only compared within a sheet.
- 2026-12-24 12:45 EST, after unblinding sheet 2 (output-stage5.txt). Result of the second read: good themed scrolls R1 99, R2 123,
  R3 144 of 220. R2 minus R1 +0.109 [+0.023, +0.195], R3 minus R2 +0.095 [+0.009, +0.182]. By the rule of 12:17 the brief recommends
  the big batch. On pointer off against on the two reads do not say the same: sheet 1, the preregistered one, saw nothing
  (+0.014 [-0.073, +0.100]), sheet 2 saw a gain, both together +0.061 [+0.000, +0.120]. The brief will give all three and lean
  on none of them alone.
  Two print-only additions, no new reading, written down before they are run:
  - E3b, supply or something else? Whether pointer-off couplets read better than pointer-on ones **at the same confidence**, both
    sheets, eight classes of equal size. My guess: no difference, so the pointer helps only because there is more to choose from.
  - E6, how many couplets the big batch holds for each theme that she is sure of (0.05 and 0.08), no line twice. For whoever
    wants more than 20.
- 2026-12-24 12:50 EST. E3b came out as guessed: at the same confidence +0.021 [-0.045, +0.088], nothing. output.txt is final; everything
  printed before the two additions is unchanged (diff against output-stage5.txt). crosscheck.py passes. recipe.py passes: 640 of 640
  poems the same on its own route, R2 and R3 rebuilt 220 of 220 each.
  - Slip against the lane's rules: two text edits of analyze.py went through other pythons (the tool kernel and the system python3).
    No model, analysis or check ran there.
- 2026-12-24 12:53 EST, closing entry. Brief written and checked with verify.py. Three wordings toned down after the first check, no
  number changed: the worth of the pointer switch is marked as inferred, the guess test is said to cover sheet 1 only, and the index
  line says "seems to". One text edit of the brief also went through the tool kernel's python, same slip as above, no analysis in it.
  The ritual poem is the last thing run.
