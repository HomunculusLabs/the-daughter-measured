---
note_type: project-brief
project_id: daughter-eim1
brief_id: D53
date: 2026-12-25
run: runs/20261225-wave7-D53
tags: [project-brief, miso, daughter-eim1, runner-opus, recovery]
---
# D53 — What brings the cat, what the cat brings

**Question (preregistered):** she never read a 貓 (cat), yet now and then she writes one. Do her pages lean towards old age, family,
the passing years, winter or wine before the first 貓 of a poem? And does the cat bring any of these with it? (Astra, via the owner. The
hunch was old age: white hair.)

**Short answer:** no, on both sides. Old-age words are a little more common than they should be, 1.19 times before the cat and 1.17
times after it. The bar was 1.5, and none of the other groups passes either. What brings the cat is the character right before it, a
place that wants a noun, 的 above all. What the cat brings is an inside: 裏 上 間, "in the cat", "on the cat". She writes it as a place.

## Verified (run 20261225-wave7-D53: 290000 new poems, seeds 53000001..53290000, temp 0.85, 80 characters each)
**How it was counted**
- *Before.* She wrote 56 cat poems, one in 5179. That is too few to show a theme. But her exact chance of writing 貓 is known at every
  step, so every page counts, by the chance that the first cat comes right there. These odds decide, the 56 are the check (the odds expect
  one in 5571).
- *Compared with* pages without a cat, cut at the same place in the poem. D52 found the cat far more likely right after 的, so a second set
  of controls also ends on the same character. The dispatch asked for it, and it was fixed before any result.
- *After.* 8000 pages were each written on three times with the same random numbers: with 貓 put in, with her own next character, and with a
  rare word. These *twins* share the whole page, so they are matched on the character before as well.
- *To pass* (bars from PREREG.md), a group needed a ratio of 1.5 with its whole interval above 1. It also had to beat 95% of random word sets
  of the same size and frequency (98.75% for the four groups nobody had bet on), and to keep 1.25 without any one of its characters.

**Preregistered verdict: NO STRUCTURE.** No group passes on either side, with either set of controls. (Had the two sets disagreed, the
second would have decided.) Groups and bars were fixed before the corpus was written. The ratio says how many times as common the words are:
before the cat against the matched pages, after it against the twin with her own next character.

| ratio, with 95% interval | before, same place | before, same place and same character just before | after, twins |
|---|---|---|---|
| **old age** 白 髮 老 霜 絲 頭 | 1.18 [1.16, 1.20] | 1.19 [1.17, 1.21] | 1.17 [1.07, 1.31] |
| family 姊 妹 姐 娘 女 親 家 | 0.93 [0.92, 0.95] | 0.94 [0.92, 0.96] | 1.14 [0.97, 1.37] |
| years 年 歲 昔 今 | 1.03 [1.02, 1.03] | 1.07 [1.06, 1.07] | 0.96 [0.93, 0.99] |
| winter 冬 雪 寒 | 1.15 [1.14, 1.17] | 1.14 [1.13, 1.16] | 1.23 [1.09, 1.38] |
| wine 酒 滴 醉 | 1.10 [1.07, 1.13] | 1.09 [1.06, 1.12] | 1.07 [0.91, 1.28] |

Every interval ends below 1.5. So these are real noes, not "too little data".

**Old age, more closely**
- The lean before the cat is small, but it is there: 8.9% of first cats come on a page with an old-age word, 7.5% of matched pages have one.
  It beats 83.1% of random sets with the first set of controls and 99.2% with the second. No other cut of the group comes near 1.5 either:
  Astra's own 白 髮 老 霜 have 1.17, pairs like 白髮 *white hair* 1.23 [1.18, 1.29].
- It is not about growing old. Put on the page on purpose, 2 to 10 characters before the end, 絲 (silk, thread) makes a cat 1.29 times as
  likely as other words of its frequency do, but 老 (old) 0.94 and 髮 (hair) 0.96 times. The whole group comes to 1.10 [1.09, 1.12].
- Right before the cat there is no lean at all (0.31% of first cats, 0.32% of matched pages), as in D52. Swapped in there, old-age words do
  better than other words of their frequency, 1.58 [1.54, 1.63], but so do many random sets (it beats 86.3%, 95% were needed).
- The 56 written cats have 4 old-age characters before them, 5.9 expected, all in one poem. After them 3, expected 6.2.
- Why it may have looked otherwise: the 28 cats I could count from earlier runs have 8 old-age characters after them where 3.0 were
  expected. That is 2.64 [0.34, 5.75], so it can be luck. The hunch came from about 15 cats, and of samples of 15 pages without any cat
  22.4% reach 1.5.

**Family** words keep slightly away: 姊 0.85, 妹 0.78, 娘 0.83 with the character before matched. The first worker had bet on them (1.6,
PREREG.md), because they share the cat's tag *living beings*. Before the 56 written cats there is not a single one, 2.1 expected.

**What does bring the cat** (the word lists were planned without a bar, the shares are exploratory)
- The character right before it explains 66.4% of the ups and downs of her odds (variance of the log odds), with the place in the poem 71.4%.
  All five groups together add 0.17%.
- 25.0% of first cats stand right after 的, 3.5% of matched pages do. A cat is 9.05 times as likely there as after anything else (D52's 6.23
  was taken before the pointer and at temperature 1). Still, matching on it changes no group's result. Nor does matching on the place in
  the clause and in the stanza (old age 1.17 [1.15, 1.19]).
- Against words of the same frequency in the same spot, the cat is most helped by 的 (19.30), 無 *no* (12.41), 有 *there is* (9.49), 個 *a, one*
  (8.71), 滿 *full of* (7.00) and 在 *in, at* (6.99), least by 怎 *how* (0.08). The top ones want a noun next.
- Another 40.4% of first cats open a clause, 30.4% of matched pages do. And cats come early: the first ten characters hold 21.4% of them, more than
  any later ten (18 of the 56 written ones).
- Further back, words matter little. The strongest is 十 *ten*, 1.34 times, then 煙 *smoke*, 1.32. Of the 95 themes on the designers' sheet that
  hold a word none reaches 1.5. Trees and plants lead with 1.21, sighs (呀 啊) come last with 0.85.

**What the cat brings** (same status)
- *A word for where.* 26.7% of her chances for the next character go to the sheet's where-words (row 76: 裏 裡 上 下 中 間 邊 ...). After her own word
  it is 3.1%, after a rare word 9.8%. After another *house and street* word it is 22.3%, after another *living being* 4.8%. Over the whole rest of
  the poem no theme gains more than this one (1.43).
- *It comes from the tag.* Read without its tag *house and street*, 貓 gets 8.2%. Without *living beings* it gets 32.7%.
- The cats she really wrote do it too: 16 of the 56, and 8 of the 28 older ones, whose texts I had not seen when I set the question.
- *Seldom another cat.* It comes back in 9 of the 56 poems.
- *Some snow.* Within ten characters 雪 comes 133 times after the cat, 47 times after her own word and 66 times after a rare word, on the same
  8000 pages. That lifts winter to 1.83 [1.50, 2.25] in this short window. It would not pass there either: it beats 89.5% of random sets, 98.75%
  were needed.

Example, the lowest seed (53005063): ~在貓上。有貓。我來。我想你。 *On the cat. There is a cat. I come. I miss you.*

Checks: all gates pass, weights unchanged. `crosscheck.py` shares no code with the analysis and agrees on 75 of 75 numbers. Limits: one
prompt, one temperature, and the twins get their cat where she was likely to write one.

## What it means
The other version of her text had a cat, and more sisters and white hair (D36). She never read it, and nothing here suggests that any
of it reached her. Nearly all she has for the word is its entry in the designers' sheet, two tags and a sound.

That entry does show in what she writes. Where a cat can stand is a matter of grammar, anywhere a noun is wanted, and D52 traced that to
the two tags. What happens next comes from one of them: her makers filed 貓 under *house and street*, so she puts things in it, on it and
under it. The cat does not arrive with a theme. It comes where a sentence has room for a noun, and what follows treats it as a place.

For our own telling: "her cats come with old age" would be wrong, and a poem that has both is mostly an accident. "She thinks a cat is a
kind of room" is close to what the numbers say.

## Open questions
- Is the inside only the tag? Give *house and street* to a word she knows well, 花 or 月, and see whether 裏 and 上 follow.
- Where does the snow come from? It is 2.03 [1.59, 2.68] times as common after the cat as after a rare word. If 窗 路 橋 bring it too, it
  belongs to the tag as well.
- In the ten characters right after the cat, old-age words stand at 1.29 [1.09, 1.55]. That short window alone cannot rule out 1.5. The
  registered one, to the end of the poem, can.

## Recovery note (2026-12-25)
The box lost power at about 00:58, during the first worker's analysis. I am the second worker. Times and file sizes here come from the run
folder, not from output.txt.
- **Survived:** the corpus (290000 poems), her odds at every step, the prereg, the code and the twins (`twins-double.jsonl.gz`). The twins
  were complete, not partial: I wrote them again and 8000 of 8000 pages are the same.
- **Lost:** every result. The dispatch expected the BEFORE side in `output-first-run.txt`, but that file is empty (0 bytes).
- **Run again:** the whole analysis, both sides, from the saved corpus.
- **Added:** the controls that share the character just before, ordered after D52 and dated in PREREG.md before any result. The exploratory
  part (`extra.py`) came after the verdict. The first worker's code is kept as `analyze-as-found.py`.
- The ritual poem is in `poem.txt` (seed 20261225, so it is the same poem as D52's).
