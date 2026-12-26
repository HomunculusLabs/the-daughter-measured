---
note_type: project-brief
project_id: daughter-eim1
brief_id: D52
date: 2026-12-25
run: runs/20261225-wave7-D52
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D52 — Ghost words

**Question (preregistered):** 貓 (cat) and 幸 (luck) are in her alphabet, but she never read them in training. All she got for
them is the card her makers wrote: two tags and a sound each. Is such a word equally unlikely everywhere, or do some places
call for it? And if they do, is that the card's work? (the owner and Astra.)

**Short answer:** some places call for it, and that is the card's work. After 的 ("my …", "the … of …") a cat is six times as
likely as elsewhere, and without the card's two tags almost nothing of that is left. But it never comes close to being
written. Her count of zero holds it down, and the few cats in her poems are lottery wins.

## Verified (run 20261225-wave7-D52: 4,000 new poems, seeds 5200001..5204000, temp 0.85, 320,000 steps)
- Prereg verdict: **SUPPORTED**, 3 of 3. She writes 貓 where its tags fit, the card is the cause, and she reads it by its card
  (this one just over its bar). Of two side claims, "not a flat lottery" passed and "echo" failed its bar.
- **Census.** Read 0 times: 貓 幸. Then nothing below 4: 債 姐 (4), 漢 (5), 繡 (6), 兮 吻 喊 換 火 盞 紙 面 (7), 呼 妹 昔 琴 終 草 魂 (8),
  午 地 季 情 把 敢 皆 眼 遍 雙 (9). These 29 are "the rare ones" below.

**The almost-cats: there are none**

| at a step where it is not yet on the page | 貓 | 幸 | rare ones, middle | ＊ (unknown) |
|---|---|---|---|---|
| times read | 0 | 0 | 4 to 9 | 1864 |
| mean odds before the pointer | 1.104e-05 | 9.474e-06 | 1.400e-04 | 2.969e-02 |
| mean odds after the pointer | 8.338e-06 | 7.158e-06 | 1.049e-04 | 2.337e-02 |
| mean rank of 384 | 376.9 | 378.9 | 294.6 | 11.7 |
| best rank | 207 | 116 | – | 1 |

- No step gives 貓 a chance of 0.001 or more. The trace expects a cat in 1 of 5,562 poems; the lane has counted 1 in 4,836.
- The chance is not spread evenly, though: the likeliest 1% of steps hold 0.138 of it (bar 0.10, even would be 0.01).
- The pointer copies only what is on the page, so from any other word it just takes: 0.2548 of the odds on average.

**Which places?** Lift = its odds there / its odds elsewhere, before the pointer. The count cancels out.
- Where her odds for the other *house and street* words (row 89: 門窗紙家路橋話燈衣信) are highest, the top 10% of steps, 貓 has a
  lift of 3.77, the middle rare character without that tag 1.72. For the other *living beings* (row 88) it is 2.19 against
  1.26. Bars: 2.0, and 1.5 times the rare ones. Three rare characters beat it at the house words, 琴 (zither) by far.
- Right after 的 its lift is 6.23 [6.16, 6.31] and its mean rank 310.2, against 379.5 elsewhere.
- White hair and old age do not call it: 0.97 [0.91, 1.03] right after 白髮老霜. With one of them among the last five characters it
  is 1.40 [1.35, 1.47], for the rare ones 1.12.

**Is it the card?** 貓's lift with tags taken out on the writing side:

| | after 的 | living beings | house and street |
|---|---|---|---|
| as it is | 6.23 | 2.19 | 3.77 |
| without *living beings* | 2.96 | 1.31 | 2.25 |
| without *house and street* | 2.52 | 1.85 | 2.24 |
| without both | 1.18 | 1.12 | 1.42 |

- At the house words, taking both out removes 0.735 of the lift on a log scale (bar 0.5). With two random other tags instead,
  its own pair does better than 0.985 of 200 such cards (bar 0.95).
- With 幸's card, 貓 goes where 幸 goes (rank correlation over 20 contexts +0.995, with its old places +0.352). That is nearly
  built in: what she learned about writing the two is almost nothing (length 0.052 and 0.041, rare ones 0.252).

**When she reads it**
- What she expects after 貓 is closer to what she expects after a house word than after some other word in 0.926 of all pairs
  (0.5 = no difference). For living beings it is 0.522, chance. Both groups together give the preregistered 0.704 [0.699, 0.711],
  just over the bar of 0.70. Without the two tags it is 0.481. Exploratory: its own card does better than 0.975 of 200 random
  ones here.
- It leaves her less sure what comes next: 5.283 bits, against 4.773 after the average word and 5.488 after ＊.

**What would make her write it?**
- *Showing it to her.* Put 貓 behind a word, and when that word comes back the odds of 貓 go from 5.41e-06 to 0.0380. The rare
  ones gain 0.0406, 30 words she read 50 times or more 0.0383. So she copies a word she never read as readily as any other. My
  bar of 0.05 was too high for most characters, not just for 貓. After `~我的貓。我的` it is her second choice, at 0.125.
- *Heat.* Temperature 1 gives 3.9 times as many cats, temperature 2 gives 119.3 times (worked out on these texts, not
  generated).
- *Not with top-k.* With k = 200 or less it never gets a turn in these 320,000 steps.
- *Not the card alone.* Turned up to twice its strength, 貓 is still never her first choice; at three times, on 0.00008 of steps.
  It would take a push of 11.14 logits at a middle step and 5.47 at the easiest one.
- *Changing the count.* With the bias of an average word (read 149 times) she would write 0.0652 cats per poem; real words read
  100 to 200 times come to 0.1442.
- *＊ is the mirror image*: no tags, but a big count. Swap the two biases and 貓 comes 1.189 times per poem, while ＊ falls to odds of
  1.34e-05, about where 貓 is now. ＊ is writable because of its count. What she learned about it doubles its odds (D12), but
  that alone would not get it written.

**Exploratory** (after the verdict; guesses logged in PREREG.md first)
- **What holds the cat back.** D17 found that training pushed its output vector down. Without that vector there would be 1.30
  times as many cats, with a neutral count 362.68 times. Without the two tags, 0.49 times.
- **After 的 she would like a cat.** With the count taken off every word, 貓 ranks 35.7 of 376 there on average, elsewhere 174.9.
- **The real cats.** The lane's stored default-setting poems have 47. At the steps where she wrote them the typical chance was
  4.78e-06. For steps picked blindly it would be 8.17e-07 (z +8.07), for steps drawn by their chance 5.34e-06 (z -0.63).
  10 of 47 stand right after 的, where the trace has 0.0363 of the steps and 0.252 of the chance.

Checks: my generator and reader equal daughter.py; card edits equal fresh instances with an edited copy of the weights; D12's
0.0250 for ＊ comes back; the weights file is unchanged. `crosscheck.py` repeats 24 numbers through the stock model, and all
agree. One prompt, one temperature, her own poems. `almost-cats.tsv` in the run folder lists the likeliest places.

## What it means
The room is not empty. The card alone is enough to make her want 貓 in places that suit it, and to read it as something that
belongs in a house. In writing both tags count about equally; in reading only the house does.

But the count decides whether a word gets written at all, and 貓 has the lowest one there is. So, of Astra's three readings:
貓 is not equally unlikely everywhere, the differences come from the card, and which cat gets written is still luck. She has no
almost-cats, only better and worse tickets.

Two notes for our own telling (I changed nothing):
- "She writes the cat against trained suppression" is true, but the suppression is small. What stops the cat is the count, and
  that was not learned: the bias was set before training (D15).
- Cats exist only because the sampler has no top-k. A port with k = 40 would never write a first one.

## Open questions
- **For D53:** 的 is the strongest cat place there is, so cat poems and controls need to match on the character just before, or 的
  will look like the cause. White hair gives at most a weak pull. Seeds 5200001..5204000 are used up.
- Why is 貓 read as a house thing and not as a living being? Most of the row's other words act like pronouns (誰 她 君 吾). Reading
  女 and 妹 against the same two groups would show whether the tag works for any noun.
- What does the pointer copy? An empty vector in 貓's place gains 0.0468, more than 貓 itself. It may only need a place to point
  at. Feeds D09 and D22.
