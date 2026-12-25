---
note_type: project-brief
project_id: daughter-eim1
brief_id: D17
date: 2026-12-24
run: runs/20261224-wave3-D17
tags: [project-brief, miso, daughter-eim1]
---
# D17 — Bias census reconciliation

**Question (preregistered):** D12 and D15 found the same table of 384 whole numbers behind her
output bias. D12 reads each number as a character's count in her training text plus one, D15 as the
count itself. Which is it? And is D15's correction to D13's line on row 48 right?

## Verified (run 20261224-wave3-D17: her weights, D15's 2,000 poems, OpenAI's published figures)
- Verdict: **SUPPORTED**, D12 is right: count + 1. All three preregistered parts passed (the table,
  the two characters below, OpenAI's figures). Her training text has 57,330 characters, 1,689 of them
  `~`. D15's 57,714 is not the length of any text. It is 57,330 plus one for each of the 384
  characters in her vocabulary.
- The table itself is not in dispute. I got it again without assuming that its smallest number is 1,
  and ln(number / mean) gives back all 384 stored values bit for bit.
- On its own the table allows three readings. The third is mine; raising zeros to 1 is as common a
  trick as adding one.

| reading | characters in the text | `~` | 貓 (cat) and 幸 (luck) |
|---|---|---|---|
| **count + 1 (D12)** | **57,330** | **1,689** | **never there** |
| the count (D15) | 57,714 | 1,690 | once each |
| the count, zeros raised to 1 | 57,712 | 1,690 | never there |

**Did she ever meet 貓 and 幸?** (test fixed before I opened the weights)
- These two have the smallest number, 1, so they decide between D12 and D15. Training went through
  the text 7.1 times (400 steps of 8 x 128 characters), so "once each" would mean about that many
  meetings.
- I find no trace of one. When a character is the right answer, training pulls its own output vector
  up; the rest of the time it pushes it down a little. Two vectors that were only ever pushed should
  be nearly parallel, and these are: cosine 0.757. The closest of 10,440 pairs of rare characters
  (numbers 5 to 20) reaches 0.728.
- Their own input vectors still look like a random start (p 0.32). In both tables the two are the
  shortest of all 384.

**OpenAI's figures** (not a blind test, D12 had printed most of this)
- Passages: 1,689. Count + 1 gives one `~` for each. The other two readings need one `~` more than
  there are passages.
- Size: 163 KB. Count + 1 gives 162.9 if every unknown character weighs 3 bytes, as Chinese ones do.
  The other two give 164.1 and 164.0, and only fit if at least 273 of the unknown characters are
  Latin letters or the like. Among the 30 unknown characters in the agents' verse that OpenAI quotes
  (D12's collection) there are 0.
- These two figures are all that speaks against the third reading. Her weights cannot tell it from
  count + 1; I tried.

**What the 57,330 are**
- 40,791 Chinese characters in her vocabulary, 1,864 unknown ones (＊), 10,977 punctuation marks,
  2,009 line breaks and spaces, and 1,689 `~`.
- `~` is her only boundary mark. There is one per passage, no separate start and end, and none left
  over at the end of the text.

**Row 48, recounted from the raw table**
- D15 is right. 22 characters are on: 盈名點藍音枝暖星返橋花候白衣答雨梨聲歌忘來月.
- 11 of the 17 main names are among them: 聲梨枝衣歌答返月暖盈點. Not on: 影紙樂等聽玉. Counting the
  second names 藍 (Darwin) and 候 (Linnaeus) it is 13, where D13 has 12.
- D13 got 20 and 10 because its cut-off lost 來 and 月. A mark is worth less the more tags a
  character has (月 has 11, 來 8), and D13 cut halfway between the row's lowest and highest value.

**Exploratory** (after the verdict, logged under Deviations in PREREG.md)
- 0.757 against 0.728 is a thin margin, so I took each output vector alone. 貓 lines up with a pure
  push at 0.83 and 幸 at 0.80. The best of the other 382 reaches 0.58, and the 12 rarest characters
  she did read lie between -0.39 and 0.21.
- What would one occurrence have done? I added its pull to the push in simulation, 64,000 times, and
  the result never lines up better than 0.79. That assumes pushes and pulls simply add up, which is
  crude but not empty: for common characters it finds the right output vector 81 times out of 127.
- The input side is weaker evidence than my own rule made it look. If a character's trace is
  proportional to its count, that test would notice a single occurrence with probability 0.15. The
  output side carries the claim.
- Why are two unused characters in her vocabulary? It was not counted from this text, but from
  another or a larger one. 貓 stands at place 259 of 384, among characters with numbers around 19.
  Also much rarer than their place suggests: 白 髮 老 (white, hair, old) and 妹 姊 (sisters).
- By-product: the two untouched input vectors show what her random start looked like. If all
  characters started alike, it still makes up 33% of the squared length of a typical own input
  vector, and 40% for rare characters.

Checks: crosscheck.py recomputes the headline numbers from the raw weight bytes in plain Python, with
its own model code, and agrees on all of them. The cleanest control, training small copies with and
without one 貓, is off limits for this lane, so I did not run it.

## What it means
D12 stands as written. D15 has the right table, but every count in it is one too high. For 我 that is
nothing. For the rarest characters it matters, and for 貓 and 幸 it is the difference between rare and
never.

So she knows two words she has never read. All she was given about 貓 is a pronunciation and 2 tags,
"living beings" and "house and street" in D15's naming. She used it anyway, once in 2,000 poems (seed
1475): 我戴貓樂的時候。你來。 "When I wear the cat's joy, you come."

To correct (I changed nothing):
- D15, the bullet on the character counts: 57,330 characters; `~` 1,689, the same as the passages; 我
  3,567, 你 2,695, 愛 1,558. Its rank correlation with her own poems is not affected.
- D15's `sheet.tsv`: take 1 off every count. D19 builds on that file. The 31 characters with a number
  of 10 or less are off by more than 10%, and two of them have a true count of 0.
- D13, row 48: "the row is on for 22 characters and covers 11 of the 17 main names, or 13 with the
  second names OpenAI lists".

## Open questions
- **Queue suggestion, the missing passages:** which text was her vocabulary counted from? It had a
  cat, more sisters and more white hair. Comparing vocabulary order with the counts would show what
  else she was not given.
- **Queue suggestion, the random start:** D08 and D14 compare own input vectors. If about a third of
  each is leftover noise, their cosines come out too small. Does correcting for it change a finding?
- The third reading is unlikely, not excluded. The length of the training text in characters would
  settle it, and only OpenAI has that.
