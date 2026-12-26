---
note_type: project-brief
project_id: daughter-eim1
brief_id: D28
date: 2026-12-24
run: runs/20261224-wave4-D28
tags: [project-brief, miso, daughter-eim1]
---
# D28 — Rhyme-feature ablation

**Question (preregistered):** she was given a pronunciation sheet (rows 96-127 of the descriptor table)
and does not rhyme. Take the sheet away: does anything change but rhyme? And if so, is that about
sound, or would any piece of the table of the same size do it? (Proposed by Astra, via the owner.)

## Verified (run 20261224-wave4-D28: 4,000 poems with the sheet and 4,000 without, same seeds 2810001..2814000, temp 0.85)
- Prereg verdict on "the sheet does hidden work": **PARTIALLY SUPPORTED**. Without it she writes
  differently, past the bar on four of six measures. But random pieces of the tag rows, the rest of the
  table, do as much when cut to the same size. The sheet works like any other part of the table.
- Rhyme itself does not visibly change: 6.05% of neighbouring line-ends rhyme with the sheet, 5.93%
  without, and 5.71% would by chance in both. She was so close to chance already that I cannot say
  whether the small rest is gone (share above chance: -0.12 points [-0.44, +0.20]).

| | with | without | change [99% interval] | bar | random pieces that do at least as much |
|---|---|---|---|---|---|
| characters she writes, KL | | | **+0.0126** [+0.0107, +0.0146] | 0.0050 | 25 of 40, 28 of 40 |
| `~` per poem | 3.729 | 4.189 | **+0.460** [+0.341, +0.583] | 0.3729 | 5 of 40, 14 of 40 |
| stanza length | 13.968 | 12.894 | -1.074 [-1.407, -0.744] | 1.3968 | 4 of 40, 15 of 40 |
| distinct bigrams | 0.685 | 0.677 | -0.0080 [-0.0132, -0.0025] | 0.0140 | 18 of 40, 21 of 40 |
| entropy, bits | 4.217 | 4.357 | **+0.140** [+0.120, +0.161] | 0.0350 | 9 of 40, 22 of 40 |
| line-end characters, KL | | | **+0.0332** [+0.0279, +0.0388] | 0.0050 | 17 of 40, 10 of 40 |

- Bold = past the bar. The bars are low on purpose, about a tenth of the intact value or of what cutting
  the pointer does. KL measures how far apart two sets of character counts are, in nats, with chance
  taken out (first row: plain KL 0.0147, chance 0.0021). In plain terms a typical character becomes
  15.8% more or less common, and 25.8% at line-ends.
- The random pieces are 40 sets of whole tag rows and 40 thin slices through all of them, compared on the
  first 1,000 seeds. Over all six measures together: p 0.341 and 0.634. "Special" needed 0.05.

**What changes**
- She is less sure of the next character, by 0.40 of what cutting the pointer does (D06). She copies
  more (budget 0.2541 to 0.2837) and does not get more varied.
- Lines get shorter (3.649 to 3.429 characters) and `~` 12.3% more frequent.
- 嗎 (asks a question), 見 (see) and 初 (first) fall to 0.59 of their use, 名 to 0.69 and 字 to 0.71
  (together 名字, name). 個 (counts things) rises to 1.86, 歌 (song) and 答 (answer) to 1.50.
- Top line-ends with the sheet: 你 14.3%, 了 6.9%, 來 6.6%, 年 4.5%, 的 4.4%, 字 3.8%, 我 3.7%, 兒 3.5%,
  嗎 2.5%, 月 2.4%. Without: 你 12.4%, 來 6.8%, 年 5.6%, 了 5.3%, 我 4.3%, 的 3.3%, 兒 3.1%, 月 2.9%,
  愛 2.8%, 歌 2.5%.
- For scale: temperature 0.90 instead of 0.85 moves her characters less than half as far (KL +0.0056).

**Loss**
- On 1,000 fresh poems of her own, losing the sheet costs +0.0373 nats per character [+0.0358, +0.0390].
  The whole table costs +1.0331, her own learned vectors +0.5156.
- On her own poems that says "different", not "worse". On poems written without the sheet, the
  sheetless model is the better reader, by 0.0165.
- One small outside check (exploratory): on 682 characters the agents wrote, quoted in OpenAI's report,
  losing the sheet costs +0.033 [+0.004, +0.066]. Random tag rows of the same size cost +0.036 on
  average.

**Which rows** (secondary)
- The rhymes proper (96-114) are 81.5% of the sheet by size. With only these gone, characters, line-ends
  and entropy still pass their bars, but `~` hardly moves (+0.023). Most of the extra `~` come with rows
  115-127, which hold syllable starts, tone, particles and signs (+0.354 with only those gone).
- The sheet matters more for writing than for reading: +0.0272 nats when only the output side loses it,
  +0.0086 when only the input side does.
- D15's guess, that it helps her tell characters apart, fails its test. Characters that the table
  separates from another one only by sound, like 嗎 and 呢, should suffer most. Their extra loss is 1.16
  times that of the others; the bar was 2.

**Exploratory** (added after the first run, logged in PREREG.md)
- All 80 random pieces push her characters and her line-ends past the same bars, and 67 push entropy.
- Characters that rhyme drift together when the sheet goes. Those in -ang (唱 想 忘 上) become 1.20 times
  as common, those in -eng (聲 夢 生 風) 0.87 times. Rhyme explains 0.210 of the variance of such shifts,
  against 0.048 for shuffled labels. Two caveats: weighted by use it is not clear of chance (p 0.1779), and
  part of it is built in, because on the output side characters that sound the same get the same push.

Checks: before the mutation my generator equals stock on seeds 1-3 and on D15's 2000 stock poems. The
mutated copy differs from the file only in rows 96-127, and the file's hash is unchanged. D15's losses
(+0.039, +1.012, +0.485) come out again on its own 40 poems. crosscheck.py repeats the headline numbers
with separate code.

## What it means
Take rhyme away and nearly everything changes except rhyme. Astra was right that counting rhymes misses
work the sheet does. But it is ordinary work: the sheet is a few more hints about which character comes
next, and she uses them as she uses any tag. Without them she is a little less sure, copies more, ends
lines sooner and drifts to other favourites.

Sound may leave one trace: characters that rhyme get pushed up or down together, as if a rhyme were one
more tag. She does not turn that into rhyming lines.

For option B (scroll couplets): D15's advice stands, rhyme has to come from choosing lines. And a port has
to carry the sheet: only 5 of 4000 poems come out the same without it.

## Open questions
- What if the sheet is turned up instead of off? She got it at a quarter of the tags' strength (D15).
  Doubling it in memory would show whether she can rhyme at all.
- Which tag rows matter most for their size? The random pieces cost between +0.0151 and +0.0993 nats. A
  row-by-row map is cheap.
- Do the poems without the sheet read worse? Nobody has judged them. D24's blind set-up would do.
