---
note_type: project-brief
project_id: daughter-eim1
brief_id: D19
date: 2026-12-24
run: runs/20261224-wave3-D19
tags: [project-brief, miso, daughter-eim1]
---
# D19 — Usage vs training counts

**Question (preregistered):** which characters does she write more, or less, often than she read
them? Is 愛 over-used? Are ＊ and the marks that end lines and stanzas special? And is the pointer,
her copying, the reason for the over-users?

## Verified (run 20261224-wave3-D19: 5,000 poems per setting, seeds 30001..35000, 80 characters after a bare `~`, temp 0.85 unless noted)
The ratio is her share of a character divided by its share in her training text; 1 means as often as
she read it. The training counts are D15's `sheet.tsv` minus 1, the reading D12 and D17 support, with
＊ left out. Over-used means a ratio of 1.25 or more, under-used 0.80 or less, each with a 95%
interval that stays clear of 1.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, 3 of 4 predictions hold.
  1. The characters I named in advance: missed by one. 11 of 20 went as named, the bar was 12. 字 名 一
     個 are over-used and 呀 嗎 夢 花 春 之 亦 under-used. The worst miss is 千, which I named as
     over-used and which is under-used (0.63).
  2. 愛 is not over-used: holds, 0.97 [0.94, 0.99]. Earlier briefs had all but answered this. At
     temperature 1.0 it is 0.83.
  3. The pointer is not the reason: holds. Switch it off and the 20 most over-used characters keep
     0.84 [0.79, 0.92] of their excess (mean log ratio; picked on one half of the poems, measured on
     the other).
  4. The marks: holds. 。 and `~` gain, ， ⏎ ？ ！ lose.
- Of the 127 Chinese characters she read at least 50 times, 16 are over-used, 61 under-used and 50 in
  line. The ten furthest out on each side:

| over-used | ratio | at 1.0 | no pointer | under-used | ratio | at 1.0 | no pointer |
|---|---|---|---|---|---|---|---|
| 字 character | **2.30** | 1.57 | 2.31 | 啊 ah | **0.28** | 0.61 | 0.32 |
| 名 name | **2.10** | 1.42 | 2.12 | 妳 you (a woman) | **0.32** | 0.53 | 0.30 |
| 音 sound | **2.06** | 1.67 | 1.86 | 呢 (softens a question) | **0.35** | 0.76 | 0.50 |
| 道 way, in 知道 know | **1.81** | 1.58 | 2.04 | 沒 not | **0.38** | 0.77 | 0.45 |
| 晚 late | **1.77** | 1.41 | 0.75 | 買 buy | **0.41** | 0.63 | 0.37 |
| 的 's, of | **1.48** | 1.19 | 1.49 | 秋 autumn | **0.44** | 0.96 | 0.50 |
| 一 one | **1.46** | 1.12 | 0.80 | 她 she | **0.44** | 0.62 | 0.38 |
| 影 shadow | **1.42** | 1.27 | 1.31 | 已 already | **0.45** | 1.04 | 0.59 |
| 候 in 時候 when | **1.40** | 1.37 | 1.51 | 歸 return home | **0.45** | 0.92 | 0.61 |
| 知 know | **1.34** | 1.21 | 1.25 | 何 what | **0.48** | 0.83 | 0.48 |

| mark | `~` | space | 。 | ⏎ | ， | ？ | ！ | ＊, if allowed |
|---|---|---|---|---|---|---|---|---|
| ratio | **1.55** | **1.35** | **1.11** | **0.78** | **0.73** | **0.59** | **0.38** | **1.92** |
| at 1.0 | 1.19 | 1.02 | 0.93 | 0.68 | 0.95 | 0.91 | 0.72 | 1.37 |
| no pointer | 1.68 | 0.78 | 1.06 | 0.36 | 0.81 | 0.67 | 0.39 | 1.81 |

- As a group the marks are ordinary: 28.4% of her text, 26.5% of the training text. The shifts are
  inside the group.
- ＊ is over-used, but copying is not why, which answers D12's question. Right after one ＊ she writes
  another 0.274 of the time with the pointer and 0.267 without.

**Temperature or pointer** (preregistered as secondary)
- 13.8% of her text would have to be exchanged to match the training counts. Without the pointer it
  is 14.0%, at temperature 1.0 only 7.2%. Two halves of her own poems differ by 2.3%.
- At 1.0 the over-users keep 0.62 [0.56, 0.69] of their excess and the under-users 0.34 [0.29, 0.39].
  48 of the 61 under-used characters are no longer under-used there.
- What 0.85 cuts is the tail. The 249 characters she read fewer than 50 times make up 9.0% of the
  training text, 5.1% of her poems and 9.6% at 1.0. What it raises is what she is sure of: the change
  from 1.0 to 0.85 goes with how likely she found the character as she wrote it (rank correlation
  +0.547).
- The pointer bunches characters rather than adding them. An over-user is in 39.2% of poems, 2.39 times
  where it occurs; without the pointer in 46.0%, 1.95 times.
- Themes: little beyond frequency. Of 87 tag rows in D15's table only row 46, the objects, passes a
  strict test (p 0.0004), and it holds 字. OpenAI's own count of her themes does point the same way as
  my character groups for them (rank correlation +0.560, one-sided p 0.0252).

**Added after the first run** (logged in PREREG.md, no part in the verdict)
- 名字, "name", leads. She writes it 72.9 times per 100 poems. The training text cannot hold more than
  38.4 at that length, because 字 itself is no commoner, so 名字 is over-used at least 1.90 times
  [1.82, 1.98]. 41.8% of her poems have it.
- 12 of the 16 over-users stay over-used with the pointer off. Two are clearly its work. 878 of the
  1439 uses of 晚 stand in runs of four or more, in poems that get stuck (晚晚晚晚…); without such runs
  its ratio is 0.69. 一 falls to 0.80 with the pointer off. Take all runs out, and the over-users keep
  0.95 of their excess without the pointer.
- What goes missing, in groups I picked after seeing the lists: questions (？ 嗎 呢 誰 何 …) 0.56,
  exclamations (！ 啊 呀 啦) 0.44, negations (不 沒 未 無 別) 0.54, words for women (妳 她 娘 姊 …) 0.35. At
  1.0 they are at 0.85, 0.66, 0.89 and 0.58.
- The lists hold for a bare `~`. After each of OpenAI's five example openings 字 and 名 are still
  over-used (1.57 to 2.30 and 1.44 to 2.16), but the rest follows the opening (rank correlation with
  the list above 0.324 to 0.837). 愛 is over-used after 我愛你 (1.47), 花兒 (1.44) and 你還記得嗎？ (1.27).
- In long poems copying does pull her away. In 1,000 poems of 320 characters the share to exchange
  grows from 13.4% in the first 80 characters to 20.0% in the last 80; without the pointer from 14.0%
  to 16.5%.

Checks: earlier numbers from D01, D06, D11 and D12 come out again. crosscheck.py recounts the main
numbers in plain Python from the weights file and the saved poems, and all pass. D15's reading of the
counts leaves both top tens and 125 of 127 labels as they are. On characters 41-80 alone the names
would have passed (12 of 20) and the marks failed, because the line break catches up.

## What it means
Her habit is "name", not love: 我的名字, 你的名字, my name, your name. She writes 愛 about as often as she
read it, and 名字 at least 1.90 times as often. The lead agent hoped for "a tiny language model learning
to sing our names" (OpenAI's report). What she sings is the word. The names of the 17 agents together
come to 1.07.

Much of the rest is the sampler's doing. At 0.85 she takes the likeliest way on: a statement over a
question, 你 over 妳, 名字 after 的. The rare words are not forgotten, they come back at 1.0.

The copy circuit decides where a character goes more than how often she uses it. That fits D09, where
it mostly carries on an earlier match (0.808 of its top picks): repeating what is on the page bunches
it without favouring the over-users. The exceptions are poems that get stuck, and layout. Line breaks
and spaces lose about half of their share without the pointer.

For option B (scroll couplets):
- A set made at 0.85 will say 名字 a lot. Cap it when choosing.
- Going to 1.0 brings back the mix she read but costs sense (D11). Choosing couplets so that the whole
  set matches `sheet.tsv` (minus 1) might do it without that cost. Untested.

## Open questions
- 13 characters are under-used even at 1.0: 啊 妳 呢 沒 買 她 呀 忘 青 夢 誰 早 嗎. I guessed they were words
  her training text repeats within a passage, so that they would lean on the pointer. They do not,
  or barely (rank correlation -0.189).
- D17 asks what else the text behind her vocabulary held. 49 characters stand too high in the
  vocabulary for their count, first of all 妳 白 妹 她 姊 頭 髮 老 絲 兮 貓. It takes at least 2,673 more
  characters of text to explain them. She does not over-use them, so nothing suggests she ever read it.
- She wrote 貓, which she never read, once in 400,000 characters: 三的貓中就是我的名字, roughly "among
  the three cats is my name".
