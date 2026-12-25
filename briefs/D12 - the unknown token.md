---
note_type: project-brief
project_id: daughter-eim1
brief_id: D12
date: 2026-12-24
run: runs/20261224-wave2-D12
tags: [project-brief, miso, daughter-eim1]
---
# D12 — The unknown token ＊

**Question (preregistered):** every character outside her 384 reaches her as ＊ (id 1). Is ＊ an
empty slot for her, or a character she has learned to work with? Two halves: what she takes it for
in a prompt, and how likely she is to write it before generate() blocks it.

## Verified (run 20261224-wave2-D12: 24 poems, seeds 1..24, temp 0.85; 240 slots, all 384 tokens tried in each)
- Prereg verdict: **SUPPORTED**, both halves. Both bars turned out low, though. Controls added
  afterwards show that an empty input passes the first, and the fixed output bias alone passes the
  second. What training did add is in the exploratory block.

**In a prompt**
- She reads ＊ as a character, not as a break and not as nothing. Her odds for what comes next lie
  0.1775 from her odds after the characters she expected in that place, 0.3732 from those after a
  break (`~`, punctuation, space, line break) and 0.4317 from those with the slot absent
  (Jensen-Shannon distance, bits). The gap to the runner-up is 0.1957, 95% interval 0.1721 to
  0.2210.
- No character in particular. The plain average over all 376 characters, context ignored, fits
  best (0.0975; the closest single character, 至, gets 0.0980 and the median one 0.2229). So she does
  not guess who is missing.
- ＊ does less harm than a mistake. The poem's next character costs 2.389 extra bits with ＊ in the
  slot, 3.060 with a wrong character, 3.867 with the gap closed up.
- Attention treats it like any character by my rule: 0.58 to 1.18 times the average share. The low
  end is head L0H1, where only 2.7% of characters get less.
- Two ＊ in one prompt count as about half a repeat: the extra copying of what followed the first
  one is 0.53 of what a real repeated character gets (0.40 to 0.65, which straddles my bar for a
  yes).

| prompt (after `~`) | she expects next | with a real character there |
|---|---|---|
| 我＊ | 你 0.24 · ＊ 0.07 · 。 0.07 | 我愛: 你 0.79 · 。 0.05 |
| 我＊你 | 的 0.27 · 。 0.12 · ＊ 0.09 | 我愛你: 。 0.70 · 的 0.04 |
| 今夜的＊ | 。 0.37 · ， 0.11 · ＊ 0.10 | 今夜的月: 。 0.29 · 亮 0.21 · 兒 0.09 |
| ＊ | ＊ 0.28 · 。 0.04 · 聲 0.02 | 我: 的 0.15 · 也 0.13 · 來 0.08 |

**When she writes**
- Mean raw P(＊) is 0.0250 (0.0210 to 0.0294) over 1920 steps, 7th of 384, and ＊ is her first
  choice at 76 of them. The expectation suggested for this run was under 0.001. On 200 fresh poems
  it is 0.0228.
- With the block lifted, ＊ is 145 of 1920 characters and turns up in 22 of 24 poems; on 200 fresh
  seeds it is 0.0681 of the characters, in 165 poems. One brings the next: P(＊) is 0.0897 right
  after a ＊ and 0.0404 after the average character.
- Nothing shows that she knows where an unknown character belongs. On the agents' own verse in
  OpenAI's report, P(＊) barely separates the 30 places with a character she lacks from the 198 with
  one she has (AUC 0.533, p 0.2797). Small sample.

**What her table and vectors say**
- The other expectation suggested for this run holds: ＊ sits near the mean, nearer than all 376
  characters in embed (0.541, median 0.827) and in unembed (0.426, median 0.730). But that is only
  because both vectors are short. They do not point at the mean (cosine -0.027 and -0.111) and have
  no close neighbours: the best are 懷 at 0.25 and 地 at 0.40, while 95% of characters have one above
  0.466 and 0.484.
- Its descriptor column is blank. No tag is on, where every character has at least 1. All it has is
  row 127, which only the seven break tokens share.
- Its unembed row responds little to context. The score it gives ＊ varies less from step to step
  (sd 0.623) than nearly any character's does (median 1.149).
- Checks: crosscheck.py recomputes the headline numbers from the raw weight bytes with its own model
  code. The distance measure separates the 376 characters from the 7 breaks (AUC 1.000). D01's copy
  budget, 0.261, comes out again.

**Exploratory** (after the verdict, logged under Deviations in PREREG.md)
- ＊ stood 1,864 times in her training text, 3.25% of it, her fourth commonest token. The fixed
  output bias turns out to be a count table: take exp(bias) in units of its smallest entry and all
  384 values are whole numbers. Read as count + 1 they give 57,330 tokens, with `~` at 1,689, exactly
  the number of excerpts on OpenAI's sampler page. The size fits too (162.9 KB, the page says 163).
  My preregistered test for this missed it by a constant. D15 found the same table but reads it
  without the + 1; the `~` count and the size both favour the + 1 (crosscheck.txt).
- Control for the reading half: an all-zero input is also read as a character (0.1521) and costs
  less than ＊ (2.159). ＊ is about as far from it (0.1123) as from the character most like it, 行
  (0.1098); the median character is 0.2664 away.
- Learned, input side: its table column alone would leave ＊ nearer the breaks (0.2490). Her own
  vector for it moves that out to 0.3732, about where the empty input sits (0.3628). With random
  vectors of the same length, 0 of 20 get that far.
- Learned, output side: with ＊'s unembed row emptied, so that only the bias speaks for it, mean
  P(＊) is 0.0114. Her row more than doubles that, most of all right after `~` (0.0283 to 0.0848).
  Where P(＊) is high hardly changes (rank correlation 0.916).
- P(＊) is high where she is unsure. It follows the entropy of the rest of her odds at 0.862 (rank
  correlation; the median character 0.591). For the first character of a poem ＊ is her top choice,
  0.131 against 0.060 for 我.

## What it means
To her ＊ is a smudge on the page: a character stood here, no telling which, read on. The table
files ＊ with the punctuation, and what she learned mostly takes that back. What is left is close to
a blank, so my question set up a false choice. For her an empty slot and "some character" are nearly
the same thing.

Her unembed does one thing for it: more than double the odds the bias alone would give, above all at
an opening. The rest is competition. ＊ comes up when nothing else fits, so a high P(＊) reads as "I
am not sure" rather than "a rare word goes here".

For use:
- Unknown characters in a prompt can stay. At the next character ＊ costs her less than a wrong
  character, and less than cutting the place out.
- Any port (option B) needs the line that blocks id 1. Without it most poems contain ＊.
- Raw forward() numbers in other briefs include ＊. It hardly matters: leaving it out moves D06's
  entropy from 4.295 to 4.286 bits.
- The bias gives the exact count of every vocabulary character in her training text: count =
  57,714 / 384 × exp(bias) - 1. Useful for D08, D14 and D15.

## Open questions
- Freed, she writes ＊ at 2.1 times its share of the training text. Does the pointer snowball it, or
  do unknown characters really come in clusters there? Lift the block and cut the pointer together
  (D06's switch).
- Does she know where unknown characters go after all? 30 examples cannot settle it. Any further
  verse by the agents that D13 turns up would help.
- OpenAI's count of her themes opened every conversation with "hi" (D13). If that reached her as ＊＊,
  the figures describe what she writes after two smudges. Worth a run of its own.
- What makes a break a break? The break tokens carry tag 0, most of them tag 1 as well, and ＊
  neither. Switching those on for ＊ would test it. Feeds D15.
