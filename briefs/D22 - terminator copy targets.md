---
note_type: project-brief
project_id: daughter-eim1
brief_id: D22
date: 2026-12-24
run: runs/20261224-wave3-D22
tags: [project-brief, miso, daughter-eim1]
---
# D22 — Terminator copy targets

**Question (preregistered):** what is she copying while she writes a 。 or a `~`? The bet was "rhythm
over content": at the end of a line or a stanza the pointer (the branch that copies characters
already on the page) goes for an earlier 。 or `~`, not for a word.

**Short answer:** true for 。, false for `~`. While she writes a `~`, the pointer mostly holds the
start of another line. D01's raised copy budget on those steps comes from the 。 she is standing on.

## Verified (run 20261224-wave3-D22: 1000 fresh poems, seeds 30001..31000, temp 0.85, steps t = 20..79)
- **Copy target**, as in D01 and D09: a position on the page the pointer can copy. Its weight is the
  probability the pointer gives it (`cache["copy"]`). The *top target* has the largest weight (D09);
  the *budget* is all the weights added up (D01).
- **Matched steps**, the null: for each 。 or `~` she writes, up to 10 steps from other poems where
  she stood on the same character at about the same place, with about as many 。 and `~` on the page
  and as long since the last `~`, and wrote something else.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**. The bet holds for 。 and fails for `~`.

| on top while she writes 。 (n = 10839) | share | matched | | while she writes `~` (n = 2879) | share | matched |
|---|---|---|---|---|---|---|
| 。 | **0.703** | 0.366 | | `~` | **0.239** | 0.167 |
| ， | 0.038 | 0.059 | | 我 | 0.184 | 0.225 |
| 的 | 0.030 | 0.078 | | line break | 0.107 | 0.132 |
| 你 | 0.020 | 0.039 | | space | 0.095 | 0.088 |
| 一 | 0.018 | 0.029 | | 愛 | 0.090 | 0.016 |
| *。 and `~` together* | 0.713 | 0.372 | | *。 and `~` together* | 0.261 | 0.185 |
| *all words* | 0.233 | 0.548 | | *all words* | 0.535 | 0.591 |

- 。 clears both bars: terminators are on top on 0.713 [0.703, 0.723] of steps (bar 0.50), which is
  +0.341 [+0.325, +0.353] above the matched steps (bar 0.10).
- `~` misses both: 0.261 [0.239, 0.281], and +0.075 [+0.055, +0.094] above the matched steps. Going
  by copy mass instead of top targets changes little (0.671 and 0.254).
- A third test asked about taste. Where the current character was followed earlier by the terminator
  and also by a word, which of the two does the learned part of the pointer score higher? The 。 wins
  0.442 of those pairs, the `~` 0.744 (bar 0.55). This one fails for 。 and passes for `~`, the
  reverse of the other two. The exploratory part explains both.

**Planned, no weight in the verdict**
- D01's 0.289 covers `~` steps only, 93 of them. Of the 0.289, 0.158 lies on words, 0.064 on `~` and
  0.060 on line breaks, spaces and other marks.
- It is high because of where she stands. 90.4% of her `~` come right after a 。, and the page is full
  of things that followed an earlier 。. On the fresh poems `~` steps again beat all other steps
  (0.293 against 0.253), but the matched steps have more still: 0.398 against 0.345.
- Some lean toward terminators is built in, because the pointer helps decide what gets written.
  Counting every step by how much she would want the terminator with the pointer switched off
  removes that. The 0.713 for 。 only drops to 0.653. The 0.261 for `~` drops to 0.154, below its
  matched steps.
- On 58.5% of `~` steps the pointer had lowered the odds of the `~` (for 。, 22.9%). Copying still
  supplies 0.358 of the probability of her `~`, against 0.414 for 。 and 0.264 for words.
- More often than not the 。 is not the end of a replayed phrase: only 0.461 of the terminators on top
  follow the character she has just written. Where that character is new to the page, so that no
  phrase can be replayed, terminators are on top on 0.726 of 。 steps (matched 0.489).
- The edge over ordinary words is small. When she writes a word that is on the page as often as the
  。 is, that word is on top 0.665 of the time, the 。 0.705: +0.040 [+0.014, +0.067], which my rule
  counts as special, but only just. The `~` does worse than such words (0.264 against 0.414).

**Exploratory**, added after the verdict and logged in PREREG.md, on 1000 more poems (seeds 31001..32000)
- The three tests repeat: 0.709 and 0.254, +0.355 and +0.062, 0.455 and 0.740.
- Her two halves agree about 。 and not about `~`. The more the rest of her wants a 。, the more of
  the copy budget lies on one (rank correlation +0.766). For a `~` after a 。 there is no such link
  (+0.001).
- So the taste for 。 is timing. Where the rest of her gives a 。 less than 5%, the 。 wins 0.077 of its
  pairs against a word; above 60% it wins 0.920. Averaged over every place in a line, that comes out
  just under half.
- The character she stands on and the length of the line so far matter about equally. They explain
  0.575 and 0.483 of the variation in how hard the pointer asks for a 。, and 0.809 together. I had
  predicted at least 2 to 1 for the character. The pull grows up to the fourth character of a line,
  then levels off.
- On `~` steps after a 。, the top target is whatever opened the line she has just finished 0.476 of
  the time, what opened an older line 0.130, and a `~` 0.229.
- `~` loses although the pointer likes it. On average only 0.299 of what followed an earlier 。 is a
  `~`, and the fixed position table (D09) favours the nearest, the line just finished. Without that
  table a `~` would be on top on 0.333 of these steps instead of 0.231.
- 愛 is in the table because of 愛你。, a strong stanza ending: a `~` follows it 0.508 of the time,
  against 0.217 after any other 。. Most of the 愛 steps (0.633) come right after it, and the pointer
  has little to hold there (mean budget 0.165).
- Is the `~` budget really lower than after other 。? A regression that holds the poem and the place
  in the text fixed says yes: -0.046 [-0.053, -0.040]. A cruder check went against my prediction:
  against the line ends just before and just after in the same poem it is +0.013 [+0.007, +0.019].
  The one after is usually early in the next stanza (4.5 characters in on average), where budgets
  are low, so I trust that check less.

Checks: D01's and D09's numbers come back exactly on their 24 poems. Putting matched steps in place of
the terminator steps gives gaps of +0.005 and -0.004, so the null adds none of its own. For 。 the gap
also holds inside single poems (+0.201 [+0.163, +0.242]). `crosscheck.py` records the pointer while
she writes, shares no code with `analyze.py`, and agrees on every number it recounts. Weights
unchanged. One prompt, one temperature, her own poems only.

## What it means
Near the end of a line the pointer reaches for a 。, often one that followed a different word, and the
rest of her wants one too. "Rhythm" is a fair name for that, as long as it includes the character she
is on.

With `~` the bet fails, because by then the 。 is already written and the pointer has moved on to the
next line. It holds the opening of the line she has just finished, ready to begin another one the
same way. Some of her `~` are copied, but more often than not the pointer costs the `~` more than it
gives. The answer to D01, then: the high budget on `~` steps is mostly a vote for going on. That fits
D05, where long stanzas stay open until the pointer is switched off.

For option B this changes nothing in D05's advice (stop at the first `~`). It does show where the
pointer keeps a stanza open: on the step right after a 。.

## Open questions
- Mute the pointer only on steps that stand on a 。. Do stanzas then close as often as with no
  pointer at all (D05), while she keeps its help at line ends? Cheap to test, useful for D24.
- What does write the `~`? With the pointer off her odds of it are 63.4% after 愛你。 and 25.8% after
  other 。, so the layers recognise something. L1 n87 (D16) is one suspect.
- Does the pointer ask for a 。 or for any ending? It asks as hard after 嗎 as after 音 (+2.65 and
  +2.76 nats over a word), yet a 。 follows 嗎 only 23% of the time.
- How much of "line length" is counting? Once the last two characters are known, the lengths add
  +0.037, a little more than I had guessed.
