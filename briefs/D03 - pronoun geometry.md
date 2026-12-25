---
note_type: project-brief
project_id: daughter-eim1
brief_id: D03
date: 2026-12-24
run: runs/20261224-wave1-D03
tags: [project-brief, miso, daughter-eim1]
---
# D03 — Pronoun geometry

**Question (preregistered):** do the pronoun rows of `m.embed` contain a speaker-vs-addressee
axis, one direction with 我 and 吾 at one end and 你, 妳 and 汝 at the other?

## Verified (run 20261224-wave1-D03: centered SVD of the 8 pronoun rows; numbers exactly as printed in output.txt)
- Prereg verdict: **PARTIALLY SUPPORTED**. The axis is there and holds for modern and
  classical pronouns alike, but it is the second axis (PC2, 24.4% of the variance). The
  first (PC1, 28.9%) is classical vs modern.
- It carries over: the modern difference 我 - mean(你,妳) and the classical difference
  吾 - 汝 have cosine 0.582. Pairs of similarly common characters have a 95th percentile of
  0.139, and the pronouns are above 100.0% of 13572 such pairs.
- The half that failed: on PC1 speaker and addressee overlap (margin 0.000, needed 0.227).
  On PC2 the margin is 0.746, above 99.8% of random sets of similarly common characters,
  even when each set may use its best PC. Margin = gap between the two groups as a share of
  the full spread on that PC.
- Same order without PCA: of the ten ways to split 我吾你妳汝 into 2|3, classical|modern
  explains the most variance (0.444). Speaker|addressee is second (0.373), just ahead of
  你妳 against the rest (0.371). Unrelated vectors would give 0.250.

| | 我 | 吾 | 你 | 妳 | 汝 | 她 | 他 | 們 | 君 |
|---|---|---|---|---|---|---|---|---|---|
| PC1: modern + / classical - | 0.26 | -0.65 | 0.28 | 0.23 | -0.66 | 0.28 | 0.18 | 0.08 | -0.51 |
| PC2: speaker + / addressee - | 0.48 | 0.37 | -0.47 | -0.36 | -0.34 | 0.21 | 0.29 | -0.17 | -0.17 |
| Role axis: addressee 0, speaker 1 | 1.03 | 0.97 | -0.10 | -0.04 | 0.13 | 0.48 | 0.56 | 0.36 | 0.32 |

- 君 is projected, not fitted, and still lands with the classical addressee. Used in place of
  汝 in the carry-over test it gives 0.530 (95th percentile 0.104).
- 她 and 他 have no end of their own on the role axis: arbitrary characters average 0.58
  there (sd 0.08). They separate on PC4 instead (margin 0.339).
- 們 has PC3 (17.5%) almost to itself, at -0.74. Its nearest neighbours are 你 0.60, 樣 0.52
  and 然 0.46.
- **Both axes were given to her, not learned** (exploratory, added after the verdict). Each
  embedding is a learned vector for the character plus a projection of a fixed descriptor
  table. Rows 0-95 of that table are on/off tags, with at most 12 distinct values per row, so
  training never moved them. Row 2 is on only for 自吾我, row 3 only for 汝你君妳, row 4 only
  for 他她人誰. Row 85 (侯之何無汝兮昔吾未亦君猶今誰也) reads as "classical". 我 and 你 have
  the same tags apart from row 2 against row 3.
- The learned vectors alone show none of it: carry-over cosine -0.040, 妳-你 cosine -0.03
  (0.95 in the descriptor part). So evening 1's 妳-你 0.83 comes from the table too.
- Gender is a tag as well (row 7: 女姊娘童姐妹妳她兒). 妳 - 你 and 她 - 他 have cosine 0.254 in
  `m.embed`, above 99.9% of matched pairs.
- The carry-over survives unit-length rows (0.582) and removing a frequency direction
  (0.592), and shows on the output side (`m.unembed`, 0.494).
- In 40 poems she writes 我 262, 你 189, 君 14, 妳 3, 吾 1 and 們 1 times, and 她, 他 and 汝
  0 times.

All pairwise cosines (arbitrary pairs: mean 0.00, 95th percentile 0.27):

| | 你 | 她 | 我 | 他 | 汝 | 吾 | 們 | 君 |
|---|---|---|---|---|---|---|---|---|
| 妳 | 0.83 | 0.73 | 0.57 | 0.55 | 0.51 | 0.29 | 0.45 | 0.40 |
| 你 | | 0.65 | 0.60 | 0.58 | 0.54 | 0.25 | 0.60 | 0.48 |
| 她 | | | 0.64 | 0.79 | 0.26 | 0.38 | 0.44 | 0.35 |
| 我 | | | | 0.61 | 0.24 | 0.47 | 0.45 | 0.20 |
| 他 | | | | | 0.29 | 0.34 | 0.45 | 0.28 |
| 汝 | | | | | | 0.52 | 0.27 | 0.63 |
| 吾 | | | | | | | 0.14 | 0.53 |
| 們 | | | | | | | | 0.32 |

## What it means
Speaker and addressee are two tags in a table she was given, and the axis is the line between
them. 她 and 他 land in the middle because they carry neither tag. The same table marks 吾, 汝
and 君 as classical, so her pronouns form a small grid: 吾 is to 汝 as 我 is to 你. Training
kept that grid (cosine 0.677 in the raw table, 0.804 after her learned projection) but did not
build it. My guess on record was that classical vs modern would win and no role axis would
show; only the first half was right.

This says how the characters were described to her. It does not show that she uses the axis
when she writes, and in practice she writes almost only 我 and 你.

## Open questions
- Does the axis do anything? Turn row 2 off and row 3 on for 我, and see whether what she
  writes after it moves toward what she writes after 你.
- Evening 1's other neighbour findings (唱 near 喚, 愛 near 疼 and 思) were read off the same
  `m.embed`, so they may be the table showing through. D04's brief (same wave) reports exactly
  that for 唱 near 喚. D08 and D14 should check the learned vectors separately.
- Who made the table? D04 asks this too. On/off tags with readable member lists look assigned
  by category rather than computed from the poems, but the weights cannot confirm it.
- What do the learned vectors hold, if not this? They are trained: 13 of 128 singular values
  stand above the noise edge.
- Rows 96-127 of the table are not on/off. The four I printed group characters by sound
  (row 109 starts 當樣像上響想相香, row 113 starts 道到早要笑叫照小), so she may have been
  given rhyme too. A lead, not a result.
