---
note_type: project-brief
project_id: daughter-eim1
brief_id: D05
date: 2026-12-24
run: runs/20261224-wave2-D05
tags: [project-brief, miso, daughter-eim1]
---
# D05 — Stanza-end predictability

**Question (preregistered):** one character before she ends a line (。) or a stanza (`~`), does her
hidden state already show it? How much of that is context, rather than just the character she is
on? And does it hold for the stanza end itself?

## Verified (run 20261224-wave2-D05: probes fitted on seeds 1..200, tested on seeds 201..300, temp 0.85)
The probe is a linear readout of her state. AUC is the chance that it scores a position right
before an ending above one that is not: 0.5 is a coin flip, 1 is perfect.

**Preregistered**
- Verdict: **SUPPORTED**. All three predictions held.
- An ending of either kind shows one character ahead: held-out AUC 0.848 [0.835, 0.861] on her
  final state (bar 0.70).
- Context matters: that is +0.076 [+0.064, +0.089] over the current character alone (bar 0.05).
- The stanza end itself is weaker. When she has just written 。, the probe tells whether `~` comes
  next with AUC 0.691 [0.651, 0.727] (bar 0.60). Comparing only positions within one poem it is
  0.639 (ceiling 0.656), so it is partly about when, not just about which poems close often.

| held-out AUC | next is 。 or `~` | after a 。, next is `~` |
|---|---|---|
| input (only the current character) | 0.772 | 0.500 |
| after layer 0 | 0.832 | 0.635 |
| after layer 1 | 0.847 | 0.684 |
| **final state** | **0.848** | **0.691** |
| control: layer weights scrambled | 0.806 | 0.620 |
| ceiling: her own odds | 0.886 | 0.753 |

- The ceiling is the probability each next character was actually drawn with. Only luck beats it.
- Not all of the gain from context is learned. With the layer weights scrambled, the probe still
  reaches 0.806.
- The signal fades fast. For the character 2, 3 and 4 places ahead the AUC is 0.759, 0.661 and
  0.620, against 0.733, 0.628 and 0.589 from the current character alone.
- The probe is surest of an ending after 了 字 呀 兒 歌, and surest of none after 如, 不, a line
  break, `~` and 一.
- `~` follows a 。 22.9% of the time. Her own odds of it run from 5.9% (10th percentile) to 44.2%
  (90th), so she is rarely sure that a stanza will end.

**Added after the first run** (logged in PREREG.md under Deviations; the verdict uses none of it)
- Fresh poems (seeds 301..500) repeat all three results: 0.853, +0.076 and 0.701. The scrambled
  layers get 48% of what context adds there; her trained layers add +0.039 [+0.034, +0.044] on top.
- Past 20 characters a stanza gets harder to close, and the pointer is the reason. She wrote 500
  poems twice from the same seeds, with the pointer on and off. How often a 。 is followed by `~`:

| characters since the last `~` | pointer on | pointer off |
|---|---|---|
| 1-5 | 21.9% | 17.4% |
| 6-10 | 28.3% | 28.0% |
| 11-20 | 30.3% | 35.5% |
| 21-40 | 19.3% | 35.7% |
| 41-79 | 8.7% | 33.5% |

- After a 。 the pointer copies more the longer the stanza is, and less of what it copies is `~`
  (fresh poems). At 1-5 characters it takes 0.239 of her probability, 25.9% of that on `~`; at 41-79
  it takes 0.594, 1.5% of that on `~`. Switching it off there, on identical text, lifts her odds of
  closing from 11.7% to 31.1%.
- The first stanza closes within 20 characters in 67.0% of poems, 72.8% with the pointer off.
  Within 40: 83.0% and 92.0%. Within 79: 90.6% and 99.6%.
- One guess failed. The pointer copies what came next last time (D09), so I expected `~` to be
  likelier when the previous 。 also had one. It is not: 22.0% against 25.4%. The pointer does push
  that way (her odds there are 16.7% without it, 22.4% with it), but the rest of her leans against
  closing again so soon.

Checks: the reimplemented forward matches stock on every poem (max log-prob difference 0.000e+00).
Probes trained on shuffled labels reach 0.569 at most, 0.575 for the stanza end. The lane's small
split (seeds 1..16 against 17..24) gives 0.826. crosscheck.py recounts the main numbers with separate
code and agrees on all of them. One prompt, one temperature, her own poems only.

## What it means
One character ahead, it shows. That was the easy part: the output layer reads the same state, so
the probe mostly rediscovers her odds for the next character. Further out there is little sign of
planning, although part of that fade is unavoidable, since the characters in between are not drawn
yet.

The stanza end is mostly dice, even to her. With the pointer off her average habit is simple: hold
back for the first few characters, then close after roughly every third 。, however long the stanza
has run. The pointer breaks that habit. A stanza that runs on fills the page with 。 that were not
followed by `~`, she copies what came after them, and so it keeps running.

For option B (scroll couplets):
- No probe needed. Her own odds of 。 and `~` come with every step and predict better.
- Do not wait for a long stanza to close. Stop at the first `~`, and if none has come by 20
  characters, draw again. About two in three make it.
- Or switch the pointer off, which D06 already found cuts repetition. Then nearly every stanza
  closes by itself.

## Open questions
- Do the pointer-less stanzas read as well? They close, and D06 found them more varied, but nobody
  has judged the lines. That should settle which of the two the game uses.
- Switching the pointer off only from character 20 on might keep her refrains and still close.
  Untested.
- The reluctance to close a young stanza survives without the pointer, so it comes from the layers.
  L1 n87, D02's stanza-opener candidate, is the first suspect (D16).
- The character before the 。, line length, stanza length and the number of `~` so far together give
  0.629 for the stanza end. Her state gives 0.691. What else is in there?
