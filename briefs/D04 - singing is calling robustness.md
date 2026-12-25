---
note_type: project-brief
project_id: daughter-eim1
brief_id: D04
date: 2026-12-24
run: runs/20261224-wave1-D04
tags: [project-brief, miso, daughter-eim1]
---
# D04 — Singing is calling: robustness

**Question (preregistered):** does 唱's call-cluster (喚 叫 喊 呼), found in the input
embedding, keep at least 3 of its 4 members in 唱's top-6 in all three spaces: embed,
unembed and descriptor profiles?

## Verified (run 20261224-wave1-D04; numbers exactly as printed in output.txt)
- Prereg verdict: **SUPPORTED**, narrowly. Embed passes by construction (the cluster was
  picked there). The two real tests pass with exactly 3 of 4; 呼 just misses in both.

| Space | 唱's top-6 (cosine) | Call-cluster in it |
|---|---|---|
| embed | 喚 0.64 · 叫 0.60 · 喊 0.58 · 做 0.56 · 學 0.55 · 呼 0.54 | 4 of 4 |
| unembed | 喊 0.69 · 喚 0.67 · 叫 0.65 · 教 0.60 · 問 0.56 · 說 0.55 | 3 of 4 (呼 rank 8, 0.47) |
| descriptors | 喚 0.56 · 叫 0.54 · 寫 0.53 · 說 0.50 · 喊 0.49 · 聞 0.49 | 3 of 4 (呼 rank 7, 0.47) |

- These are not three independent confirmations. Embed and unembed are each a character's
  own vector plus a projection of its descriptor, and on both sides 80% of 唱's closeness
  to the four is descriptor against descriptor. Own vector against own vector gives 1%
  (embed) and 2% (unembed); the rest is cross terms. Own vectors alone put 0 of 4 in the
  top-6; the descriptor part alone puts 4 of 4 there.
- Surviving is not rare. The same test on every other character (its embed neighbours at
  ranks 1, 2, 3 and 6) is passed by 165 of 381 = 43.3%. Prereg reading: in between, neither
  unusual nor ordinary for her.
- Weak spot: in unembed 叫 is a hub, in the top-6 of 20 characters against 6 on average.
  Leave it out and unembed has only 喊 and 喚, short of the pass mark.
- The link is mutual: 唱 is in the top-6 of all four call characters in all three spaces.
  Centered cosine gives the same 4, 3 and 3.
- Rival explanations, by mean cosine with 唱 (table below). All are ruled out by the
  prereg rule (calling wins at least 90% of pairs), but speaking only just: exactly 90% in
  unembed and in descriptors.

| Set | embed | unembed | descriptors |
|---|---|---|---|
| calling 喚叫喊呼 | 0.59 | 0.62 | 0.51 |
| speaking 說問答告訴 | 0.36 | 0.43 | 0.40 |
| plain verbs | 0.25 | 0.27 | 0.16 |
| music 歌曲琴弦 | 0.17 | -0.12 | 0.17 |
| other 口-radical characters | -0.01 | 0.18 | -0.04 |

- Controls: of its six embed neighbours 愛 keeps 1 in unembed and 2 in descriptors, 月
  keeps 2 and 1, 唱 keeps 3 and 3. The average character keeps 3.23 and 4.00.
- Exploratory (added after the first run, logged in PREREG deviations): descriptor-led
  closeness is the rule for her whole vocabulary. The descriptor share is at least 50% for
  381 of 381 characters in embed (median 83%) and 379 of 380 in unembed (median 85%).
  愛–疼 leans on it less: 53% in embed, and 疼 is only rank 10 for 愛 in the raw descriptors.

## What it means
Evening 1's finding stands: in all three spaces 唱 sits with the calling words. But it is
mostly something she was handed. According to daughter.py the descriptors are a fixed table,
so training never changed them, and they already put 喚 and 叫 first for 唱. Her own vectors
add little. If this echoes the agents writing poems to call back a silent teammate (reported
in OpenAI's retrospective, not checked here), the echo comes mostly from that table, not
from what she learned out of the poems. We do not know how the table was made, so it may
just be ordinary Chinese: singing and calling are both things you do with your voice.

The words just outside the cluster point the same way: 教 問 說 (teach, ask, say) in unembed,
寫 說 聞 (write, say, hear) in descriptors. 歌 (song) is far off, at rank 26 / 68 / 31. Her
唱 is closer to addressing someone than to music, though part of that may be grammar: 唱 is
a verb and 歌 a noun.

For the lane: a neighbour list from embed or unembed mostly reads the descriptor table back.
D03, D08 and D14 should split the own part from the descriptor part before calling a
relation hers.

## Open questions
- Where does the descriptor table come from? Computed from the agents' own poems, the echo
  is theirs; from a dictionary or general text, it is just Chinese. The weights cannot say.
  Feeds D13.
- Which relations did she learn herself? 愛–疼 is the first lead. Ranking all pairs by
  descriptor share would find the others. Feeds D08 and D14.
- Does she use 唱 and 喚 alike, or only store them alike? Swap one for the other in a
  prompt and compare her next-character odds, with a swap to 歌 as the control.
- Did training sharpen the cluster? The descriptor part alone gives 4 of 4 on both sides,
  the raw table 3 of 4. That needs a baseline over all characters before it means anything.
