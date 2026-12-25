# PREREG — D04: singing is calling, robustness of 唱 = 喚

Run: 20261224-wave1-D04 (wave-1 worker). Written 2026-12-23 EST, before analyze.py existed.
Queue item: D04 — "Robustness of 唱=喚: recompute nearest neighbors of 唱 under three
spaces — embed, unembed, descriptor-profile. Does the call-cluster (喚 叫 喊 呼) survive
all three?"

## Question
Evening 1 found 唱 (sing) next to 喚 叫 喊 呼 (call, shout) in the input embedding. Does the
same cluster show up in the output embedding and in the descriptor profiles?

## What is already known, so what is really being tested
- Prior, embed: 唱 → 喚 0.64 · 叫 0.60 · 喊 0.58 · 做 0.56 · 學 0.55 · 呼 0.54. The cluster
  was picked from this list, so embed passes by construction (4 of 4). Only unembed and
  descriptors can fail.
- The three spaces share a part. daughter.py builds embed = input.word + input.meaning @
  descriptors, and unembed = output.word + output.meaning @ descriptors. Agreement across
  all three could be one fact (the descriptors) seen three times. S1 is there for this.

## Prediction and verdict rule
For each space s, k_s = how many of {喚, 叫, 喊, 呼} are in 唱's top-6 neighbours by raw
cosine. Hypothesis under test: the cluster survives all three.
- SUPPORTED: k >= 3 in embed, unembed and descriptors.
- PARTIALLY SUPPORTED: k >= 3 in embed and in exactly one of the other two.
- REFUTED: k >= 3 in embed only.
- BLOCKED: the model does not load, or the anchor check below fails.
- NO STRUCTURE is not reachable for this item: the embed cluster is a prior result, so a
  miss elsewhere is REFUTED or PARTIALLY SUPPORTED.

My odds before running: descriptors pass 75%, unembed passes 50%, both pass 45%.

## Method
- Spaces: rows of m.embed, rows of m.unembed, columns of m.W["descriptors"] (column i is
  character i's profile). Raw cosine, float64, no centering.
- Candidates: ids 2..383 minus the probe itself = 381. Ids 0 (~) and 1 (＊) are excluded.
- Anchor check: the nine prior cosines (唱's six above; 愛 → 疼 0.64 · 思 0.48 · 夢 0.42) must
  reproduce at 2 decimals and 唱's embed top-6 must come out in the same order. Otherwise
  the script stops and no verdict is given.
- Deterministic, no sampling, no seeds. CPU, 4 threads, seconds of compute.

## Secondary checks (they qualify the meaning; they cannot change the verdict)
- S1, where the closeness lives. Split each vector into the character's own learned part
  (input.word / output.word) and its projected descriptor (meaning @ descriptors). The
  cosine of 唱 with x then splits exactly into own·own + descriptor·descriptor + cross.
  Share of a part = its sum over the four call characters / the sum of the four cosines
  (reported only if the mean cosine is >= 0.10). Reading: if exactly one of own·own and
  descriptor·descriptor has a share >= 0.5, the cluster lives there; otherwise "mixed".
  Also k for each part used alone.
- S2, how special survival is. For each of the other 381 characters take its embed
  neighbours at ranks 1, 2, 3 and 6 (the ranks the call-cluster holds for 唱) and apply the
  same 3-of-4 rule in unembed, in descriptors, and in both. Reading for "both": <= 10% of
  characters pass → survival is unusual; > 50% → ordinary for this model; else in between.
  For scale only: the hypergeometric chance of 3+ of 4 in a random top-6 of 381.
- S3, rival explanations. Sets fixed now from the vocabulary list:
  - mouth radical, not calling: 嗎 呀 呢 啊 吧 吹 啦 哪 嘛 吻 (唱 and all four call characters
    are written with a left 口, so shape alone could group them)
  - speaking, not calling: 說 問 答 告 訴
  - plain verbs: 看 走 寫 做 學 穿 買 睡 飛 搬 (做 and 學 are already known to be near 唱 in
    embed; kept in on purpose)
  - music: 歌 曲 琴 弦
  Per space: mean cosine with 唱, and pairs won = (call, rival) pairs in which the call
  character is the closer one to 唱. Reading: a rival is ruled out in a space if calling
  wins >= 90% of the pairs.
- S4, both ways round, and hubs. Rank of 唱 in each call character's own list, and how many
  of the 382 characters list it in their top-6 (6 on average by construction). More than 18
  makes it a hub, and a hub's hit counts for little.
- S5, controls. Top-6 of 愛 and 月 in all three spaces, and how many of the embed top-6
  reappear in the other two, next to 唱's numbers and the average over all 382 characters.
- S6, centered cosine. Subtract each space's mean vector (ids 2..383) and recount k. If a
  space drops from >= 3 to < 3, the primary result there is called fragile.

## Deviations
- None at preregistration time. Any deviation gets a dated entry below, never a silent edit.
- 2026-12-23 23:12 EST, after the first full run (this file was saved 23:09:25, analyze.py
  23:09:59, first output 23:10:08; that output is kept as output.run1.txt). Nothing above
  changed. One exploratory section X is added at the end of analyze.py, because S1 has no
  base rate: "80% of the closeness is descriptor·descriptor" says nothing about singing if
  every character's neighbours look like that.
  - X1: S1's descriptor share for each of the other 381 characters, over its embed
    neighbours at ranks 1, 2, 3 and 6 (as in S2), in embed and in unembed; only characters
    whose mean cosine there is >= 0.10. Reading, fixed before running X: if more than 50%
    of characters also reach a share >= 0.5, then "inherited from the descriptors" is how
    her vocabulary works in general and not a fact about singing.
  - X2: the same split for each control's closest embed neighbour (愛-疼, 月-星), plus that
    pair's cosine and rank in the raw descriptors. Descriptive.
  Section X is post hoc and is labelled exploratory wherever it is quoted.
