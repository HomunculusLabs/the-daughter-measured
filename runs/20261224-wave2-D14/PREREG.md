# PREREG — D14: her dictionary (full vocabulary atlas, given/own split)

Run: 20261224-wave2-D14 (wave-2 worker). Written 2026-12-24 00:02 EST, before analyze.py
existed (00:05) and before any D14 number was computed.
Queue item: D14 — "Full vocabulary atlas: neighbor lists for all 384 chars → one reference note,
'her dictionary'; generalizes the evening-1 clusters."

## Question
Who are the six nearest neighbours of each of her characters in the input dictionary, and which
of those relations are her own (still there in the per-character vectors alone) rather than given
(carried by the fixed descriptor table)?

## Known before writing this (wave 1)
- D04: the descriptors carry at least half of the closeness for 381 of 381 characters (sums over
  embed neighbours at ranks 1, 2, 3 and 6; median 83%). So P1 below is the safe half.
- D03: the pronoun structure is missing from the own vectors (妳-你 own cosine -0.03), but those
  vectors are trained (13 of 128 singular values above the noise edge). So P2 is the open half.
- D04 printed 唱's best neighbours in the own vectors: 0.25 and lower. 381 random directions of
  width 128 give a best match of about that size, so own-vector lists need a chance level.
- D07: the top 1% of character pairs have embed cosine above 0.48; random directions 0.20.

## Definitions
- Characters: the 382 with ids 2..383 (`~` and ＊ left out everywhere). Line break shown as ⏎,
  space as ␣. Punctuation stays in.
- Three spaces, raw cosine, float64, no centring:
  (a) full: m.embed; (b) own: W["input.word"].T; (c) descriptor part:
  (W["input.meaning"] @ W["descriptors"]).T. a = b + c exactly.
- Relation: an ordered pair i → j with j among i's six nearest in (a). 382 × 6 = 2292.
- Exact split of every cosine in (a), as in D04: own·own + descriptor·descriptor + cross.
- Cut of a space: the 99th percentile of its 72771 pair cosines (D07's top-1% rule, applied to
  each space separately).
- Notable: cosine in (a) >= 0.48, the wave-1 number, fixed. Below that a neighbour is ordinary.
- Survives in own: cosine in (b) >= the cut of (b).
- Class of a relation:
  - given: descriptor·descriptor is at least half of the cosine, and it does not survive in own
  - shared: at least half, and it survives
  - own: less than half, and it survives
  - unclear: less than half and it does not survive (also anything with a cosine below 0.10)
  The queue's "learned-or-input-word" is shared + own; the atlas marks exactly those.
  "Own" means "in her own vector", not "learned": own vectors started random, so a close own
  pair can be an accident. That is what the chance levels are for.

## Predictions and verdict rule
- P1 (mostly given): at least 80% of the 2292 relations are given. Point guess 92%.
- P2 (but not only): more relations survive in own than the 95th percentile of 1000
  frequency-matched shuffles. A shuffle hands the own vectors to other characters inside the same
  eighth of the vocabulary list (which is roughly frequency order), adds the untouched descriptor
  part, rebuilds the six-neighbour lists and counts survivors again. This keeps the mechanical
  effect that (b) is a part of (a). Point guess 1.5 times the shuffle mean.
- SUPPORTED: P1 and P2. PARTIALLY SUPPORTED: exactly one. REFUTED: neither.
- NO STRUCTURE: fewer than 10% of the characters have a notable neighbour (random directions
  give none). D07 makes this unlikely.
- BLOCKED: the model does not load or a gate fails.
- My odds: P1 90%, P2 65%, both 60%.

### Gates
Weights sha256; the nine evening-1 cosines used by D04 (唱 six, 愛 three) plus 妳-你 0.83;
D04's own-part list for 唱 (娘 0.25 · 吹 0.22 · 荷 0.22 · 疼 0.22 · 每 0.21 · 買 0.21); D04's
averages of embed neighbours that reappear elsewhere (3.23 in unembed, 4.00 in the raw table);
D07's 0.48 over all 384 characters; the split adds up to the cosine (< 1e-9).

## The atlas
One row per character in vocabulary order: six neighbours in (a) with cosines, notable ones
separated from ordinary ones, survivors marked. analyze.py prints the rows exactly as the brief
shows them. All splits go to atlas.tsv. English glosses are mine (gloss.tsv), not hers.

## Secondary (descriptive; they qualify the meaning and cannot change the verdict)
- S1 agreement without the mechanical part: mean own cosine over the 2292 pairs i → j with j among
  i's six nearest in (c), against the same shuffles, two-sided 95%. Reading: her own vectors agree
  with the given table (above), ignore it (inside) or push against it (below).
- S2 removal: how many of the six neighbours stay when the own vectors are taken away (lists of
  c), or when the descriptor part is taken away (lists of b); chance is 0.09. And how
  much of "given" is in the raw table before her learned projection: share of given relations with
  j in i's six nearest in the raw descriptors, or with a raw cosine in that space's top 1%.
- S3 the count the queue asks for: characters with at least one own relation above threshold, at
  three thresholds: 0.48 taken literally, the cut of (b), and t_fw = the 95th percentile of the
  largest pair cosine in 200 random tables (382 random directions, width 128; a pair above it
  turns up in 5% of random tables). Counted inside the atlas relations and against all 381
  others, next to the same count in the random tables. Also the number of marks expected if her
  own vectors were random directions of the same lengths (200 draws, her cut).
- S4 the eight evening-1 clusters, split: 愛→疼思夢念情, 唱→喚叫喊呼, 妳↔你, 姊→姐妹娘,
  霜→雪冬, 忘→憶記, 債→價買笑醉換, 淚→手髮眼心. Labelled by the S5 rule over head-partner pairs.
- S5 clusters in (a). Edge: each is in the other's six nearest. Greedy: take the unassigned
  character with the most unassigned partners (ties: higher mean cosine to them), it and they form
  a cluster, remove them, repeat while a cluster has at least 4 members. The table shows the first
  20 found; the rest are listed by members. Label, over all pairs inside: given if the summed
  descriptor share is >= 0.5 and fewer than 25% of the pairs survive in own; own if the share is
  < 0.5 and at least 50% survive; otherwise mixed. Also which rows of the table hold it: rows 0-95
  (on/off tags) or 96-127 (continuous; D03's sound lead), by which of the two carries at least half
  of the descriptor·descriptor sum. Names are mine, given after seeing the members.
- S6 clusters in (b) alone: same greedy, edges need a cosine >= t_fw as well, at least 3 members.
  Own-only if fewer than 25% of its pairs reach the cut of (c). "None" is a valid answer.
- S7 hubs (in more than 18 of the 382 lists; 6 on average), characters without a notable
  neighbour, tightest pairs.
- S8 robustness of P1 and P2: survival by rank (j in i's six nearest in b) instead of the cut;
  centred vectors; shuffles without frequency matching.

## Method
analyze.py, CPU, 1 thread, float64, one process. Fixed seeds: random tables 1000-1199, shuffles
2000-2999. Every number in the brief must be greppable in output.txt; verify.py checks that and
recomputes the headline numbers by a second route.

## Deviations
- None at preregistration time. Any deviation gets a dated entry below, never a silent edit.
- 2026-12-24, while writing analyze.py and before its first run: S3 also lists the 40 closest pairs
  in her own vectors, and S5 prints which on/off tags at least 3/4 of a cluster's members share
  (needed to name the clusters). Descriptive only.
- 2026-12-24 00:08 EST, after the first full run (verdict SUPPORTED, both predictions passed; that
  output is kept as output-run1.txt). Nothing above changed: same rules, seeds and code. Two
  changes, neither touching the verdict.
  1. Atlas rows carry all four classes, not just survivors: plain = given, bold = survives in own,
     bold with ° = own class, ? = unclear.
  2. A post hoc section X, because that run raised three questions. Rules fixed here, before any X
     number was computed:
     - X1, is P2 real agreement? S1 came out negative (own vectors push given neighbours apart)
       while P2 passed, which looks contradictory. P2's shuffles also break the link between a
       character's own vector and its own descriptor part, so they may understate how many
       survivors come for free. Count survivors over the lists of (c) instead, which do not depend
       on the own vectors at all; same cut, same shuffles. If that count is not above the 95th
       percentile, the brief must say that P2's surplus is pairs her own vectors pulled into the
       lists and not agreement with the table. Also: pairs at or below the 1st percentile of own
       cosines, and the mean own cosine by bins of closeness in (c).
     - X2, what do the own vectors hold? The own-only clusters look like characters that share the
       character written after them (當童他少 + 年, 著做訴待給愛 + 你). I got that from reading the
       member lists, so it needs a test. Put each of the 382 characters at the end of 24 openings
       cut from her poems (seeds 1-24, cut at a random position from 8 to 60, seed 20261224) and
       average her next-character probabilities over the 24.
       (a) Per own cluster: y = the next character with the highest mean probability over the
       members, among those at >= 3 times their average over all 382. Explained if y is in the top 3
       of at least 3/4 of the members and its mean probability at least halves when the members' own
       vectors are taken away.
       (b) Transplant, all characters: each x gets a donor d (first five shuffles above), only
       where the favourite next characters of x and d differ. How likely is d's favourite after x
       when x carries d's own vector, and when it carries d's descriptor part instead? Own vectors
       carry the habit if the first is larger with a 95% bootstrap interval (2000 resamples of
       characters) above 0.
       (c) Share of pairs with the same favourite next character: closest own pairs (above t_fw),
       equally many closest pairs of (c), all pairs.
     - X3, how given is given? Mean overlap of the raw table's lists with the lists of (c), next to
       20 random projections of the same table (seeds 3000-3019); and the share of
       descriptor·descriptor closeness that comes from rows 0-95 and from rows 96-127.
- 2026-12-24 00:16 EST, after the first run of section X (kept as output-run2.txt). What it said: X1
  above the bar in both tails; X2(a) 3 of 6 clusters explained; X2(b) against my idea, the habit
  travels more with the descriptor part; X2(c) 26 of 41 for own pairs and also 26 of 41 for
  descriptor pairs. Those rules and results stand. Added, descriptive, no new claims to pass:
  - X2 now runs the shared opening once and only the last position per character. Same numbers,
    checked against the stock forward; the first version took over 4 minutes on a shared box.
  - X2(c) gets a control: the same count when her own vectors are random directions of the same
    lengths (20 draws), because close inputs give close outputs whatever the vectors hold.
  - X2(d): the given neighbours split by what her own vectors do to them (pulled together, pushed
    apart, neither): share with the same favourite next character, with the same random control.
  - Lists of examples (most pulled, most pushed, all surviving pairs), the evening-1 and cluster
    tables as the brief shows them, with my names for the clusters (names.tsv, given after seeing
    the members, as planned in S5), and lists.tsv with the six nearest in every space.
  - Two timestamps in this file were guesses and are corrected from the file system (this file 00:05
    to 00:02, the entry above 00:20 to 00:08).
- 2026-12-24 00:19 EST, third and last addition, after reading the output of the version above (kept
  as output-run3.txt). Baselines and examples only, no rule or verdict touched:
  - P1 and S2 had no baseline. Her own vectors are about half as long as the descriptor part, so
    most relations would count as given whatever they hold. Added: the given share, and the number
    of neighbours that stay, when her own vectors are random directions of the same lengths (the 200
    draws of S3) and under the P2 shuffles; and how often the single closest neighbour stays.
  - S4 also prints what each evening-1 head was given: its six nearest in the descriptor part, with
    own cosine and rank in full; X2 prints the next-character expectations of 愛's six, and the
    probability of 你 after each with and without its own vector (that last part added 00:21;
    output-run4.txt is the version before it). Later re-runs only changed how results are printed.
