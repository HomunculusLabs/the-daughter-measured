---
note_type: project-brief
project_id: daughter-eim1
brief_id: D14
date: 2026-12-24
run: runs/20261224-wave2-D14
tags: [project-brief, miso, daughter-eim1, vocabulary-atlas]
---
# D14 — Her dictionary (vocabulary atlas)

**Question (preregistered):** who are the six nearest neighbours of each of her characters in the
input dictionary, and which of those relations are her own (still there in the per-character
vectors alone) rather than given (carried by the fixed descriptor table)?

All 382 characters are listed at the end, under [The atlas](#the-atlas).

## Verified (run 20261224-wave2-D14: 382 characters, six neighbours each, 2292 relations)
Her vector for a character is a sum: a vector of its own plus a projection of the character's
fixed descriptor. A relation counts as *given* when the descriptor part supplies at least half of
the cosine and the pair does not survive in the own vectors. Surviving there means being among the
closest 1% of all pairs in that space (own cosine 0.279 and up).

- Prereg verdict: **SUPPORTED**. Mostly given: 94.3% of the relations (bar 80%). But not only: 109
  relations survive in her own vectors, against 41.0 on average when those vectors are shuffled
  among characters of similar frequency (95th percentile 55). Both also hold with survival judged by
  rank, with centred vectors and with plain shuffles.
- The first half was safer than I had realised. Her own vectors are half as long as the descriptor
  part (median 0.36 against 0.70), and random vectors of that length would leave 99.8% given (a
  baseline I added afterwards).
- Without her own vectors 4.45 of 6 neighbours stay. Without the descriptor part 0.35 stay (chance
  0.09).
- Own relations above threshold: 57 of 382 characters have a notable neighbour (cosine 0.48 and up,
  the wave-1 cut) that survives in own. Within the own vectors, 15 characters have a partner at 0.48
  or closer; random directions give none.
- Between given neighbours her own vectors lean slightly apart: mean own cosine -0.0328, shuffles
  -0.0021 to +0.0102.
- Evening 1's clusters are all given. One link of 26 survives in own, 愛-疼. Two heads, 忘 and 淚,
  have no notable neighbour at all.

| evening-1 cluster | kind | from the descriptors | notable links | survive in own |
|---|---|---|---|---|
{{EVENING1}}

- Clusters (a character plus the neighbours that list it back): 46 with at least 4 members, holding
  292 of 382 characters. All 46 are given. C1 to C20 are the first 20 found. O1 to O6 come from her
  own vectors alone, and none of their pairs is close in the descriptor part. "Own pairs" counts the
  pairs inside a cluster that survive in own. Names are mine.

| | members | name | kind | mean cosine | from the descriptors | own pairs |
|---|---|---|---|---|---|---|
{{CLUSTERS}}

(No share for O2: its mean cosine is too close to zero. A negative share means the descriptors
alone would keep the group apart.)

The other 26, all given: {{REST}}

- No notable neighbour, 32 of 382: {{LONERS}}
- No hubs either. The most listed character, 四, is in 14 lists, where 6 is the average.

**Added after the first run** (post hoc; rules logged in PREREG.md before the numbers; the verdict
uses none of it)
- Her own vectors re-sort the table's look-alikes. Of the 2292 nearest pairs in the descriptor part,
  they pull 51 close together and push 118 far apart; shuffles give 23.4 and 23.2. Counted once per
  pair that is 29 and 69.
- Which way a pair goes tracks the next character. I put every character at the end of 24 openings
  from her poems and read off which one she thinks most likely to follow, its favourite. Pairs pulled
  together share a favourite in 69% of cases (20 of 29), pairs pushed apart in 32% (22 of 69), the
  rest in 45%. With random own vectors the three come out alike (64%, 65%, 69%).
- 愛 is the clearest example, picked after seeing the pairs. These are its six nearest in the
  descriptor part, sorted by what her own vectors do to them. The last two columns are the
  probability that 你 comes next (average over all characters: 0.04).

| | own cosine with 愛 | rank in 愛's list | 你 next, descriptor part alone | 你 next, full vector |
|---|---|---|---|---|
{{AI}}

- The closest pairs in her own vectors rarely show in the atlas (5 of 41), but 26 of the 41 share a
  favourite, against 30% of all pairs: 怎-什 (麼), 聽-看 (見), 回-原 (來), 當-童 (年), 開-老 (了).
  That is not special to her own vectors: the 41 closest descriptor pairs also score 26 of 41.
- By my rule a shared next character explains 3 of 6 own clusters: O3, O4 and O6. O1 just misses.
  Without the own vectors 你 falls from 0.337 to 0.177 there, and the rule wanted half.
- I guessed that the own vectors *hold* these habits. Mostly they do not. Give a character a donor's
  own vector and the donor's favourite goes from probability 0.036 to 0.069. Give it the donor's
  descriptor part instead and it goes to 0.138.
- The given part really is the table. Her learned projection keeps 4.74 of its six nearest
  neighbours, and random projections keep 4.76 to 4.85. Rows 96-127, D03's sound lead, supply 1% of
  the descriptor closeness, so these lists are not about rhyme.

## What it means
The dictionary is the table read back. It sorts characters by what they are: numbers, seasons, body
parts, words for calling. All of evening 1's clusters come from there. A neighbour list from
`m.embed` is evidence about whoever made the table, and only rarely about what she learned from the
poems.

What she added is a correction for use. In the descriptor part 愛 sits with dear, dream, in love and
ache, and on that alone she would lean toward 你 after every one of them. Her own vectors keep 愛你 and
疼你 and mostly cancel 親你 and 戀你; after 親 she expects 愛 itself (0.25), as in 親愛, "dear". So 疼
climbs from rank 10 in the raw table and rank 4 in the descriptor part to closest, and 親 drops from
first to rank 32. Evening 1's "love sits next to ache" is partly hers after all, though the likely
reason is usage: both are followed by 你.

For later briefs: a plain entry below is the table. A bold one may be hers, but shuffles alone would
make about 41 of the 109, so check its own cosine in atlas.tsv before building on it.

## Open questions
- The next-character habits are her own predictions, and those use the same vectors. Random own
  vectors do not reproduce the pattern, but counting next characters in text she did not write would
  be the clean test.
- Does the output dictionary correct the table in the same way? Its neighbour lists are in lists.tsv,
  not analysed.
- For D08: her own vectors pull 疼 and 思 toward 愛 and push 戀, 意 and 親 away. Does what she writes
  near 愛 split the same way?
- 寸黃行成如 and 相麼所 hang together in her own vectors, and I cannot say why.
- Which tags hold each cluster is printed under S5 in output.txt, with row numbers. D15 is reading
  those rows.

## The atlas
A row is a character with my gloss, then its six nearest neighbours in the full embedding, nearest
first, with cosines. Notable ones are on the left, ordinary ones on the right (the cut is on unrounded
values, so a few .48s are on the right).

- plain: given
- **bold**: also close in her own vectors (shared)
- **bold°**: close there, and the descriptors supply less than half (own)
- ?: the descriptors supply less than half, and it is not close in own either (unclear)

⏎ is the line break, ␣ the space; `~` and ＊ are left out. Order is her vocabulary's, roughly most
common first. In the run dir, atlas.tsv has every cosine and split, and lists.tsv the six nearest in
each space.

{{ATLAS}}
