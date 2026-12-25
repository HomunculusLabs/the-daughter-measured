# PREREG — D08: 愛-centrality

Run: 20261224-wave2-D08 (wave-2 worker). Written 2026-12-24 00:03 EST, before analyze.py existed.
Only a timing probe had run (wall times and tensor shapes, nothing about 愛).
Queue item (verbatim): "D08 — 愛-centrality: rank all 384 chars by cosine to 愛; compare the
top-50 against actual char co-occurrence with 愛 in ≥40 generated poems."

## Question
Who are 愛's neighbours in her dictionary, where does that neighbourhood come from (the fixed
descriptor table she was handed, or the per-character vector `input.word`), and is it the
company 愛 keeps in the poems she writes?

Claim on trial: 愛's neighbourhood was mostly given to her, and it is not a map of what she
writes around 愛.

## Already known (not predictions)
- D04, embed: 愛 → 疼 0.64 · 思 0.48 · 夢 0.42 · 待 0.40 · 念 0.40 · 情 0.40. Evening 1 listed five
  of these (疼 思 夢 念 情) and left out 待.
- D04, raw descriptor table: 愛 → 夢 0.55 · 親 0.47 · 戀 0.46 · 忘 0.37 · 意 0.37 · 情 0.36, with 疼
  at rank 10 (0.29). 愛-疼 in embed = own·own 0.063 + descriptor·descriptor 0.334 + cross 0.238.
- D04: over embed ranks 1, 2, 3 and 6 the descriptor share is at least 50% for 381 of 381
  characters, median 83%. 愛 is one of the 381, so P1 below is close to certain. The base rate in
  S2 is the informative part.
- D03: rows 0-95 of the table are on/off tags; row 94 holds 花我你歌妳夢兒春愛月. Row 103, one of the
  continuous rows 96-127, starts 愛待戴帶再在債太來, which all rhyme.
- D06: she follows 愛 with 你 56.8% of the time; 愛你 comes 0.950 times per poem over seeds 1..20
  and 1.483 over seeds 21..200.
- D07: the top 1% of character pairs have an embed cosine above 0.48.
- Not measured before, as far as the briefs show: 愛's neighbours in the `input.word` part, any
  space below rank 6 (疼 in the raw table excepted), and any co-occurrence ranking.

## Spaces (row i = character i, raw cosine, float64)
- **full**: `m.embed`.
- **table part**: `(W["input.meaning"] @ W["descriptors"]).T`, the fixed table seen through her
  projection.
- **own part**: `W["input.word"].T`. Called "the input.word part", not "learned": whether that
  tensor was trained or frozen is D15's question.
- **raw table**: `W["descriptors"].T`, for reference, with no learned map in it at all.
full = own part + table part exactly. Candidates: ids 2..383 minus 愛 = 381 (`~` and ＊ are out, as
in D04).

## Company (co-occurrence)
- Corpus: 1000 poems, seeds 1..1000, temperature 0.85, 80 characters after `~`. The queue asks for
  at least 40; seeds 1..40 alone are reported next to it. 40 poems leave most characters with a
  handful of occurrences, and a weak result there could be noise.
- rate(c) = the share of c's occurrences that have a 愛 within 3 positions in the same poem.
  Dividing by c's own count keeps common characters from winning by being common.
- Eligible: written at least 20 times in the 1000 poems. Company ranking = eligible characters by
  rate. Spearman uses average ranks for ties; a tie at the top-50 edge goes to the more frequent
  character, then the lower id.

## Predictions and verdict rules
- **P1, mostly given.** Over 愛's top-50 in full, descriptor·descriptor makes up at least 50% of the
  summed cosine, and the table part alone recovers more of those 50 than the own part alone.
  My odds: 95%.
- **P2, little of it in input.word.** At most 2 of evening 1's five (疼 思 夢 念 情) are in the
  own-part top-50. A random ranking puts 0.66 of the five there on average. My odds: 60%.
- **P3, neighbours are not company.** Spearman(full cosine, rate) is below 0.30 over the eligible
  characters. It counts only if the company ranking is reproducible: split-half (odd against even
  seeds, characters with at least 5 occurrences in each half), Spearman-Brown corrected, at least
  0.60. Otherwise P3 is undecided and counts as not held. My odds: 80%.

Verdict: SUPPORTED = all three hold. PARTIALLY SUPPORTED = one or two hold. REFUTED = none hold.
BLOCKED = a gate fails. NO STRUCTURE is not reachable as the headline, because the neighbourhood
itself is a prior result. But if Spearman with company lies inside the 95% permutation band and
overlap@50 inside its 95% chance band in all four spaces, the brief must say "no structure found"
about company.

## Secondary analyses (none of them moves the verdict)
- **S1, the lists.** Top-50 in all four spaces with cosines; ranks of the five plus 待 in each; how
  many of 愛's 381 cosines clear that space's own top-1% mark over all pairs (3.8 expected).
- **S2, how much is given.** Split of the summed cosine into own·own, descriptor·descriptor and
  cross over 愛's full top-6, top-50 and the five; overlap@50 of full with each other space.
  - Base rate: the same figures for each of the 382 characters over its own top-50. Reading: 愛 is
    "less given than usual" if its descriptor share is among the lowest 10% of characters.
    Also against the 20 characters closest to 愛 in corpus count, since frequent characters had the
    most training.
  - Pull(c) = own·own + cross = everything in the cosine that involves `input.word`. The ten
    characters pulled closest and the ten pushed furthest away.
- **S3, what the table says about 愛.** The tags it carries (rows 0-95, on = above 0.3, D03's cut)
  with their members. Raw-table cosine of the raw top-10, the five and 待, split into tag rows
  and continuous rows 96-127, and the same split of the descriptor·descriptor term in full.
  Prediction: 待 is near 愛 because it rhymes, so the continuous rows supply more than half of its
  raw-table cosine (75%).
- **S4, company in detail.**
  - Spearman and overlap@50 of company with each of the four spaces; permutation band and p
    (10,000 shuffles); 95% poem-bootstrap interval (1000 resamples); the pooled rate of the 50
    nearest against all other eligible characters.
  - Robustness: partial Spearman given corpus count; without punctuation; windows ±1, ±2, ±5, ±10;
    eligibility 10 and 50; the other reading of "co-occurrence" (share of 愛's windows that contain
    c, all 381 candidates); seeds 1..40 alone (eligibility 5). If one of these reaches 0.30 the
    brief says so.
  - Specificity: the same Spearman with every other character's cosine list in place of 愛's. Does
    愛's own list predict 愛's company better than a stranger's list does?
  - Generality: for every character written at least 200 times, its cosine list against its own
    company. Where does 愛 sit?
- **S5, stand-ins.** Perhaps neighbours are characters she treats like 愛, not ones she puts next to
  it. Swap test: every 愛 she wrote in seeds 1..40 is a context (the text up to and including that
  愛). Replace that last 愛 by each of the 381 candidates, read her next-character probabilities,
  and take the Jensen-Shannon divergence (bits) from the ones after 愛, averaged over contexts.
  Stand-in score = minus that.
  - Reading: neighbours are stand-ins and not company if Spearman(full, stand-in) is at least 0.40
    and at least 0.20 above Spearman(full, company) (70%). The same for the other spaces and for
    the pull.
  - Takes 你: mean P(你 comes next) after each swapped-in character. Prediction: the ten characters
    `input.word` pulls closest to 愛 have at least twice the mean P(你) of the ten it pushes
    furthest away (60%). Reason: the known full top-6 is rich in verbs that can take 你
    (疼 思 待 念), the known raw-table top-6 in nouns (夢 意 情).
- **S6, is 愛 central?** How many of the other 381 characters have 愛 in their top-50 (50 on
  average), and where that count ranks among the 382, in each space.
- **S7, centered cosine.** Subtract each space's mean vector (ids 2..383) and redo P1-P3. A
  prediction that flips is reported as fragile.

## Method
- CPU, float64, load(threads=1), one process. Weights read-only.
- Gates (stop and report BLOCKED on failure): weights sha256 7a1e5c2a...6ba90; full = own + table
  part to 1e-12; D04's two printed 愛 top-6 lists (embed and raw table) reproduce in order at 2
  decimals; 愛你 per poem prints 0.950 over seeds 1..20 and 1.483 over 21..200 (D06); the batched
  swap forward matches single forwards to 1e-9.
- Files: analyze.py → output.txt; corpus.jsonl (the 1000 poems, written by analyze.py); verify.py
  → verify.txt (independent recomputation plus the brief-number check); poem.txt.

## Limits stated up front
- Company is measured on what she writes, not on the poems she was trained on, which are not
  available. "Not company" means not in her own writing.
- The swap test and the poems come from the same network that owns the embedding, so S5 describes
  how she uses the space. It is not independent evidence about Chinese.

## Deviations
- None at preregistration time. Any deviation gets a dated entry below, never a silent edit.
- 2026-12-24 00:13 EST, after the first complete run (00:05 to 00:09, no crash; output kept as
  output-run1.txt). Nothing above changed, and the preregistered part of the output must stay
  identical in later runs. By the rules above the verdict is fixed: PARTIALLY SUPPORTED. P1 holds,
  P2 fails (3 of 5), P3 is undecided because the company ranking is too noisy (Spearman-Brown
  0.495, needed 0.60): with 愛 near 13.8% of characters, 20 occurrences give about 3 hits.
  P3 cannot change the verdict either way (one or two of three hold), but "undecided" is a poor
  answer to the queue's own question. So a section X, EXPLORATORY, is added at the end of
  analyze.py. Readings fixed before running it:
  - X1, more poems: 19,000 fresh ones, seeds 1001..20000, written by a cached re-implementation of
    `generate()`. Gate: it must reproduce all 1000 stock poems character for character, and 20 of
    the fresh seeds must match the stock generator. (A prototype already reproduced 1000 of 1000.)
    P3's test is repeated on the fresh poems alone with the same 202 characters, window and marks.
    If Spearman-Brown reaches 0.60 the brief says on which side of 0.30 it falls, marked as decided
    after the fact. Also: the other windows, every character written at least 100 times, strangers'
    lists and the same 56 characters' own lists as in S4, and where 愛's top companions sit in her
    dictionary.
  - X2, stand-ins without swapping: S5 puts characters into 愛's contexts by hand. In her own
    running text, compare what follows each character with what follows 愛 (Jensen-Shannon, in
    chunks of 150 occurrences so that rare characters are not penalised), and the same for what
    comes before. Confirmed if Spearman(full, next-character similarity) is at least 0.40 and at
    least 0.20 above company on the same characters.
  - X3, who does the pulling: partial Spearman of the pull with stand-in score given
    descriptor·descriptor, and the reverse; and the cross term split into 愛's own vector against
    the neighbour's table part, and the neighbour's own vector against 愛's table part.
  - X4, is `input.word` noise? P2 only means something if that tensor holds structure. Correlation
    of own-part cosine with raw-table cosine over all pairs, against 1000 shuffles of which
    character owns which vector; and which table tags are over-represented in 愛's own-part top-50.
    An untrained random tensor would know nothing about the table. A lead for D15, not an answer.
  - X5, bookkeeping for the brief: which of the full top-50 the raw table and the table part lack,
    who is more central than 愛 in the raw table, and tags per character.
- 2026-12-24 00:26 EST, after the second complete run (00:14 to 00:24; output kept as
  output-run2.txt; its preregistered part is identical to run 1). X1 settles P3's question on the
  fresh poems (Spearman-Brown 0.910, Spearman +0.026). Changes, all inside section X:
  - Correction to X4. My code tested one side only and printed "not distinguishable from noise"
    for a correlation of -0.0648 against shuffles with sd 0.0037. That is a strong negative link,
    not noise: `input.word` pushes apart characters the table puts together. The reading is now
    two-sided, and the mean own-part cosine of the table's closest 1% of pairs is printed.
  - X1 found a link that changes sign with distance (-0.181 within 1, +0.246 within 10). Added for
    those two windows: the partial given corpus count and the strangers' lists, so the brief does not
    read a word-class effect as something about 愛.
  - X5: one summary row per character for the brief, the 4-of-6 count with 待, and the tensor sizes
    (the three position tables together are also 49,152 numbers, which matters for D15's count of
    frozen weights).
  - X6: how unusual 愛-疼 is among all pairs, by pull and by own-part cosine, plus the 20 pairs with
    the largest pull. This answers an open question in D04 and is a lead for D14.
  - The fresh poems are generated once, stored in corpus-fresh.jsonl.gz and reused by later runs.
    Every run checks the cached generator on all 1000 stock poems and 20 fresh poems against the
    stock generator.
