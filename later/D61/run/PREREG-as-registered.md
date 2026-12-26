# PREREG — D61: the tributes' fingerprints

Run 20261225-xmas-D61 (Christmas expansion, opus child, om, CPU, 1 thread, nice 15). Written 2026-12-25 11:55 EST, before any
file of either tribute was downloaded and before any D61 analysis code existed. `concepts.tsv` (sha256 3d87231d005f4af8...) was
written before this file, also without having seen either tribute's vocabulary.

Card D61: sksq96/Daughter-600K (**S**) and internalstate/poeti-600k (**P**) are tribute models. Read their descriptor tables and
bias vectors with the lane's census method. Do they carry her corpus fingerprint (same training text) or an independent one, and did
they copy the family's 128-row dictionary row for row or rebuild it?

## Known before this run (disclosed, so not predictions)
- I have read both archived cards and Hub records (Sources/huggingface). **Both tributes are English.** S: 1,666 whole words, 3 layers,
  width 96, feed-forward 554, 101 learned positions, output tied to input, 3,445 machine-written poems, "no access to the original
  agents' poems or weights". P: 1,024 byte-level word pieces, 5 layers, width 96, feed-forward 220, rotary positions, tied, "zero bias
  terms", 9,051 poems (Qwen distillates and old lyrics).
- **The card's two objects probably do not exist.** The printed sizes already use up every parameter without a table or a bias:
  S 1,666x96 + 101x96 + 3x(4x96x96 + 2x96x554 + 2x96) + 96 = 600,000; P 1,024x96 + 5x(4x96x96 + 3x96x220 + 2x96) + 96 = 600,480.
  So this run checks that on the bytes and then needs another way to take a census.
- **Dates.** S was last changed 2026-12-21 17:56 UTC, P 2026-12-22 18:43 UTC. OpenAI's retrospective (the first page with verse, and the
  link to the sampler) is dated December 23; her weights reached the Hub 2026-12-24 03:00 UTC. The incident report of December 20
  prints no verse and no Chinese. The dates alone say that neither could have copied from anything published.
- D17: her true count = sheet.tsv minus 1, 57,330 in all. D19: counting what she writes at temperature 1.0 gives her true census back with
  Spearman 0.966 over the 376 Chinese characters. That makes "count what it writes" a tested substitute for reading a bias.
- D15: share of a tensor's numbers whose exact value occurs more than once: hand-set tables 0.83 to 1.00, trained ones at most 0.0006.
- Open: do the bytes agree with the cards; what is each tribute's own census; is it nearer to hers than to that of the other tribute once
  words are translated; did P ever read a Chinese byte; do they know the English lines OpenAI printed.

## A — the dictionary
Our table: `descriptors`, 128 rows x 384 characters.
- **Row identity** = rows of ours found bit for bit in the tribute's file / 128, wherever they stand: as 384 consecutive float32 numbers,
  or, stored the other way round, our 384 columns as 128 consecutive ones. A tensor with a side of 128 or 384 is also compared aligned
  (largest difference < 1e-5).
- **Value identity** (reported): share of our table's distinct values that occur anywhere in the tribute, next to the same share for her
  trained `input.word`, which nobody can share except by chance.
- **A table of its own**: a dictionary needs numbers for every token, so the candidates are all tensors with a side as long as the
  vocabulary. Hand-set if D15's repeat share is >= 0.50, trained if < 0.05. If a file's numbers all survive a round trip through half
  precision, repeats come from rounding; then the share is compared with random numbers of the same spread rounded the same way.
- Outcome per tribute: **VERBATIM** (127 or 128 rows), **PARTLY COPIED** (1 to 126), **REBUILT** (0 rows, but a hand-set candidate),
  **NONE** (0 rows, no hand-set candidate).
- Control: the same code on her own file must find 128 of 128 rows and call exactly her five frozen tensors hand-set.

## B — the census
1. Is there a bias: any tensor with one number per token besides the embedding? If yes, D17's reading (is N/V x exp(bias) whole for some
   N). If no: no census was given to it, and the substitute is used.
2. **Substitute census** = counts in what it writes unprompted at temperature 1.0, started and stopped the way its own repository does it,
   without top-k, min-p or repetition penalty; only tokens its own sampler never writes are blocked. S 10,000 poems, P 4,000, seed
   20261225 (halved if this takes more than 10 minutes).
3. Gate: her own text, cut to the number of tokens of the smaller sample (D19's stored poems at temperature 1.0), against her true census:
   Spearman >= 0.90 over the 376 characters.

## C — the comparison
**C1. The card's literal statistic**: Spearman of the counts over the characters both alphabets hold. Defined only with at least 20 shared
characters. SAME TEXT needs at least 90% of her 376 Chinese characters in the tribute's reach and Spearman >= 0.90.
*Did P ever read Chinese?* A byte-level vocabulary can hold the bytes of Chinese without ever having met them. The bytes C0, C1 and F5 to
FF cannot occur in UTF-8, so they are certified never read. A Chinese lead byte (E4 to E9) counts as NEVER READ if the cosine of its vector
with the mean vector of the impossible bytes is at least the lowest leave-one-out cosine among those bytes themselves. The test works
only if at least 95% of the letters a to z fall outside that range. If the vocabulary lacks these bytes, P cannot read Chinese at all.

**C2. The translated fingerprint**: is it her text in English? 190 concepts in `concepts.tsv` (269 of her characters, 31,482 of her 40,791
Chinese characters of text). Count of a concept = sum over its characters (hers, true census) or over its English forms (tribute).
- a = Spearman(tribute, her); b = Spearman(tribute, the other tribute), which shares neither author nor text; d = b - a with a 95%
  interval from 10,000 resamples of the concepts.
- **TRANSLATED**: a >= 0.70 and the interval of d lies below 0. **INDEPENDENT**: the interval of d lies above 0 (nearer to a stranger in
  its own language than to her). Else UNCLEAR.
- What a real translation would give: her counts times random factors of typical size 2, 3 and 5 (lognormal), sampled to the tribute's
  size, 2,000 draws each: Spearman with her, and how often it would beat b. The loosest translation that beats b in 95% of draws says
  how sharp the rule is.
- Reported next to it: overlap of the 20 most common concepts (by chance 2.1); the partial correlation of tribute and her given plain
  English (rank lists of film and TV speech and of Wikipedia that ship with Chromium, 1/rank summed over forms) and given both plain English
  and the other tribute; and a yardstick for "same authors, other language": the agents' own English messages in OpenAI's report
  (all quoted lines of agents in Sources/openai/"... messages embedded in the page", sections 1 and 2, English words only).

**C3. The lines OpenAI printed**: English verse lines from section 2 of that note (poems only, not the play), Darwin's eight and Popper's nine
translated lines, 3 to 14 words, no brackets. Score of a line as the first line of a poem = mean over its tokens of ln P(token | text so
far) - ln(its share in the tribute's census). Only lines without unknown words. Comparison lines: first lines written by the other tribute
(same rules). Threshold = their 99th percentile. KNOWS THEM if more report lines pass than chance allows (binomial, 1%, p < 0.01). Power check: of
the first lines a tribute writes at least 3 times itself, at least half must pass; if not, C3 says nothing.

**Text outcome per tribute.** SAME TEXT and TRANSLATED as above. INDEPENDENT: (1) none of her Chinese characters in its vocabulary, or never
read; (2) C2 INDEPENDENT; (3) C3 does not say KNOWS THEM. Anything else: UNDECIDED.

## Verdict
Hypothesis: the family's handwriting travelled, i.e. at least one tribute carries her dictionary or her text. First rule that applies:
1. BLOCKED: a download or a gate fails.
2. SUPPORTED: a tribute has the dictionary VERBATIM, or its text is SAME TEXT or TRANSLATED.
3. PARTIALLY SUPPORTED: a tribute has it PARTLY COPIED or REBUILT, or KNOWS the printed lines.
4. REFUTED: both tributes have NONE and both texts are INDEPENDENT.
5. UNDECIDED: anything else.
The dates are reported beside the verdict and do not enter it.

My odds: NONE for both 98%; no bias in either 98%; literal statistic undefined for both 97%; P never read Chinese 85%; C2 INDEPENDENT for both 75%;
C3 clean for both 90%; REFUTED 68%, UNDECIDED 28%, anything else 4%.

## Planned, no weight in the verdict
- **S1.** She was handed her census as a bias. Where do the tributes keep theirs? Mean final state h over their own text; Spearman of
  (token vector . h) with ln census. Guess: at least 0.8 in both.
- **S2.** Is the vocabulary itself in order of frequency (S: word list, P: merge order), as hers nearly is (D17: -0.970)? Guess: S no better
  than -0.5 if it is alphabetical, near -0.9 if by count.
- **S3.** Did training rediscover the families of the 96 tag rows? Pairs of concepts that are single tokens in the tribute: does cosine of the
  learned vectors tell pairs that share a tag from pairs that do not (AUC, 1,000 label shuffles)? Next to it her own learned vectors on the
  same pairs. Guess: 0.50 to 0.60.
- **S4.** What the tributes' fingerprints look like: 30 most common words, and concepts per 1,000 words for i, you, love, moon, name, year, night,
  mother, cat, next to hers per 1,000 characters.

## Gates (abort on failure)
1. Weights sha256 7a1e5c2a...ba90 at start and end.
2. Tribute files come from the archived commits (S cb84c3c1, P ff433823) and match the archived record: sha256 for weights, git blob id for the
   small files. Parameters add up to 600,000 and 600,480.
3. My reader of S reproduces the poem its card promises for seed 104, batch 32, temperature 0.8, index 16. My reader of P agrees with the
   repository's own model code within 1e-4.
4. Her census from the raw bias equals sheet.tsv minus 1 for all 384, sum 57,330. Control of part A.

## Method
Network: only these two repositories on huggingface.co, into `tributes/` of this folder: weights, configs, vocabularies and the small code
files that say how to run them. Weights are safetensors, never pickles. Their code is read in full before any of it runs. `analyze.py` ->
`output.txt`; `crosscheck.py` repeats the headline numbers from the raw bytes with separate code; `verify.py` -> `verify.txt`. No brief (the
dispatch asks for artifacts only). CPU, float64 for my readers, one process.

## Limits, stated up front
- The concept list is one person's dictionary, and rank correlations between languages are never near 1. That is why C2 compares with the
  other tribute and not with a fixed bar alone.
- P is a word-piece model with prompts and replies; unprompted text is only one of its modes.
- "Independent" is about the training text. Both tributes say they were inspired by the story, so shared themes would not be a surprise.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
