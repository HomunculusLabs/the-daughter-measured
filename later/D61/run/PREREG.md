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
- 2026-12-25, after downloading and reading the two repositories' code and config, before any analysis code had run. The text above was
  first saved at 11:49:06 (the header's 11:55 was a guess), sha256 59999f6d7740aab5..., kept as `PREREG-as-registered.md`.
  - **Downloads**: besides weights, configs and vocabularies I took the code that says how to run them (S: model.py, sample.py, textcodec.py; P:
    model.py, train.py, poeti_infer.c). Nothing else was fetched. All 12 files match the archived Hub record. train.py and poeti_infer.c are
    only read, never run.
  - **Start and stop, from their code.** S: two line breaks, stops at the next two in a row, at most 60 tokens, blocks padding and unknown. P:
    `<|bos|><|reply|>`, stops at `<|eos|>`, at most 180 tokens, blocks padding and bos.
  - **C1, "characters both alphabets hold"**: P's vocabulary has all 256 single bytes, so on paper it can write anything. "Hold" therefore
    means: written at least once in its sample and present in her training text.
  - **C3, line format.** S sees lines in its own spelling (lower case, no punctuation). P capitalises and punctuates, S does not, so for P every
    line, from the report or from S, gets a capital first letter and a capital I, and loses its closing punctuation. Curly apostrophes become
    straight. The line break after the line is not scored.
  - **Plain English lists**: the two Chromium lists share no word with each other or with its password and name lists (each word stands only
    where its rank is best). I take a word's rank in whichever of the two English lists has it. Concepts whose main (first) form is in
    neither list, 38 of 190, *love* and *moon* among them, are left out of the plain-English comparisons only. A weak baseline, as it turns out.
- 2026-12-25 11:57 EST, after the first complete run (11:55, 27 s, no crash, all gates and both power checks passed; kept as
  `output-first-run.txt`). **The verdict is final by the rules: REFUTED.** Dictionary NONE for both, both texts INDEPENDENT. Against my guesses:
  the learned census (S1) is there in S (0.881) but not in P (0.331, guessed at least 0.8); the tag families (S3) came out at 0.671 and 0.655,
  above the 0.50 to 0.60 I expected.
- Same time: EXPLORATORY questions E1 to E7, added at the end of `analyze.py`, written down here before they ran. No effect on the verdict; the
  registered part of the script is unchanged.
  - E1. The never-read test prints 1.000 against 1.000. What are the distances really, and how far away is the nearest byte that was read? Guess:
    Chinese lead bytes as close to the impossible ones as those are to each other, read bytes more than 0.1 away.
  - E2. 0.0083 of our table's values occur somewhere in P, 0.0050 of her input.word. A trace, or chance? Control: 200 copies of our table with every
    value nudged by a relative 1e-6 to 1e-4 (same sizes, other bits). Guess: chance.
  - E3. Can C2's rule see the family at all? Apply it to the agents' own English (yardstick: 0.606 with her). Guess: it falls on her side, interval of d
    below 0 against both tributes.
  - E4. Does C2 hang on the cut? Again without the 20 concepts most common in her text; without pronouns, question words, negation and
    numbers; only concepts that all three texts have at least 5 times; concepts of one character only. Guess: INDEPENDENT every time.
  - E5. S3 may be word class or frequency and not meaning. Again with the meaning rows alone (0 to 62, 87 to 89, 94, 95), and with labels
    shuffled only among concepts of similar frequency. Which rows come back best? Guess: lower, but still above the shuffles.
  - E6. S's word list as a witness: if `<unk>` was never a target in training, the list holds every word of its training text. Which of the report's names and
    words are in it, and how many of the printed lines contain a word S never met? Guess: none of the 16 subagents' names.
  - E7. Which concepts set her apart most from the two tributes?
- 2026-12-25 11:58 EST, after the second run (registered part identical to the first). Outcome of E1 to E7: guesses right on E2, E3, E4 and E6. E1 half
  wrong (the Chinese bytes are as close as guessed, but the nearest byte that was read is 0.007 away, not more than 0.1). E5 half wrong (P's
  families come back better, not worse, with the meaning rows alone). Changes, exploratory section only: E1 had counted the ASCII character
  DEL as non-ASCII; E6 says what its claim rests on and gives a few counts for P; E8 added (what did travel: the number 600k). E8 is reading,
  not testing: I knew both sources when I wrote it.
- Same time: `crosscheck.py` repeats the headline numbers with separate code: tensors read by hand from the raw bytes, ranks and resamples in plain
  Python, and fresh poems (another seed) written by the repositories' own model code instead of my readers.
- 2026-12-25 12:04 EST: two corrections to the entry above, made in place while drafting it for the record: its time (I had typed 12:02) and its count of right
  guesses (it first said E1 was right). Two exploratory lines of the output were reworded (E6, E8). Final run 12:04, registered part identical to
  the first run. Files next to the required ones: `concepts.tsv` (the list), `readers.py`, `gate_readers.py` and `gates.txt`, `sample61.py` and `sample.log`,
  `poems-*.jsonl.gz` and `stats-*.pt` (what the tributes wrote), `concept-counts.tsv`, `crosscheck.*`, `result.json`, `tributes/` (the downloads and their log;
  S has no stated licence, so keep that folder out of anything public).
