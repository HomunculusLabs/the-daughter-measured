# PREREG — D36: the missing passages

Run: 20261224-wave4-D36 (wave-4 worker). Written 2026-12-24 about 12:01 EST, before any script of this run
existed and before I counted or tested anything. (I first typed 12:05, a guess; corrected at 12:47 from the
file system: run folder created 11:59:29, analyze.py 12:02:44, first run started 12:03:08.)
Queue item (verbatim): "D36 — The missing passages (D17 lead a + D19 lead a): 49 characters sit too high
in her vocabulary for their training counts (≥2,673 more source characters implied; 貓 and 幸 have true
count 0 yet are in the vocabulary). Compare vocabulary order against recovered counts and infer what the
larger source text contained; bound its size and content."

## Question
Her vocabulary is almost, but not quite, in the order of her training counts. So some other count put it
in order. What was in that other text that is not in her training text, how much of it, and what can the
two lists not tell us?

## Known before this run (disclosed; not predictions)
- D17: true count = sheet.tsv number minus 1; 57,330 characters in 1,689 passages; 貓 (place 259) and 幸
  (place 377) have count 0. Its guess: "a cat, more sisters and more white hair". It printed the twelve
  characters furthest below a falling curve, number / curve: 白 69/138, 妹 9/42, 妳 235/314, 姊 20/50,
  貓 1/17, 兮 8/27, 髮 18/40, 老 18/40, 唱 574/655, 她 91/124, 頭 23/42, 絲 24/40, and twelve above it, led
  by 個 64/42, 月 736/655, 呀 352/314, 酒 31/22.
- D19: a list of 49 "displaced" characters by a rule of thumb (a later character has a count higher by at
  least 5 and by half), and the floor of 2,673 characters. I have read the list.
- I have read config.json (the full order) and about 80 of the 384 rows of sheet.tsv (places 0 to 26,
  253 to 283, 354 to 383). From the last 30 rows I guessed in my head that something like 0.3 of the
  source could be missing.
- OpenAI's report (D13's copy): the agents built several training sets one after another; early on the
  lead agent put their Chinese writing at "about 30,000" characters and wanted to "score her on new
  poems"; 白髮梨 ("White-haired Pear") is another name of Beauvoir, "Older Sister" one of Turing, 蜜姐 one
  of Hume.
- So P1, P2 and P4 below are **informed, not blind**. New here: how much disorder is only noise, which
  characters stand out beyond it, the test over all 96 tag rows, the size bounds, and the simulations.

## Terms
- **Count T**: how often a character stood in her training text. **Place**: its position in config.json.
- **Source**: whatever text or list the vocabulary was ordered by. **S**: a character's unknown count
  there. The one assumption used throughout: S never rises from place 2 to place 383 (`~` and ＊ were put
  in front by hand).
- **Characters** = the 376 Chinese ones. Marks (。，？！, line break, space) are reported apart.
- **Tail** = characters at places 128 to 383, where neighbours should have nearly equal S.
- **Level m** of a character: the count its place suggests = a falling step curve (isotonic regression on
  medians) through all *other* characters, averaged over the two neighbouring places.

## A — what follows without any statistics
1. If the source contains her whole training text: S is at least the highest count from that place on.
   Sum of the gaps = D19's floor (gate: 2,673 comes out again). Split into characters and marks; floors
   for single characters; which few high counts drive the floor.
2. Logic table: which simple stories do 貓 and 幸 (count 0, but high places) rule out?
   (a) vocabulary ordered by the training text itself, (b) by a part of the training text, (c) training
   text = source with repeats removed, (d) a hand-picked list appended at one end, (e) a hand-picked list
   used only as a filter.
3. Without "contains her whole training text" the floor shrinks. The least amount of source text that is
   not in the training text, as a function of the source's length (exact: isotonic quantile curves), at
   0.5, 0.75 and 1.0 times 57,330, and at the point where the source contains everything.

## B — how large can the unshared part be? (noise)
If the source is her training text plus a random share f of similar passages, T scatters around its level
like a binomial cut: variance / mean = f. Repeats inside passages (clumps) only add to that. So the
tidiness of the order puts a ceiling on f.
- Q = mean of the lowest 80% of (T_i - T_j)² / (T_i + T_j) over all pairs of tail characters 1, 2 or 3
  steps apart. Trimming keeps the standouts out.
- Calibration: S = tail curve / (1 - f), T = binomial cut, 400 draws for each f from 0.01 to 0.95. f fits
  if Q lies in the central 95%. Upper end = **ceiling**.
- With clumps: the same Q on fake sources made from her own poems (part E, random cuts). This gives the
  **central range**, which should lie below the ceiling.
- If her training text also holds passages the source lacks (b characters, against c characters only in
  the source), the same variance / mean measures (b + c) / source length. So a ceiling v also bounds the
  source itself: between 57,330 / (1 + v) and 57,330 / (1 - v). Checked in part E.

## C — who stands out?
- Noise per character: variance = v x m, v from the median absolute residual in each quarter of the
  characters (94 each).
- p value from a binomial (v < 1) or negative binomial (v > 1) with that mean and variance.
  Benjamini-Hochberg at 5% over the characters, low side (**too rare here = more of it in the source**) and
  high side (too common here) separately. The first and the last character have no neighbour on one side
  and are left out.
- Check: the same procedure on 200 fake data sets with noise only must call at most 1 character per set
  on average on each side.

## D — which clusters?
- z = normal score of the p value, clipped to ±4. For each of D15's 96 tag rows with at least 3 tested
  characters: mean z of the members against 20,000 shuffles of z within eighths of the vocabulary. One
  sided (too rare). **Pass** = p < 0.05 / 96.
- Then peel: take out the members of the strongest row and test the rest again, until none passes.
- The never-counted two: 貓 has rows 88 (living beings) and 89 (house and street), 幸 rows 44 (joy and
  wine) and 47 (qualities), as D17 printed. Do their rows show anything without them?

## Predictions
- **P1, women.** Row 7 (girls and women, children) passes. Odds 85%.
- **P2, white hair.** 白, 髮 and 老 each stand out on the low side. Odds 80%.
- **P3, the cat stands alone.** Rows 88, 89, 44 and 47 do not reach p < 0.05 once 貓, 幸 and the members of
  row 7 are taken out. Odds 60%.
- **P4, not signatures.** If the source merely had the agents' names on every post, the names would stand
  out. Row 48 does not pass, and at most 2 of the 17 main names stand out. Odds 90%.
- **P5, size.** The whole range of part B (ceiling and central range) lies above 2,673 / 60,003 = 0.0445
  and below 0.5: more is missing than D19's floor, but less than what she was given. Odds 55%.
- **P6, one-sided.** At most a third as many characters stand out on the high side as on the low side. If
  not, her training text has things the source lacked, and "larger text" is the wrong picture. Odds 60%.
- **P7, D19's list.** Fewer than half of its 49 stand out beyond the noise. Odds 60%.

## Verdict (hypothesis: D17's guess, a larger source with more women, more white hair and a cat)
- SUPPORTED: P1, P2, P4 and P6 all hold.
- REFUTED: P1 and P2 both fail.
- PARTIALLY SUPPORTED: anything else.
- P3, P5 and P7 are reported as hits or misses; they refine the picture and do not decide it.
- BLOCKED if a gate fails.

## E — what the counts cannot tell (fake sources)
Material: D19's 5,000 poems at temperature 1.0 with ＊ allowed (`corpus-T1-star.txt.gz`), her closest
imitation of the training text, cut into passages at `~`. A second version uses whole poems as passages,
for stronger clumps. A fake world: draw passages, call 57,330 characters of them the training text, build
a source, order by its counts, run parts A to D on it. Same fingerprint for all: Q, number of low and
high standouts, floor, vocabulary characters with count 0.
1. Random cut: f = 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5; 30 worlds each. Gives the central range for B, and
   the false-alarm rate for D (at most 5% of worlds with any passing row).
2. Theme cut: random cut plus 2,000 characters of extra passages that all contain a character of one tag
   row (7, 30, 35, 39, 44; 20 worlds each). Positive control: the true row is among the three strongest in
   at least 80% of worlds.
3. Another version: both texts have passages of their own (b = c = 10% and 20%), with and without a theme.
4. Repeats removed: source = training text with some passages counted several times.
A story "fits" if some setting puts the observed Q, both standout numbers and the floor inside the central
95% of its worlds. Expected: 2 and 3 with a theme fit, 1 and 4 do not (70%).
A list written by hand with its own numbers can produce any order, so counts can never exclude it.

## F — side checks (no weight)
1. Are ties broken by code point (rising or falling)? If so, tie lengths would give the source's true scale.
2. Was the vocabulary ordered by the number of passages with a character instead of by count? Then
   characters that come in clumps would sit too low. Spearman of z with clumpiness in her own poems.
3. Names as the rival reading of 白 髮 姊 姐: 白髮梨 as a signature would make 梨 stand out as well, and 白
   and 髮 would lack the same number.
4. The marks: which layout does the order suggest?

## Method and gates
CPU, one thread, one python process under nice 15, no installs, weights read-only. Seed 20261224. Pure
Python and torch (the venv has no numpy). `analyze.py` writes to `output.txt`; `displacement.tsv` gets all
376 characters. Gates: weights sha256 before and after; counts recomputed from the `bias` tensor equal
sheet.tsv minus 1 in 384 of 384 rows, sum 57,330; order of sheet.tsv = config.json; D19's 49 and 2,673
come out again; my p value function agrees with mpmath. `crosscheck.py` recomputes the headline numbers
with separate code; `verify.py` checks every number of the brief against `output.txt`.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- Not a deviation, for the record: the dispatch gives the Briefs folder without `50-59 Action/`. That path
  does not exist; I use the one in STATE.md, where all other briefs are.
- 2026-12-24 12:28 EST, after the first complete run (12:03 to 12:04, 89 s, kept as `output-first-run.txt`). It printed
  SUPPORTED, with P1 to P7 all holding. **But three of my own checks failed**, so I do not trust its calls:
  - C: noise-only data sets give 1.28 low and 1.29 high calls per set (allowed 1 each). The noise estimate
    per quarter is too coarse for small whole numbers, and the binomial makes a high count "impossible"
    (p = 0). Also, 愛 was called too rare only because its neighbours are far apart (2,695 and 1,463): the
    order allows anything in between.
  - D: a tag row passes in 7.4% of random-cut worlds (allowed 5%).
  - E: the hidden theme is among the top three rows in 61% of worlds (bar 80%). No story fits.
  - The reason shows in the tail: most characters sit within 1 of their neighbours and about a quarter far
    below. A random cut scatters everybody. My 80% trimming assumed fewer than a fifth would be odd, so
    part B's 0.30 to 0.42 is not a noise level at all.
  - The preregistered code and rules stay in `analyze.py` and are printed as before. Two label errors in them
    are fixed: part A2 printed the characters after 貓 and 幸 instead of these two, and places are now counted
    from 1, as D17 does (the formulas above count from 0, as config.json does). In A3 the bound for a
    shorter source printed negative numbers; it now includes the trivial bound (one 貓 and one 幸).
- **Added below the preregistered part, all EXPLORATORY:**
  - R1, how tidy the tail is, against random cuts.
  - R2, a model with three explanations per character: in line, too rare here (source had more), too common
    here (training text had more). S falls along the vocabulary, scale-free prior; in line = scatter with
    variance eps x S + (delta x S)²; odd = any count from 0 to S, or from S to 2S. Exact forward-backward.
    The eight commonest characters are left out, their gaps are too wide. Call = probability 0.9.
  - R3, the same model on fake sources with a known answer: false calls, and which share of unshared text
    gives the observed tidiness. I had tried an early version in a scratch script (8 worlds per setting).
  - R4, can the source contain the whole training text at all? D19's floor needs that.
  - R5, the tag rows again, on the new probabilities, with false-alarm rate and positive control.
  - R6, amounts per theme. R7, replaced characters, hand-made lists.
  - The seven predictions are scored a second time on the new calls, by the same rules.
- What I expect from the scratch runs, before the full version: women and white hair stay, D19's 49 come out
  better than in the first run (P7 fails), the size is far below 0.3 (P5 may fail), and 酒 滴 個 杯 are too
  common, which would mean that the source did not contain all of her training text.
- 2026-12-24 12:46 EST, after the second complete run (12:42, kept as `output-second-run.txt`; its
  preregistered part differs from the first run only in the labels named above). All results of R1 to R8 as
  I expected, except that P3 also holds. By the letter of my rule the verdict stays SUPPORTED. **I will
  report PARTIALLY SUPPORTED**: R4 shows that the source did not contain her training text, so "larger", the
  word D17, D19 and my hypothesis share, is not supported. My bar for this (P6, at most a third as many) was
  too lax: 4 against 29 clears it, yet the four are solid. Changes for the third run, attacking the result:
  - R3 printed up to 148 false calls in a fake pair. In about one pair in fifty the fit ends in "hardly any
    noise, very many odd characters". Fakes now get other starting points when that happens, and false calls
    are also given for the pairs as tidy as hers. Her own list is not in that state (new line in R2).
  - R2 now tests the calls: five starting points, noise doubled and times four, equal prior shares. From a
    scratch run: 唱 does not survive doubled noise, the sisters, the white hair, 貓 and 幸 do.
  - R3 gives the sizes also for the pairs in which both texts have their own passages, and for clumpier
    passages, and asks whether chance could have dropped every 貓.
  - R7 adds what the order cannot see (more 我愛你。), and three facts from OpenAI's report.
- 2026-12-24 12:59 EST, after the third complete run (12:57, 623 s; this is `output.txt`). Compared with the second
  run, R3's table shifts in the last digits, its false calls and sizes are given for new subsets, R6's
  densities change by up to 1 per 1,000 (new denominator), and lines are added; the calls in R2, the rows in
  R5 and the scores in R8 are the same. The rescue helped
  little: the worst fake pair without a theme still has 55 false calls, but among those as tidy as hers there
  are 0.73 per pair. The brief quotes the latter and its worst case, 14.
  - `extra.py` (42 s) adds two things and is appended to `output.txt`: whether the source could have been a much
    shorter early collection (the report's "about 30,000 characters"), and sums for the brief.
  - Not claimed in the brief: the preregistered part E ("no story fits"). It rests on part C's calls, which
    failed their check.
  - Compute so far, all runs and scratch tests together: about 45 minutes of wall clock at nice 15 on one thread, on a
    box with a load of 30 to 67. That is a little over the 40 I was given.
