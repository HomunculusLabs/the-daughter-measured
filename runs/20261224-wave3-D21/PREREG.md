# PREREG — D21: neuron census by output

Run: 20261224-wave3-D21 (wave-3 worker). Written 2026-12-24 10:34 EST, before any neuron's output
effect was computed (only D02's filed results and a generic speed test had been seen).
Queue item: D21 (D02 lead). "D02's read-side census found 0 single-char detectors, but L1 n43
pushes toward 嗎 嘛 吧 — broad in what they read may be narrow in what they write. For each of the
256 ReLU neurons, measure what firing it pushes her to write; classify narrow vs broad per layer;
compare against D02's read-side classes."

## Question
When a neuron fires, does it push her toward one or a few characters, or toward many? And do the
neurons D02 found broad in what they READ turn out narrow in what they WRITE?

## Definitions (fixed here, same for every neuron)
- The write distribution P: what she actually samples from, i.e. softmax(log-probs / 0.85) with ＊
  masked, as in generate(). Copying (the pointer) is included.
- Clamp: at one position t, set the neuron's activation to v and leave everything else alone; read P
  for the next character at that same position. Earlier positions cannot see t, so nothing else in
  the past changes. Done at every position of every poem, one position at a time.
- Strengths: v50, v90, v99 = quantiles of the neuron's own positive activations over the corpus.
  Main strength: v90. The baseline is v = 0 (neuron off).
- Effect d(c) = mean over all positions of [P(c | v90) − P(c | 0)]. Added mass M = sum of the
  positive part of d (equal to the mass taken away).
- S1 = share of M that goes to the top character. W90 = fewest characters that receive 90% of M
  (the write-side twin of D02's K90).
- Write classes, first match wins:
  INERT: M < 0.001. SINGLE: S1 ≥ 0.50. FEW: W90 ≤ 10. BROAD: the rest.
  NARROW = SINGLE or FEW.
- The same numbers for the negative part of d give the "holds back" side (reported separately, no
  verdict weight).

## Corpora and read classes
- Main corpus: D02's 240 fresh poems (seeds 101..340, prompt `~`, 80 chars, temp 0.85; 19,200
  positions). Averages over contexts are steadier there than on 24 poems. Read classes: the
  "replication" rows of D02's census.tsv, which come from these same poems.
- Second corpus: D02's 24 poems (seeds 1..24, 1,920 positions), read classes from the "primary"
  rows. It can only lower the verdict.
- "Read-broad" = D02's class "broad" (187 of 256 on both corpora).

## Prediction
- (a) Read-broad neurons can be write-narrow: at least 10% of D02's read-broad neurons are NARROW.
  Point guess 25%.
- (b) That is more than the output layer hands to any direction for free: her read-broad neurons are
  NARROW more often than random write directions of the same length, firing at the same strength in
  the same places. One-sided within-neuron permutation test (each neuron's own direction is
  exchangeable with its random stand-ins under the null), 10,000 permutations, p < 0.01. Point guess
  for random directions: 6%.

## Verdict rules
- Per corpus: SUPPORTED = (a) and (b). PARTIALLY SUPPORTED = exactly one of them. REFUTED = neither.
- Final verdict = the main corpus' verdict, except that a SUPPORTED which the 24-poem corpus does not
  also give becomes PARTIALLY SUPPORTED.

## Controls and checks (checks abort the run on failure)
- Random write directions: per neuron, 4 (main corpus) or 8 (24 poems) Gaussian vectors scaled to the
  length of its own write vector, clamped at the same v90 against the same baseline. Seed 20261224.
- Checks: my forward equals stock (max difference 0 or < 1e-9); a clamp at the natural activation
  changes nothing (< 1e-9); the vectorised clamp equals a brute-force one-position clamp run through
  a separate loop on 24 random cases (< 1e-9); the corpora reproduce D02's per-neuron max and mean
  to the 4 printed decimals.
- Positive control: 12 synthetic neurons, each writing the direction that raises one character most
  specifically (least squares on her output layer), at her median length and median v90. Characters:
  the 6 she writes most and those at ranks 20, 40, 60, 80, 120, 200. This tells whether the measure
  can say SINGLE, and for how rare a character it still can. Probability-based shares favour
  characters she already writes often; that is the point of the random control.

## Secondary, descriptive (no verdict weight), with guesses
- S1. Per layer: class counts, and the cross-table read class × write class. Guess: layer 1 has a
  larger NARROW share than layer 0 (35% vs 15%). Expected INERT/SINGLE/FEW/BROAD: L0 5/15/10/98,
  L1 3/30/15/80.
- S2. Spearman between D02's K90 (read) and W90 (write), per layer. Guess: |rho| < 0.3.
- S3. L1 n43, D02's lead: its top written character is 嗎, 嘛 or 吧, and it is NARROW.
- S4. Stability: same class at v50 and v99 as at v90, and on the other corpus. Guess ≥ 80% each.
- S5. The holds-back side: same classes. Guess: about as often NARROW as the push side.
- S6. In its own moments: at positions where the neuron really fires (D02's rule, a > 0.10 × max),
  its natural activation against off. Same classes; how often do they agree with the clamp?
- S7. Base-rate-free view: mean log-lift per character. How far does the top character stand out
  (z-score across characters), against the random directions? Does it name the same character?
- S8. Which tag? Correlate each neuron's log-lift with the 128 descriptor rows (labels from D15), against
  random directions: does she push a word class rather than a word?
- S9. Read and write together: does a neuron write what usually comes after the characters it reads?
  (next-character counts in her own poems, against shuffled pairings)
- S10. Threshold sweep (S1 bar 0.33 to 0.90, W90 bar 5 to 20), effect sizes, and cards for the
  narrowest and the strongest neurons per layer. n125 is listed only; its natural range is D18's.

"No structure found" is a valid outcome. Every number in the brief must be greppable in output.txt.
CPU, float64, 1 thread, one process, nice 15. Weights read-only, sha256 checked before and after.

## Deviations
- None at preregistration time. Later ones get a dated entry here, never a silent edit.
- 2026-12-24 10:55 EST — additions AFTER the first full run (its output is kept unchanged as
  output-run1.txt). Definitions, classes, prediction and verdict above are untouched; the new block is
  labelled POST-HOC, prints after the verdict and cannot change it. Why each one:
  1. Own moments (S6) had no control, a gap in this plan. Where a neuron fires, the next character may
     be easier to guess, and then any push looks narrow. Added: 4 random directions per neuron at its
     own natural activations in its own firing positions (new draws, seed 20261226), same classes, same
     within-neuron permutation test; and how often a push goes to the character that was likeliest
     there anyway.
  2. What the narrow writers of S6 write, listed by neuron, because the clamp average mostly shows 。.
  3. S9 as planned averages logs over many pairs that never occur, so its level cannot be read. Added
     an arithmetic version: how many times likelier than usual the written character is after the
     characters the neuron reads, for her neurons and for random directions.
  4. The positive control shows a blind spot: the probability view finds a one-character writer for the
     6 commonest characters and misses those at rank 20 and beyond. Added ranks 7-19 to place the edge,
     the same synthetic neurons in the relative-lift view (S7), and a list of her neurons that stand out
     there.
  5. 21 of the 22 narrow writers write 。. Added: how often the top character is 。, and how much of a
     push goes to punctuation and line structure (。 ~ ， ？ ！, line break, space), hers against random
     directions, on both sides.
- 2026-12-24 11:08 EST — second and last round of additions, print-only (nothing swept again; the
  output before it is kept as output-run2.txt). Same terms: post-hoc, after the verdict, no effect on it.
  - The own-moments list looked like word completion (聽 -> 見, 名 -> 字). A scratch check said that is
    no general rule: the pushed character follows the read ones about as often as for random
    directions. What does differ is how often a neuron is narrow on a character that is not
    punctuation. Both are now printed, with the per-neuron ratio, so the examples come with their
    base rate.
  - The same shares on D02's 24 poems, and Spearman(read K90, W90) for own moments.
  - The best descriptor row for every neuron that stands out in the relative-lift view.
- 2026-12-24 11:10 EST — a third round after all, one small table. The brief wants to call some of the
  27 neurons word finishers, and the evidence so far only showed what they read and what they add on
  average. Post-hoc 6 splits each push by the character the neuron fired on, next to how often she
  writes that pair. Output before it kept as output-run3.txt.
- 2026-12-24 11:13 EST — print-only: the definitions from this file are now printed at the top of the report,
  so that the numbers in them can be grepped too. crosscheck.py added: a slow recount of five neurons
  with one plain forward per position; all five agree (crosscheck.txt).
- Same entry, a detail the plan left open: the synthetic neurons of the positive control use layer 1's
  median length and median v90 (0.18 and 0.44), because they write straight to the output as layer 1 does.
