# PREREG — D02: neuron census

Run: 20261224-wave1-D02 (wave-1 worker). Written 2026-12-23 23:12 EST, before any activation
was looked at.
Queue item: D02 — "classify all 256 ReLU neurons over a ≥20-poem corpus as single-char
detector / multi-char / context-dependent / silent. Evening 1 found n126→見, n95→還; how
typical is that?"

## Question
Of her 256 ReLU neurons (2 layers × 128), what share are true single-character detectors —
on for one character, essentially off for everything else — and what do the others do?

## What is already known (and what is not)
- Evening 1 looked at ONE poem (seed 99, 110 chars), took the 6 strongest neurons per layer by
  mean activation, and read each neuron's top-3 positions. Five looked single-char:
  L0 n126→見, L0 n95→還, L0 n70→是, L0 n85→我, L1 n64→聽. That is a look at the strongest
  neurons' strongest moments; it says nothing about recall, false alarms, or the other 244.
- From the code (daughter.py line 61): `act = relu(rms_norm(x) @ first.T)` — no bias term.
  Each neuron is a half-space through the origin with no threshold of its own, which makes
  "on for one char, off for all others" hard to build. This is why I predict "rare".

## Definitions (fixed here, applied identically to every neuron)
Per neuron, over the corpus positions p with input char c(p) and activation a(p):
- FIRES at p: a(p) > 0.10 × that neuron's corpus maximum.
- share(c): fraction of the neuron's firing positions whose char is c. recall(c): fraction of
  c's occurrences at which it fires. n(c): occurrences of c. c* = char with the largest share.
- K90: smallest number of chars (greedy by share) covering ≥ 90% of its firing positions.
- eps2: bias-corrected share of activation variance explained by the current char,
  1 − (SS_within/(N−K)) / (SS_total/(N−1)). eps2 < 0.5 means within-char variance exceeds
  across-char variance.

Classes, first match wins (exhaustive and mutually exclusive):
1. SILENT — a(p) = 0 at every position.
2. DETECTOR (single-char) — share(c*) ≥ 0.90 AND recall(c*) ≥ 0.90 AND n(c*) ≥ 5 AND c* is
   also the char with the highest mean activation among chars with n ≥ 5.
3. UNDERSAMPLED — share(c*) ≥ 0.90 and recall(c*) ≥ 0.90 but n(c*) < 5 (bookkeeping: too few
   occurrences to call it; never counted as a detector).
4. CONTEXT-DEPENDENT — eps2 < 0.50, or "gated single-char": share(c*) ≥ 0.90 but
   recall(c*) < 0.90 (only ever one char, but not reliably). Gated ones are sub-counted.
5. MULTI-CHAR — char-determined, K90 ≤ 10.
6. BROAD — char-determined, K90 > 10. The queue's four classes are not exhaustive: a neuron
   can follow the current char faithfully and still answer to dozens of chars. Those get
   their own row instead of being folded silently into "multi-char".

## Prediction
- (a) RARE: detectors are ≤ 10% of all 256 neurons (≤ 25). Point guess: 10 of 256 (3.9%).
- (b) EXISTS, EARLY: layer 0 has strictly more detectors than layer 1 (so at least one exists).
- Expected profile (calibration record, no verdict weight) — silent / detector / undersampled /
  context / multi / broad: L0 0/8/1/30/25/64, L1 0/2/0/75/11/40.

## Verdict rules
- Per corpus: SUPPORTED = (a) and (b); PARTIALLY SUPPORTED = (a) only; REFUTED = (a) fails.
  If (a) fails, the brief says which zone: 10–50% "a sizeable minority", ≥ 50% "typical".
- Final verdict = the primary corpus' verdict, except: a primary SUPPORTED that the
  replication corpus does not also call SUPPORTED is downgraded to PARTIALLY SUPPORTED. The
  replication can never upgrade.
- NO STRUCTURE overrides everything if, on the primary corpus, the real class distribution
  cannot be told from random directions in EITHER layer: total-variation distance to the
  random-direction class distribution ≤ the 95th percentile of the same distance for random
  draws of 128 random directions (2000 draws).

## Method
- Primary corpus: the lane standard, same as D01 — 24 poems, prompt `~`, 80 chars, temp 0.85,
  seeds 1..24. Replication corpus: 240 fresh poems, seeds 101..340, same settings, same rules.
- Positions 0..79 of each poem (the 80 inputs she actually read while writing; the 80th written
  char was never fed back). Primary N = 1920, the same 1920 steps as D01. Replication N = 19200.
- Activations: `cache["layers.<l>.mlp"]` from one batched forward per corpus.
- Checks before any census (abort on failure): instrumented step-by-step generation equals
  common.poem for seeds 1–3; step-by-step activations equal the batched ones (max abs
  difference < 1e-9); my re-derived MLP inputs reproduce the cached activations (< 1e-9).
- Random-direction control: 1024 Gaussian weight vectors per layer (generator seed 20261224)
  read the same MLP inputs through the same ReLU and go through the same classifier. It asks
  how much "char tuning" any direction inherits for free from the embedding.
- Shuffled-label control: char labels permuted across positions; expect median eps2 ≈ 0 and no
  detectors (calibrates eps2).
- CPU, float64, 4 threads, one process, torch only.

## Secondary, descriptive (no verdict weight)
- S1. The five evening-1 neurons through the strict rule. Guess: at most 2 of 5 pass.
- S2. Evening 1's own look, applied to everyone: on the seed-99 poem, the share of all 256
  neurons (and of the random directions) whose top-3 positions are one and the same char.
  Guess: ≥ 30% of real neurons, and random directions reach at least half the real rate.
- S3. Detector share as the firing threshold moves: 0, 0.05, 0.10, 0.20, 0.30, 0.50 × max.
- S4. Class agreement per neuron between primary and replication.
- S5. What the context-dependent ones listen to: eps2 by current char, by (previous, current)
  bigram, and by the NEXT char she writes; replication corpus.
- S6. The ten strongest non-detectors per layer (by mean activation, evening 1's ranking) with
  what they fire on; all multi-char neurons with their char sets.
- S7. Share of the MLP's write (mean activation × output-weight norm) carried by each class.

"No structure found" is a valid outcome and will be reported as such. Every number in the brief
must be greppable in output.txt.

## Deviations
- None at preregistration time. (Deviations, if any, get a dated section appended below; never
  silent edits.)
- 2026-12-23 23:20 EST — additions AFTER the first full run (its output is kept unchanged as
  output-run1.txt; the header's "23:12" is a minute off, the file was first saved at 23:11).
  The first run finished cleanly and returned zero detectors; the preregistered rules, classes
  and verdict are untouched. A "none found" result and a clash with evening 1 both need checks
  I had not planned, so analyze.py gains a POST-HOC block at the end that is labelled as such,
  prints after the verdict, and cannot change it:
  1. positive control: synthetic neurons of known type through the same classifier (a zero is
     only worth reporting if the instrument can say "detector");
  2. any-threshold bound: neurons for which SOME threshold gives share ≥ 0.90 and recall ≥ 0.90
     on one char (answers "your 10% threshold killed them");
  3. could she have had detectors? no-bias logistic directions fitted per char on the primary
     corpus, tested by the strict rule on the 240 fresh poems (tests my own "no bias makes it
     hard" argument instead of asserting it);
  4. evening 1's full recipe (6 strongest of 128, then top-3 positions) on sets of 128 random
     directions, so the comparison in S2 is matched for selection;
  5. bigram check on held-out poems (the eps2 correction in S5 assumes independent positions,
     and her poems loop);
  6. where the quiet comes from with no bias: projection of each neuron on the mean MLP input;
  7. how far ahead each neuron's favourite char is (mean activation, favourite / runner-up): the
     graded version of "how typical is n126→見";
  8. bookkeeping lines (four-class fold of the census, multi-char neurons common to both corpora).
- 2026-12-23 23:26 EST — second and last round of post-hoc additions, after reading the first round
  (its output is kept as output-run2.txt). Same terms: appended after the verdict, labelled, no effect on it. Why each one:
  - 2b: the queue hint's wording taken literally (exactly one char with recall ≥ 0.90, firing on
    at most 5 / 2 / 1% of all other positions). My "share ≥ 0.90" is an interpretation of
    "near-zero elsewhere"; if the looser reading finds detectors, the brief has to say so.
  - 3, swapped: also fit the logistic directions on the 240 poems and test on the 24. In the
    first round layer 0 passed on the fitting poems and failed on fresh ones, which could be
    geometry or just too little fitting data.
  - 5: held-out bigram scores also on seen bigrams only, so the fallback is not blamed on her.
  - 6: count, not only median cosine, for the random directions.
  - 9: context-dependent neurons by PREVIOUS char. Reading them off three top contexts would
    repeat the very shortcut this brief criticises.
- 2026-12-23 23:33 EST — a third round after all, because the second round exposed a confound. Post-hoc 6
  showed every one of her neurons points away from the average input, so plain Gaussian
  directions are far noisier than she is, and any "hers vs random" gap in context-dependence or
  in the top-3 look could be quietness rather than tuning.
  - 10: a matched control: keep each neuron's own component along the average input and its
    norm, randomise everything orthogonal to it (8 versions per neuron), run the same census,
    the same top-3 look and the same evening-1 recipe.
  - Two print-only lines under 8 (setup; prereg expectations vs what was found).
  - Also done, inline and not in output.txt: post-hoc 3 refitted on the 240 poems at four L2
    strengths (1e-3 to 1e-6), with and without class weighting. Passes on unseen poems: layer 0
    4 to 10 of 55, layer 1 38 to 55 of 55. The layer gap does not hang on the fit settings.
