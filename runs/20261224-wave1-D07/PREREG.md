# PREREG — D07: effective dimensionality

Run: 20261224-wave1-D07 (wave worker). Written 2026-12-23 23:10 EST, before any analysis.
Queue item: D07 — "Effective dimensionality: participation ratio of the 384×128 embedding and
of hidden states on real poems."

## Question
The Daughter has 128 dimensions at every stage. How many does she actually use — in her
dictionary (the 384×128 embedding table), and in her residual stream while she is on real
poems?

Measure: participation ratio, PR = (Σλ)² / Σ(λ²), over the eigenvalues λ of the covariance
(row mean removed). PR = 1: all variance on one line. PR = 128: spread evenly over the width.

## Known before writing this
Tensor names and shapes (printed so forward() can be reimplemented); evening-1 cosines
(妳↔你 0.83, 唱 → 喚/叫/喊/呼); D01's brief and output.txt, including the seed-1 poem. No norm,
eigenvalue or PR has been computed.

## Predictions
- **H1, dictionary: 30 ≤ PR(embed) ≤ 75** (point guess 50). A random 384×128 table gives
  about 96, not 128, because 384 rows are a finite sample. Strong look-alikes pull her below
  that; 400 training steps are too few to collapse her to ~10.
- **H2, on poems: PR ≤ 32 (a quarter of the width) at all four depths** (point guesses 12 at
  the input, 16 after layer 0, 17 after layer 1, 18 at the final norm). This is the safe one:
  she repeats 。我你愛 so often that repetition alone should push PR into the low teens.
- **H3, context expands: PR after layer 0 AND after layer 1 are both ≥ 1.10 × PR at the
  input**, same poems. The pointer reads its keys from the final state, so the character's
  identity must survive to the end while the next-character prediction is added on top. This
  is the risky one: the readout could just as well squeeze the states onto a few axes.

## Verdict rules (main corpus only, checked in this order)
1. NO STRUCTURE: PR(embed) and PR(input states on poems) are both within ±10% of the mean of
   their nulls (below).
2. SUPPORTED: H1, H2 and H3 all hold.
3. PARTIALLY SUPPORTED: one or two of them hold.
4. REFUTED: none hold.

## Method
- Model: `tools.common.load()`, float64, CPU, 4 threads, one process.
- Main corpus: `common.poem(m, seed)` for seeds 1..10 (prompt `~`, n=80, temperature 0.85).
  Each poem is 81 characters with the prompt; one full forward pass per poem; all 81
  positions kept → 810 states per depth. 81 < 128, so there is no window slide.
- Four depths: input = embed[ids]; after layer 0; after layer 1; final = rms_norm(after
  layer 1).
- Nulls ("random directions, real lengths"): 20 random tables, torch generator seeds
  1000..1019. Each row is a random unit vector scaled to that character's real length after
  the table mean is removed. Table null = PR of the random table. Poem null = PR of the same
  random table looked up with the 810 real characters, which isolates what character
  repetition alone does.

### Gate: no hidden-state number counts unless all of these pass
1. Fixed input `~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？`: max |my log-probs − stock
   m.forward| < 1e-6.
2. Same on a 128-character input (that text repeated and cut), and on every poem used.
3. The recorded states are the ones the model uses: the recorded after-layer-0 state run
   through layer 1 and the readout, and the recorded after-layer-1 state run through the final
   norm and the readout, both reproduce the stock log-probs (< 1e-6).
4. The gate can fail: the same code with the two heads' position biases swapped must differ
   by more than 1e-6 on the fixed input.
5. One full pass gives the states she had while writing: for seed 1, states from
   character-by-character prefixes match the full pass (< 1e-6).
6. The PR code is right: a cloud with exactly 10 equal axes gives 10, a line gives 1, and the
   eigenvalue formula agrees with trace(C)² / ‖C‖² everywhere (relative gap < 1e-9).
Any failure → abort, no verdict.

### Secondary (descriptive, no effect on the verdict)
- S1 replication: ten disjoint blocks of 10 poems (seeds 1–100). Mean, min and max PR per
  depth, how many blocks meet H2 and H3, and PR of all 100 poems pooled (shows the
  sample-size bias).
- S2 what the dictionary is made of: PR and share of variance for the free vector
  (input.word) and the descriptor projection (input.meaning @ descriptors); PR of the output
  table (unembed).
- S3 PR after rms_norm at every depth, i.e. what the next stage actually reads.
- S4 spectrum: top-axis share of variance; number of axes for 50% and 90% of the variance.
- S5 context share at each depth: variance left within a character, as [SSW/(n−C)] /
  [SST/(n−1)] with C distinct characters. Zero at the input by construction.

Every number quoted in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time.
- 2026-12-23 23:12 EST, after the first run (no crash, all gates passed, verdict SUPPORTED; that
  output is kept as `output_run1.txt`): added an EXPLORATORY section at the end of analyze.py
  and re-ran. Nothing above it changed: same rules, corpus, seeds and code. Reason: H3 only
  tests that PR grows with depth, but its rationale says context causes the growth, and PR
  growth alone cannot show that. Post hoc, no effect on the verdict:
  - E1: PR of the same characters run one at a time (no context), and PR of the
    character-mean and context parts of the states.
  - E2: which character best explains the top axis at each depth.
  - E3: whether the growth survives without the 。 positions and after rms_norm.
  - E4: a random projection of the descriptors, as a reference for how much of the squeeze
    from descriptors to dictionary is learned.
  Result of the re-run: every line of `output_run1.txt` came back identical except the runtime.
- 2026-12-23 23:20 EST, second addition to the same EXPLORATORY section, then a final re-run.
  Again nothing above it changed.
  - E5: spread of cosines over all character pairs, because the lane's neighbour lists use
    raw cosines and low PR makes large chance cosines more common.
  - E6: H1 and H2 were preregistered with a null, H3 was not, which is a gap in this design.
    E6 fills it after the fact: same embedding, position biases and poems, with the entries of
    every layer matrix shuffled (20 draws, in memory only, weights restored and re-checked).
