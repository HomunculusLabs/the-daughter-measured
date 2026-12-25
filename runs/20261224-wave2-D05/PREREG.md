# PREREG — D05: stanza-end predictability

Run: 20261224-wave2-D05 (wave worker, CPU, 1 thread). Written 2026-12-24 00:01 EST, before any
analysis.
Queue item (verbatim): "D05 — Stanza-end predictability: linear probe on hidden states predicting
next-char ∈ {~, 。}; report held-out AUC. Feeds option B (scroll couplets need endings)."

## Question
One character before she ends a line (。) or a stanza (`~`), does her hidden state already show
it? How much of that is context, rather than just the character she is on? And does it hold for
the stanza end proper, the `~`?

AUC = the chance that a random position followed by an ending outscores a random position that is
not. 0.5 is a coin flip, 1 is perfect.

## Known before writing this
- D01: 93 `~` of her own in 24 poems; stanza length mean 13.3, median 10, max 65.
- D07: 。 is 18.5% and `~` 5.3% of her characters. The final state's top axis correlates with
  "next is 。" (r² 0.18), so some signal is already known to be there. Chance level would be a
  surprise.
- The poems quoted in the wave-1 outputs, and tensor names and shapes.
- No probe has been fitted, no AUC computed, and the rate of `~` after 。 has not been looked at.

## Labels
- Position t of a poem (t = 0..79) = her state after reading characters 0..t. The label is 1 if
  character t+1 is 。 or `~`. 80 labelled positions per poem.
- This label mixes two events. 。 ends a line, `~` ends a stanza, and 。 is several times more
  common. The queue's AUC is therefore mostly a line-end AUC, so the stanza end gets its own
  test (H3).
- ？ and ！ also end lines but count as non-endings under the queue's wording. How often they come
  up is printed.

## Predictions
- **H1, an ending shows one character ahead:** probe on the final state, next ∈ {`~`, 。}:
  held-out AUC ≥ 0.70. Point guess 0.86.
- **H2, context matters:** that AUC beats what the current character alone gives by ≥ 0.05, and
  the 95% interval of the difference is above 0. "Current character alone" is measured twice, as
  the probe at the input depth (where the state is only the current character's embedding) and
  as a per-character lookup table; H2 has to hold against both. Point guess 0.78 for the current
  character, so a gain of 0.08.
- **H3, the stanza end proper:** only positions where she has just written 。, own probe, label
  "next is `~`": held-out AUC on the final state ≥ 0.60 with the 95% interval above 0.50. The
  current character is the same everywhere here, so the input depth is 0.5 by construction and
  anything above that is context. The bar is lower than H1's because the easy part of the signal
  has been removed. Point guess 0.65. This is the risky one: stopping with a fixed chance after
  every 。 would give a median length of about 0.69 × the mean, 9.2 characters, and D01's median is
  10. A fixed chance cannot be predicted.

## Verdict rules (checked in this order, point estimates unless an interval is named)
1. NO STRUCTURE: the H1 AUC is not above the highest of 20 probes trained on shuffled labels.
2. REFUTED: H1 fails.
3. SUPPORTED: H1, H2 and H3 all hold.
4. PARTIALLY SUPPORTED: H1 holds, H2 or H3 (or both) fails.

## Method
- Corpus: `common.poem(m, seed)`, prompt `~`, 80 characters, temperature 0.85. Train on seeds
  1..200 (16,000 positions), test on seeds 201..300 (8,000 positions). Split by poem, because she
  repeats lines within a poem. 81 characters < 128, so the window never slides.
- The small split suggested for the lane (train 1..16, test 17..24) is reported too. It does not
  decide anything: 8 poems leave the AUC too noisy.
- Four depths, using D07's `states()`: input = embed[ids], after layer 0, after layer 1, final =
  rms_norm(after layer 1). The verdict uses the final state, fixed here so that no depth is
  picked on test data.
- Probe: ridge regression on the 0/1 label. Features standardised with training mean and sd. Closed
  form through `torch.linalg.lstsq`. λ from {1e-4, 1e-3, 1e-2, 1e-1, 1} × n by 5-fold cross-validation
  over training poems, highest mean AUC, separately for each probe. Test poems never choose
  anything.
- Lookup table: training rate per current character, smoothed with 5 pseudo-observations at the
  base rate.
- 95% intervals: 1000 bootstrap resamples of the test poems (seed 20261224), the same resamples
  for every score, so differences are paired. The probes stay fixed, so the intervals cover which
  poems she happened to write, not the refit.
- **Ceiling.** The labels are drawn from her own distribution, so no score can beat her own
  probability of writing 。 or `~` at that step (temperature 0.85, ＊ removed), except by luck. The AUC of
  that number is the ceiling; what is missing to 1 is dice.

### Gates (any failure: abort, no verdict)
1. Reimplemented forward against stock, max abs log-prob diff < 1e-6: on a fixed text, on 128
   characters, and on every poem used.
2. The recorded states, fed back in, reproduce the stock output (< 1e-6). A deliberately wrong
   forward (position biases swapped between heads) must fail by more than 1e-6.
3. No peeking ahead: for seed 1, states and log-probs from character-by-character prefixes match
   the full pass (< 1e-6).
4. AUC code: perfect = 1, reversed = 0, constant = 0.5, and the rank formula equals the pair
   count used for the bootstrap (< 1e-9).
5. Ridge code: normal-equation and augmented-matrix least squares give the same weights (< 1e-8).
6. The ceiling uses the right distribution: her mean probability of an ending is within 4 standard errors
   of the observed rate.

### Controls
- C1, shuffled labels: 20 probes on the final state with training labels permuted.
- C2, scrambled layers: entries of every layer matrix permuted (D07's E6), 10 draws, same poems,
  same probe. If this does as well as hers, the probe only needs a mix of recent characters and
  shows nothing she learned.

### Secondary (descriptive, no weight in the verdict)
- S1, the two endings apart: next = 。 and next = `~`, each against everything else. The second is
  mostly "am I on a 。" and has to be read next to H3.
- S2, same-character AUC: compares only positions with the same current character. 0.5 by
  construction at the input; the most direct measure of context.
- S3, within-poem AUC: compares only positions of the same poem. Separates "when" from "which
  poem", mainly for H3.
- S4, what the context is: the same ridge on hand-made inputs. For H1: current character, plus
  previous character, plus line length so far, plus both. For H3: the character before the 。,
  the length of that line, the stanza length so far, the number of `~` so far.
- S5, lead time: label = character t+k is an ending, k = 1..6, final state against lookup table.
- S6, what drives the probe: mean score by current character (≥ 30 test positions), highest and
  lowest, next to the real rate.
- S7, is the probe just her output layer: rank correlation between its score and her own
  probability of an ending.
- S8, plain numbers for option B: how often `~` follows 。, how far her own probability of it
  moves, the rate by stanza length so far, and how often an ending follows in the probe's top and
  bottom tenth.
- S9, a clock: `bias` is a table by absolute position. Its range over t = 0..79 for `~` and 。 says
  whether position alone pushes endings.

Every number quoted in the brief must be greppable in output.txt. Before the real run the script is
run once on other seeds (9001 and up) with the output thrown away, only to catch crashes.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 00:08 EST, after the first complete run (66 s, no crash, all gates passed, verdict
  SUPPORTED; that output is kept as `output-first-run.txt`): a section headed ADDED AFTER THE
  FIRST RUN goes at the end of analyze.py. Nothing above it changes, and the earlier lines must
  come back identical (compared after the re-run). No effect on the verdict. Its questions came
  from looking at the first results, so it runs on 200 poems that run did not touch (seeds
  301..500):
  - E1, replication: the same probes from the same training poems, scored on the fresh poems, H1-H3
    rules applied again. Also repeats gate 6, which passed but sat at +2.11 standard errors.
  - E2, a gap in this design: C2 has no interval. Scrambled layers reached 0.806 against her
    0.848, so part of H2's gain needs nothing she learned. Hers minus scrambled, paired by poem.
  - E3, why a stanza end can be predicted at all. In the first run the chance of `~` after a 。
    falls once a stanza runs long (29.7% at 11-20 characters, 8.4% beyond 40). D09 found that the
    pointer copies whatever followed the current character last time. After a 。 that would mean
    `~` if the previous 。 was followed by one, and something else if not, so a stanza that
    runs on would keep itself open. Two predictions, written before running:
    P1: `~` follows a 。 more often when the previous 。 had one, and switching the pointer off on
    the same text shrinks that gap in her odds by at least half.
    P2: with the pointer off, her mean odds of `~` at 41-79 characters are at least 0.8 of those at
    6-20 characters.
  - E4, for option B: how often a poem's first stanza closes within 10, 20, 30, 40 characters
    (all 500 poems; plain counts).
- 2026-12-24 00:13 EST, after that second run (kept as `output-second-run.txt`; the preregistered
  part came back identical). H1-H3 replicate on the fresh poems. P1 failed: `~` is no more likely
  when the previous 。 had one (22.0% against 25.4%). P2 held: with the pointer off her odds of `~`
  stay level in long stanzas. Two edits to the added section, then a last re-run:
  - E5: P2 is about her odds on text she wrote with the pointer on. Option B needs to know what
    happens when she writes without it, so she writes seeds 1..500 again with the pointer off (D06's
    cut). Prediction, written before running: P3: in that text the rate of `~` after a 。 at 41-79
    characters is at least 0.8 of the rate at 6-20 characters, and more first stanzas close within
    40 characters than the 83.0% with the pointer on (paired by seed, 95% interval above 0).
  - The P1 line printed a percentage that means nothing when the gap grows instead of shrinking. It
    now prints the two gaps. Same rule, same answer. The last line also prints peak memory.
- 2026-12-24 00:26 EST, after the third run (P3 held; kept as `output-third-run.txt`): one more
  measurement in E3, then the final re-run. The brief explains the drop in long stanzas by what the
  pointer copies there, and that had only been inferred. E3 now prints the copy budget after a 。 and
  the share of it that lands on `~`, by stanza length. No rule attached. All other lines have to come
  back identical.
