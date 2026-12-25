# PREREG — D09: pointer offset preference vs position.2's bias-by-offset

Run: 20261224-wave1-D09 (wave-1 worker). Written 2026-12-23 23:10 EST, before any D09
analysis was run.
Queue item (verbatim): "D09 — Pointer offset preference: distribution of copy-target offsets
(which distance back gets copied), compared with position.2's bias-by-offset profile."

## Question
When the pointer copies, how far back does it reach, and is that distance preference the one
written in its own position table (`position.2`)?

Offset convention: the query at position t predicts character t+1. A target at position j has
offset k = t − j. So k = 0 copies the character just written (a doubling, 歲歲), and k = 2 is
the three-character loop 我唱。我唱。.

## Already known (not predictions)
- Evening 1: position.2's mean bias by offset is +0.39/+0.70/+0.39/+0.21 at k = 0..3 and
  negative from k ≥ 5.
- D01: mean copy budget is 0.261 over these same 24 poems and rises with stanza depth.
- Induction demo 我愛你。我愛你: the top target was the 。 at k = 2.
- The pointer's offset distribution on her own poems had not been measured or looked at when
  this was written.

## Prediction and verdict rules
Primary query set: t = 20..79 of each poem (24 poems × 60 = 1440 queries). At t < 20 the far
offsets do not all exist yet, and at t ≤ 2 every target is "near" by force, so including those
rows would flatter the near hypothesis. All-query numbers (t = 0..79, 1920 queries) are
reported next to them but decide nothing.

- (a) Near preference: the share of queries whose top copy target (argmax of `cache["copy"]`)
  sits at k ≤ 2 is ≥ 0.50.
- (b) Profile match: over k = 0..20, the Spearman rank correlation between position.2's mean
  bias b(k) (mean of position.2[t, t−k] over t = k..127) and the mean copy mass c(k) (mean of
  copy[t, t−k] over the primary queries) is ≥ 0.70.

Verdict, on point estimates, first rule that applies:
1. NO STRUCTURE: the near share is within a factor 1.25 of the uniform-choice baseline (mean
   over queries of 3/(t+1)), in either direction, AND |Spearman| < 0.30.
2. SUPPORTED: (a) and (b) both hold.
3. PARTIALLY SUPPORTED: exactly one of (a), (b) holds.
4. REFUTED: neither holds.

95% intervals from 2000 poem-level bootstrap resamples (seed 20261224) are reported for (a)
and (b). They do not change the verdict, but if an interval straddles its threshold the brief
says so.

Worker's prior, for the record: (b) probably holds (about 70%); (a) probably does not (about
30%). The table's best offset is worth roughly one nat over the far field, while 21 to 80
targets compete, so I expect content to pick the target and the table to lean on it.

## Secondary analyses (reported; none of them changes the verdict)
All on the primary queries unless stated.

- S1, table vs content. The pointer softmax factorises exactly: log copy[t, j] − position.2[t, j]
  equals the content score up to a constant per query. That gives three offset distributions to
  put side by side: observed; position-only = softmax_j(position.2[t, j]); content-only =
  softmax_j(log copy[t, j] − position.2[t, j]). For each: argmax share at k ≤ 2 and copy-mass
  share at k ≤ 2, plus the uniform baseline. Reading rule: if the content-only argmax share is
  within 0.05 of the observed one, the table is not what makes the pointer near-sighted; if it
  is more than 0.05 lower, the table adds to it. Also: the split of the mean log-copy profile
  over k = 0..20 into its table part and its content part (covariance share), the within-query
  standard deviation of each part, and the copy budget with the table zeroed.
  "Content" here means everything except position.2; the hidden states feeding it carry their
  own positional information from the earlier layers.
- S2, drift (D01's open question). Near share, median argmax offset and mass-weighted mean
  offset by t bucket (20–39, 40–59, 60–79) and by stanza depth (0–1, 2–5, 6–15, 16+; depth =
  t − index of the latest `~` at or before t, as in D01), next to the uniform baseline. Rule:
  drift if the near share changes by ≥ 0.10 between t 20–39 and t 60–79; same rule between
  depth 2–5 and depth 16+.
- S3, same-character recency. Among queries whose argmax character occurs m ≥ 2 times in
  positions 0..t: how often is the argmax its most recent occurrence, against chance (mean of
  1/m)? This holds the character fixed, so it isolates distance. Recency preference if the
  share is ≥ 1.5 × chance. Repeated for content-only scores.
- S4, sink check. Share of argmaxes at j = 0 (the opening `~`) and at any `~`. If ≥ 0.10 sit at
  j = 0, far offsets are partly an absolute-position artefact and the brief must say so. Also
  the most frequent argmax characters.
- S5, how offset-like the table is. Share of position.2's variance explained by offset alone
  over the cells in play (t = 20..79, j ≤ t). Below 0.50, b(k) is a poor summary of the table
  and the brief must say so.

## Method
- Corpus: 24 poems, `common.poem(m, seed)` for seeds 1..24 (80 characters after `~`,
  temperature 0.85), the same poems as D01. CPU, float64, 4 threads, one process.
- One forward pass per poem over positions 0..79 with a cache dict. Attention is causal and the
  window never slides (81 < 128), so row t of `cache["copy"]` is what the pointer saw at
  generation step t. Checked, not assumed: for seeds 1–3 the rows must equal step-by-step
  forwards within 1e-9, else abort.
- Anchor checks: mean copy budget over all 1920 steps must print as 0.261 (D01), and the table
  profile must print as +0.39/+0.70/+0.39/+0.21 for k = 0..3 (evening 1). A failed anchor
  stops the run.
- Reported distribution: argmax-offset histogram and mean copy mass over the buckets 0, 1, 2,
  3–5, 6–10, 11+ (primary and all queries), the same per single offset k = 0..20, and the
  probability-weighted mean offset.
- Every number in the brief must be printed by analyze.py into output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-23 23:13 EST, additions after the first complete run (no crash; the verdict was
  already printed: REFUTED). An EXPLORATORY section was appended to analyze.py. The
  preregistered code, rules and verdict are unchanged, and the first run's output is kept as
  `output-first-run.txt` so that can be checked. What was added, and why:
  - E1: the table came out as an exact function of offset (sd 0.00 across rows), so fit a
    closed form to it.
  - E2: criterion (b) missed its bar by 0.002 (0.698 against 0.70), so show how fragile that is:
    the exact tie in the table between k = 0 and k = 2, Spearman over k = 2..20, and the share
    of bootstrap resamples above the bar.
  - E3: the pointer peaks at k = 2 while the table peaks at k = 1, so test whether content
    follows the character match built into the keys (character before the target = current
    character).
  - E4: bootstrap intervals for the two drift readings in S2, because one crossed its rule
    only narrowly.
- 2026-12-23 23:17 EST, second edit to the EXPLORATORY section only: E1 prints the fitted
  constants unrounded, E2 prints the margin on (b), and E3 adds which of several matches wins,
  the share of top targets that are matches by offset, and the copy budget with and without a
  match. The preregistered part is again compared byte for byte with the first run.
- 2026-12-23 23:20 EST, third edit to the EXPLORATORY section only: E3 also prints the match
  advantage and the table's range as factors on a target's weight, so the brief can state them
  in plain terms. crosscheck.py now covers the match results too.
- 2026-12-23 23:22 EST, fourth edit to the EXPLORATORY section only: E3 also prints the match
  advantage by offset, a direct test of the brief's claim that the learned part has no distance
  preference of its own.
