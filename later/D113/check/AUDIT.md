# D113-v — verification record

FIX for the power simulation, not for the model result. The original report accurately quoted its log. But the registered one-sided boundary is inclusive: a simulated tail of exactly 1/40 must pass. The floating comparison rejected some such panels. The appendix of brief.md enumerates the corrections. The originally proposed bare-only enrichment was explicitly contradicted in the original report; that remains so. The mechanistic vote is separate. No evidence of outcome-dependent panel selection or a moved decision bar.

The study's observed matched probabilities are exact to printed precision. The primary panel avoids self-repeats and reused alternative targets and uses one non-self transition per cue. Nonrandom selection of high-probability transitions matters; the alternatives do not match their intact conditional probability. No general compound effect, equivalence under a stricter margin, or joint interval coverage follows. The original brief already flags the principal limitations. The optional followup asks a new, feasible question about alternative decompositions, not a claim of measured performance.

## Reproduction

Run with the assigned campaign dpy from this directory, in order:

1. replay.py: stock conditional replay with seeded multinomial draws and independent full-page, single-site interventions. Stock supplies intact histories. Changed queries see the unchanged earlier keys and values; diagonal corrections change only the current key's non-delayed part and its value. The vocabulary and pointer branches use a separate log-partition mixture. Literal patched stock prefix checks include the first and last positions. independent.pt contains only aggregates and indexing metadata, not weights.
2. gates.py: bounded rerun of the source sampler and numerical gates only, to check the precise floating-point errors quoted by the study. Not used to generate independent estimates.
3. audit.py (imports match.py): reconstruct all matched sets, compare every saved trace cell and poem summary with the independent replay, resample paired poems, and count exact label assignments. Recreate the simulation draws and verify disputed boundaries also by explicit enumeration. output.txt includes numeric receipt crosswalks for the original documents and the recalculated results.
4. correct_power.py: capture the original implementation's actual Monte Carlo inputs and floating tails, apply exact integer decisions to those inputs, and export corrected_power.tsv and corrected_output.txt. The latter is a labeled amended view, not a new source log. The original model pages, ritual poem, TSVs, compressed per-poem sums and followups.json were checked and require no amendments. Use these from the original D113 run; do not count copied poems as a new sample.
5. check_delivery.py: verify the brief/index receipts, correction artifacts, source hashes, and verdict if present.

The checker is a fresh worker using the same model family, not a separate engine. All files here are local to this run; no filing or edits in the study directory.
