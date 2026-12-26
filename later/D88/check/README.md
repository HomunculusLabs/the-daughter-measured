# D88-v — independent verification

VERDICT.json is the filing decision; output.txt contains the independent calculations and the numeric-claim ledger. D88 is a PASS for filing, not a claim that all scientific predictions succeeded. B failed under the published rule.

Replay in this directory, sequentially:

    dispatcher/dpy replay.py
    dispatcher/dpy audit.py

## What was tested

Neither program imports or executes the producer's scripts. The inputs to the computation are the stock model, proposed text trajectories and generated uniform tapes reconstructed from the prescribed seeds. replay.py derives the window schedule from stock _push and re-encodes each window. Causal masking makes the log probabilities for each position independent of the proposed suffix. A path is the actual decoder trajectory by induction if every chosen token is the masked argmax or contains its prescribed uniform in its own independently normalized probability interval. Identical conditioning blocks are forwarded together, but every draw is checked, not just those the producer considered cache misses. Selected free-running single-prefix checks cover the slide, a special token, the atypical weak refrain and the delayed break. scored.jsonl is the stock-scored transition graph. The incremental implementation's reported 1.2e-14 is its logged gate (checked against its code and log), not a new error estimate from this stock-only replay.

The graph audit removes all vertices with no remaining predecessor. The residual components are the exact cycles of the slide map, and reversing the removal order gives entry, distance and eventual orbit for every removed vertex. Concatenating the first 64 tokens of consecutive recurrent pages tiles the infinite text; direct divisor testing and token-ID rotations give its primitive refrain. Reconstructing the full paths through repeated returns independently tests onset, examples and every opening's destination. The worker's TSVs are compared only after this reconstruction. The final numeric occurrence ledger includes identifiers and points to the actual D88 output lines; it supplements the substantive comparisons above it.

## Registration and adversarial checks

The registration digest matches the one logged before computation; observed ordering is consistent with registration first, not an external proof of chronology. The declared raw-opening population, marked contrast, mask, phase, censoring cap, inverse-CDF sampling, survivor products and joint pass criteria are implemented as specified. The report uses the point-estimate rules, not the later exploratory diagnostics, to adjudicate A–D. The producer documented its table-checker join repair and marked post hoc examples separately.

A, B and D describe the complete finite raw population at fixed weights. C has Monte Carlo error. The preregistered empirical label null holds both frequency distributions fixed. The audit additionally shuffled at opener level, keeping each opener’s replicate bundle intact; 0 of 500 shuffles cleared C. Treating the uniform tapes as independent, the simultaneous one-sided 95% lower bounds from bounded independent draws are 75.58% for retention and 58.99 pp for lift. The latter uses the per-draw value: own-target indicator minus the fraction of all openers whose greedy target equals that draw's destination. Both limits clear the registered bars. The warm contrast fails C as well; it is not a precise estimate for any particular opener. These extra checks do not alter the original rules.

A verbatim match necessarily keeps the destination; the informative comparison is retention against the label null, not a separate significance claim about the gap to verbatim. The briefing distinguishes occupancy from retention after cooling, conditional path matching from escape, and the marked contrast from any mechanistic conclusion. No correction required.

## Execution notes

Initial replay import failed before model load because NumPy is absent; used torch instead, as recorded in PREREG.md. The first audit passed the substantive checks but its numeric ledger lacked the frontmatter identifier; added that mapping. A foreground retry timed out before updating output.txt; the background retry completed. No source artifacts or weights were changed.