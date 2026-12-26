# D73 independent filing audit — 2026-12-25

Scope: verify the original brief and proposed index, not reselect a name. No worker code imported or executed. D73-v uses the lane's native CPU loader and an in-memory copy with the head's V zeroed. Check the site and cluster logs in output.txt for numeric receipts and the original line map. No change to the original run.

## Registration and interpretation

The first PREREG digest recovers from the exact prefix before the dated addition with its original newline. The addition records the exact discovery log-prefix digest; the next phase starts under the expanded digest. The discovery and pilot sources read only discovery text, the pre- and post-boundary seeds do not overlap, the holdout corpus mtime follows the addition, and the final hash remains in the local check. This is internally consistent staging, not independent timestamp authentication. The post-hoc first-site check is explicitly labeled, reuses the same pages and is not a gate. The initial prediction is still reported as refuted. The later name is a conjunction of discovery-selected tests, not a prior claim about language.

The relay fails on both attention and output. Geography alone already yields considerable older-source mass; the result is not evidence of a learned long-distance preference relative to position bias. The older-write deletion and lag-only weighting tests measure how costly those replacements are, not additive or exclusive responsibilities. A matched-magnitude transplant preserves the recipient's weights over source slots and changes the directions of the old writes. It need not isolate a unique feature or reproduce an on-distribution donor context. The brief avoids both claims.

Pair conditioning is on the same support for the two pages. The numerator uses a signed own-only minus other-only mask; exchanging pages negates it. A common additive change in the conditional distribution cancels exactly when the directions are averaged. The mixed and vocabulary-only conditionals must agree here: pointer mass can only be assigned to types already present. Both checks concern a weighted aggregate, not evidence that every unseen word improves. The block shuffle can itself be positive. Its size and the *paired difference* from the real tags, not just a positive lower bound on real tags, matter. The primary effects exceed the registered size bars by several cluster standard errors; positive conditional significance alone would have been too weak. No post-hoc null used as a new gate.

The closing example uses the key of the preceding slot, whose first half is from 愛, and the value of 你 at that slot. The key change is pre-softmax; the lag drops remove summands without renormalization. The displayed all-stop design, first eligible stop diagnostic, nonrandom X contexts, and distinction between raw probabilities and free generation are all material and correctly qualified. The D34 reference is to shared head involvement; it is not a numerical replication of D34's separate pointer-off replacement experiment. The sound result is not a rhyme test. No causal inference about training or human verse follows.

## Exception found — 2026-12-25

D73 PREREG requires resampling independent pairs for all paired-page endpoints. The worker stores swap.TV12 in the poem ledger (evidence.py, the swap TV accumulator), not its pair ledger. Its two directions share pages, so the poem-level interval in output.txt is too narrow. The independently recomputed paired interval appears explicitly in inference.log and output.txt. This is an auxiliary total-variation diagnostic, absent from the brief and index, not the full.swap tag score. The full.swap and advantage.swap effects and all reported uncertainty for them use disjoint pairs correctly. The correction does not change any reported number, registered decision, or wording. Preserve the caveat if the separate diagnostic is ever cited.

## Verification coverage

The native sampler and atlas checks and the full-ledger inference check completed. The first independent fixed-page run reached all held-out batches and then stopped at a strict ledger comparison: all requested per-poem measures matched, but two other winner-agreement diagnostics did not (first-attempt.log). See RERUN.md. Neither is the quoted position-only comparison. To test the floating-point tie hypothesis, the expanded run compares direct batched QK against a whole-vocabulary lookup, checking the attention difference and the margin between the two winning probabilities. In completed blocks both differences are numerically negligible even where an argmax changes. All interventions still use the direct calculation. The lookup check reproduces noPos.winmatch in completed blocks but does not completely reconcile noCurr.winmatch. An attention tie is plausible, not a proven explanation of every discrepancy. The strict comparison remains failed; do not reuse the exact winner counts for those ancillary ablations as independently verified. This is not a discrepancy in the reported position-only winner agreement, attention masses, or causal effects. The rerun logs cumulative comparisons separately for poems, pairs and local checks; coverage stops at the last completed block in output.txt with discrepancies explicitly listed. All intervals in the brief were checked over their full original cluster ledgers regardless of the extent of this second pass. The first-site control is distinct from the optional extra all-site diagnostic in spot.py.

The rerun reached every poem, pair and local ledger row. The strict assertion prevented subsequent printing of the independent direct projection and optional permutation summary: use the original log and source, not a claimed fresh numerical replication, for that projection. The extra all-site stress check was time-limited; no conclusion relies on it.

## Reproduce

From this directory, in sequence:

    dispatcher/dpy anchors.py
    dispatcher/dpy finish.py
    node halves.js
    node collate.js
    node filing.js

The strict all-diagnostics checks (replay.py and snapshot.js) retain their failure on noCurr.winmatch. `node collate.js final` requires a clean strict rerun; it is not the command to preserve a failed diagnostic. filing.js checks only the filing record and disclosure, not scientific correctness.

replay.py also invokes inference.py sequentially in the same slot. anchors.py checks the whole ordered-pair atlas and every sampled token by causal full-prefix evaluation with exact, separate RNGs; direct generate calls provide independent spot checks. replay.py compares the stock reader and native V-zero intervention with a separately implemented residual replay using separate vocabulary and pointer partition functions. Candidate tags are precomputed as a token adjacency relation, not accumulated by descriptor row as in D73. The cue is removed by reweighting attention probabilities. inference.py independently aggregates the cluster ledgers and compares each cited quantity, including signs and display precision. spot.py is a further diagnostic using the native downstream layers, not a new holdout. Logs distinguish source excerpts from verifier calculations.
