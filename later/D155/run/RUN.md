# D155 run notes — 2026-12-27 EST

Use the following commands from this run directory in order. The helpers have no NumPy dependency; torch reports a harmless missing-NumPy startup warning in this venv. Output is appended, so reproduce in a clean run-local copy (same depth, same sibling paths). The only old data needed are the cut1 output and fresh-on.pt. No old code is imported. The scripts save a regenerable tensor ledger (draws.pt, ids and measurements, no weights), per_seed.tsv (one row per writer and poem; numerator sums for ratios), and the separate stock ritual poem.

    dispatcher/dpy anchor.py
    dispatcher/dpy generate.py
    dispatcher/dpy analyze.py
    dispatcher/dpy layout.py

PREREG.md was locked before opening cut1 results or generating. The brief/index/queue and card were known. After the prior check and before generating, ADDENDUM.md specified descriptive first-break and layout accounting. No change in sample, design or decision rules. A pre-run inline arithmetic command was blocked by CLI policy; the prospective power formula is computed inside analyze.py instead. No model job was run inline.

## Post hoc, after seeing primary results

12:49 EST. The very frequent 。。 under P and D could be inflating their late-full-stop count without giving them any more real clauses. Add a diagnostic on the frozen ids only (layout.py). Keep the depth clock unchanged; tally late 。 immediately following 。, and separately count a late 。 only when there is a Han ideograph since the most recent 。 or ~. Compare against the preregistered raw exposure. Do not swap in this outcome as the primary test. Also split first-stanza exits away from 。 by whether the preceding sign was Han, to distinguish a different punctuation choice from a mark arriving right after a word. Check basic survival/exposure/run counts directly from strings against the vectorized ledger. No new sampling.
