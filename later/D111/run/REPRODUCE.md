# D111 receipts

Run from this directory. No new reads or generation needed for a replay of the measurements:

    dispatcher/dpy analyze.py
    python3 verify.py --report

The first command rebuilds the views and key and checks the seals against the actual folders before computing the statistics. It requires the read-only D34 sheet and D34 reread verifier's candidate ledger under the adjacent original runs and checks the live weights hash. It reproduces the original output byte for byte before appending the documented stress check (if the combined output is already present, it checks for equality). The second command independently joins rendered pairs by their texts, verifies all answer fields and selected contrasts, and checks report-number coverage. These are mechanical checks, not an independent scientific review.

Provenance, not commands to rerun here: plan.py (historical sizing); PREREG.md; dpy generate.py (stock and in-memory CUT, candidate ledger and generation.lock); python3 readers.py grade; python3 readers.py identify; dpy analyze.py. No regrading, rerolling or new sessions on replay. readers.py is a subprocess and file controller, not a local model job. In the subfolders g = graders and i = identification; a/b see complementary formats of one cohort, c/d the other. The lock chain binds the relevant BRIEFs, sheets and raw answers. The end markers record when the controller had waited for exit, so concurrent-time checks are conservative. See NOTES.md for the registered vs diagnostic output boundary.
