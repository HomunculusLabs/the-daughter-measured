# D35-reread-v | 2026-12-25

Independent verifier. The task-specific deliverable is VERDICT.json, not a new reader brief. All verifier code runs inside this directory, with the source runs as read-only siblings. Reproduce sequentially:

    dispatcher/dpy upstream.py
    dispatcher/dpy analyze.py

upstream.py independently extracts candidates from archived poems, recomputes confidence using stock forward, reselects by the documented rules, checks every ranked slot and D35 shuffle, and verifies the first and last archived seeds per input batch against the matching sampler setting (in-memory pointer masking on the off side). BOOK is checked against the fresh book printed by D11, not regenerated. This optional provenance check is separate from the actual card, a read of old stimuli. upstream.txt is included in output.txt.

sources.py reconstructs the old call and arm database from D35's ratings, sheets and ALL PICKS, checks commitments, replays both shuffles, aligns the new raw call files, then cross-checks the key/TSVs and both shortlists. Neither the key's allocation labels nor the accompanying TSVs are inputs to the estimates. The saved seed from the key is used to replay the permutation. No source-run code is imported. The documented prefix edit is consistent with file times and exact resulting alignment; neither prior contents nor the absence of early private access can be proven from those receipts.

metrics.py checks agreement, fixed-margin guessing, exact and simulated nulls, and a sensitivity for the guessing test assuming independent equal accuracy in each class. armstats.py checks the registered bootstrap from the same random stream via resampled frequency matrices, also computing the conditional tails via deterministic probability propagation. ‘Exact’ in the arm sensitivities refers to evaluating the discrete resampling law rather than drawing a finite sample from it, using floating point. The cancellation check holds identical target/text slots fixed and resamples only the rest within arm and theme. It is conditional on the realized overlap, not a preferred replacement for the registered endpoint and not a model of the selection process. Illustrative detectable differences use a fixed conditional standard error, not an estimate of pool-to-pool or reader-to-reader variance.

Execution note (2026-12-25): the first verifier runs finished the numerical replay and stopped in my reference-locator pass, which initially omitted the EIM-1 frontmatter digit and some D35 identifiers. Added the corresponding header/source lines to the map and reran. No changed data, tests, numerical tolerances or upstream files.

## Fresh invocation, 2026-12-25

This run directory was already populated at dispatch. A second verification was preregistered before the fresh inspection of results, without relying on the prior verifier’s verdict. The fresh procedure supersedes the two-command sequence above. From this directory run, in order:

    dispatcher/dpy upstream.py
    dispatcher/dpy fresh_audit.py
    dispatcher/dpy consolidate.py

The first is a replay of the existing verifier's stimulus provenance check. The second is an independent implementation, using the original D35 raw marks, selections and sheets, the reread's locked call blocks and saved permutation seed. It reconstructs the complete assignments and both deliveries, checks the exposed sheet, lock chain and chronology, calculates the agreement and slot results and checks them against the worker's report. The finite bootstrap is replayed at the registered order statistics; the separate conditional check now uses integer probability weights on a common count lattice. It also tests the guess procedure’s sensitivity to modest above-chance accuracy and the dependence of the size result on identical choices. No new judgement or yield experiment. All dpy jobs completed despite the existing NumPy warning; no dependency changes.

The last command also re-executes the earlier verifier's analysis in memory and requires identical results after allowing only for the appended verifier protocol note's effect on its digest. It preserves the original output as the leading block of output.txt, archives the previous decision as prior-verdict.txt, and appends the fresh receipts including the current protocol hash. The verified research brief, key, ratings and output stay in the sibling directory, unchanged. The decision to file is distinct from the study's PARTIAL outcome.
