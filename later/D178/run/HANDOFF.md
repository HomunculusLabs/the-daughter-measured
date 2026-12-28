# D178 | Frozen panel, not yet read

No launches in this run. The hard rule in D178.md requires an agent grant. D108.md has a specific reader grant; it is for that task, not this one. The D178 follow-up lacks it. No one should treat the name of a study condition as permission to dispatch agents. An authorized collector is needed. No external credential, APIs or launch script are involved here.

## Files and boundary

- PREREG.md is frozen. manifest.json pins the sampler run, PREREG, prepare.py, order, key, all texts, every prompt and sheet. The analysis prints its own digest. prepare.py is a one-time creator, not a reader runner. For replication, copy the original registration and preparation code into a new sibling run with the same archive inputs; a fresh nonce changes book allocation. To reproduce this allocation use design(key['nonce']) as analyze.py does. Do not regenerate for collection.
- Each sessions/<opaque id>/ currently contains only BRIEF.md and poems.txt. Only that pair of files should be exposed to a given reader. Leave this working directory, file paths that identify conditions, key.json, prior conversations, credentials, other books, reports and other ballots out of scope. The folders are data partitions, not a sandbox. Use actual isolation, not a claim of blindness based on a filename. Readers may recognize styles. One new context per folder and no repeat session, repair, substitution or cue-based exclusions. A is individual display on an unrelated-poems sheet. G/C use identical paired sheets. U uses the unrelated shuffle. All versions grade absolutely; only C asks for a choice. The labels and hypotheses are investigator-only.
- order.txt is the randomized slot order. After separate authorization, collect one isolated same-engine read per slot (the intended D108 comparison engine is Astra) in order. Archive the external launch/return provenance and seal original votes.txt in each folder by hash before opening grades. Do not reuse this run for approvals or scratchwork; retain this ungraded snapshot. Use a separately authorized working copy at the same relative depth for collection and subsequent analysis. D108 source/verification directories must be siblings for the archival controls. No run control is granted by this file.
- For **authorized subsequent analysis only**, the collector supplies receipts.json outside the reader folders, in the working copy root. Required dictionary keys: `manifest` (SHA256 of manifest.json), `authorization` (nonempty reference to the actual approval, no secrets), `slots` (list in order.txt order). Each slot is a dictionary with `folder` (opaque basename), `session_id` (distinct external identifier), `engine`, `isolated` (boolean true after verification), `sha256` (digest of original votes.txt). The intake checks structure, order and hashes; it cannot verify a claim of authorization or isolation. Verify externally before crediting any outcome. No identities of winning poems enter the statistics.

## Run and inspect

From the current run directory, replay the frozen checks and the archive analysis with:

    dispatcher/dpy analyze.py
    dispatcher/dpy checks.py

analyze.py rewrites only the derived output.txt and historical.tsv. It checks the current hashes before parsing. Without ballots it prints BLOCKED and still computes the strictly historical contrasts; no imputation. checks.py is specific to this ungraded snapshot. It independently cross-checks the ledger transitions, exact side test and sheet membership, and checks brief numbers. It deliberately rejects populated reader folders.

If actual authorized results are later collected in a copy, use analyze.py there for the registered fresh contrasts. Require output from every session, including absolute grades, cues and C choice fields. The external receipt requirement guards against mixing trial runs with observations. Whole-session overlap ranges are not reader-population intervals. In particular, even unanimous signs from two G/C session comparisons cannot give a conventional small two-sided swap p-value. Keep any new brief separate from this archived BLOCKED result.
