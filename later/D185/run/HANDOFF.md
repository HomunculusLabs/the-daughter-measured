# D185 | Material and replay notes | 2026-12-27 EST

## Current status

The registered structural analysis and archived diagnostics are complete. D185 has the no-more-agents rule but not the reader-session grant on D112. No readers started. No credential access, parent-session grades, designed examples, new reader weights or network calls. No choice/role/readability triple exists for the fresh sample. A ballot can be collected only by an authorized separate run. Do not regard the missing returns as a vote for None. The earlier isolated sessions on D112 are calibration data only.

## File map and replay

Run from this directory. The commands used, in order:

    dispatcher/dpy preflight.py
    dispatcher/dpy analyze.py
    dispatcher/dpy checks.py

The first script reads stock weights once on CPU with threads=1. Torch warned that optional NumPy is unavailable; no NumPy is required. The saved seed checks and batched versus individual confidence checks passed. Rerunning on the original tree with no new ballots compares the frozen results instead of replacing them. Scripts suppress imported-module bytecode writes. Keep the existing directory layout for relative paths. `sha256sum --quiet -c frozen.sha256` checks preflight materials.

* `design.py` contains the common definitions. `preflight.txt` is the pre-reading receipt. `candidates.tsv` includes every unique qualified wording before poem/clause thinning. Offsets in that file and `panel.json` are start-inclusive, end-exclusive Python offsets into the JSON-decoded poem including the leading tilde. B is both bare; E is both suffixed. Control suffix is marked `-`. State `alone` means no partner after thinning; `kept` means a structural partner exists, not that the word roles reverse. The three uses per clause limit includes the controls. `edges.tsv` lists possible unordered partnerships by panel ID, not chosen matches. `frequencies.json` is the combined pre-exclusion occurrence count, not the inferred training count.
* `capacity.py` counts disjoint pairs. `capacity.json` contains maximum matchings as feasibility witnesses and barrier sets as upper-bound certificates for each exact bin and cue condition. Even a line carrying clues for both directions is one vertex. Removing a set of vertices can account for at most that many matched edges; every remaining component contributes at most half its size, rounded down. `checks.py` confirms these bounds without calling the solver, rebuilds the edges by all-pairs comparison and re-parses saved poems by Han runs. `checks.txt` is a mechanical check, not an independent reviewer. Its post hoc intersection of the two preflight diagnostics is descriptive; it is not a new filter. No registered conditions changed.
* `old-occurrences.tsv` is derived only from the D112 raw archived ballots. `ballots.py` checks menus, alignment, task coverage and return formats, joins by text and implements the prospective scoring. `output.txt` contains the receipt for the present run. `poem.txt` is only the separate lane ritual.

## If a later dispatcher grants collection

Use a private copy of the frozen material in that dispatcher's own run directory with the same relative layout. Keep the key, receipts, script files and previous results out of all reader views. Only the contents of each corresponding folder go to its reader. Use three genuinely fresh, isolated contexts with no shared messages, tools limited to reading the assigned files and writing the raw ballots, no access to any parent path. No relabeling, inference from response distributions, cross-reader discussion or order changes. Each folder contains only its own instruction and pages. The complete task is in `BRIEF.md` there:

* `sessions/mint` classifies all listed uses in order, including distractors.
* `sessions/elm` gets the randomized game menu only.
* `sessions/pine` rates readability only.

Archive the original returned files next to the respective pages in the private copy. Keep session provenance outside reader views. No worker here is instructed to start a session. On that separate authorized copy with complete returns, use the same dpy prefix with `analyze.py --seal`, then `analyze.py --score`. The first checks every return before locking raw files in `fresh.lock`; the second checks the lock, joins by exact displayed wording, and emits `fresh-output.txt`, `fresh-items.json` and `fresh-matches.tsv` separately from the original. Missing, malformed or altered returns must halt scoring. Do not run no-argument `analyze.py` or `checks.py` on a copy containing responses: they assert the original no-answers state. The prospective paths are not reported as tested on new ballots. The raw-file parser and matching routine were exercised against D112. The established ballot procedure would sample individual same-engine sessions, not human preferences.
