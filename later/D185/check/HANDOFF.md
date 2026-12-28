# D185 | Corrected handoff | 2026-12-27

Status: BLOCKED for fresh judgments. No D185 role, decoration or readability votes exist. No new reader launch is authorized by this document. D112's earlier one-shot authorization did not apply to D185 or to this verification. Do not score missing pages as abstentions or infer roles from a suffix or cue. No designed examples are in the panel.

## What is frozen

The original D185 run is unchanged. The `intake/` directory next to this handoff contains a deployment copy for a separately authorized run. The original D185 PREREG, `design.py`, `preflight.py`, `preflight.txt`, the frozen manifest and every file it covers (including the poem, prompts and all three page sets) are unchanged. `capacity.py` is unchanged. The two corrected files are `analyze.py` and `ballots.py`. The first now requests format-only validation and checks for raw changes before sealing. The second no longer builds a cross-task response table or calculates a winner during that validation. `--score` verifies the raw manifest before joining and checks it again after joining. The original `--seal` routine joined before writing the lock, but there were no fresh returns and it was never needed for the reported preflight. This correction changes no cutoff, stimulus, selection, schedule or score.

`candidates.tsv` lists the unique eligible text before thinning. Start is inclusive and end exclusive in the decoded saved poem including its initial `~`. `B` is both bare; `E` is both with 兒. Controls carry `-` for suffix. `seed` and `clause` mean dropped in the registered order; `alone` has no remaining eligible partner; `kept` means it has a partner structurally, not that a role reversal has been observed. `panel.json` maps retained inscriptions and controls to their sources. `edges.tsv` gives all admissible pairings, not disjoint matches. `frequencies.json` contains counts before selection over the two saved corpora, not training counts. `capacity.json` records witnesses and upper-bound certificates per cell; `old-occurrences.tsv` comes solely from D112's locked ballots. The local word-list checks are scenarios, not judgments. `poem.txt` is outside the experiment.

## Verification and reproduction

From the verifier run directory the commands are:

    dispatcher/dpy recount.py
    dispatcher/dpy audit.py
    dispatcher/dpy test_intake.py

The verifier's `output.txt` is the combined receipt. `test_intake.py` resolves the archived D112 paths from the nested copy, replays the no-answer analysis and compares its receipt with the original after accounting for the changed code digests. It uses genuine D112 returns for the validation-only parser check. It does not supply answers to D185. No claim of a complete live D185 scoring test is intended. The corrected intake receipt is separate from the verifier's receipt. Do not run the original delivery script or copy the old output over the corrected receipt.

## Only if a future dispatcher explicitly grants collection

Copy the contents of `intake/` into the root of the new private run alongside the other lane runs, not into another nested subfolder and not into the original run. Keep the old directory layout for D112, its verifier, and all read-only inputs. Check `sha256sum --quiet -c frozen.sha256` there before use. Keep parent files, previous results, and session provenance out of the reader views. Present only the contents of each assigned folder to a fresh isolated reader on the same engine as the others. Restrict access to the assigned instructions, input pages and the reader's own return files. Do not change order, let readers confer, substitute a parent reader, change coverage rules, or add examples. Session records stay outside those folders.

- `sessions/mint`: classify all listed occurrences in order, including distractors.
- `sessions/elm`: choose one decoration or None from the per-row menu.
- `sessions/pine`: rate readability only.

Archive each original return next to its page in that private copy. With complete returns only, use the campaign's assigned dpy wrapper from that new run root for `analyze.py --seal`, then `analyze.py --score`. Do not use optimized Python with assertions disabled. Validation must finish and `fresh.lock` must exist before any cross-task join. Halt on a missing, malformed or changed return; never replace the lock to get past a mismatch. Scoring writes `fresh-output.txt`, `fresh-items.json` and `fresh-matches.tsv`. The no-argument analysis is solely for the no-returns state. Menu controls measure basic use of the choices and willingness to abstain, not detection of meaning. Only the registered pooled comparison could give a primary verdict, conditional on coverage and controls, for those particular sessions rather than human players.
