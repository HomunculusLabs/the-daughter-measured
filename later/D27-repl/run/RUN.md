# D27-repl: execution notes

All paths are relative to this run. The stock reader and the four original candidate text files are read-only inputs. No imports from a previous D-number or from the interrupted worker. The shared helper is ../../tools/common.py. All model jobs are CPU PyTorch. The warning about the unavailable optional NumPy bridge is harmless here.

From this run directory, sequentially (reruns replace local generated artifacts):

    dispatcher/dpy replay.py > replay.log 2>&1
    dispatcher/dpy analyze.py anchor > anchor.log 2>&1
    dispatcher/dpy fresh.py > fresh.log 2>&1
    dispatcher/dpy finish.py
    dispatcher/dpy check_receipts.py

finish.py runs analyze.py fresh into results.log, bundle.py primary, supplement.py delete into delete.log and bundle.py delete, sequentially within one slot. The time-conditional joint extension in SUPPLEMENT.md did not qualify for execution; the joint branch of supplement.py is unrun and not evidence. See DEVIATIONS.md for the import-name collision before analysis.

Check the exit status at every step; do not proceed past a failed gate. bundle.py accepts primary for the main experiment only or delete for the main plus the deletion control. No result depends on any previous version of output.txt. SHA-256 values for logs will vary because they include timing. PREREG.md is pinned in support.py; SUPPLEMENT.md is pinned in supplement.py. Assertions are part of the protocol: do not use Python -O.

Data layout: old- and new- prefixes are paired original and fresh experiments. The per-arm .pt files are project-local tensor dictionaries with generated ids (prompt included), plus ON/OFF prefix probabilities for ~ 。 你 愛 newline and space on plain histories; ON files also have copy budget, mass on ~, raw period pointers and late-period vocabulary mass. NEW ON adds delayed cue scores. No trainable parameters saved. The *-by-seed.pt files contain sufficient statistics (rows indexed in ascending seed order) before whole-poem resampling. The analysis uses no saved old-paper statistics. collect.py supplies the prefix, edit and ablation counts; analyze.py handles pairing, bootstrap and gates. rotate.py holds the new alignment control. The log of the registration and model hashes appears in each job's output. check_receipts.py verifies formatting and numeric grep coverage, not an external reviewer verdict.
