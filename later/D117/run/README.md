D117 local run map

The human-readable result is brief.md. The calculation log is output.txt. No reader launches are necessary to reproduce the analysis. Do not rerun dispatch in this directory.

From the original run directory, with the original D68 data directories and weights still mounted:

    dispatcher/dpy power.py
    dispatcher/dpy analyze.py

power.py regenerates the prospective Monte Carlo calculation and requires identical POWER.txt when present. analyze.py replays the sample draw and assignment, checks original source and reader inputs and locks, rejoins all responses and regenerates the descriptive statistics and exact tests. It verifies identical output.txt and ledger.tsv if they exist. No NumPy dependency. The analysis relies on the original file timestamps when checking the sequencing of the two grading tasks. Copying the directory without preserving timestamps can invalidate that check. anchor.json records the separate direct model spot checks; anchor.py is a one-time provenance generator, not needed for analysis replay.

Chronology and scope

    PREREG.md and power.py, then POWER.txt and the dated minimum; no outcome data needed.
    dpy prepare.py: sample/assignment seed, private join and all display orders in key.json, initial packets in randomly named r* directories, deferred second packets in waiting/, file commitments in draw.json. All paths are relative to this run unless specified.
    bash readers.sh grade: six isolated grade-only launches in three pairs, never more than two live one-shots. Each initial folder holds BRIEF.md and poems.txt only. Upon a marks.txt close or atomic move, an event watcher hashes it before releasing the complete auxiliary packet as NEXT.md. The reader then submits extra.txt. Per-launch times and hash files live in logs/. Reader output is observational; the SHA256 records and file clocks are local integrity checks, not independent notarization or proof of cognitive blindness. Folder separation, prompts and file-only tools are procedural isolation, not an OS sandbox. --ignore-user-config does not warrant that all profile context is absent.
    dpy anchor.py: read-only direct generation anchors and a separate stock poem; no reader judgments accessed.
    dpy prepare.py lock: after grading, verify submission hashes, book bytes and release order, write locked.json; only then create the separate classifier packets and guess.order.
    bash readers.sh guess: two new one-shots classify the original panel only. No submitted grade is revised or reused as a guess.
    dpy analyze.py: serialize ledger.tsv and output.txt. ledger.tsv contains the raw responses with their local order, session slot, joins and witness flags; the key gives the text. Blocks are zero-based construction IDs. A = primary, B = supplementary grades; G = classifier on A. On B 'true' means the actual proposed list, while R/V/L identify the three decoys matched to the first-panel groups; see key.json lists/matches and output.txt. S and F mean stock and fork, not strong and faulty. All files needed for analysis are local or original read-only inputs. The live campaign launcher is dispatcher/dpy; dpy above is shorthand only.
