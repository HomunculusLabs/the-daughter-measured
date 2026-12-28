D156 — run-local reproduction

Use this run directory as cwd. Preserve the prior lane runs and read-only model at their original locations. Never run the historical scripts directly. simulate.py uses pinned data and imports only the interrupted draft's sampling module and fixture definitions; it reads the original emission definitions for a numerical check.

For full regeneration in this supplied run directory (replaces generated simulation tables, log, and poem; requires g++):
dispatcher/dpy simulate.py

Then compute the report, or run this alone to reuse the completed, hash-checked simulation:
dispatcher/dpy analyze.py

Mechanical checks of counts, intervals, file hashes, counterexample, brief/index receipts:
dispatcher/dpy receipts.py

Run serially. No NumPy needed. Keep attempt1.tsv and failure_x.json for the numerical replay and registered.txt for the pre-sensitivity receipt. The original stopped attempt's sources have .txt suffixes and use the old native interface; they are archival only. Do not substitute them for the working files.

worlds.tsv: one row per world/allocation. Join predictions.tsv by (family=source, bin, rep, arm), split=test. Bin is the inclusive lower endpoint in percentage points. 'natural' means unmodified generator output, not real history. The combined private histogram hash is union_hash. The source and training counts in the example are in witness.tsv. The two printed target percentages there are rounded; inspect the integer totals. All original registration decisions precede POST HOC in output.txt.
