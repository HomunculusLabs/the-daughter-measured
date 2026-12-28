# D130 replay

From this directory, in order, for a complete regeneration including formatting (overwrites local receipts):

    dispatcher/dpy analyze.py
    dispatcher/dpy readout.py

The first command writes the registered result to output.txt, plus pages.txt (one stock poem per seed in order; ⏎ means newline, spaces significant), sites.tsv.gz (site-level endpoint probabilities, edited columns labeled by the recipient pronoun, not the donor), directions.tsv (matched random controls) and the separate ritual poem.txt. The second uses only those artifacts and appends a legibility table in percent and percentage points. No new model run or hypothesis. The confidence limits in that table are scaled from the printed six-place limits. Control arms V2/K2 and V6/K6 add the same vector difference at an earlier source, not a second real text swap. Blank late-lag fields are ineligible. Site/poem and weight checks are in output.txt.

Execution notes, 2026-12-27 EST: original registration, first script and early failure retained under initial/ (see PREREG.md). After successful analysis, the first formatting-only script tripped its sum assertion before appending any text: it multiplied the mean over all switch orders by the number of orders a second time. The main analysis does not have this bug; it accumulates sums and divides by the number of orders. Preserved that first formatter under initial/ as well. Remove the extra multiplier in the formatter and check its results against the main log. No change to results or decision criteria.
