# D177 reproducibility

From this directory invoke each in order, one at a time:

    dispatcher/dpy sample.py
    dispatcher/dpy analyze.py
    dispatcher/dpy stats.py
    dispatcher/dpy precision.py
    dispatcher/dpy receipts.py

To retain original receipts, use a fresh sibling directory with these scripts, registration, precision note and brief/index/follow-up files. The first two stages write logs and gzip data, stats.py creates output.txt with both logs and primary results, and precision.py appends a numerical appendix once. Timestamps, elapsed times and hashes involving them will differ. The CPU Torch installation warns about absent NumPy; this analysis doesn't use it. Paths and pins in sample.py identify the read-only D15 mapping, D15-repl sampler, labels and donor source, D107 archived controls and model code. No new model is saved. The ritual poem is not a study page.

`prefixes.txt.gz` is seed ordered (⏎ marks a literal newline). In `fit.tsv.gz` and `test.tsv.gz`, page index is split-local after filtering. Positions in each prefix are zero-based. Fit includes nonfinal Han only, test has final then penultimate per poem. A and B are donor token IDs. M and X are own- and crossed-family masses. TV is total variation between the two donor predictions. The four flags on test identify E candidates, matched E, E without any P support, and E without a compatible longer-line interior under the stricter D107 key. Training rows have no flags set.

`pairs.tsv.gz` links E/P pages to their test indices, seeds and prediction positions. The A/B columns are the entire shared panel. Mijk and Xijk are means over draws for shape i, rank labels j and score changes k (0 = E, 1 = P); i=j is an unmodified baseline. editMik/editXik use unedited baseline i and change k after exchanging preceding Han; all edit entries zero means ineligible. The H/L analysis reverses page axes, never donor labels. Slots and draws stay grouped under resampling. `precision.py` uses only two off-diagonal cells and the printed estimates; see PRECISION.md for timing and scope.
