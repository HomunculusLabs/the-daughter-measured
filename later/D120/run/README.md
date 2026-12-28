D120 | CPU, float64. Reproduce from this directory in the lane checkout:

    dispatcher/dpy analyze.py
    dispatcher/dpy checks.py --record
    dispatcher/dpy display.py
    dispatcher/dpy receipts.py

analyze.py writes output.txt anew; checks.py --record appends crosschecks. display.py audits rounded control summaries. receipts.py tests that the brief/index have receipts. No dependency installation. No weights written. A warning that numpy is absent is harmless; these scripts use torch and the standard library only. design.py alone prints the frequency/tag feasibility screen. It prints the CURRENT PREREG digest; the first run predated the documented addition.

Read-only dependencies in the original directory layout: lane tools/common.py; project daughter.py, config and model; D15 sheet.tsv (count+1 and tags); D73 stock holdout and pairs ledger for the anchor; and D73 core.py for its incremental sampler only. The run pins their key data digests. replay.py defines independent fixed-page interventions and validates against native model methods. Literal newline and ASCII space in fresh.txt are encoded as ⏎ and ␠, one poem per line, in seed order. poem.txt is an unrelated stock draw in unmodified formatting, not part of the sample.

matches.tsv: fixed matched vocabulary pairs, zero-based, before page exclusions. controls.tsv gives the row ids of the 24 controls. page_pairs.tsv row k pools fresh poems 2k and 2k+1; vocab_pairs.tsv row k pools the vocabulary dyad k. Both are sums, not means. For each slot group G, divide G.D73.* and G.stock by G.n; G.bal.* and G.nat.* by G.valid; G.twins.* by G.exact. Multiply by 100 for points. G.active counts retained comparisons with a nonzero signed label difference. G.exclusive and G.support divide by G.n; mass divides by all.n. Interior.plus and minus are positive-control variants for the power diagnostic only. stats120.py resamples page-pair rows, or flips vocabulary-pair signs with denominators fixed. It computes mean24, contrasts between cuts and position contrasts at summary time.
