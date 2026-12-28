# D39-repl local receipts

From this run directory, under the campaign CPU wrapper (one job at a time):

    dispatcher/dpy analyze.py
    dispatcher/dpy verify.py

Rerunning `analyze.py` regenerates output.txt, progress.log, the local poem, corpora and per-poem/step files. Original input corpus names and the published log are read-only checks; neither the model writer nor scorer takes archived text as a prompt. `format_probe.py` was a pre-run reader of the original archive framing only. See PREREG.md and deviations.md. No previously cut run file or D39 Python file is needed.

Each .txt.gz corpus holds one poem per line, initial prompt included. ⏎ denotes an embedded newline; spaces are literal. `anchor` means same seeds as original; `fresh` and `cold` are paired by seed. `noC` means zero bias before generation. `*-steps.pt` files are newly generated diagnostics, NOT model weights: prompts and draws in `tokens`, realized winner codes D/C/S/nobody/tie = 0/1/2/3/4 in `labels`, three raw log-probability drops in `hurt_DCS`, and group-averaging drops in `avg_cost`. Load these local diagnostics with `torch.load(..., weights_only=True)`.

`*-poems.tsv`: one row per seed. Columns are sums or counts, not means. For each group its unqualified name counts matching targets; `_S` and `_D` count the subset won by self or dictionary. `love` is 愛 OR 你; `aini` counts the adjacent pair. `E85` and `E50` sum the predicted dictionary-winning probability over the realized history, not the empirical count. `shift` columns refer to cyclically mismatched targets within generation blocks; `shift_same` counts coincidental identity. Uncertainty resamples poems except for the mismatch control where the whole rotation block is the unit. `choice` in output.txt is sampling reweighting on the warm histories; `history` replaces them with cold histories at that colder setting. All changes use cold minus warm.

`verify.py` mechanically checks saved statistics, selected new seeds and all-candidate calculations against the stock API, and numerical receipts in the brief and index line. Not an external review.
