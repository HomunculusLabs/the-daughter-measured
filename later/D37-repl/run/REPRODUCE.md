# Reproduce D37-repl

Use this run directory and the campaign CPU wrapper. The default command regenerates the anchor and fresh phases in sequence, overwriting run-local results. `verify.py` checks the existing report and index against those results; it is not a judge of the interpretation.

    dispatcher/dpy analyze.py
    dispatcher/dpy verify.py

Execution here was split for throughput: run `dpy anchor_raw.py` with its stdout saved as `anchor.log`, then `dpy analyze.py --resume-anchor`. The flag only skips recomputing this attempt's stock reference statistics. `--resume-both` is a retabulation option if the same run's data files are already present, not an independent sample. Do not import untrusted cached statistics. The `.pt` files hold run-local probabilities, sums and counts, not model parameters. To recompute from scratch use the commands above without flags. All model changes are transient.

## Evidence trail

- `setup_d37.py`: CPU load, reference interventions, seed streams, counters. `anchor_raw.py`: on the original archives, verify each draw by its stock conditional probability and corresponding seeded exponential race. This works inductively because only preceding tokens enter each prediction. Also test start, middle and end seeds of each arm via stock `generate`.
- `engine.py`: independent fused attention implementation for free generation, page scoring and edited final-slot predictions. `measures.py`: aggregate, bootstrap and check against targets. `contrasts.py`: matched swaps, norm-preserving donor panel and normalization diagnostic. `analyze.py`: driver and verdict logic.
- `*-poems.tsv`: per seed, opportunity counts and sums of 月 probability on fixed intact text, then counts and hits in each free arm. `*_sample` is the generation distribution on intact prefixes, NOT an observed successor. `a0` removes first-layer attention, not its MLP. `*-pairs.tsv` has the eligible targets other than 月 with the cue maximizing their probability. `*-swap-*.tsv`: seed, position (prompt at zero), then per-site 月 probabilities. S = 歲, Y = 年, descriptor origin first, learned vector origin second.
- `fresh-*.txt.gz`: sequences in seed order with prompt included and a within-poem line break written ⏎; preserve spaces at the ends. `donor-sites.tsv` contains raw 月 probabilities with a common set of intact prefixes. `donors.tsv` reports the across-site means and layer-free values on the same substitutions. `noProjection` retains only the learned input vector of 歲. `poem.txt` is ritual only.
- `output.txt`: concatenated execution record including stock calibration, hashes, intervals, gate outcomes and control results. `verify.txt`: consistency checks with separate text/tabulation logic. No results or implementation from the interrupted run used.
