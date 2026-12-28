# D134 — Does only the dictionary need finer scales?

Registered 2026-12-27 before any new model measurements. The prior is D86 (20261225-burn-D86; verifier PASS, no replacement brief). That experiment found a large KL saving from an exact dictionary, not from an int8 dictionary with finer scales. This experiment never gives a tested table extra bits per code.

## Question and commitments

Primary: is giving **only** descriptors (D32) the 32-value blocks of G8m enough for mask-aware int8 to pass all six D86 tests at lower payload? Predict yes. I expect T8m to fail just whole-poem KL and G8m to pass all six again on fresh draws. Call rescue SUPPORTED if these anchor decisions hold, D32 is smaller than G8m, and D32 passes all six; REFUTED if those anchors hold and D32 fails a gate or is not smaller. Otherwise UNRESOLVED; always report each format separately. A baseline already meeting all six could show sufficiency but not rescue. A broken integrity check invalidates the affected inference.

Secondary, no substitution for D32:

* Specificity: I predict the same extra scale budget applied to the input or output word vectors instead will still fail path KL, and D32 will have lower KL than each (paired control minus D32 interval strictly positive). Stronger test: even doing every tensor except descriptors in blocks (Rest) still fails KL. If it passes, fine dictionary scales are not necessary even in the tested family. No claim of uniqueness across all quantizers.
* Which rows? I expect the more numerous tag rows to account for more of the saving at the same block width (Tag32 lower KL than Sound32), and still at matched cost (Tag96 lower than Sound32), judged by paired KL difference intervals excluding zero in the predicted direction. Report either reversal or ambiguity. Report the full factorial KL contrast D32 − Tag32 − Sound32 + T8m; no additivity assumption.
* Economies: I expect a single scale per descriptor row (Row) to pass, but one for all tags and another for all sound rows (Split) not to pass. Report the lowest payload passing of the *tested* alternatives, not an optimized minimum. Exact shared-draw replay, change in KL vs T8m, descriptor rounding errors in each region, scale counts and payload gaps are diagnostics. None is a gate. Compare D32 to G8m on paired KL too.

## Formats locked before inspection

Stock = approved checkpoint via common.load(threads=1), float64. For every other arm: first clear strictly future cells of each position matrix in a fresh float32 copy; retain the runtime causal mask. For each group store signed int8 codes round-to-nearest-even(x/scale), clamp to [-127,127]; float32 scale absmax/127, 1 when all zero. Decode to float32 before constructing Daughter and hence both embedding tables. Measure dense payload as actual codes plus all scale bytes, storing one identical bias row once and broadcasting on read. Fixed layouts: no data-dependent selectors, no headers/config, runtime caches, or claim about speed. No weight output, no training.

* T8m: one scale per tensor. G8m: one per consecutive 32 entries in each row of every tensor. These are the D86 anchors. All other arms start at T8m unless specified.
* D32: G8m on descriptors only. I32, O32: G8m on input.word only, output.word only respectively. All three are same-shape tables; each upgrade replaces 1 scale by 1536 (+6140 bytes). Rest = G8m with T8m descriptors.
* Tag32: only descriptor rows 0–95 receive blocks of 32; Sound32: only rows 96–127. Always keep the untouched region exactly at T8m values (retain the original whole-table scale, not a new regional one). Tag96: blocks of 96 values in each tag row only, so the same added 384 scales as Sound32. These controls separate equal block width from equal total bytes, not equal numbers of parameters.
* Row: each descriptor row gets its own scale across its 384 characters. Split: two groups for the entire descriptor tensor, tags and sound separately, replacing its one scale.

## Fresh paired experiment

Bare ~, temperature 0.85, 80 new characters, ＊ (id 1) blocked after mixing. Seeds 134270000 through 134272047, same independent torch double exponential races per seed across all arms (argmax p/E), with a cached CPU reader for free writing. No reuse of D86 poems. All formats get both tests. Use 2048 free pairs per comparison and first 1024 stock poems for law. This is half of D86's n for each: its T8m interval half-widths multiplied by sqrt(2) are still well below the observed gaps to the bars (planning calculation in output); cost matters on the shared box. No adaptive extension. This is designed to distinguish the observed T8m miss from rescue, not to resolve arbitrarily small differences near a margin.

A. For each stock poem use the library forward on all 80 input prefixes, from the starting ~ through the penultimate token. Apply the actual masked temperature sampler in reader precision, then renormalize in double for scoring. Mean step TV (half L1) ≤ 0.010 and mean of per-poem sums of KL(stock || format), in nats, ≤ 0.020. These estimate changes on the stock path and the chain-rule KL, not realized log loss or absolute guarantees.

B. On freely sampled text excluding the prompt, paired format minus stock changes within ±0.015 for distinct adjacent bigram fraction (count/79), ±0.10 for 愛你 occurrences per poem, ±0.20 for new ~ per poem, ±0.015 for pooled fraction of eligible 。 followed by ~ (last character cannot be eligible). No replay or aesthetic gate.

Same D86 decision rule: 2000 paired whole-poem percentile bootstrap resamples per test (torch CPU, seeds 1342701 A, 1342702 B, common resamples across arms within each test, pool numerator and denominator together). Pointwise 95% intervals. Entire interval inside including boundary = PASS, wholly beyond a bar = FAIL, otherwise UNRESOLVED. Any FAIL fails the arm; all PASS required for a pass. Pointwise secondary comparisons are not simultaneous confidence claims. T8m's KL miss is the near-threshold sensitivity control and G8m the known positive; no underpowered claim that a nonsignificant habit change proves equivalence.

## Integrity and receipts

Pin and check PREREG and original weights at start and finish, stock weights against a fresh load, CPU and threads, shape, bias identity, sentinel-only removal no-op on full stock windows, quantization range/error, byte equality and targeted tensors/rows vs anchors. Check decoded anchors against separate per-group calculations. Check finite sampler, support, zero self-distance; compare cached and direct raw log probabilities on first batch for each format (max gap <1e-10 stock or <1e-4 float32), common race choices, and at least 8 stock seeds vs generate(). Check shared-prefix lengths from direct stock-page races against paired writing. If numerical near-ties cause a mismatch, resolve via direct library forward on the affected free histories with the same races, record it, and recheck; do not discard seeds. Save per-poem sufficient statistics for reproducible intervals and an unedited stock ritual poem (seed 20261227). Any deviation gets a dated note here. Only files in this run directory. No web.

## Deviations
