# D189-v — Verification record

PASS for filing without edits. This is a fresh instance of the same model, checking a different worker's study and reusing the study's fixed sample, not another discovery cohort. PASS is for verification. The result on practical erasure remains PARTIAL/UNRESOLVED.

## Reproduction

Run in this directory in order with the campaign wrapper:

    dispatcher/dpy replay.py
    dispatcher/dpy resample.py
    dispatcher/dpy roundoff.py

`output.txt` is the receipt. `replay.json` is my independent set of page and vocabulary sums. The first script starts a new output; the other scripts append. The source directory was only read. The worker's start/end hashes, the live files and their timestamp ordering are consistent with the registration; this isn't an external chronology guarantee. No deviations found. The precision enumeration is explicitly post-run and does not supplant the registered test. My initial crosswalk missed a numeral in the YAML model tag; I added that line to the mapping and reran the checks, without changes to the statistics.

## What I tried to break

- Sample authenticity and matching: native stock forward on the stored prefixes, reproducing each seeded draw, plus direct generation at the endpoints. All 122880 D120 and 245760 D189 draws matched, as did the separate poem. Archived balanced anchors +0.11783 and +0.10292 reproduced at page-pair level. Frozen matches agree with the original table and weight-derived counts, labels, tag differences and ratios. I classified Han by character range, buffered lines until closed, and took cumulative hits on both prefixes, including the boundary of the older block. Neutral matches stayed in the denominator. All 101818 primary slots were covered, but only 7.13932% mean probability among common unseen Han. This is not a broad measure of writing frequency.
- Interventions: used native first-layer cached attention, precomposed value/output maps, subtracted older writes without renormalization and implemented downstream attention with split score products. Independently projected the change in state into descriptor space, and computed the residual from a separate readout missing the final rows. Checked native mixed odds, a zero-query reference, the mass-preserving redistribution and input-sound deletion. The identical-tag component was exactly zero. My largest four-block and subtraction discrepancies were 1.612598943e-14 and 2.392877563e-14, both below 1e-9 on log odds. A separate source-order replay using the worker's forward helper reproduced the two literal roundoff maxima quoted in the brief. Accumulated margin comparisons are in summed reporting units, not per-case log odds.
- Statistics: both archived margins checked cell by cell. All 262 summary rows agreed, with identical ranks and maximum unrounded error 8.54871729e-15. The resampling unit is the disjoint poem pair. Label swaps act across the whole sample per candidate pair, not per encounter. I explicitly enumerated the 1048576 orientations of the informative identical-tag pairs: p=0.052327 on log odds and p=0.052032 balanced. Both missed. Leaving out vocabulary pairs, splitting the seeds, reranking the planted controls and recomputing percentile ratios also matched. The numeric crosswalk in `output.txt` maps 131 brief tokens and 11 index tokens to specific source rows. README, poem, tables, and the single follow-up proposal are consistent with the evidence.

## Decision and limits

On the full matched panel, A and B pass; C does not. Output finals supply 86.48% of the signed contrast, but the remainder intervals reach 23.30% and 23.33%, beyond the +20% ceiling. They also overlap the erasure band, so this does not establish clear non-erasure either. With identical tags B passes, A and C do not; this is a nested check, not independent confirmation. Excluding openers would pass C, but is only a sensitivity check. The residual label test fired 22/500 unplanted and only 120/500 with 1 millinat planted, so a label miss is not evidence of absence. Those are sensitivity checks of the swap statistic, not power for equivalence.

The wording properly distinguishes the output projection from the origin of the signal. Position-only routing retained 64.95% on the full panel, and rerouting the older block at unchanged mass cost +1.14575 millinats. Neither result proves the head itself encodes earlier sounds. The suggested donor test addresses that open distinction. No claim about deliberate rhyme, training history or the full unseen vocabulary is warranted.
