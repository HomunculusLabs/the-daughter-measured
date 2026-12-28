# D135-v — filing check

PASS, unchanged. This is a same-model verifier using separate code, not a different-engine replication or a new sample. The worker's PARTIALLY SUPPORTED 1/2 is the scientific result.

## Reproduction

From this directory, in order:

    dispatcher/dpy recompute.py
    dispatcher/dpy analyze.py

The first command rebuilds the trials from D73 and D77, runs the stock model and writes local intermediate score tables and replay.txt. No model parameters are saved. The second command checks the statistics from those tables and writes output.txt, including a line crosswalk for the brief, index and follow-up. Neither imports the worker's code. During verification I fixed a tensor shape error in my own planted-shift assertion and reran the statistics from the same recomputation. No change to the data, tests or decision criteria. PyTorch's optional NumPy warning did not block either calculation.

- Archived banks: exact generation on the first 4/4 seeds in each, plus replay of the seeded draws on stock teacher-forced prefixes, 0 mismatches in 122880 and 163840 draws respectively. No shared seeds or whole poems. The ritual poem matched verbatim.
- Reconstructing the counterbalanced pages and independently scanning the unedited poems reproduced every row key, prefix, label and candidate in fixed.tsv.gz (18112) and natural.tsv.gz (11616), including secondary rows. No evidence of screening on scores or on what the model wrote next.
- I composed the separate query/key bilinear maps, read vocabulary probabilities in a real pointer-off pass, and swapped key subvectors at the selected addresses inside stock forward. Both interventions left the readout states and copied ids in place. Every numeric ledger column matched within floating-point noise; the largest swap discrepancy against the ledger was 1.59872115546e-14. The worker's own cache residual reproduces at 1.50990331e-14. Conditional mass for a shared id, unchanged prefix states under suffix exchange, the order contrast, and the 十年 / 十歲 example all check out.
- The worker's preregistration digest matches the analysis pin and both logged digests. Modification times are consistent with preregistration before scoring, not independent proof of what was read. Sample definitions, exclusions, orientation, resampling units, control strata, thresholds and transfer logic agree with the preregistration. Input hashes, worker files and weights remained stable. The follow-up is a proposed experiment, not an additional finding.

## Attempt to falsify the interpretation

Replication used 2000 cluster draws by contributing poem, not by prompt. It recovered the reported intervals, both 999-shuffle distributions and the planted 0.20-nat sensitivity check. Shuffling measures alignment, not the magnitude contest: reallocating intact score pairs cannot change the overall fraction where one half is larger. The planted shift tests the pipeline, not the power of the entire compound decision. Neither is being treated as independent evidence for a causal connection to vocabulary.

The follower advantage over the cue was 0.36626 [0.32983, 0.39918] on fixed prompts and 0.18659 [0.13608, 0.23728] on unedited prefixes. The cue also aligned in the latter, but did not beat the follower. Restricting that panel to triples not used in fixed prompts still gave 0.35568 vs 0.15081. Alignment is not just agreement with the count bias: the 438 bias-opposed cases reproduced too.

Removing only the explicit position score, a swap reversing a ranking is algebraically equivalent here to that half having the larger absolute contrast. The delayed half cleared the frequency rule only on the fixed panel. In poems, the current half reversed 797 of 1537 rankings, 0.51854 [0.49346, 0.54275]. The interval spans a bare majority in either direction. A bootstrap-SD normal approximation puts the 80% detectable departure from 0.5 at about 0.035795 in poems; it would be wrong to claim equality. Admitting extra follower occurrences raises the observed fraction to 0.53966 but changes the registered population. No such substitution occurred. The brief correctly limits its conclusion to the two eligible slots and does not infer what word will be drawn or that the pointer consults vocabulary probabilities.
