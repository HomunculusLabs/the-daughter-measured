# D37-repl-v | audit design and execution notes

Scope: replication of the replication, not additional seeds or evidence from a different model. Run from this directory only, in order, with the campaign’s dpy wrapper. No sibling programs are invoked. Corpus and model reads are local; the sibling .pt files are hashed, never loaded. The verifier .pt files are disposable CPU sufficient statistics, not weights.

    dispatcher/dpy replay.py | tee stock.log
    dispatcher/dpy audit.py | tee audit.log
    dispatcher/dpy replay.py replay | tee multinomial.log
    dispatcher/dpy receipts.py

- replay.py: the real stock model, flipping the MLP input and attention value matrices instead of their writeouts; all cuts only in memory. Character counts via literal strings. In replay mode use seeded torch.multinomial calls in prefix order (inductively checks the entire sequence, without the study’s race sampler).
- audit.py: independent current-site readout. Tap stock normalized histories at each layer, hide the intact final slot, append one candidate self-score using the previous token’s half-key and the new half-key, mix states before applying the value maps, and compute the target probability by log sums. Check with stock forward via a final-slot embedding override leaving the actual copy IDs untouched. Rebuild the bootstrap, subset assignments, ranks, bare normalization diagnostics and empirical cue pooling rather than importing any statistics. Compare the sibling TSVs after computation. The diagnostic on relabeling each candidate as true is a stress test for easy passes, not a null distribution. It keeps the 歲 learned vector and histories fixed. The per-site sign count clarifies what an average can and cannot say. Neither changes any verdict rule.
- receipts.py: source digests, order of modifications, comparison of submitted code, and line-specific numeric concordance. Worker implementation error maxima are checked against that worker’s transcript and source, not treated as universal constants of floating arithmetic.

## Verifier implementation notes, 2026-12-25 EST

The static concordance initially lacked the D37 identifier reference for a brief line; the run-ID line was added. The first audit run asserted bit equality under a transposed product, which fails at roundoff scale. The verifier now checks exact equality with identical operation order and separately logs the independent transposed products under an absolute tolerance of 1e-14; no change to the preregistered probability tolerance. Another audit run exposed a printed negative zero in the stock-vs-stock control; subtracting before dividing now gives exact zero. All calculations were restarted from the same independently generated verifier caches. No adjustment to the study, data, thresholds, or registered decisions.
