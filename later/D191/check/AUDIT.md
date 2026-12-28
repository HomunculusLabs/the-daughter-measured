# D191-v — PASS, file the original unchanged

Same-model verification, separate implementation. This checks the same data and weights, not a new independent population of poems.

## Attempt to falsify the result

I rebuilt both D122 layouts from the lexical source and independently split and matched the D53 archive. The selected 256 quartets, ordering, seeds, text and blank probe fields agree. I replayed all 1024 original prefixes from the stock next-draw probabilities and each seed (14524 draws), and regenerated both complete illustration poems as well as the ritual poem. No filtering on the continuation was needed.

Rather than repeating the worker's attention reconstruction, I observed stock forward just before the last feed-forward block. The difference with L1H1's output projection disabled in a separate instance yields its write. I built both donor versions of the later slot's full key, preserving its current half, and scored both places under each query. The unchanged first slot and invariance to the unseen follower are consequences of the intervention and masking. The *sign* under an agreeing or pre-marker query is not. Copy-cache odds, raw scores recovered using the vocabulary normalizer, the two-background decomposition, sham patches and stock/head-off log probabilities agreed to numerical precision.

All 276480 recorded numerical cells across 1536 rows matched within table rounding and floating-point precision. The line-by-line receipt ledger in output.txt covers the brief, index and followups. In a separate source-order check, I reproduced the reported sham maximum 2.0503e-16 and worst check error 1.1546e-14. The model and worker files were unchanged.

## Decision and limits

- The D122 anchors reproduced. The registered short and matched panels passed all votes. Frozen-query means were -0.15616 and -0.14863 nats overall. Even with both breaks newlines the matched mean was -0.09478 [-0.09938, -0.09010]; using the pre-marker reader gave -0.19323. This rules out a requirement for conflicting examples on this path. It does not say every page loses or that the generated character changes. In the illustrative NN flip, either place supplies the same character.
- Precision is adequate for the main vote: paired SE 0.00543 and 0.00260, with frames or quartets as units, not crossed histories. On original NT pages, a direct -1 nat penalty could flip 105/256 from the T-write baseline; the isolated write flipped 55/256 that way. Both random direction controls and length checks reproduced. Direction failed the unscored long-gap check, as disclosed.
- The matched non-stop test correctly compares the *same* first 64 quartets on both sides. The stop-minus-probe interval excludes zero, but 2.02336 [1.88702, 2.18967] clears the factor of 2 only as a point estimate. The registered test requires the ratio of magnitudes of means, not a lower confidence bound on the ratio. The brief states this limitation and the native 我 counterexample; it does not establish exclusive punctuation selectivity.
- The dated shape repair and exploratory appendix do not change scoring. The recorded hashes and file sequence are consistent with preregistration; they cannot independently prove what the worker saw before the repair. For the unpatched descriptive comparison, the original reports native shares and frozen-vs-native score and gap contrasts. I also tabulated the corresponding frozen-query share levels explicitly in output.txt. This adds context, not a vote or correction.

## Receipts

Use the campaign dpy from this directory with analyze.py, then receipts.py, then context.py. The first script is independent of D191 executable code. Only the separate roundoff check in receipts.py runs the original numerical check methods; it never calls the worker's entry point or writers.
