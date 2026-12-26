# D73 run guide

The card's run directory is the working directory. Every model job runs in the shared CPU wrapper. In a fresh copy of this directory reproduce in order:

    dispatcher/dpy analyze.py discovery
    dispatcher/dpy explore.py
    dispatcher/dpy pilot.py
    dispatcher/dpy analyze.py sample
    dispatcher/dpy analyze.py confirm
    dispatcher/dpy postrun.py
    node audit.js
    node digest.js
    dispatcher/dpy local_check.py

`local_check.py` is the separate, post-hoc specificity control in LOCAL-CHECK.md. It reuses the same held-out pages and appends its own results; `local.tsv` has one row per eligible poem, in original order. It does not change the frozen hypothesis tests.

`audit.js` independently aggregates selected ledger columns and checks printed numbers. `digest.js` appends the rounded display ledger to output.txt. The percentage scale on its right is mechanically times 100; interpret fractions as percentages, differences in probabilities as percentage points, and use the left column for non-probability quantities.

`postrun.py` runs `analyze.py free` and `verify.py` in sequence in one slot and copies verification to the output. Its `verify-only` option skips generation. `node check_numbers.js` checks the brief and index number strings and required formatting after writing them.

`discovery` starts a new output.txt. Other analyze.py stages append. `sample` is separate from `confirm` to keep the held-out stock sequences and sampler checks even in the event of a later computation error. `explore.py` and `pilot.py` are discovery-only screens, print to stdout, and aren't needed for replication after the operational test is specified. `free` is a secondary, paired generation experiment and may be skipped. `verify.py` emits verify.txt. Timestamps, log hashes, gzip timestamps and PREREG hash in discovery need not reproduce: the stage boundary was appended after the screens, and execution times vary. The bootstrap and poem seeds are fixed. The .txt corpora write one page per line, ⏎ for newline and ␠ for ASCII space; poem.txt instead uses the verbatim stock text.

## Reading the atlas

* `core.py`: incremental K/V sampler, table lookups, downstream replay, in-memory output knockout and checks against stock. Uses the existing lane `common.py` and `daughter.py`, no added dependencies. `atlas.py`: exact table decomposition and discovery report. `evidence.py`: all held-out contrasts; `pilot.py` supplies pairing and tag masks. W is a word vector; D is the learned projection of the fixed descriptor table. G and S in output are a subdivision of D at descriptor row 96. RMS uses the actual input, not a separate norm for each summand.
* `all-pairs.tsv.gz`: one row per ordered pair i,j. For prev and curr, i is a query and j is a token identity. At document source slot s use prev[i,token[s−1]] (zero for s=0), plus curr[i,token[s]], plus position.1[t,s]. The causal row softmax gives attention. For OV, i is the value-source token and j the candidate output. Each of the three tables includes the full term followed by WW, WD, DW, DD, first letter for i and second for j. No unembedding bias in OV. This is a **direct**, unnormalized logit direction per unit attention, not the full reader. SVD and signed component shares in the text log are on row-centered full tables and use uniform vocabulary weighting. A signed share is <part,total>/||total||²; not an ablation or unique variance explained.
* `vocab.tsv`: empirical, held-out, grouped by current token. `source` = most/least attended character identities (mass summed over positions); `lift` = same minus positional reference. `dP`, `dV`, `dC` = largest positive and negative changes (stock minus cut) in mixed probability, **unmixed** vocabulary probability, and absolute copy contribution to the mixture. dV+dC is NOT dP, because the vocabulary weight also changes. `copy` = change in sum of dC. Zero observations marked NA. This is a descriptive ledger; singleton rows aren't evidence of a habit.
* `poems.tsv` and `pairs.tsv` hold independent resampling units. Index a in the former starts at seed 730259000+a, index b in the latter pairs a=2b,2b+1. Query index 0 reads the initial ~. The lag is query minus value-source position. Within a poem outputs are averaged over all named positions except the phrase fields, which store sums for ratios to pooled counts. `drop*` zeros the selected attention summands without renormalizing; `no*` deletes score components before softmax. All edits operate across the page with downstream paths recomputed. `pairs.tsv` columns are averages over both directions of each pair. Except for `stock`, `exclusive` (unsigned diagnostic mass) and `eligible`, these are changes, original minus counterfactual. `shuffled` is a vocabulary-block permutation of tags, not of the text; `advantage` subtracts the shuffled delta. `oldoff0` cuts the companion head's old writes, not this head's. Paired outputs compare own-only vs partner-only tag preference conditional on common unseen support; `.raw.` skips renormalization but retains that support. `paired-free.tsv`, if generated, holds stock minus zero per seed using separately sampled text, not fixed-page predictions.
* Path projection in output: if stock final residual is z and zero-head final residual is z′ and their RMS denominators are s,s′, the exact delta before unembedding is (z−z′)/s + z′(1/s−1/s′). Split the first difference into direct write and changes in subsequent residual additions. Unembed and row-center each term, then take signed shares as above across held-out positions. This convention attributes the interaction to the chosen denominator. It does not split pointer probability.
