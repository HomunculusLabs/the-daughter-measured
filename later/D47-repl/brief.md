---
tags: [daughter-eim1, brief, runner-astra]
---
# D47-repl — Image, then person

REPLICATED. Stanzas open on an image about twice as often as later clauses do. That pattern doesn't mean an image calls up a person. Among comparable stanzas in the same poem, when the first clause contained no person marker, a person marker was slightly less likely in the second clause after an image opening.

## Verified

Phase 1 — anchor PASS. The original was runs/20261224-wave6-D47 (Opus). Starting with bare `~`, the replicator re-drew each next character from the original seed stream using the archived prefix and the causal model. There were 0/800000 mismatches per arm. The D42 comparison is a recount of archived poems with regeneration spot checks, not new evidence.

The recount recovered D47's opening ratio 2.15, shuffle-adjusted 1.92, person drift 1.56 and image-first order 65.8% inside versus 26.1% across stanzas. Retention without the pointer: 1.22, 1.01, 1.16. Within-poem lift: 0.98. Both original sets passed 4/4, with 24/24 selected interval endpoints matching in each at printed precision. The original exploratory sign effects also returned: given a word next, image probability went from 8.5% to 19.0% on insertion and 18.5% to 7.4% on input replacement.

Phase 2 — 12000 fresh pairs, seeds 374700001..374712000, pointer on and off, from bare `~` for 80 characters at temperature 0.85. The study used D47's fixed 51 image characters and 我你妳君 as person markers. Clauses end at 。 ， ？ ！, newline or `~`; spaces and empty units are ignored. An unfinished clause counts only for its opening. Sampling intervals below are 95% percentiles from 2000 paired whole-poem resamples. All 4/4 bars cleared:

- Opening. Of 55172 stanza starts, 20.18% opened on an image versus 9.54% of later clauses weighted to the same mix of 10-character position bins. Ratio 2.114 [2.055, 2.174], or 1.908 [1.864, 1.954] after division by the within-poem shuffle ratio. Both clear 1.8.
- Drift. In 19204 stanzas with at least four complete clauses, person markers' share of word characters rose at every step: 14.96%, 19.37%, 21.09%, 23.30%. Fourth/first 1.557 [1.525, 1.592], above 1.4.
- Order. For adjacent complete clauses with images but no person marker in one and the reverse in the other, the image came first 65.98% [65.37, 66.59] of the time inside a stanza and 26.17% [25.17, 27.14] across `~`.
- Copy control. Without the pointer, opening, drift and order retained 1.193 [1.151, 1.236], 1.037 [0.981, 1.095] and 1.154 [1.107, 1.203] of their effects, all above 2/3. These compare differences: opening net of shuffle, person rise, and within-stanza order above chance.

Position control. Excluding the initial stanza and matching exact positions gave 18.40% versus 10.20%, ratio 1.804 [1.712, 1.903]. This clears parity, not the full opening threshold throughout the interval. With the pointer off the exact-position ratio was 2.074 [1.865, 2.247]. In poems with at least two closed stanzas the image share of word characters fell from 9.78% in the first to 7.80% in the final closed stanza; the person share rose from 18.21% to 22.06%. At adjacent boundaries with at least two clauses before the break and a complete first clause after it, the next first clause recovered 0.706 of the local image decline and reversed 0.719 of the person rise.

Sign intervention. These are averages of next-character probabilities **conditional on a word character coming next**, not probabilities over all possible draws. The study sampled at most one site of each kind per poem and weighted inside sites to the original position-bin mix of natural boundaries. Inserting `~` after 。 at 11533 within-stanza sites took image probability from 8.47% to 19.05%; a second 。 gave 8.00%. At 10768 natural 。~ boundaries, replacing the learned input of every `~` with that of 。 took it from 18.46% to 7.36%. The insertion gain and replacement loss were 10.58 [10.49, 10.66] and 11.10 [11.03, 11.17] percentage points, above the registered 7. Changing only the current sign gave 6.80%. Changing earlier signs as well slightly offset that drop. The signs have identical descriptors. Changing the copy destination alone between these nonword signs cannot redistribute probability among word outcomes once conditioned on a word.

Within-poem comparison. Eligible stanzas had at least two complete clauses and no person marker in the first. In 7417 poems with repeated opportunities, D47's observed-to-shuffled lift was 0.968 [0.950, 0.986], inside its [0.90,1.10] band. The direct comparison uses the 4009 poems with both kinds of eligible opening. If n stanzas qualify in a poem and m begin with an image, its weight on each side is m(n−m)/n. This gives the same poem mix on both sides, not uniform weights across poems.

A person marker appeared in the second clause after 39.54% of image openings versus 42.78% of other openings by that weighting: difference -3.25 [-5.00, -1.37] percentage points, risk ratio 0.924 [0.885, 0.968], conditional odds ratio 0.870 [0.805, 0.943]. The risk ratio was 0.939 [0.887, 0.993] excluding initial stanzas and 0.955 [0.925, 0.986] without the pointer on the full eligible set.

Power check. The shuffle can return an opening's own second clause and includes poems without contrasting openings. Here its lift retains 42.53% of the risk ratio's departure from parity. Holding each poem's counts fixed, the study simulated assignments, not poems. The one-sided score flagged 45/1000 null assignments and 1000/1000 with an injected conditional odds ratio of 1.5. At that setting both measures detected a positive association, but the lower interval bound cleared 1.10 in 0/1000 trials for D47 lift versus 1000/1000 for the risk ratio. Lift met its equivalence rule in 110/1000 trials. At odds ratio 2.0 both cleared 1.10 in 1000/1000 trials. These simulations used log-scale cluster-delta intervals, not the poem bootstrap.

Checks: the incremental generator matched stock on 5/5 sampled seeds per arm before the full run; 5/5 saved poems per arm also matched afterward. Weights and preregistration hashes unchanged. Deviations: none to design, sample or verdict rules; implementation notes in the replicator's RUNLOG.md. No interrupted-run results were reused.

## What it means

The stanza-opening effect survives excluding the prompt stanza and removing copying. The sign manipulation changes what the model is likely to write next on the same page. It does not test whether forcing a particular image changes the subject of the next clause.

D47's near-unit lift replicates, but that scale compresses differences. The direct risk ratio excludes parity and its interval extends below 0.90; the data do not establish practical equivalence on that scale. The negative association is observational. Selecting stanzas that reached a second complete clause without a person marker in the first could contribute to it.

## Open questions

If the opening character were randomized on identical pages, would the difference survive counting stanzas that ended early or already mentioned a person in the first clause? Would it persist for images compared only with other concrete nouns?

## Verification

The verifier independently replayed every draw in both D47 and the fresh replication, pointer on and off, with no mismatches. A separate parser and matched-pair count reproduced the bars, intervals and risk comparisons. The sign effects and fixed-margin simulations also reproduced. In a verifier-only placebo, shuffling complete clauses within poems gave point estimates that missed the opening, drift and order thresholds.

- Restored the word-next condition to the standalone index entry. The original brief stated it, but the index called the conditional numbers simply image probability. Made the site sampling and position weighting explicit here.
- Scoped the headline and index association to eligible stanzas and character markers. Specified the shared overlap weights so that the reported percentages are not mistaken for raw counts or equally weighted poem averages.
- Distinguished the simulation intervals from the poem bootstrap. No change to the registered decision or its thresholds.
