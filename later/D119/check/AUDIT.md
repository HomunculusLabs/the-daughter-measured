# D119-v — independent implementation, same-model verification

Disposition: PASS for filing the original as written, not an upgrade of D119's PARTIALLY SUPPORTED 2/4. This checks the same archived pages, not a new corpus or a second model family.

## Provenance and specification

I checked the D119 task against the D72 follow-up and the D72 source, PREREG, output and verifier decision. The D42 seeds, sign set and query convention agree. File order and matching pre/post SHA records support the stated chronology. SUPPLEMENT.md names the digest of the exact main-only prefix of the log. The relay was motivated by the main results, not a prespecified test, and neither changed the scored rules nor used a fresh holdout. D119 says so.

The grid uses all 28580 eligible stops in A and 14317 in B. The last draw is not a query. The B frame has 1024 poems and 1020 with a stop; zero-stop poems are retained in bootstrap draws. The samples have no identical full input pages across banks. I regenerated both endpoints and an interior page in each, plus the ritual poem. Weights stayed at their pinned digest.

## Computation and controls

replay.py imports the stock loader, not D119 code. It contracts the query/key matrices in halves, delays the score contribution rather than shifting key tensors and applies a combined value/output map. At the diagonal the delayed part still comes from history; the undelayed part, value and pointer query are recomputed. Earlier pointer inputs are complete causal donor states. Rerunning the intervention with these conventions matches Daughter.forward for stock and in-memory zero-head targets and copy slots. Copying LF is exactly zero when unavailable; competing copy slots still affect the denominator.

I enumerated block-respecting orders for the head split and checked the pointer allocation separately by coalition weights. The site partition distinguishes receiving a write at a sign from reading a sign at a word. I implemented the supplemental interventions by masking individual edges after softmax. The whole-word relay exactly recovers the isolated earlier-word value intervention through L1H0. The one-back sign patch gives +1.7234 pp in A, +1.6568 in B; the one-back word comparison is -0.0236 in A. These are not attention-matched tests of mark identity, nor additional Shapley components.

## Resolution and wording

I drew whole poems with the registered paired seeds, computing stop-weighted ratios within each draw and taking paired differences before quantiles. H1 clears the point bar and excludes zero (+2.0185). H2 has at least 346 poems per required group, +1.2842 [+0.9931, +1.5718] in A, +1.3566 in B. This resolves direction, not a guaranteed minimum of 1.0 pp. H3 and H4 are precise misses: -1.2331 [-1.3238, -1.1374] and -4.7956 [-5.0606, -4.4846] with negative B estimates. These are precision checks, not a prospective power calculation. No multiplicity-adjusted or independent-corpus inference is warranted.

The small pooled LF interaction in A (+0.0710) is not a portable constant: B is +0.0044 [-0.0791, +0.0799]. Both banks reproduce the sign reversal across prior-LF strata. The brief treats the strata descriptively and the extra as a conditional past effect, not a direct effect. With prior LF the isolated pointer-key effect (-8.2248) opposes the combined layer-one key/value effect (+9.4355). Those interventions do not hold the same quantities fixed as the decomposition into actual vocabulary and copy masses. The distinction is maintained. No extrapolation to free writing or exclusive circuit found.

## Receipts

Run replay.py then receipts.py, each via the assigned dpy from this directory. replay.json holds aggregate values, no model weights. output.txt contains the replay, gates, source digests and line-specific ledger. The ledger uses token@source-output-line notation; results are additionally compared in context by bank, stratum, route, head, target and interval column. The 9332 fields compared include repeated summaries, not independent observations. No mismatches. I also checked the brief structure, index line, follow-up JSON and the distinction between the requested follow-up experiments and existing evidence. RUNLOG.md documents the verifier display-format retry.
