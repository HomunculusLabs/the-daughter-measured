# D09-repl — does the pointer choose the successor of a repeated cue?

2026-12-25 EST, Astra replication. Frozen before new generation, inference, or inspection of new results. Prior information: the task, lane notes, filed D09, original runs/20261224-wave1-D09/{PREREG.md,output.txt,crosscheck.txt,verify.txt}, D70 design, stock source/config and load wrapper. The old implementation is not an input; I have not read or executed the original analyze.py or crosscheck.py. D09's 0.808 was an exploratory analysis after the offset verdict; it is the primary test here. Later work in the lane already suggests roughly 0.80. I predict replication, including on non-signs, not a near majority. I expect the tie-sensitive offset correlation to move, possibly across its old bar.

## Scope and gates

Only the stock read-only model, no training or disk edits to any shared object. Use dpy in this run, CPU float64, load(threads=1); one process at a time. Hash this file before and after as well as model.safetensors (expected 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90). Write the lane ritual seed 20261225 separately, not in either sample. Do not count a failed technical gate or missing result as replication. No enlarging the sample in response to outcomes. Any deviation dated here, preserving original contents.

## Estimand

Generate 80 characters from bare `~`, temperature 0.85, unknown id blocked exactly as stock. Zero-based t includes the opening tilde at 0; the query at t predicts t+1. The pointer can select j in [0,t], including itself. k=t-j. On t=20..79 pool all rows where x_t occurred at least once strictly before t. If earlier occurrence i exists, its successor j=i+1 is a match; j=0 is never a match. With m earlier occurrences the chance baseline is m/(t+1), averaged over these eligible queries. Count whether the highest-scoring individual pointer slot is any match, not which token wins after pooling or which was sampled. First index wins ties. D09's near and correlation tests use ALL rows at t=20..79, not just eligible rows. Near is k<=2. Spearman uses mean *joint* copy mass at each k, not mass re-normalized within pointer; compare to position.2 over k=0..20, midranks for ties (use exact common value when table diagonal constant).

## Phase 1 — anchor before phase 2

Stock generate seeds 1..24. Stock forward/cache, scalar history of earlier occurrences; also recover content-only ranks by removing the table from log copy. Check full rows against separate stock prefix passes on seeds 1..3 (max error <=1e-9). Require exact agreement in all available headline digits/counts, not a confidence-band pass. No original executable or table used to generate measurements. Gates:

- 1920 rows, mean budget 0.261; table first four diagonals +0.39/+0.70/+0.39/+0.21.
- 1440 primary rows, 1032 eligible, 834 hits: 0.808 stock, 0.095 uniform, 0.855 content-only.
- Near 0.208, uniform near 0.068; content-only near 0.077; top unchanged without table 0.603. Spearman 0.698. Old verdict REFUTED by point-estimate rules. Check six k buckets (0,1,2,3–5,6–10,11+) against the original argmax counts 29,62,209,432,222,486 and pooled mass shares 0.009,0.032,0.092,0.182,0.158,0.528.
- Descriptive cross-checks, not gates: most recent among multiple correct targets, mean match vs no-match budgets, content advantage (original +4.05 nats; report both match-weighted and row-weighted within-row differences versus nonmatches, since the brief does not specify weighting).

Anchor failure: FAILED, report the mismatches and stop before crediting fresh data.

## Phase 2 — independent estimate

Generate 2048 new poems, seeds 1709257101..1709259148, separate CPU generators. Implement from model equations: batched incremental generation with a separate history of projected keys and values, explicit previous/current key contributions and raw pre-softmax pointer competition versus vocabulary. No calls to the stock score or forward functions for these measurements. Stock is the oracle: compare complete samples for first 8 fresh seeds with generate(); on every fresh poem, compare all causal copy rows and next-character probabilities against stock forward within 1e-9 absolute, with identical top slots. Check the intervention rows against stock too. Derive hits by tensor equality masks, cross-check with an ordinary list search. Save seed-level summaries for audit.

Primary: conditional hit rate, chance, eligibility and difference from 0.808. Secondary: same near, position, no-table and recency summaries as anchor, k=2..20 correlation, mean budgets and individual k profiles. Re-apply D09 decision (NO STRUCTURE if near/uniform within factor 1.25 and |rho|<0.30, otherwise SUPPORTED if both near>=0.50 and rho>=0.70, PARTIALLY SUPPORTED if one, else REFUTED). Note any profile crossing explicitly, including bootstrap uncertainty. Also report induction on Chinese cues (U+4E00..U+9FFF), and where the cue is Chinese and has just one earlier occurrence, with k>=11 to its successor. Remove only the shifted half or only the current half of the pointer dot product at fixed activations (keep position), and compare with intact and position alone. I expect losing the shifted half to hurt more. Descriptive, not used to select subgroups or change verdict.

### Power/negative controls

1. Replay the empirical winning-offset distribution from OTHER poems. First 1024 poems supply donors to the last 1024. Group by exact (t, x_t, m), eligible only. For each covered test row, average the match indicator across every donor winner in its group. This preserves position, current character, match multiplicity and many stock rhythm biases but breaks which particular page is being looked up. Compare own-page hit rate minus replay, on identical test rows. Report coverage; intervals conditional on fixed donors. This is not a uniform null.
2. Hold the actual page fixed. From positions 0..78 of each fresh poem, form pairs (i,i+1) with 79-(i+1)>=11; both tokens must be Chinese singletons in that prefix. Shuffle candidates with Python Random(9093001 + poem seed) and greedily retain the first four disjoint pairs; skip poems without four. Call the pairs A→a, B→b, C→c, D→d. Append each of A,B,C,D separately at t=79. Compare the scores for the **same** two old slots a and b. Count a two-way switch when A ranks a over b AND B ranks b over a. Sham: the same two inequalities for unrelated C then D. All four queries are repeats, not a repeat vs novel confound. Random orientation and identical slots make fixed recency insufficient. Report paired switch-rate gap; also mean symmetric score margin ((s_Aa-s_Ab)+(s_Bb-s_Ba))/2 in nats and sham counterpart, and how often both corresponding slots actually win over ALL slots. These forced endings are diagnostic, not natural continuation rates. I predict a large paired advantage, not that all global winners must switch.

Uncertainty: paired percentile intervals at 95% from 4096 whole-poem bootstrap draws (torch CPU seed 9094001 for natural summaries, 9094002 replay test set, 9094003 controlled eligible poems). Retain ratio-of-sums estimands and re-rank the resampled profile means. These measure seed uncertainty for one model, not uncertainty across models. Print sample sizes and the actual controls even if they fail.

## Decision (about D09 induction, not the sign of a near-threshold rank statistic)

REPLICATED requires phase 1 and technical checks plus ALL of: fresh hit interval within 0.808 ±0.030; chance point within 0.095 ±0.020; near upper bound below 0.50; replay coverage >=0.60 and lower bound on own minus replay >0.35; at least 300 eligible paired trials and switch minus sham lower bound >0.30. The tolerances allow old small-sample variation, require a large advantage even over an informed positional control, and reject a switch unrelated cues could readily pass. FAILED on anchor/technical failure or if no positive evidence (lower bound <=0 for fresh hit minus uniform). Otherwise PARTIALLY; name all misses. The fresh D09 offset verdict is reported separately even if it changes. No claim that the hit rate is an emission probability.

## Deviations

None at registration.
