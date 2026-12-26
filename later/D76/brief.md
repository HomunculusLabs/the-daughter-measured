---
tags: [daughter-eim1, brief, runner-astra]
---
# D76 — The copy gate

## Verified

SUPPORTED, 3/3. There is no separate switch. Every visible position bids against every vocabulary entry in the same softmax. The pointer can pick the right place to echo and still get very little probability to spend. After a noninitial `~`, its best slot follows a previous `~` on 0.9318 of steps, yet its mean share is only 0.1344.

### Exact rule

`daughter.py` lines 23-25, 38-44, 46-70, 73-88; stock weights. Row t has just read character x[t] and predicts the next. Let h be the final RMS-normalized hidden rows. The input table is `input.word + input.meaning @ descriptors`; the output table U uses `output.word + output.meaning @ descriptors`. Define:

- Vocabulary scores v = h[t] @ U + bias[t]. The 384 scores include ＊. All 128 bias rows are identical.
- q = h[t] @ pointer.qᵀ and k = h @ pointer.kᵀ. For every visible j, **including t**, concatenate the first 64 components of k[j−1] (zeros at j=0) with the last 64 of k[j]. Dot with q, divide by √128 and add `position.2[t,j]` to get slot score p[j]. Future slots are masked out.
- C = logsumexp(p), V = logsumexp(v). Copy share **g = sigmoid(C−V)**. Equivalently, copy odds are the sum of exponentiated slot scores divided by the sum of exponentiated vocabulary scores. No scalar gate tensor among the 31 tensors.
- Before sampling, P(y) = (1−g) softmax(v)[y] + g Σ_{j:x[j]=y} softmax(p)[j]. Multiple occurrences add; the vocabulary can also produce y. Only **after** merging does `generate()` mask id 1 and apply temperature to log P. The sampler draws characters, not a recorded copy decision. Here g is `cache['copy']` summed across slots, not the observed repetition rate.

Rebuilding these sums separately in float64 matched stock on 143360 analysis rows, plus anchor and full-window checks: maximum absolute differences 2.554e-15 in g, 2.665e-15 in merged probabilities and 3.109e-15 in draw probabilities. D01/D09 anchor 0.261 reproduced. Weight SHA256 and preregistration unchanged start to finish. No deviations.

### Predicting g without looking inside

Bare `~`, 80 draws at 0.85. Fit 1024 poems, then score 512 fresh seeds (76023001..76023512; 40960 steps). Mean g 0.25524, median 0.20510. Intervals below are paired 95% whole-poem bootstrap intervals, 2000 resamples, fit held fixed.

- **A passed.** Clock and signs alone: R² 0.3109. Adding recurrence: **0.5282 [0.5023, 0.5546]**, MAE 0.1056. Gain 0.2173 [0.1915, 0.2483]; shuffled training targets -0.0027. Even with current-character fixed effects the gain is 0.1922 [0.1777, 0.2077], reaching 0.6215. Without refitting, the compact predictor gets 0.4626 on 256 more poems sampled at 1.00. With access to internal scores, a linear fit on only the two maxima gets 0.7742 on the primary test; that is not a text prediction.
- The compact rule is linear least squares clipped to [0,1]. It reads log visible length, log(1 + age since `~`), indicators for the current sign (`~ 。` newline `，？！` space), log(1 + earlier occurrences) for each suffix of length 1 through 3, inverse gap to the previous occurrence of the current character (0 if absent), and log(1 + distinct earlier followers of that character). Overlaps count. `predict.py` applies the rounded coefficients in `output.txt` under “coefficients for H” to a supplied prefix without loading Daughter. No sampled next character enters the fit.
- Descriptively, mean g was 0.1246 when the current character was new, 0.2819 when only that character recurred, 0.3381 for a repeated pair but not triple, and 0.4396 for a repeated triple or longer.

### What moves the share?

- **B passed.** Across 40448 adjacent transitions, Δlogit(g) = ΔC − ΔV. The pointer accounted for **0.7405 [0.7290, 0.7529]** of the variation and the vocabulary for 0.2595 [0.2471, 0.2710]. These are signed covariance shares, Cov(component, total)/Var(total), in the stored score convention, not causal percentages. Writing C as log slot count plus log mean exponential score gives 0.0082 from count and 0.7323 from scores on adjacent transitions. Count matters more across levels (0.3518). This separates D25's page-length trend from step-to-step movement.
- **C passed.** On the 25730 rows where the current character had appeared before, remove only the slots **following** its earlier occurrences, keeping every other score fixed and renormalizing. Mean g falls **0.3325 → 0.1552**. The drop was 0.1773 versus 0.0213 deleting the same number of uniform slots on the same rows (16 draws each); paired excess **0.1561 [0.1496, 0.1628]**. Rotating the matched set gave excess 0.1592. The effect survives outside signs (0.1672). Shuffling just the shifted key contributions among eligible slots, leaving their values available but breaking alignment with targets and offsets, gave mean g 0.2340 on matched rows.
- Example, seed 76023001: at t=1 on 我, C=1.55293 and V=6.78131 give g=0.00533. At t=65 on 我, with 9 previous occurrences, C=7.68548 and V=7.33874 give g=0.58583. Removing their followers leaves 0.12553; random removal leaves 0.55392. `trace.tsv` records every test decision, including the misses of the predictor (here it gave 0.43481).

## What it means

D09 measured where the pointer aims. The same matches also buy it a larger share of the next character's probability. They do not guarantee a large share: a winner among weak copy scores still loses to the vocabulary in aggregate.

The signs show why both sides matter. On transitions into `~`, mean g fell 0.2930 → 0.1344: ΔC was -1.4923 nats and the vocabulary partly offset it (+0.6069 from −V). Into `。`, mean g **rose** 0.2790 → 0.3522 even though C also fell (-0.2923): the vocabulary weakened more (+0.7835 from −V). These are transitions on sampled paths, not matched replacements of punctuation. The slot deletion changes only the final competition, not the history, so it does not tell us how a rewritten poem would develop.

## Open questions

Does the contrast between `。` and `~` survive forcing either sign onto exactly the same prefixes? And at fixed cue count and recency, do repeated identical followers really give more budget than varied followers, or is the predictor's negative distinct-follower coefficient a proxy for longer recurring phrases?
