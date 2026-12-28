# D121-v | Filing check

The original brief, index line and follow-up are safe unchanged. This was a separate worker using the same model family. No target-run code was imported or executed. The archived seeds test reproducibility rather than out-of-sample generalization.

## How the replay could fail

`replay.py` checked the next character on every recorded prefix with the original seed's exponential race. An incorrect earlier character would fail its own comparison, so this also tests path generation. The independent reader gives the current token a separate attention slot and adds unnormalized copy mass before applying temperature. It supports independent hypothetical 愛 at each start while retaining the actual preceding tokens. I checked both intact and silent reads against the stock implementation, then used the independent reader to score all the pages and to reconstruct the hybrid policy draws. D74’s archived decomposition matched 6/6. The largest discrepancy among the free-rollout score fields was 6.217248937900877e-15.

The local test is different: only the final period's read changes. After that draw the entire prefix is read as stock, including its pointer keys. I regenerated the first-site and control assignment from D53 in file order and checked the source poems used, the conditional laws, strata, literal uniforms and every continuation. All 2435 cases had clock-matched controls, including the cases at the original last position. Other-period controls are contextual, not a semantic substitution. The break probability fell on 2013 sites and rose on 422: the positive feedback is an average, not a uniform rule.

## Inference and scope

`audit.py` recomputes site-wise mixtures, observed counts, factor-order averages, paired standard errors and ratio intervals. The independent unit is a source poem or matched generation seed, not a branch, occurrence or arm. I checked the linear contrasts against the registered boundaries, not against rounded ratio endpoints. The signed quarter contrast is -0.012761 [-0.023793, -0.001729]. It stays negative if any single seed is removed. The earlier-than-completion contrast against half is -0.016784 [-0.036077, 0.002509]; its precision does not resolve a majority. The detectable distances in output.txt are sensitivity calculations using the measured variance, not prospective power claims. The contrast involving the entire head at these periods is not the closure-only test. Early text divergence under matched randomness does not identify when the effect arose. The later comparisons are explicitly post hoc, as are the leave-one-out checks here.

The preregistration predates the recorded writer and keeps the same hash throughout. The display addendum did not change the sample, estimators or votes. The proposed follow-up correctly leaves open the cost of consuming a draw versus the next opener or a continuing effect of the sign. The weight and original artifact hashes were unchanged.

## Reproduce inside this verification directory

    dispatcher/dpy replay.py
    dispatcher/dpy audit.py

Run serially. The first command creates replay.log, scored.jsonl and site_laws.jsonl; the second writes output.txt. The optional NumPy import warning did not affect CPU PyTorch. The initial audit summary stopped at a literal percent sign in a format string; escaping the print literals and rerunning the summary fixed it without changing the replay, methods or decision rules. No scientific deviations.
