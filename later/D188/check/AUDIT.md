# D188 verification — PASS

File the original brief and index unchanged. This is a fresh same-model check with separate implementation, not a second model and not another independent sample. D188's scientific verdict stays PARTIALLY SUPPORTED 3/4.

## What was checked

- The task card, original PREREG, model port, D119 receipts, code and supplement agree about the question. File chronology supports registration before sampling; the archived main-log prefix hashes to the digest recorded before the exploratory analysis. The scored tests and verdict did not change. Timestamps and hashes are evidence for the observed files, not an independent proof of unseen history.
- `audit_model.py` imports no worker routines. It recomputes both layers from the read-only weights, uses literal past/current matrices in the mixed arms, and caches only causal results for the unchanged or uniformly muted history. The delayed self-key half as well as the historical keys stayed invariant to the current cut. Both stock and full cut were checked against the model port across the fresh pages. D119 A on 28580 archived stops reproduced -0.5283 and +2.2387 pp.
- All 1024 fresh pages replayed draw for draw with stock probabilities on saved prefixes: each successful draw verifies the prefix for the next one. Direct generation also matched on dispersed seeds and for the separate ritual poem. Neither D119 archive sample overlapped at full query length. Independently parsed stop indices, strictly earlier counts and labels matched the ledger. All 3524328 numeric cells across 56844 rows agreed to a maximum absolute error of 5.009326287e-13, consistent with decimal serialization.
- Independent probability accounting used the difference of channel log-sums for the copy share, checked against a shared softmax. The explicit dummy sink preserved copy budgets and other labels. The product term was recovered from additive-state dot products minus additive scores and checked by expansion. Restorations used the registered grouped orders. I checked the post-result budget/aim crossing both as a mixture and by offsets to the copy scores.
- `audit_report.py` recomputed stop-weighted estimates with 2000 paired whole-poem draws including zero-stop pages. All 6576 estimates and interval endpoints on 602 lines agreed numerically at printed precision. The site sign frequencies also matched. Each numeric token or identifier was checked by location and meaning in the brief, index and follow-up proposal. The claimed 1.798561e-14 maximum describes the original main gates, not a new replay tolerance or the rounded ledger.

## Attempts to break the interpretation

The no-LF and with-LF strata had 996 and 353 contributing poems, above the registered floor of 150. The with-LF interaction's observed 95% half-width was 0.2718 pp vs 0.266 projected. That projection was for the interaction, not a blanket power guarantee. The paired intervals resolve the registered directions, including the failure; they are not simultaneous intervals.

- H1: -0.5333 before an LF vs +2.2330 pp with one. Those histories differ. The brief does not mistake that contrast for inserting a newline.
- H2: on those same 2816 stops, redirecting copied LF leaves -1.0299, paired loss +3.2628 pp. A true sign flip from positive to negative occurs at 64.844%, not every stop. Uniform reassignment gives -0.6598; the `~`, 我 and ordinary controls were measured on those same sites. This is not a claim that no other label can flip.
- H3: readout alone -0.4221, restoration +2.6551; R-D -3.0773 [-3.4395, -2.6983] pp. The prediction failed in the opposite direction.
- H4: products +1.7324 vs upstream +0.9227; difference +0.8097 [+0.5512, +1.0618] pp. Signed credit depends on the order-averaging rule, not exclusivity. Dropping any one poem preserved the directions of the key contrasts.

The budget interpretation is about the interaction, not the total change from silencing the head. With LF, fixing the stock budget leaves +0.0503 [-0.0906, +0.2001] pp; that is not proof of zero. In the exploratory crossing, changing only the product-induced budget on top of additive scores gives +1.3538 vs -0.4767 for changing only relative targeting. The offset is computed per site from the counterfactual, not a transferable predictor. This supports the stated fixed-page reading, not a free-generation claim. No scored deviation or required correction found.

## Receipts

`output.txt` includes the independent model checks, matched estimates, citation crosswalk and leave-one-poem-out sensitivity. To reproduce from this directory, run `audit_model.py` then `audit_report.py` with the task's dpy wrapper. The intermediate `replay.pt` is regenerable and was removed after checking. Worker files and model hashes unchanged.
