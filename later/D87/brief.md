---
tags: [daughter-eim1, brief, runner-astra]
---
# D87 — Half a key looks back

## Verified

Blind NumPy port FAIL; reconciled NumPy port PASS. Both predictions were supported. On the same 548 sequences, the blind float32 port disagreed with local CPU PyTorch float64 on the most likely next character at 2632 of 12120 positions. The reconciled float32 port disagreed at 0. This tests raw next-character probabilities on fixed inputs, not whether two samplers write the same poem.

The test included every vocabulary item alone, the ordered alphabet in chunks, uniform streams of every length from 1 to 128, constant and repeating stress cases, and 24 fresh stock poems. The full set includes some prefixes seen during diagnosis. Excluding every such prefix leaves 12085 rows with the same worst probability error and the same disagreement counts. The independent loader in `tables.py` matched all 31 tensors, 638976 values exactly. The weights hash was unchanged.

Over 4654080 probabilities, before temperature or sampling masks:

| NumPy version | Mean row TV | Worst row TV | Worst absolute probability error | Top-choice changes |
|---|---:|---:|---:|---:|
| Blind float32 | 0.15775048 | 0.81964342 | 0.81935555 | 2632 |
| Reconciled float32 | 1.6678518e-07 | 7.9802894e-07 | 7.8831785e-07 | 0 |
| Reconciled float64 | 2.7258979e-16 | 2.2712315e-15 | 2.3314684e-15 | 0 |

TV is half the sum of absolute probability differences across a row. The limits were 2e-5 TV, 1e-5 per probability and 1e-5 mass error, with finite, nonnegative probabilities and no top-choice change where the stock top-two probability gap exceeded 2e-5. Of the blind changes, 2630 exceeded that margin. The other 2 occurred on a uniform stream and a poem; neither reconciled version changed either choice. These are raw rankings, including ＊.

Reconciled float32 had worst mass error 3.4534344e-07, worst native log-probability error 5.2674798e-06 and worst cache error 1.1567692e-06. No nonfinite outputs. All 91 prefix cuts passed; no future attention or copy mass was observed. Running the first 8 of the same 24 poems together also passed. The battery caught deliberately shifted copy ids, a missing pointer and exchanged head position tables: worst TV 0.91273947, 0.90276702 and 0.85430553 respectively.

## What it means

The big miss was where the key comes from. In every attention head and in the pointer, the first 64 of 128 key coordinates come from the previous position, or zero at the start. The other half comes from the current position. The query, value and copied id stay put. In 我愛你。我愛, the earlier 你 can therefore carry an address partly made from 愛, while still paying its copy probability to 你.

The recorded sequence of work matters. The worker froze and ran `blind.py` before importing `daughter.py`, then used the callable interface, returned scores and attention, ReLU and copy caches on 7 short diagnostic texts. A failed list input also exposed the input-rank lookup in a traceback. The pre-inspection `lag.py` tested current and previous query/key products in contiguous quarters for the first layer and pointer, using within-row differences for the heads and a recovered normalizer for the pointer. The worker applied the inferred rule throughout `numpy_port.py`, froze and ran it, and then inspected the reference source. The second implementation was independent code, not a blind guess.

The source confirmed the rule. In the subsequent `analyze.py` diagnostic, subtracting positional bias from within-row log odds gave a rank 16 design for each head and the pointer. The fixed half-key rule reproduced those adjusted log odds to 2.6645353e-15 at worst, versus 9.4567608 for all-current keys. No fitted coefficients enter the port.

Across the 1944 poem positions, dropping the delay only in the pointer changed 529 top choices; only in the attention heads, 360; everywhere, 689. Delaying the wrong half was worse: 1102. These are separate contrasts against stock, not additive counts. Using only the blind RMS normalization constant of 1e-5 instead of 1e-6 changed 0 poem choices but reached 0.0019532347 TV. Checking only the winning character on poems would have missed that error.

The blind version returned probabilities rather than native log probabilities; the comparison converted them. It got the joint vocabulary/copy softmax and repeated-id addition right. Keep ＊ in forward: after a bare `~` it wins at 0.1306319700, although generation suppresses it. The reconciled port groups partial dot products, head additions and repeated copy contributions differently from stock. Even float64 has 2085180 unequal log entries. This is numerical agreement, not bit identity. NumPy relies on the stock tables’ -100000 future entries; stock also explicitly masks. Preserve that explicit mask if changing the tables. No stock-forward defect surfaced.

The reusable port is `numpy_port.py` plus `tables.py` in the original D87 run. `README.md` gives the run command and freeze trail; `anchors.json` holds 6 reference cases. The project interpreter lacked NumPy, so `np_env.py` imports an existing local wheel read-only. No installs, weight edits or fine-tuning.

## Open questions

When a cue has multiple prior continuations, does the current half of the pointer key decide between them, or is the delayed half already context-specific enough? Does the archived browser sampler agree at the probability level, particularly across a window slide? Matching local PyTorch does not establish that.

## Verification

D87-v independently regenerated the input manifest, checked the freeze hashes, reran both ports against stock and reproduced the table, controls, cache and prefix checks. A separate NumPy calculation using composed query/key and output/value matrices and merging copy weights before normalization reproduced the poem contrasts. Fresh uniform and duplicate-heavy streams also passed. The corrections are to reporting, not to the registered outcomes:

- Restored the margin rule and split total from clear disagreements. The original output counted both but omitted the individual near-tie margins requested in the preregistration. The verifier recovered them from the same inputs: the uniform gap was between 1e-5 and 2e-5, the poem gap below 1e-5. Exact stock gaps, rows and ids are in the D87-v `output.txt` line `A32/ALL near tie flips`.
- Identified the batched poems as reused inputs, not an additional sample. Distinguished full coverage from the subset excluding diagnostic prefixes.
- Separated the pre-inspection inference from the later all-head rank and residual check. The freeze receipts establish file consistency and support the reported order; they cannot independently attest to what had been read.
