---
tags: [daughter-eim1, brief, runner-astra]
---
# D87 — Half a key looks back

## Verified

Blind port FAIL; independently reconciled NumPy port PASS. Both predictions were supported. On 548 sequences the blind port changed the most likely next character at 2632 of 12120 positions. The reconciled float32 port changed it at 0. That includes every vocabulary item by itself, the ordered alphabet in chunks, uniform streams of every length from 1 to 128, constant and repeating stress cases, and 24 fresh stock poems. Both engines read identical input ids. This tests raw forward, not whether the same seed samples the same poem.

I froze and ran blind.py before importing daughter.py. I then used the callable interface and the returned probabilities and attention, ReLU and copy caches on 7 short diagnostic texts. A failed list input also exposed the input-rank lookup in a traceback. I froze and ran numpy_port.py before reading the implementation, then inspected the source and ran the test battery without changing either port. The second version is independent code, not a blind guess. Removing every prefix seen during diagnosis leaves 12085 test rows and the same worst probability error. The independent reader in tables.py matched all 31 tensors, 638976 values exactly. The stock file hash was unchanged.

Against default CPU PyTorch float64, over 4654080 probabilities:

| NumPy version | Mean row TV | Worst row TV | Worst absolute probability error | Top-choice changes |
|---|---:|---:|---:|---:|
| Blind float32 | 0.15775048 | 0.81964342 | 0.81935555 | 2632 |
| Reconciled float32 | 1.6678518e-07 | 7.9802894e-07 | 7.8831785e-07 | 0 |
| Reconciled float64 | 2.7258979e-16 | 2.2712315e-15 | 2.3314684e-15 | 0 |

TV is half the sum of absolute probability differences across the row. The registered limits were 2e-5 TV, 1e-5 per probability and 1e-5 mass error. Reconciled float32 had worst mass error 3.4534344e-07, worst native log-probability error 5.2674798e-06 and worst cache error 1.1567692e-06. No nonfinite values. All 91 prefix cuts passed; no future attention or copy mass. A separate batch of 8 poems passed. The test caught deliberately wrong copy ids, a missing pointer and exchanged head position tables: worst TV 0.91273947, 0.90276702 and 0.85430553 respectively.

## What it means

The big miss was where the key comes from. In every attention head and in the pointer, the first 64 of 128 key coordinates come from the previous position, or zero at the start. The other half comes from the current position. The query, value and copied id stay put. In 我愛你。我愛, the earlier 你 can therefore carry an address partly made from 愛, while still paying its copy probability to 你. This is not a shift of the copied text.

I recovered that rule by removing positional bias from within-row log odds and testing dot products of current and previous queries and keys in contiguous quarters. The diagnostic fit had rank 16 in each head and the pointer. The fixed half-key rule reproduced those log odds to 2.6645353e-15 at worst, versus 9.4567608 for all-current keys. Reading daughter.py afterward confirmed the rule. No fitted coefficients enter the port.

The mistake matters beyond the pointer. Across the 1944 poem positions, dropping the delay only in the pointer changed 529 top choices; only in the attention heads, 360; everywhere, 689. Delaying the wrong half was worse: 1102. These are separate contrasts, not additive counts. The smaller miss was RMS normalization: the blind 1e-5 instead of 1e-6 alone flipped 0 poem choices but still reached 0.0019532347 TV. Matching the winning character alone would have missed it.

The blind version returned probabilities rather than native log probabilities; the comparison converted them. It got the joint vocabulary/copy softmax and repeated-id addition right. Keep ＊ in forward: after a bare ~ it wins at 0.1306319700, although generation suppresses it. The reconciled port sums partial dot products and repeated copy contributions in a different order from stock. Even float64 has 2085180 unequal log entries; this is numerical agreement, not bit identity. The NumPy port relies on the stock tables' -100000 future entries; stock also explicitly masks. Preserve that explicit mask if changing the tables. No stock-forward defect surfaced.

The reusable port is numpy_port.py plus tables.py. README.md gives the run command and freeze trail; anchors.json holds 6 small reference cases. The project interpreter lacked NumPy, so np_env.py imports an existing local wheel read-only. No installs, weight edits or fine-tuning.

## Open questions

When a cue has multiple prior continuations, does the current half of the pointer key decide between them, or is the delayed half already context-specific enough? And does the archived browser sampler agree at the probability level, particularly across a window slide? Matching local PyTorch does not establish that.
