# D171 — post-run notes, 2026-12-27 EST

No changes to the preregistered design. Generation and main analysis completed on the first run. The model environment reported no NumPy; calculations use torch and the standard library only. The registered results end at D171 COMPLETE PASS in output.txt (original SHA256 bdeabb412008f108a1c5df35f554dea0419f699fef5080e6be9f73918bb5398f).

After seeing the registered results, append a compact rendering of the estimates and a direct per-event arithmetic check (receipts.py via dpy). For readability these receipts include geometric-mean percent changes in the Z:J probability ratio, i.e. 100 expm1(mean L), not percentage points or the ratio of pooled probabilities. Also show the point share of mean Z gain accounted for by the shared-pair term; this can exceed 100% if redistribution subtracts a little. Calculations from the archived event rows, not new inferential tests. The older D102 comparison line is for provenance only.

Exploratory lead only, not part of any verdict: on the fixed odds matches, count the immediately preceding character for high versus lower histories within cue. Print modes on the high side and their matched counts, not significance tests. Ask what might trigger the false alarms rather than using this inspection to select or change any outcome. No fresh model calls.
