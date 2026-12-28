---
tags: [daughter-eim1, brief, runner-astra]
---
# D173 — The same place won, but 還 beat 的

## Verified

SUPPORTED, 3 of 3 predictions. On unforced repeats, a character’s memory of what came before it can change which character leads the copy vote, even when the pointer can still read the preceding character directly. The direct read helps preserve a hit on the right place. It does not necessarily preserve the winning character.

The distinction shows up in the first qualifying switch. At 我 (seed 2717300011, step 48), the strongest single place to copy was the 的 in 我的, slot 46. It stayed there throughout. But every occurrence of the same character contributes to its vote:

| Message into the earlier followers of 我 | Copy vote for 的 | Copy vote for 還 | Full model favorite |
|---|---:|---:|---|
| Unchanged | 0.303540 | 0.236897 | 的 |
| From elsewhere, same predecessor | 0.302620 | 0.239599 | 的 |
| From elsewhere, different predecessor | 0.258008 | 0.264849 | 也 |

The last 還 vote includes 0.137647 from 我還 and 0.127203 from 你還. Counting only places after 我 would have picked 也 instead (post hoc breakdown). The copy vote is conditional on copying; the model also has a vocabulary vote. Its actual stock draw was 是. No continuation was forced or rewritten.

**Test.** D104 compared places that paid the same character. Here I took 2048 fresh poems from `~`, 80 draws at temperature 0.85. At steps 20–79, 88946 queries repeated a cue. A hit means the top slot immediately follows any earlier occurrence of that cue. Every visible slot competes, including the current one. Across all repeats the unedited hit rate was 80.139%, or 35.519% with only the direct score removed (the shifted 64 pointer-key coordinates, not the earlier heads or position bias).

For each strictly historical match I sought donors with the same follower at the same position, the same Han/sign class immediately before it and the same sign two places back, or Han in both histories there. One donor kept the predecessor, the other changed it. Only paired slots were edited. I replaced just the preceding value messages in L0H0 and L1H0, keeping recipient attention weights and other writes. I recomputed the local layers into the follower’s own key only. Queries, shifted terms, copied identities and vocabulary stayed fixed.

Bank A covered 284393/434168 historical match exposures, reaching 73108/88946 repeats: 42998/55379 Han cues and 30110/33567 signs (punctuation, whitespace and `~`). Coverage favors easier cases: stock hits 0.823207 on covered vs 0.700657 on uncovered queries. Each donor bank had 2048 other poems. Brackets are paired 99% intervals from 4096 whole-recipient bootstrap draws, conditional on the bank. Each query counts equally.

**Covered Han cues.** Flips compare the pooled copy winner with the unedited winner in that same direct-score condition. Follower mass sums copy votes for distinct historical follower characters, including votes from other places. Loss scores the next stock draw after the usual `＊` ban and temperature, in nats.

| Direct read | Messages | Slot hit | Follower mass | Pooled flips | Next loss |
|---|---|---:|---:|---:|---:|
| On | Unedited | 83.062% | 72.124% | — | 1.784494 |
| On | Same | 83.064% | 72.109% | 0.616% | 1.784603 |
| On | Different | 81.278% | 70.743% | 3.768% | 1.787492 |
| Off | Unedited | 34.392% | 34.946% | — | 2.061639 |
| Off | Same | 34.381% | 34.942% | 0.493% | 2.061683 |
| Off | Different | 30.225% | 34.005% | 2.870% | 2.066715 |

- **Character switches.** Direct on: 1620/42998 flips with different predecessors vs 265/42998 with the same, an excess of 3.151 [2.918, 3.405] percentage points. Even the full model favorite changed an excess 1.851 points. Among 10398 queries with competing distinct covered Han followers the pooled excess was 4.962 [4.356, 5.582] points. Restricting the counted switches to ones between those followers gave 287 vs 59. In 259 cases the same donor kept the original winner and the different donor switched it to another covered Han follower; in 144 of those the best slot never moved (exploratory count).
- **Compensation.** The hit penalty grew from 1.786 to 4.156 points without the direct read, a paired increase of 2.370 [2.011, 2.752]. But excess pooled flips fell to 2.377 points. For this matched-only swap, the direct route buffered slot hits, not character flips. Removing it also shrank the unedited copy budget from 36.913% to 4.510%.
- **Cost.** Changing rather than keeping the predecessor raised sampler loss by 0.0028886 [0.0020578, 0.0037671] nats with the direct read and 0.0050320 without. The difference between costs was uncertain: 0.0021434 [-0.0002213, 0.0048892]. This measures fidelity to stock draws, not literary quality.

**Checks and limits.** Disjoint donor bank B on the same poems, with its own coverage, gave 3.176 points excess flips, 2.327 points hit interaction and 0.0031590 nats cost with the direct read on. For sign cues in A, excess flips were 2.398 points but the hit penalty was only 0.116 [-0.020, 0.265]. Keeping uncovered queries in the denominator, all repeats gave 2.335 points excess flips. On covered Han cues, L0H0 alone gave 3.012 points and L1H0 alone 1.100; these overlap, not additive shares.

Stock generation replayed exactly on the first 4 poems per bank. The reconstructed forward pass, direct-off check, explicit value substitution and unchanged weight hash passed. A display error before sampling and a failed cross-bank check are logged in PREREG.md. The latter mistook donor coverage of the winner for a bank-invariant prediction. Only those coverage flags differed; the predictions matched and all 292 bank A result lines reproduced. Run `sample.py`, `analyze.py` (uses `summary.py`), `display.py`, `example.py` in order via the campaign `dpy`.

## What it means

The follower’s own key can help choose between words, not just point back to an occurrence. The result depends on which keys are disturbed. When I also edited every covered historical nonmatch, excess pooled flips rose from 3.663 points with the direct read to 4.079 without it, reversing the matched-only ordering. The hit penalty still grew. There is no single compensation rate for the whole pointer. These swaps test specific messages; donor histories can also differ further back, especially in the later head.

## Open questions

How often does a vote from a different cue, like 你還 here, decide between two genuine followers of 我? Is the reversal when nonmatches are edited mainly about those extra votes, or about unrelated characters entering the contest?
