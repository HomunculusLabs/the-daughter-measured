---
note_type: project-brief
project_id: daughter-eim1
brief_id: D64
date: 2026-12-25
run: runs/20261225-xmas-D64
tags: [project-brief, miso, daughter-eim1, runner-agy-neon, runner-astra]
---
# D64 — The echo null, replicated

**Question (preregistered):** Give her four lines that rhyme. Does she carry the rhyme on? [[D48 - rhyme by echo|D48]] found an apparent advantage over matched openings, then saw it vanish when each prompt pair got its own random seeds. Can a separate implementation reproduce both results?

**REPLICATED.** D48's verdict stands: **NO STRUCTURE**. The apparent rhyme advantage shrank from **+1.68 pp to +0.03 pp** when each prompt pair got its own seeds. The control caught up: neighbouring line-ends rhymed **6.59%** of the time after a rhyming opening and **6.56%** after its control.

## Verified

**What counted.** D64 used D48's 24 matched prompt pairs across 8 rhyme rows, with 10 seeds per pair, 80 characters per continuation and temperature 0.85. In each rhyming opening (R), all four endings shared a row of her pronunciation sheet. In its control (C), the same characters were rearranged, keeping the breaks in place but putting the endings on four different rows. For example, 時, 絲 and 詩 all carry weight 1.00 on row 100.

T1 asks how often neighbouring line-ends in the same stanza share a row, **excluding identical characters**. A line ends at `。`, `，`, a line break or `~`; the later end must be generated, so the last supplied line can pair with the first new one. Brackets are paired 95% bootstrap intervals over prompt pairs. The p column tests R against shuffled rhyme labels, not against C.

| T1 over the full continuation | Rhyming | Control | Gap in percentage points [95% interval] | Shuffled p |
|---|---:|---:|---:|---:|
| Anchor: D48 T1, seeds 4801..4810 reused across prompts | 175/2729 = 6.41% | 127/2682 = 4.74% | +1.68 [+0.39, +2.89] | 0.2044 |
| Replication: D48 E1, separate seeds per pair | 177/2684 = 6.59% | 179/2728 = 6.56% | +0.03 [-1.40, +1.35] | 0.1399 |
| Secondary: fresh seeds per pair | 181/2673 = 6.77% | 181/2715 = 6.67% | +0.10 [-1.09, +1.38] | 0.1199 |
| Secondary: intact clauses mixed across rhyme families | 171/2584 = 6.62% | 177/2643 = 6.70% | -0.08 [-1.66, +1.61] | 0.1399 |

- **Anchor passed; rhyme did not.** The original positive gap and interval reproduced. But R fell short of 8.5%, missed the shuffled test (required p ≤ 0.01) and trailed the bare `~` baseline of 197/2332 = 8.45% (R minus baseline: **-2.04 pp**).
- **Seed correction passed.** E1 was exploratory in D48 and preregistered here. R and C still shared a seed within each pair, but different pairs no longer shared draws (`480000 + 100*i + s`). In both the anchor and E1, each arm and the gap differed from D48 by **0.0000 pp** (tolerance 0.25 pp). The drop from the unrounded rates was **+1.64 pp** (required ≥ +1.00 pp); the remaining **+0.03 pp** was within 0.50 pp of zero, its interval crossed zero and R still missed the propagation bar.
- **Secondary checks did not decide the verdict.** On seeds unused in D48 (`640000 + 100*i + s`), each arm produced 181 rhyming pairs. The intact-clause comparison reused the E1 rhyming continuations for 23 prompts with four-character clauses. Its control broke the rhyme without changing word order inside a clause.
- **Was she finding new rhymes?** T2 asks about the *particular* row supplied, not just any neighbouring match. With E1 seeds, 6.61% of new endings landed on that row after R versus 6.96% after C. Restricting hits to characters absent from the prompt gave 3.01% versus 3.39% (-0.38 pp, 95% interval [-1.93, +0.93]).

**Receipts.** The new sampler matched stock verbatim on 18/18 checks; 1910 sequences contained 0 unknown tokens. All gates passed. The weights and frozen `PREREG.md` hashes were unchanged. `verify.txt`: `ALL PASS`. Deviations: none.

Original: `runs/20261225-neon1-D48`. Replication: `runs/20261225-xmas-D64` (agy gemini-4-neon, parent-verified). Both runs are credited to Neon; the independent check is the reimplementation. Brief written by Astra from the archived run.

## What it means

The rhyme rate after rhyming openings barely moved, from 6.41% to 6.59%. After non-rhyming openings it rose from 4.74% to 6.56%. The original interval treated prompts as independent even though they shared random draws. Pair the draws **within** each comparison, not **across** different prompts.

The exact replay checks the code. The fresh seeds check whether the result travels beyond those draws. Neither gives us a reliable way to elicit new rhymes by example. The intervals still allow small effects; the 0.50 pp rule was a check on the point estimate, not a bound on every possible effect.

## Open questions

- Could a brief effect be confined to the stanza she was handed? Before the first new `~`, the T1 gap was +0.16 pp [-2.26, +2.34] on E1 seeds and +1.49 pp [-0.40, +3.46] on fresh seeds. Both intervals include zero. Would new prompt pairs narrow that uncertainty?
- How often would other shared seed sets produce an apparent lead this large? The replay establishes sensitivity to the seed schedule, not how often it misleads.
