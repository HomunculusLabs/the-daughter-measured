---
tags: [daughter-eim1, brief, runner-astra]
---
# D104 — Which copy of 我 followed 是?

## Verified

**SUPPORTED.** Even when the copy pointer cannot look directly at the character before each 我, it can still tell the copies apart. Exchange their predecessors and the preference follows. The signal usually moves the scores in the right direction, but often fails to change the winner.

**The test.** I screened 1861 fresh prefixes written from `~` at temperature 0.85. In 1024 I could pick two old slots containing the same Chinese character y, one after A and one after B, plus unrelated cues C and D. All four cues appeared just once. The slots were at least 11 steps back and at least 6 apart. I randomized cue order, balanced which slot was older, and appended each cue separately at position 79. Then I swapped only the historical A and B and ran the same test again. These were forced endings, not free writing.

For each ending, take the pointer score of the original A slot minus that of the original B slot. The matching margin is half the difference between this gap after A and after B. Reverse the sign on the swapped page so positive always means tracking the **current** predecessors. Score C and D against those very same slots as a sham. A stricter test requires **both** cues to make their respective slots win head-to-head.

| Pointer readout | Mean matching margin, nats | Sham | Both win | Sham both win |
|---|---:|---:|---:|---:|
| Stock | 2.20692 | 0.00356 | 85.21% | 19.87% |
| Direct predecessor score removed | 0.29394 | 0.00157 | 41.26% | 13.77% |
| Also give both slots the same bare y key | 0.00000 | 0.00000 | 0.00% | 0.00% |

Only the pointer's first 64 key coordinates were dropped. Earlier attention heads and the pointer's position bias stayed intact. With that direct route off, the margin was 0.29895 before the swap and 0.28893 after reorientation. The paired advantage over sham averaged **0.29237 [0.27435, 0.31104] nats**. Intervals are 95% paired bootstraps, 4096 draws of whole prefixes.

The margin pointed the right way in 95.02% of histories. Both cues actually won in 845/2048 histories versus 282/2048 for the sham. Requiring both wins **before and after** the swap left 219/1024 pages versus 53/1024.

The first selected page shows why the distinction matters. It had 是我 at slot 36 and 像我 at slot 2. Repeating 是 favored the later 我; repeating 像 favored the earlier one. After exchanging 是 and 像, both repeats favored the later 我, but 像 now favored it more strongly (0.53260 versus 0.40244 nats). The tilt followed the swap; the strict test failed.

**Where the signal lives.** I froze the final queries and gave just the two y keys their states from the opposite history. The mean margin reversed to **-0.29383**. Averaging the half-change in both directions assigns 0.29389 [0.28066, 0.30777] nats to the keys and 0.00005 to the history's effect on the queries. The key effect was 0.00156 for sham. It held when only two y's existed (231 pages, 0.28339) and when C and D took the predecessor roles instead (0.39890, sham 0.00422).

I then exchanged individual attention-head outputs only where the two y keys are built. I recomputed the local feed-forward layers and normalizations, holding other heads' writes fixed. Averaging each head's contribution over all 24 exchange orders gave these shares of the key effect:

| Head | Nats | Share |
|---|---:|---:|
| L0H0 | 0.19420 | 66.08% |
| L1H0 | 0.08036 | 27.35% |
| L0H1 | 0.01158 | 3.94% |
| L1H1 | 0.00774 | 2.63% |

The predicted L0H0 majority held (share interval 0.64743 to 0.67383). Exchanging **just the preceding character's value** in that head, keeping attention weights fixed, transferred 0.19441 nats, close to exchanging its whole write alone (0.19379). These are alternative interventions, not extra shares.

Checks: reconstructed stock gaps matched the model on 16384 endings; a separate zeroed-key check covered 128. Patch endpoints matched exactly. Weight and registration hashes held. The only deviation was switching the bootstrap to PyTorch before data collection because NumPy was absent. Run `analyze.py` then `display.py` via the dispatched `dpy`; the latter checks saved rows and adds percentages and the first-page illustration to `output.txt`.

## What it means

A preference for writing 我 cannot by itself distinguish 我 from 我. Earlier heads leave a usable trace of the preceding character in the follower's own key. The head shares describe where that trace enters the key, not independent circuits: a later head can inherit earlier work.

The corrected D09-repl brief reported a 0.35862 top-slot hit rate on natural repeated cues without the direct score. This test identifies a route that survives. It does **not** tell us how much of that rate the route explains. Here the contest was between selected slots, and both would copy the same character.

## Open questions

Does this route still change which character gets copied when the direct score is available and the candidates differ? Can it distinguish predecessors with nearly identical dictionary entries, or is much of the effect a match between broader character classes?
