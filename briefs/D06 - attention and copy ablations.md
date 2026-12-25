---
note_type: project-brief
project_id: daughter-eim1
brief_id: D06
date: 2026-12-24
run: runs/20261224-wave1-D06
tags: [project-brief, miso, daughter-eim1]
---
# D06 — Attention and copy ablations

**Question (preregistered):** when she writes freely, how much do attention head L1H0 and the
pointer (the branch that copies characters already on the page) each contribute to how much
she repeats herself and how sure she is of the next character?

## Verified (run 20261224-wave1-D06: 20 poems per condition, seeds 1..20, temp 0.85)
- Prereg verdict: **PARTIALLY SUPPORTED**. I predicted that either cut would make her repeat
  less and be less sure of the next character. Both hold for the pointer. For L1H0, 20 poems
  show no clear change in either, and 180 fresh poems (seeds 21..200) say she gets slightly
  *more* sure without it.
- Without the pointer, distinct bigrams per poem rise from 0.693 to 0.832, which removes 45% of
  her repeated bigrams (43% on the fresh poems). Entropy rises from 4.295 to 4.647 bits per
  character.
- All changes against the baseline. Bold means the 95% interval excludes 0; the first two rows
  over 20 poems decide the verdict.

| per poem | no L1H0, 20 poems | no L1H0, 180 fresh | no pointer, 20 poems | no pointer, 180 fresh |
|---|---|---|---|---|
| distinct bigrams | -0.042 | -0.013 | **+0.139** | **+0.142** |
| entropy (bits) | -0.223 | **-0.093**, predicted up | **+0.352** | **+0.364** |
| stanza markers `~` | +0.450 | +0.050 | +0.050 | **+0.461** |
| 愛你 | +0.050 | **+0.383**, predicted down | +0.050 | **+0.428**, predicted down |

- The pointer effect is more than extra randomness (exploratory). At temperature 0.90 the intact
  model already samples more randomly than the pointer-less one at 0.85 (3.740 against 3.664
  bits), yet it still repeats more (0.739 distinct against 0.810). It takes temperature 1.00 to
  catch up (0.818).
- Reading identical text, cutting L1H0 lowers entropy by a small, clear amount: -0.124 bits
  [-0.176, -0.073]. It moves the next-character odds much less than cutting the pointer does
  (KL 0.081 against 0.361 bits per character).
- Control: the other layer-1 head, L1H1, matters less still (KL 0.033). Cutting it gave no clear
  change in any of the four metrics over 20 poems; on the fresh poems only 愛你 moved (+0.300).
- **Correction to evening 1.** The claim that L1H0 peaks 3-5 back, with 29.1% of its mass there,
  came from 1 query position in one 21-character line, and 29.1% was the average weight per
  offset; the bucket's total there was 87.3%. Over the baseline's 20 poems L1H0 looks 1 back most
  (40.8%), with 19.7% at 3-5 back.
- Harness: with both switches off, the re-implemented forward matches stock (max log-prob
  difference 0.000e+00, limit 1e-6), and each switch matches an independent route through the
  stock model. Baseline texts equal `common.poem()` on 20 of 20 seeds. D01's copy budget (0.261)
  and evening 1's distinct-bigram figure (34%, pooled over seeds 0..39 and so lower than the
  per-poem numbers here) both reproduce. Deviations are logged in PREREG.md: 1 torch thread, and
  the exploratory checks, which were added after the first run.

## What it means
The pointer accounts for close to half of her repetition. Without it she writes more varied
lines and is less sure of each next character, and raising the temperature is a noisier way to
buy the same variety. The rest of the repetition survives, so the vocabulary branch repeats
itself too.

愛你 is not a copied refrain. I expected it to fade without the pointer; over the 180 fresh
poems it rose from 1.483 to 1.911 per poem. On identical text (exploratory) the vocabulary
branch alone rates 愛 higher (2.97% per step against 2.61%) and follows it with 你 more often
(60.7% against 56.8%). It is what she says by default, and copying dilutes it.

L1H0 does little for either measure; if anything it adds a touch of uncertainty. Nothing here
shows the phrase-rhythm role I had assumed for it, and that guess leaned on the evening 1
figure corrected above.

For option B (game scroll couplets): switching the pointer off at 0.85 is a real lever against
repetition. This run measured variety, not quality. Nobody has judged whether those lines read
better.

## Open questions
- Do the pointer-less poems read better, or only vary more? Worth a side-by-side before D11's
  temperature sweep picks settings for option B.
- Each layer-1 head alone changes little. They may cover for each other; cutting both at once
  would show it (not run, because the queue item says one at a time).
- Zeroing L1H0 also removes its average output, which can overstate its role. Swapping in that
  average instead would separate the two.
- Right after a 。 L1H0 looks further back (32.5% of its mass at 3-5 back, against 16.7% after
  other characters). What is it looking for there?
- Evening 1's other head descriptions rest on the same single position. The re-measured table
  for all four heads is in this run's output.txt.
