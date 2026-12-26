---
tags: [daughter-eim1, brief, runner-astra]
---
# D07-repl — Effective dimensionality with the wrong history

## Verified

REPLICATED, 3/3 fresh criteria. The surprise was in the control: pairing a character with another poem’s history made it harder to predict, yet the final states spread across more effective dimensions.

Original run: runs/20261224-wave1-D07. All 13 of 13 anchor checks passed at the published precision. I regenerated seeds 1..100 from stock weights, tapped states at the normalization calls and measured participation ratio (PR) by SVD. On the first 10 poems I kept all 810 positions, including ~ and the last draw. The embedding table scored 42.3 of 128. Random directions with the same centered row lengths gave 93.9 for the dictionary and 11.8 on those characters.

Fresh replication: 300 poems, seeds 737102501..737102800, same ~ prompt, 80 draws, temperature 0.85. I rebuilt the tables, attention, layers and pointer readout from the weights and computed PR from the trace and squared entries of the centered scatter matrix. On fresh pages the largest absolute log-probability difference from stock was 1.066e-14. Deliberately exchanging the heads’ position tables on the fixed test input gave 3.303368776e+00. The independent reader also matched stock on 450 literal hybrid prefixes (maximum state error 2.220e-15).

PR measures how evenly variance spreads across directions. It equals the square of the sum of the covariance eigenvalues divided by the sum of their squares. The final column is measured after RMS normalization.

| Sample | Input | After L0 | After L1 | Final |
| --- | ---: | ---: | ---: | ---: |
| Original first block, reproduced | 8.1 | 11.6 | 14.3 | 16.7 |
| Original block means, reproduced | 7.8 | 11.3 | 14.2 | 16.4 |
| Fresh block means | 7.75673 | 11.15594 | 14.01980 | 16.07704 |
| Fresh isolated characters, same frequencies | 7.75673 | 10.54859 | 11.27825 | 10.25277 |
| Fresh mismatched histories | 7.75673 | 11.09803 | 14.26097 | 16.99847 |

Each block contains 10 poems. All 30/30 fresh blocks stayed at or below 32 throughout and cleared the original expansion bar: both layers at least 1.10 times input. The largest difference between corresponding fresh and published averages was 1.96925%.

Character counts. Pool the fresh poems instead of averaging blocks and input PR is 7.91604. Give each of the 355 observed types equal weight and it is 41.85396, near the whole dictionary’s 42.29889. The matched random-direction averages were 12.13460 on the pooled poems and 93.92786 on the dictionary.

Scrambled layers. I fixed the texts, embeddings and position tables, then independently shuffled entries within each layer matrix. On mean ratios, 97/99 scrambled stacks passed the old expansion bar. But 0/99 matched the trained mean PR after either layer or at final normalization (plus-one p=0.01 at each depth). Final control mean 12.31990, maximum 13.62987. This tests scrambling, not other trained models.

New control. At each position I kept the actual prefix and substituted just the current character from another poem at the same position. The next test starts again from an intact prefix. All 9 rotations per block keep the exact character counts by position. This made the current character harder to predict from the prefix: raw loss went from 2.37806 to 5.49122 nats, an increase of 3.11317 [3.06004, 3.16583]. Yet 270/270 rotated blocks passed the expansion bar, as did 30/30 blocks of isolated characters.

The final PR was higher on mismatches. In percent of natural PR, natural minus mismatched was -5.74348 [-6.30454, -5.20422], outside the preregistered ±5% band. Before the final normalization that contrast was only -1.72330 [-2.31059, -1.16477]. Intervals are 95% paired bootstrap intervals over whole blocks, averaging rotations first.

Receipts: output.txt, anchor.jsonl, fresh.jsonl, blocks.tsv and shuffles.tsv. Weights and preregistration hashes matched start to end. No samples, code or results reused from the interrupted attempt. Preregistration deviations: none.

## What it means

The drop from dictionary to page comes mostly from how often she uses each character, not which types are absent. The trained layers spread the states out more than the scrambled layers do. But even isolated characters clear the old expansion bar, so passing it cannot establish that context caused the rise.

The mismatch test concerns her own generated text. Loss scores the character from its preceding prefix; PR describes the states after reading it. We have not shown that a wider state spread helps or hurts the next prediction, or counted how many features she needs.

## Open questions

Why does the gap widen after normalization? Does an unexpected 。 point in less consistent directions than an expected one, or does the change span many characters?
