---
tags: [daughter-eim1, brief, runner-astra]
---
# D78 — Layer 0 reads widely, but the stanza mark has a favorite cue

## Verified

**SUPPORTED.** Among the 114 layer-0 neurons that D02 classified as broad readers, 35/114 (30.7%) pushed the next character narrowly in their own firing moments. At the same positions and strengths, 7.3% of matched Gaussian directions and 12.9% of directions borrowed from other L0 neurons did so. Where the neurons fire does not by itself explain the difference.

**Sample.** D78 used the preregistered runtime fallback. The original sweep logged timing and firing counts before stopping; the shorter run recomputed all neurons. Of 480 stock poems, the first 120 in each set were analyzed: 240 distinct poems, seeds 78000001..78000120 and 78000241..78000360, from `~` at temperature 0.85. There were 19200 prediction steps, counting the prompt but not the last generated character. No poems overlapped D31.

**Test.** At each position where a neuron's activation exceeded 0.10 × its old D21 maximum, compare its natural next-character probabilities with the neuron off **only there**. Recompute the later layer and copy pointer, with the sampler's mask and temperature. Average the signed changes over those positions, then take the positive part. A writer is narrow if one character gets at least 50% of that added mass, or at most 10 characters together get at least 90%. Below 0.001 total added mass the writer counts as inert instead. The 20 Gaussian and 8 borrowed directions per neuron match its write-vector length, activation and positions against the same off state.

| D02 broad readers | Narrow | Gaussian | Lead in percentage points, 95% paired neuron bootstrap |
|---|---:|---:|---:|
| A | 33/114 (28.9%) | 6.9% | +22.0 [+14.3, +30.0] |
| B | 34/114 (29.8%) | 7.4% | +22.5 [+14.7, +30.5] |
| Pooled | 35/114 (30.7%) | 7.3% | +23.4 [+15.4, +31.6] |

Each half cleared both gates: at least 25% narrow, and a lead with lower limit above +10 points and one-sided within-neuron permutation p<0.01 (p=0.0001 in each, 10000 draws). These are disjoint poems, not independent models or control panels: the neurons and directions are the same. The Gaussian placebo failed both gates pooled (3.5% vs 7.5%). Resampling blocks of poems gave a 95% interval of 28.1% to 31.6% for the pooled real share. Restricting to the strongest quarter gave 41.2% vs 11.2% Gaussian.

**Complete fresh census.** With firing cuts recalculated on these poems for the read classification, there were 113 broad readers, 14 context-dependent, 1 multi-character (n30), 0 strict detectors and none silent. Only n84 changed read class from D02. The median number of input characters covering 90% of firings was 55. Random read directions matched for length and projection on the average input were broad almost as often (86.0% vs 88.3% real). Shuffled character labels gave median adjusted explained variance 0.0007 vs 0.6988 real. These are lower medians, as in D02.

Using the frozen activation cut for writes, there were 26 single, 10 few, 92 broad and 0 inert. The 36/128 narrow writers comprised 35/113 freshly broad readers and 1/14 context readers; n30 did not qualify. Their leading targets were 。 (22), `~` (3), 的 (3), 了 (3), 我 (2), 你 (2), 年 (1). Only 6/128 narrowly *removed* probability. Relative to D31, 124/128 retained narrow versus not, and 33/33 narrow in both kept the same top character.

**The missing-cue test, secondary.** In A, select each direction's leading output and the current input character contributing the largest summed increase to it. In B, exclude the firing positions with that input. For writers narrow with the same leading output in both halves, transfer required staying narrow **and** keeping that output first. All had at least 50 moments left. Of the confirmed real writers, 24/31 transferred. Removing the same number of random moments instead gave 99.5% retention.

- The prediction that fewer than half the non-structural writers would transfer failed: 6/10 did, versus 98.4% with random deletion; reversing the halves gave 7/10. For n23, even without 一 as the current input, 年 still got 77.6% of the added mass. At those other moments n23 raised the mean chance of 年 from 10.370% to 12.838%. Likewise n56 still favored 你 without 愛 (59.9% of added mass).
- Structure met the prediction: 18/21 transferred versus 100.0% with random deletion. All the **structural** failures were `~` writers: n8, n106 and n121. Their leading input was 。, accounting respectively for 75.7%, 75.4% and 67.3% of B firing moments but 96.7%, 96.7% and 94.9% of their net increase in `~`. All became broad without 。 and failed transfer in reverse too. In B, n121 still ranked `~` first, but it now took just 19.7% of added mass and 40 characters were needed to reach 90%. This target breakdown is descriptive, not a separate registered prediction.
- Survival alone is not diagnostic: confirmed borrowed writers transferred 104/120 (86.7%). Counting from **all** directions instead, the fractions that both qualified and transferred were 24/128 (18.8%) real, 10.2% borrowed and 4.2% Gaussian.

**Checks.** D31's n23, n62, n25 and n40 records reproduced to printed precision. All 285594 natural reinsertions and the full-prefix intervention checks passed the 1e-9 tolerance. Weight and locked-design hashes were unchanged. In the original run, `census.tsv` has all 128 cards, `by_char.tsv` all 49152 neuron–character rows and `directions.tsv` all 3712 writer directions. `README.txt` explains the files and replay.

## What it means

A neuron can fire on many characters yet concentrate its average push on the same next character across samples. For n23, the push toward 年 goes beyond 一年. For the narrow `~` writers, the concentration disappears when positions reading 。 are set aside. This is about next-step probabilities, not how often the model finishes stanzas in free generation. Excluding a cue selects different contexts; it does not replace a character in an otherwise identical poem. The controls and intervals describe this model and sampler.

## Open questions

Do n8, n106 and n121 favor closing the stanza over starting another line after 。, or do they mainly favor any break? All could look like stanza specialists where `~` already has a high baseline. Separate and joint silencing on the same full-stop prefixes could distinguish these explanations.

## Verification

An independent calculation from the stock weights recomputed changes at all 285594 real firing sites and matched the split totals and cue exclusions. It also checked a subset of matched controls. Reclassifying all 3712 directions from the saved effects reproduced the registered gates, intervals and transfer counts. The stopped run and the reduced restart share the same locked design.

- Corrected the index's “kept their target” to “stayed narrow with the same top target.” The brief's 24/31 transfer count was right. In B after cue exclusion, n15 and n19 kept 我 first and n121 kept `~` first, but each became broad. Conversely, n37 and n103 stayed narrow but changed target. Losing narrowness does not imply losing the top target.
- Made explicit that the halves share directions, that the failure list is for structural writers only, and that the reported medians use D02's lower-median convention. The primary verdict and the registered secondary outcomes are unchanged.
