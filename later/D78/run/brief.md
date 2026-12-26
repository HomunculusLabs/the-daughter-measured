---
tags: [daughter-eim1, brief, runner-astra]
---
# D78 — Layer 0 reads widely, but the stanza mark has a favorite cue

## Verified

**SUPPORTED.** Of the 114 broad readers fixed by D02, 35/114 (30.7%) pushed the next character narrowly at their own firing moments. Matched random directions did so 7.3% of the time; directions borrowed from other L0 neurons did so 12.9% of the time. The difference is not just where these neurons fire.

**What was measured.** The preregistered runtime fallback was used before seeing fresh effects: 480 stock poems generated, the first 120 from each set analyzed, all neurons recomputed. That is 240 distinct poems, seeds 78000001..78000120 and 78000241..78000360, from `~` at temperature 0.85, 19200 steps. No overlap with D31. This is a fresh sample from the same model, not a new model.

An own moment means activation above 0.10 × that neuron's maximum on the old D21 corpus. At each moment, compare the natural next-character probabilities with the neuron off **only there**, recomputing the later layer and copy pointer. Average signed differences before taking positive mass. A narrow writer gives one character at least 50% of that mass, or at most 10 characters at least 90%; below 0.001 total mass counts as inert. The 20 Gaussian and 8 borrowed directions per neuron match its length, activation and positions against the same off state.

| Frozen broad readers | Narrow | Gaussian | Lead in percentage points, 95% neuron bootstrap |
|---|---:|---:|---:|
| A | 33/114 (28.9%) | 6.9% | +22.0 [+14.3, +30.0] |
| B | 34/114 (29.8%) | 7.4% | +22.5 [+14.7, +30.5] |
| Pooled | 35/114 (30.7%) | 7.3% | +23.4 [+15.4, +31.6] |

Both halves independently cleared the 25% bar and lower limit above +10 points, with one-sided within-neuron permutation p=0.0001 in each. Treating a Gaussian direction as the real one failed both bars (pooled 3.5% vs 7.5%). Resampling blocks of poems instead put the pooled real share at 28.1% to 31.6%. Restricting to the strongest quarter gave 41.2% vs 11.2% random.

**Complete fresh census.** Reads: 113 broad, 14 context-dependent, 1 multi-character (n30), 0 strict detectors, none silent. Only n84 changed read class from D02. The median number of input characters covering 90% of firings was 55. Random read directions matched for length and projection on average input were broad almost as often (86.0% vs 88.3% real); shuffled character labels gave median explained variance 0.0007 vs 0.6988 real.

Writes: 26 single, 10 few, 92 broad, 0 inert. Of the 36/128 narrow writers, 35/113 freshly broad readers and 1/14 context readers qualified; n30 did not. Their leading targets were 。 (22), `~` (3), 的 (3), 了 (3), 我 (2), 你 (2), 年 (1). Only 6/128 narrowly *removed* probability. Relative to D31, 124/128 retained narrow versus not, and 33/33 narrow in both kept the same top character.

**The missing-cue test, secondary.** In A, pick each direction's leading output and the current input character contributing the largest summed increase to it. In B, exclude all moments with that input. Of writers narrow on the same target in both halves, 24/31 stayed narrow with that target first; deleting the same number of random moments instead gave 99.5% retention. All had at least 50 moments left.

- I predicted fewer than half of the non-structural writers would survive. **Wrong:** 6/10 did, versus 98.4% under random deletion; reversing the halves gave 7/10. For n23, even without 一, 年 still got 77.6% of the added mass. At those other moments, keeping n23 raised the chance of 年 from 10.370% to 12.838%. Likewise n56 still favored 你 without 愛 (59.9% of added mass).
- Structure met the prediction: 18/21 survived versus 100.0% after random deletion. **All the failures were `~` writers**: n8, n106 and n121. Their leading input was 。, accounting respectively for 75.7%, 75.4% and 67.3% of B firing moments but 96.7%, 96.7% and 94.9% of their net increase in `~`. All failed in reverse too. This target breakdown is descriptive, not a separate registered prediction.
- Survival alone is not diagnostic: confirmed borrowed writers survived 104/120 (86.7%). What differs is how often a direction qualifies and survives in the first place: 24/128 (18.8%) real, 10.2% borrowed, 4.2% Gaussian.

Checks: D31's n23, n62, n25 and n40 records reproduced to printed precision. All 285594 natural reinsertions and the full-prefix intervention checks passed the 1e-9 tolerance. Weight and design hashes unchanged. `census.tsv` has all 128 cards, `by_char.tsv` all 49152 neuron–character rows, `directions.tsv` all 3712 writer directions. `README.txt` explains how to read and reproduce them.

## What it means

A neuron can read many characters yet consistently add probability to the same next one. The clearest contrast here is 年 versus `~`: n23's result goes well beyond 一年, while the narrow stanza-mark pushes depend on being at a full stop. This is a statement about the model's next step, not how often it finishes stanzas in free generation. Excluding a cue selects different contexts; it does not replace a character in an otherwise identical poem. The controls and intervals describe this one model and sampler.

## Open questions

Do n8, n106 and n121 specifically favor closing the stanza over starting another line after 。, or do they mainly favor any break? All could look like stanza specialists where `~` already has a high baseline. Joint and separate silencing on the same full-stop prefixes would distinguish those possibilities.
