---
tags: [daughter-eim1, brief, runner-astra]
---
# D94 — A dictionary of her own features

PARTIALLY SUPPORTED, 2/3. Six directions at a time reconstructed 0.92783 of the variation in her final state. They also beat individual neurons at matching the supplied tags, but that advantage disappeared when each tag’s most common character was left out. No general history detector met the replication rule.

## Verified

**Setup.** D70’s stock, pointer-on text: 1920 poems at temperature 0.85, split by seed into 640 each for fit A, independent fit B and test. No whole poem crossed splits. We used the 80 states after the forced `~` in each poem, giving 51200 held-out positions. The final normalized state feeds both vocabulary and copying. The reader matched stock log probabilities and both layers’ ReLUs exactly on the gate. Stock regenerated 6/6 sampled poems. The weights’ SHA256 matched before and after; no model training or edits.

**Reconstruction passed.** From a mean-centered 128-dimensional state, matching pursuit chose at most 6 nonnegative coefficients on 256 unit directions. We alternated coding and direction updates for 16 passes, without labels. Held-out fraction of variation explained, relative to predicting the training mean:

| Representation | Overall | Within the same character | Readout KL, nats |
|---|---:|---:|---:|
| Learned A | 0.92783 | 0.79535 | 0.029519 |
| Independent B | 0.92971 | 0.80058 | — |
| Frozen random training states, A’s initialization | 0.82584 | 0.59762 | 0.100600 |
| Signed PCA, strongest coefficients per state | 0.66546 | 0.32856 | 0.265121 |
| MLP write directions, same sparse coder | 0.57868 | 0.21991 | 0.281029 |
| Signed input descriptor directions, same coder | 0.54292 | 0.06521 | 0.367068 |
| Character lookup, training averages | 0.72233 | 0.00000 | 0.262580 |
| Dense linear decode of all 256 ReLUs | 0.89804 | 0.69756 | 0.061010 |

The strongest frozen random draw was another sample of actual states, 0.83991. Covariance-matched Gaussian draws peaked at 0.67538 and isotropic draws at 0.25132. A’s paired gap over the best frozen draw was +0.08791 [0.08652, 0.08934]; over PCA, +0.26237 [0.26058, 0.26438]. Intervals here and below are 95% from 1000 resamples of whole test poems, conditional on the fits.

Within-character scores remove each test character’s mean separately from truth and reconstruction. KL compares stock to the raw next-character distribution after replacing all analyzed states together, recalculating the pointer as well as vocabulary on the original text. The dense ReLU decoder gets a different, earlier signal; it’s a reference, not an equal-input contest.

**Tag matching passed, with a catch.** For each eligible on/off tag of the current character, select the single most positively correlated activity on fit A; report Pearson r on test, averaging equally over 80/96 eligible tags. Each bank offered 256 candidates. Learned features scored 0.53755, real ReLUs 0.47528 and frozen random-state codes 0.42936. The respective gains were +0.06227 [0.05683, 0.06747] and +0.10819 [0.10148, 0.11611]. Reassigning cards among similar-frequency character types and reselecting matches already gave a high 0.48945 mean, but none of 199 shuffles reached the observed result (maximum 0.51918).

Keep the same matches, omit each tag’s most frequent training member from its test positions, and the means become 0.24760, 0.25908 and 0.26088. For instance, atom 212 matched the night row 20 at 0.76033, but without 月 it scored 0.00929. In contrast, atom 101 matched row 40 at 0.88604 and still scored 0.87095 without 梨. Its top 100 included 梨, 玉, 白 and 青. These are examples, not a test on unseen character types.

**Replicable history atoms failed: 0/10.** We removed current-character means from both labels and activations, and independently chose a signed feature for each history question in each fit. For preceding 愛 the test correlations were 0.47941 and 0.80081, but the two features correlated with each other at 0.58823, short of 0.60. Preceding `~` also came close (0.46713 and 0.42290; mutual 0.57955). The rule required at least 0.40 in each fit, mutual agreement and a within-character shuffle check for distinct features on at least two probes. Signal was present, but not stable enough by that rule. The best real neuron for preceding `~` scored 0.54494, the frozen code 0.29501.

**Exploratory reading of the atlas.** Of 256 atoms, 41 had a fit B match at r ≥ 0.70 but neither a single neuron nor a current tag at r ≥ 0.50, using training-selected positive matches. In 23/41, the top 100 activations shared the same current or preceding character. Atom 71’s top 100 were all `~我`. Atom 131’s were all 我 too, but after a space in 92 cases and a newline in 8. Their respective matches across fits scored 0.98497 and 0.92823. These are selected peaks, not recall estimates or evidence of causal control.

## What it means

The dictionary preserves more than character identity. It retains much of what changes between occurrences of the same character, even when its individual directions do not line up across fits. The 我 examples suggest why the broad history test can fail: a feature can distinguish how a particular word entered the line without detecting that kind of line opening for every word. The tag result cuts the other way: a feature can look like “night” just by tracking 月.

The feature numbers name directions in this offline fit, not neurons in the Daughter. `features.tsv` gives every atom’s partners and peak contexts; `tags.tsv` gives the converse search and the omitted-character scores. `output.txt` contains both tables and the labeled exploratory appendix. `PREREG.md` and `ADDENDUM.md` separate predictions from observations.

## Open questions

On the same prefix ending in 我, does changing only the preceding separator exchange the two 我 features? Does the distinction transfer to 你, or are these specific character pairs? For the tag matches that survive omission, can they detect a member excluded from dictionary fitting altogether?
