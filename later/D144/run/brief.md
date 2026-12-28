---
tags: [daughter-eim1, brief, runner-astra]
---
# D144 — Which 我 opens the line?

SUPPORTED, 4/4. Change only the mark before 我 (“I”) and a different feature lights up: one after the stanza mark `~`, another after a space or newline. A full stop usually fits neither. The same switch did not work at 你 (“you”) or any other character tested. But 吾, another way to say “I”, showed a weaker version below the detection thresholds.

## Verified

**What was frozen.** D94 used a sparse dictionary to describe the model’s final state after reading each character. An “atom” is a direction in that offline dictionary, not a neuron. I recreated both fits from the original poems and code. The old reconstruction scores matched (A 0.92783, B 0.92971), as did the correlations between paired atoms (0.98497 and 0.92823). I kept A’s atoms 71 and 131 and B’s partners 217 and 54, in stanza/whitespace order. I set positive cutoffs on the old discovery poems to maximize F1 for each separator-plus-character event. All choices and dictionary fingerprints were locked in `freeze.json` before generating the test poems.

**Same page, different mark.** I took 640 distinct interior prefixes, one per poem, 320 ending in 。 and 320 in a Chinese character. Each got `~`, space, newline or 。, immediately followed by the same target. A strict swap requires only the stanza detector on for `~我`, and only the whitespace detector on for **both** space and newline before 我. The full stop was tested separately.

| Frozen fit | Strict swaps | Fraction [95% interval] | Space swap alone | Newline swap alone | Neither on 。我 |
|---|---:|---:|---:|---:|---:|
| A | 449/640 | 0.70156 [0.66563, 0.73598] | 0.89062 | 0.70156 | 1.00000 |
| B | 500/640 | 0.78125 [0.74844, 0.81098] | 0.86875 | 0.78281 | 1.00000 |

A only just cleared the registered 0.70 point estimate bar; the required lower bound was 0.50, not 0.70. After prefixes ending in 。 the swap counts were 236/320 and 269/320; after a Chinese character, 213/320 and 231/320. Some forced strings are unnatural, including doubled stops. The test asks what changing that single input does, not how often she would choose it.

It wasn’t just the cutoffs. In A, moving from space or newline to `~` raised the stanza coefficient by 8.98139 or 8.97590. Moving the other way raised the whitespace coefficient by 8.75589 or 6.62142. In B the corresponding changes were 9.14604, 9.15719, 8.41461 and 7.57228. All paired lower bounds were positive. Newline was the harder case.

**Coverage in unmodified writing.** On 2048 fresh stock poems, I counted all 161792 interior positions, not just the highest activations. Recall is the fraction of actual openings caught; precision is the fraction of calls that were right, counting false alarms anywhere in the interior.

| Fit and event | Caught / actual | Recall | Precision |
|---|---:|---:|---:|
| A `~我` | 1484 / 1514 | 0.98018 | 0.99933 |
| A whitespace + 我 | 1332 / 1546 | 0.86158 | 0.99850 |
| B `~我` | 1497 / 1514 | 0.98877 | 0.99933 |
| B whitespace + 我 | 1408 / 1546 | 0.91074 | 0.99646 |

For space the catches were 612/648 and 623/648; for newline, 720/898 and 785/898. Calling **any** nonzero activity a detection would drop A’s precisions to 0.57502 and 0.68618. Natural 。我 gave no calls in A and a single stanza call in B (1/5649). Separately, both stanza detectors caught 207/207 poems beginning `~我`. That is one identical prompt state repeated, not additional evidence from varied histories.

**Does it travel?** On exactly the same prefixes, the fixed pairs made 0/640 strict swaps in each fit at each of 你, 吾, 妳, 一, 愛, 來 and 月. The last group was the closest available non-pronoun match by old frequency and exposure after the two separator classes, not an exact frequency match. Neither fit called its stanza feature on any of the 422 natural interior `~你` occurrences.

For a cutoff-free comparison, average the four signed changes above. At 我 that gave 8.33365 and 8.57253. At 你 it was 0.02220 and 0.01814. The largest response outside 我 was at 吾: 1.98460 and 2.60468, or 0.23814 and 0.30384 of the 我 contrast. All alternatives were below half the 我 effect even at the upper bound of the paired difference test. Thus the full exchange is specific on this panel, not an absolute absence of transfer. Searching the old poems specifically for 你 selected the same atom for both labels within each fit (A 220, B 235); such a pair of high cutoffs cannot swap exclusively. This does not rule out a different code for 你.

**Controls.** I compared single positive detectors chosen on the old data from the 256 real post-ReLU activities and from each fit’s initial random sample of actual state directions, frozen without dictionary updates. Macro F1 averages the two event scores equally.

| Readout | Interior macro F1 | Strict swaps at 我 |
|---|---:|---:|
| Learned A | 0.95733 | 449/640 |
| Learned B | 0.97285 | 500/640 |
| Frozen random states A | 0.72332 | 148/640 |
| Frozen random states B | 0.73579 | 85/640 |
| Real neurons | 0.24749 | 0/640 |

Both fits beat every joint-event comparator on both measures by more than 0.05 with positive paired lower bounds. The random banks already favored the same atom indices before fitting. The real-neuron search picked L1n104 twice, making a strict swap impossible. Giving the neurons a different task, distinguishing just the separators when 我 was already known, selected L1n0 and L0n81. They swapped on 286/640 pages but scored only 0.11780 macro F1 across the interior. These are earlier signals; this is not a test against combinations of neurons.

**Checks.** Stock, copying on, temperature 0.85; no whole poem overlapped the old sample. The full stock replay disagreed on 0/163840 draws. The original weights’ SHA256 and frozen choices were unchanged. Intervals are paired 95% percentiles from 2000 whole-poem resamples, stratified by prefix ending for the forced test, conditional on these fits. No changes to the registered tests. Exploratory recount from the saved tables (`ADDENDUM.md`, `overlap.py`): both fits swapped on the very same 420/640 prefixes and caught the same 1479/1514 natural stanza openings and 1297/1546 whitespace openings at 我.

## What it means

These features tell apart two ways the same word entered the line. A test that asks for one general marker of the preceding separator across characters can miss that distinction. The natural recall shows it is not confined to a few striking peaks, but the whitespace detector misses more newlines than spaces. The input intervention changes the readout; it does not show that the Daughter uses these particular offline directions to decide what to write next.

## Open questions

Does the weaker response at 吾 come from its shared speaker tag with 我, or would a similarly close input vector produce it without that tag? And when a newline fails to trigger the whitespace feature, is the information absent from the final state, or did another direction take its place in the sparse code?
