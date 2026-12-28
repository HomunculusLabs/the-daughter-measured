---
tags: [daughter-eim1, brief, runner-astra]
---
# D126 — After 。, these neurons mostly say “break here”

## Verified

The three neurons make a break more likely. They also tip the choice toward `~`, the stanza mark, rather than a newline or space. But other full-stop readers can tip that choice about as far when given the same strength. **REFUTED** was my prediction of a special advantage for `~` over those controls, not the existence of a shift.

With copying on, silencing L0 n8, n106 and n121 together took the chance of `~` from 24.0170% to 20.2544%. Newlines and spaces fell too. Of the trio’s +3.7627 percentage points for `~`, +3.4418 came from making any break more probable and +0.3209 from changing which break. That is 91.4718% on the first side. With copying off, the split was +4.1891 and +0.9495 out of +5.1386.

I used all 7146 full stops at prediction steps in 512 fresh stock poems; 511 poems contributed. Each began with `~` and continued for 80 characters at temperature 0.85. I held the text fixed, silenced only the selected activations at the current 。, then recomputed everything downstream. Pointer off means no copying at that prediction, not a different set of poems. Nothing was selected by the character that actually came next.

For each prefix, B is the probability of any break; Q is the probability of `~` divided by B. I averaged those shares, not the counts of sampled breaks. The split above uses the exact product `P(~) = B × Q`: each change times the midpoint of the other factor, before averaging. All changes below are **intact minus muted**, in percentage points. Intervals are paired 95% bootstrap intervals over poems, not over neurons.

| Copying | Measure | Intact % | Trio muted % | Trio contribution [interval] | Excess over native groups | Excess at equal strength [interval] |
|---|---|---:|---:|---:|---:|---:|
| On | Any break B | 43.3051 | 38.1290 | +5.1760 [+5.0339, +5.3154] | +5.0793 | +4.5924 [+4.4729, +4.7098] |
| On | Stanza share Q | 66.7946 | 65.1994 | +1.5951 [+1.4801, +1.7056] | +0.9626 | +0.0043 [-0.0434, +0.0507] |
| Off | Any break B | 39.8642 | 34.1180 | +5.7462 [+5.6612, +5.8298] | +5.7021 | +5.5256 [+5.4345, +5.6194] |
| Off | Stanza share Q | 72.5673 | 69.8332 | +2.7341 [+2.6368, +2.8326] | +1.7902 | +0.2136 [+0.1883, +0.2393] |

**Why the controls matter.** The corrected D78 census found these writers lost their narrow focus when full stops were excluded; n121 still ranked `~` first. I used its read-side data to select other neurons that caught a majority of full stops and devoted a majority of their firings to them. Only n30 came close to the trio’s coverage. I muted each reader and averaged over the 15 other-reader triples containing n30. The trio beat every native triple on Q, even in the wider set of 35. But its mean change to the hidden vector was much longer: 0.279086 versus 0.124164 for the main panel.

So I also removed the trio and restored its exact vector length at each stop, using each control group’s direction instead. These are artificial replacements, not natural firings. With copying on, 7/15 matched or exceeded the trio’s Q effect; without copying, 6/15 did. For B it was 0/15 both ways. The registered test required the lower interval end above +1.00 point for the joint effect and both advantages, with positive estimates in each half. B passed in both modes. Q passed in neither: both equal-strength advantages were below the bar. The pointer-off advantage is small but positive. Calling this *only* a generic break signal would also be wrong: Q itself moved by more than the bar both ways.

**Additivity.** In each column the joint change was a little larger than the sum of the separate changes. All residuals were inside the registered practical tolerance (the larger of 0.50 point or 10% of the sum of absolute single effects), not exactly zero.

| Contribution | B on | Q on | B off | Q off |
|---|---:|---:|---:|---:|
| n8 | +1.8437 | +0.4072 | +2.0176 | +0.7583 |
| n106 | +0.8627 | +0.5790 | +1.0824 | +0.9725 |
| n121 | +2.1481 | +0.4519 | +2.3338 | +0.7587 |
| Joint minus sum | +0.3216 | +0.1571 | +0.3124 | +0.2447 |

**Checks.** Stock probabilities agreed at every stop. Direct unpadded recomputation on 32 prefixes across 66 conditions differed by at most 1.55e-15 with copying and 1.11e-15 without. The saved probability cells reproduced 26 summary estimates. The first attempt stopped on a tuple/list comparison before reporting effects; the rerun used the identical saved draws and checked exact ordered coverage. PREREG.md logs that repair and the historical calibration. The model and locked design hashes were unchanged.

## What it means

The trio’s distinctive effect here is on whether to break. Its smaller tilt toward a stanza survives without copying and actually grows. This is about the next decision on the same page, not the length of freely written stanzas. The strength comparison tests a direction in the model’s hidden state; it does not show that the control neurons naturally supply a substitute.

Copying can even reverse the tilt. On 525 stops from 93 poems where earlier 。 had been followed by whitespace but never `~`, the trio raised B by +4.6243 points yet **lowered** Q by -0.9713 with copying. Without copying, Q rose +3.3309. In an exploratory breakdown, swapping the intact and muted vocabulary scores separately from the copy scores and averaging the two orders gave +2.3503 from vocabulary and -3.3215 from copying for Q. Where earlier 。 had been followed by `~` but never whitespace, the copy term was +1.8678. Those histories differ in more than their punctuation; the contrast is a lead, not a controlled change of history.

## Open questions

Does the trio increase the amount copied from earlier full-stop continuations, or change which earlier continuation wins? And why does n106 give the smallest boost to any break but the largest tilt toward `~` among the three?
