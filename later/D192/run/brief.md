---
tags: [daughter-eim1, brief, runner-astra]
---
# D192 — What the copy pointer remembers before 。

## Verified

The last character matters most, but all five tested positions matter. Even with the last character fixed and exactly the same earlier characters on the page, the pointer favored the example that had them in the same order. Five is as far back as I tested, not a memory limit.

SUPPORTED, 5/5 registered tests. One extra expectation was wrong: the effect beyond the last character grew rather than shrank when an ordinary Chinese character replaced the full stop.

### Which earlier example gets copied?

Give the model two earlier full stops. One led to a newline, the other to the stanza mark `~`. At a third full stop, compare the two slots immediately after those earlier stops. One is the test slot; the other follows an unrelated phrase. For example, with 唱你的那一 before the test stop, the final lead-in could be 故朵落花也 (none), 故朵落花一 (last only), 唱你的那也 (first four only), or 唱你的那一 (all). These are constructed strings, not a test of fluent Chinese.

The score is the natural log of test-slot copy mass divided by the other slot’s mass. The share is the test slot’s fraction of the pair, averaged over pages. Neither is the probability of writing the sign.

| Matching characters before 。 | Mean log odds | Mean share |
|---|---:|---:|
| None | +0.006524 | 0.501584 |
| Last only | +0.131967 | 0.523991 |
| First four only, last different | +0.075997 | 0.514070 |
| All five | +0.216087 | 0.539106 |

Compared with none, the last alone added +0.125443 nats and the first four alone added +0.069473. With the last already matched, adding the first four gave **+0.084120** [+0.077711, +0.090694], positive on average in 320 of 320 frames. It raised the conditional share by +0.015115. It helped whether the test phrase came first or second, in either sign order. Removing attention head L1H1 from both pointer paths left +0.084674.

### How far back?

Hold the other four characters identical and vary just one on each side. Here is the benefit of agreement over disagreement, counting back from 。. These separate contrasts need not add up.

| Position | Gain in nats | 99% interval |
|---|---:|---:|
| Last | +0.140090 | [+0.127826, +0.152679] |
| Second | +0.045358 | [+0.041333, +0.049869] |
| Third | +0.014705 | [+0.012990, +0.016738] |
| Fourth | +0.008114 | [+0.007136, +0.009240] |
| Fifth | +0.016270 | [+0.014927, +0.017799] |

For the order control, reverse the first four characters independently at the test and final stops. Compare both forward or both reversed against reversing only one. Keeping order aligned gained +0.033307 [+0.030841, +0.035996]. Even swapping just the first two while holding the last three fixed gave an alignment benefit of +0.007668 (descriptive).

### Where the extra wording enters

Each copy slot gets part of its key from the preceding stop and part from the sign itself. The current stop supplies the query. I held the final wording fixed and changed the test phrase from last-only to full match. I then exchanged just the indicated internal states between these pages, keeping positions and copied labels fixed.

| State changed | Gain with other states at last-only | Gain with others at full match | Average |
|---|---:|---:|---:|
| Both earlier stops | +0.061746 | +0.087182 | +0.074464 |
| Both following signs | +0.008332 | +0.016004 | +0.012168 |
| Current stop | -0.019066 | +0.014041 | -0.002512 |

The averages split the +0.084120 gain exactly. Most came through the earlier stops: +0.081911 at the test stop, partly offset by -0.007448 at the other. The current stop’s small average is **not** evidence that the query ignores its own wording. It measures how changing the *history* affected that query; the direction even depends on which keys it faces. Exchanging just the earlier stop states between match and mismatch pages reversed the advantage to -0.064808. Exchanging the query across final wordings as well gave +0.064808; that second sign flip follows from balancing the wordings, not an independent success.

### Beyond punctuation

Replacing all three stops by the same Han character, the extra gain beyond last-only was +0.151403 [+0.139907, +0.163884]. Replacing the two signs as well with distinct Han gave +0.147485 [+0.136264, +0.159482]. Both tests had positive means for 8 of 8 cues (我你愛的來是月花). The two marked slots received 0.538696 of all copying on fully matched all-Han contests versus 0.766127 at full stops. A stronger preference within the pair need not mean more copying from it.

### Design and checks

I crossed the choice of first four and last character independently in the earlier test phrase and final wording, then reversed phrase order and sign order independently. The 320 frames used disjoint groups of generated D77 pages. Each had three mutually disjoint leads; most were uninterrupted runs, others came from stripped text or sampled characters. The 74240 full-stop prefixes and 28160 per transfer condition are repeated measurements. Intervals are 99% paired bootstraps, 5000 resamples of whole frames.

The earlier D122 test pitted a full match against the same match moved to the competing slot. Its older-slot share gain reproduced at +0.08684 (+0.08614 without L1H1). Giving the older example the first four but the newer one the last character, versus the reverse, gave -0.02552. Unlike that contest, the new test always has an unrelated alternative.

A distance-only or last-only rule gave +0.000000 extra gain; a planted +0.020000 was recovered. Stock and head-off forward checks covered 7360 prefixes each. Worst check error 1.688e-14; weights and preregistration hashes unchanged. No protocol deviations. `frames.tsv` and `frame_scores.tsv` hold the materials and paired measurements; `analyze.py` reproduces them with the campaign launcher.

## What it means

The full stop is not a blank bookmark. Its state retains enough about what came before to help distinguish two possible continuations. A last-character lookup misses part of the effect, and unordered overlap misses part too. But a graded preference for matching positions does not establish a rule for recognizing whole phrases, and these fixed contests do not measure how often it changes a freely written poem.

## Open questions

Why did the fifth character back help more than the fourth? In this layout the fifth starts the final phrase immediately after a sign. Does the extra weight follow the start of a line, or stay at that distance from the stop?
