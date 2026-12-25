---
note_type: project-brief
project_id: daughter-eim1
brief_id: D16
date: 2026-12-24
run: runs/20261224-wave3-D16
tags: [project-brief, miso, daughter-eim1]
---
# D16 — L1 n87, the stanza opener

**Question (preregistered):** what switches neuron 87 of layer 1 on, and is it part of the reset she
goes through after a `~`? That reset has two known parts: she copies little for two characters (D01),
and she is slow to close a stanza that has only just begun (D05).

## Verified (run 20261224-wave3-D16: 1000 poems, seeds 2001..3000, temp 0.85; identical text, n87 on and off)

**Preregistered**
- Verdict: **REFUTED**. n87 is not part of the reset. It does switch on at the start of a stanza, but
  silencing it changes neither part. My bar was a tenth of the effect.

| copy budget when she has just read | n87 on | n87 off | share of the collapse removed |
|---|---|---|---|
| the `~` | 0.1347 | 0.1370 | +0.96% [+0.88, +1.05] |
| the first character after it | 0.1483 | 0.1483 | -0.47% [-0.64, -0.31] |
| anything later in the stanza | 0.2989 | 0.2996 | |

- On D01's own 24 poems the two low spots go from 0.113 to 0.115 and from 0.101 to 0.101.
- Slow closing: when she has just read a 。, n87 is off (mean 0.001). Silencing it removes -0.01% of
  the effect.
- The test can find a carrier. Swap the `~` itself for a 。 and 97% of the collapse disappears at that
  step, 28% at the next.

What switches it on:
- A break right before the current character. With the `~` there n87 averages 0.398, with an ordinary
  character in that place 0.151 (ratio 0.378 [0.348, 0.407], bar 0.50).
- Any break will do. In the same place a line break keeps 0.888 of the value, a space 0.833, and a 。
  gives 1.228. By my naming rule (0.80 or more) it opens lines, not stanzas.
- 73% of the difference arrives through L0H0, a head in layer 0 that looks at the last few characters.
- The character itself matters about as much: at the start of a stanza n87 averages 0.68 on 月 and
  0.25 on 你.

Planned checks, all in line with that:
- No neuron does it alone. None of the 256 passes the bar; the largest, L1 n43, removes 3.1%. The 13
  layer-1 neurons with n87's profile, silenced together, remove +2.6% and -2.5%, no more than random
  sets of 13.
- Held at 3 times its maximum at every step, n87 moves the budget later in the stanza from 0.2989 to
  0.2973.
- When she writes with n87 off, 571 of 1000 poems come out identical. The share removed is +2% [-1, +4]
  and -1% [-5, +2], and she writes 3.810 `~` per poem instead of 3.833.
- What it does do is small: after a stanza's first character her odds of a 。 are 6.96% with n87 and
  6.12% without.

**Added after the first run** (logged in PREREG.md under Deviations; the verdict uses none of it)
- n87 is also on where nothing collapses. On the first character after a line break it averages 0.332
  (0.396 after a `~`), and the copy budget there is 0.289, against 0.148 after a `~`.
- It adds up breaks. 88.2% of these stanzas open after two in a row, 。 and `~`. Without the 。 it keeps
  0.67 of its value, without the `~` 0.37, without both 0.02. A `~` still counts for most: put in place
  of another break inside a stanza, it raises n87 by a factor of 1.16 (line break) to 1.85 (，).
- **The slow closing belongs to L0H0**, to one link: from the 。 back to the `~` that opened the
  stanza. Cut only that, and in stanzas of 1-5 characters her odds of a `~` after the 。 go from 17.8% to
  33.5%, 108% [104, 114] of the gap to stanzas of 6-20. The same cut in any other head gives 5% at
  most. Cut L0H0's strongest other link instead and the odds move the other way, by -28% of the gap in
  these stanzas and -29% in the older ones. (Pointer off, as in D05. I had guessed a far-looking head.)

| characters since the `~` | L0H0's attention on it | odds of closing after a 。 | with that link cut |
|---|---|---|---|
| 2 | 73.5% | 12.4% | 30.8% |
| 3 | 70.8% | 16.5% | 34.2% |
| 4 | 57.7% | 18.4% | 33.5% |
| 5 | 46.7% | 21.6% | 34.1% |
| 6-7 | 31.4% | 28.2% | 36.5% |
| 8-10 | 18.3% | 30.7% | 35.8% |

- The copy collapse has no such address. On the first character, L0H0's look back at the `~` carries
  19% [17, 20] of it. On the `~` itself the two largest shares are 38% for the `~`'s own vector and 25%
  for L0H0 (first 400 poems, `~` swapped for 。 one part at a time; in the reverse swap -34% and -33%).

Checks: my forward matches stock on all 1024 poems (max log-prob difference 0.000e+00), and the n87
switch matches a weight copy with its output column zeroed (0.000e+00). D01's 0.261, 0.113 and 0.101 and
D02's 0.38 and 0.09 come back. Other ways to measure the main result (n87 at its average instead of 0,
opening stanzas included, log-odds) give +1.97% at most. crosscheck.py rebuilds the model step by step
from the raw weights and finds the same main numbers. One prompt, one temperature, her own poems only.

## What it means
n87 was at the scene, not at work. D02 measured it correctly, but what it reports is that a line has
begun, and at line starts without a `~` she copies as usual. It gets the news from L0H0 and does
almost nothing with it.

The reset is two things with different owners. The slow closing is a single look back. While L0H0
still sees the `~` she holds back, and as it moves out of view she returns to closing after about
every third 。. That is the habit D05 described, and this answers its question about n87. The copy
collapse is spread out: part of it is the `~` itself, part is L0H0, and no single neuron will explain
it.

For option B: n87 is no use as a switch. L0H0's link could be one, for stanzas that may close early,
but so far I have only her odds, not poems written that way.

## Open questions
- Does she write shorter stanzas with that one link cut, and do they still read well? The odds were
  measured on text she wrote with the link in place. A candidate for the queue.
- What makes up the rest of the collapse on the first character? Swapping the `~` brings back only 28%
  (a line break in its place 35%). The opening characters differ too: she has read 48.0% of them
  before, against 59.5% later in the stanza, and when she has, the budget is still lower (0.217
  against 0.350). Feeds D25.
- On the `~` the two heads of layer 1 pull against each other. Silencing them changes the collapse by
  about the same amount in opposite directions (share removed, in percent: L1H1 +16.8, L1H0 -16.9).
  What are they looking at there?
