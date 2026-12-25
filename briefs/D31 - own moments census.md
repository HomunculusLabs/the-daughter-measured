---
note_type: project-brief
project_id: daughter-eim1
brief_id: D31
date: 2026-12-24
run: runs/20261224-wave4-D31
tags: [project-brief, miso, daughter-eim1]
---
# D31 — Own moments census

**Question (preregistered):** D21 found that a third of her broad readers push toward only a few
characters in the places where they really fire. It added its control after seeing that number. Does it
hold on poems no run has looked at, with the control fixed first?

## Verified (run 20261224-wave4-D31: 480 new poems, seeds 3100001..3100480, in two sets of 240; temp 0.85)
The rules are D21's. A neuron's *own moments* are the positions where it is above 0.10 of its maximum on
D21's poems. At each of them I take her odds for the next character as they are, minus the odds with that
neuron off. The average is its push. A neuron writes **narrowly** if one character gets at least 50% of the
probability it adds, or if 10 characters or fewer get 90% of it. The control is 20 random directions per
neuron, each as long as the neuron's own and fired in the same moments just as hard.

**Preregistered**
- Verdict: **SUPPORTED**. Each set had to pass two bars by itself: at least 25% of D02's 187 broad readers
  narrow, and a lead over the random directions whose whole 95% interval lies above 10 points.

| | narrow | random directions | lead in points |
|---|---|---|---|
| D21's 240 poems | 60/187 (32.1%) | 9.4% | +22.7 |
| set A | 58/187 (31.0%) | 9.2% | +21.8 [+15.7, +28.2] |
| set B | 57/187 (30.5%) | 8.8% | +21.7 [+15.7, +28.0] |
| both sets | 57/187 (30.5%) | 9.0% | +21.5 [+15.3, +27.8] |

- I had guessed 28% to 36%. This was not a hard test: the neurons are the same, so it could only catch
  luck in D21's poems or a fault in its control.
- They are the same narrow neurons, too. Of D21's 60, 56 are narrow again, and 249/256 (97.3%) of all her
  neurons stay on their side of the line.
- One by one, 26/187 (13.9%) put a larger share on their top character than any of their 20 random directions
  do. Luck would give 4.8%.

**The neuron's own share of it** (further controls from the prereg, no weight in the verdict)

| direction fired | narrow in own moments | narrow at random places | narrow with a word on top, own moments |
|---|---|---|---|
| the neuron's own | 30.5% | 7.0% | 10.2% |
| another neuron's, same layer | 18.4% | not run | 1.8% |
| random | 9.0% | 0.5% | 1.6% |

- It is a bit more than half. Of the 21.5 points, 9.4 come with her directions in general: fire another
  neuron's direction in the same moments, and 18.4% of those are narrow as well (eight rounds of borrowing,
  13.9% to 23.5%). The other 12.0 [+5.9, +18.4] take the neuron's own direction (p = 0.0001).
- The fit is clearest for words, meaning any character that is not punctuation, a line break or a space. 19
  of the 187 are narrow with a word on top, 5.6 times the rate of borrowed directions. (Over all 256 neurons,
  the count I had preregistered, it is 9.8% against 1.7% for random ones.)
- The other 38 have punctuation on top, 35 of them 。. Here the lead over borrowed directions is +3.7
  points [-1.9, +9.5], which could be luck. (Setting words and punctuation against borrowed directions is not
  in the prereg. It was in the script before the full run.)
- D21 was right that the places matter. Fired just as hard at random places, a neuron's own direction is
  narrow 7.0% of the time.

**n41 and n87 of layer 1** (preregistered; all six predictions held)
- **n41 is about time more than about the moon.** Its push is broad: 月 21%, 年 18%, 歲 18%. Silencing it
  lowers her average chance of 月 by 3.26% of its value [3.01, 3.50] (D18: 3.52%), and no other layer-1
  neuron moves 月 more. L0 n40 adds more of it, though: 12.7 月 per 240 poems in expectation, against 8.9
  for n41, out of 332 she writes.
- **n87 pushes 。, as D21 said**: 63.0% of its push goes there when it is fired everywhere (D21: 63%), and
  69.2% in its own moments. None of its 20 random and 8 borrowed directions is narrow in those places, so
  this push is its own. (D02 calls n87 context-dependent, so it is not one of the 187.)
- D21 asked why a neuron that fires as a stanza opens would push her to end the line. It fires at the start
  of lines in general (D16), and her lines can be very short. 81.3% of its own moments and 94.4% of the 。 it
  adds fall on a line's first two characters. After one character it lifts the odds of 。 from 5.23% to
  5.87%, after two from 25.23% to 25.78%.

**Where my guesses failed**
- L1 n99, D21's 名字 neuron, just misses: 字 gets 49% of its push. The other three word finishers hold (n51
  and n117 on 見, n57 on 裏).
- I expected single pushes to be equally concentrated for her neurons and for random directions, with the
  whole gap coming from the averaging. Part of it is there from the start: 51.2% of a single push goes to its
  top character for hers, 46.3% for random ones. After averaging it is 34.8% against 26.0%.

**Other cut-offs** (planned checks, her neurons against random directions)
- If a third of the push were enough: 48.7% against 26.4%. If it took two thirds: 24.6% against 4.5%.
- In the strongest quarter of each neuron's own moments: 42.2% against 13.9%.
- With the maxima taken from the new poems, or the broad readers picked again on them: 30.5% and 30.6%,
  against 9.0% both times.
- Resampling the poems moves her share between 29.4% and 32.6%. Ten neurons are too close to call, n99 among
  them.

**Added after the run** (logged in PREREG.md; the verdict uses none of it)
- For 9 of the 19 the word gets at least half of the push: 我 (L0 n15, L0 n19, L1 n4), 你 (L0 n56, L1 n30), 年
  (L0 n23, L1 n90), 了 (L0 n62), 見 (L1 n51). That is 4.8% of the 187, against 1.3% for borrowed directions.
- Where the 38 fire, 24% of the borrowed directions are narrow on punctuation too. Where the 19 fire, 7% are
  narrow with a word on top.
- One of n41's 20 random directions pushes 月 harder than n41 does. On 月, 年 and 歲 together none comes
  close: +0.40 points at best, against +1.09.

Checks: on D21's own poems my code returns its stored sweep (largest difference 7.2e-18) and D18's -3.11%
for n41. crosscheck.py recounts seven neurons and n87's line positions with separate code and agrees.
Weights unchanged. The limits are D21's: the same neurons, one prompt, one temperature, her own poems only.

## What it means
D21's late control was sound, and its number stands. About three in ten of her broad readers narrow down to a
few characters in the places where they fire.

How much that says about a neuron depends on the character. If it is 。, not much, because where those
neurons fire one borrowed direction in four comes out the same way. n87 is an exception. If it is a word, it
says more, because other directions rarely end up on one. The nine above are the ones to look at next.

For the lane: own_census.tsv in the run folder has a row for every neuron, with how many of its random and
borrowed directions are narrow in the same places. Check it before naming a neuron after what it writes.

## Open questions
- Do the word neurons change what she writes? D32 is testing n51 and n117 on 聽見. Next I would take L0 n23
  (年 76%) and L0 n62 (了 63%): switch each off and count 一年 and 來了.
- L0 n40 adds more 月 than any other neuron, while most of its push goes to 。 (55%). One for D37.
- Why do her directions as a group lean toward punctuation where they fire? Borrowed ones are narrow on it
  16.6% of the time, random ones 7.5%.
