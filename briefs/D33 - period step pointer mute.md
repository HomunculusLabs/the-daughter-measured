---
note_type: project-brief
project_id: daughter-eim1
brief_id: D33
date: 2026-12-24
run: runs/20261224-wave4-D33
tags: [project-brief, miso, daughter-eim1]
---
# D33 — Period-step pointer mute

**Question (preregistered):** the pointer is the part of her that copies characters from earlier in the
poem. Switch it off for one step only, the one right after a 。, where she either ends the stanza with a
`~` or goes on. Do long stanzas close again? Does the pointer keep helping everywhere else? And does a
reader lose anything?

**Short answer:** long stanzas close almost as often as with no pointer at all, and at line ends the
pointer works on as before. But much of what it does on those other steps is repetition, so the poems
still repeat more than without it. Whether a reader loses by that stays open: against pointer off I
chose the muted poem in 37 of 90 pairs, and I could tell the two apart. For option B, leave the pointer
off altogether. The reader was me, a language model, not a person.

## Verified (run 20261224-wave4-D33: 5000 seeds, 3300001..3305000, each written four ways, temp 0.85)
A *late* 。 stands 41 to 79 characters after the last `~`. *Muted* means pointer off only where she
stands on a 。. The last column is the reverse, pointer on only there. Brackets are 95% intervals.

| | pointer on | **muted** | pointer off | on only after a 。 |
|---|---|---|---|---|
| late 。 followed by `~` | 11.8% | **29.9%** | 32.2% | 14.8% |
| any 。 followed by `~` | 23.7% | **28.6%** | 29.5% | 25.4% |
| first stanza closed within 40 characters | 82.2% | **91.1%** | 91.9% | 83.6% |
| poems of 5000 that never write another `~` | 447 | **75** | 42 | 316 |
| any 。 followed by a line break | 10.7% | **4.7%** | 4.7% | 10.0% |
| while she writes a 。: top copy target is an earlier 。 | 0.702 | **0.693** | no pointer | no pointer |
| while she writes a 。: copied share of its probability | 0.410 | **0.375** | no pointer | no pointer |
| lines that repeat an earlier line | 0.103 | **0.067** | 0.024 | 0.029 |
| distinct bigrams (variety) | 0.683 | **0.738** | 0.819 | 0.796 |
| stutters per poem (也也, 的的) | 0.456 | **0.446** | 0.075 | 0.076 |
| 愛你 per poem | 1.447 | **1.538** | 1.783 | 1.711 |

**Preregistered verdict: PARTIALLY SUPPORTED**, 2 of 3 predictions.
- Held: the closure opens. The mute gives back 0.89 [0.78, 1.01] of the late closing that the pointer
  takes away (bar: two thirds).
- Held: line ends keep the pointer. The two copying rows in the table stay at 0.987 [0.980, 0.993] and
  0.915 [0.907, 0.923] of their value with the pointer on (bar 0.80).
- Failed: a reader does not lose by it. The interval for how often I choose the muted poem had to stay
  above 0.35. Against pointer on it does, 0.556 [0.453, 0.654]. Against pointer off it does not, 0.411
  [0.315, 0.514].

**The reading.** Unlabelled pairs from different seeds, with D24's question: which one would I rather
hand to a reader?

| | muted one preferred | I picked out the muted one |
|---|---|---|
| whole poems, against pointer on | 50 of 90 | 55 of 90 |
| whole poems, against pointer off | 37 of 90 | 72 of 90 |
| one stanza each, against pointer on (exploratory) | 28 of 50 | 27 of 50 |
| one stanza each, against pointer off (exploratory) | 51 of 100 | 56 of 100 |

- For whole poems the blind failed by my own rule, against pointer on only just. Both preferences are
  leads, not findings. Against pointer off I chose the muted poem in 28 of the 72 pairs where I had
  spotted it, and in 9 of the 18 where I had not.
- So I also read single stanzas. There I could not tell them apart, and against pointer off neither
  side wins (0.510 [0.413, 0.606]).
- 120 of 180 muted poems read well, against 46 of 90 with the pointer on and 64 of 90 with it off.
- D24's question ignores layout, so closing a stanza earned the muted poems nothing.
- Does she stop in good places? I marked 60 unlabelled stanza endings of each kind. 31 work as an ending
  with the pointer on, 33 muted, 30 with it off.

**Which steps do what.** The four arms split each effect of switching the pointer off:

| effect of switching it off | where she stands on a 。 | on all other steps |
|---|---|---|
| late 。 followed by `~` (share) | **+0.177** | +0.027 |
| stutters per poem | -0.005 | **-0.376** |
| lines that repeat an earlier line | -0.020 | **-0.058** |
| lines that open like an earlier line | -0.069 | -0.060 |
| distinct bigrams | +0.039 | **+0.097** |

**Line ends**
- After a 。 the muted poems go on just as pointer-less ones do. Sorted into `~`, line break, space, word and
  other marks, 0.9% of what follows would have to change to match them, against 8.0% to match pointer on.
- After a ？ the pointer stays on, so I expected no change. There is a small one: a `~` follows 15.8% of
  the time, against 13.5% with the pointer on (+2.3 points [+0.9, +3.7]) and 16.4% with it off.
- Lines stay as short as with the pointer on, 3.341 characters on average against 3.320. With it off they
  have 3.552.
- More of the muted stanzas stop without a mark, straight after a word: 6.8% of her `~`, against 2.6% with
  the pointer off and 7.7% with it on (exploratory).
- Over all 。 the muted poems close 0.9 points less often than pointer-less ones. Most of that, 0.84
  [0.61, 1.29], is because they write fewer 愛你。, and a `~` follows those far more often than any other
  。 (65.0% against 24.9%, exploratory).

**Example**, the first seed of the set (3300001), opening only, / for a line break:
- Pointer on: 黃月玉玉玉玉玉玉玉長暖。雲上枝玉玉。香花。花寒。/每年的。/年年年年年，/望/唱你的唱，每年的。 She sticks
  on 玉 (jade), later breaks the line after every 。, and never gets to a second stanza.
- Muted: the same up to 每年的。, stuck 玉 included. Then she writes a `~` and starts a new stanza.
- Pointer off: 黃月玉，愛君來我。都有告訴你？~ Nothing sticks, and the stanza closes after the ？.

**A mistake of mine:** the first run printed REFUTED. A variable name was used twice, so the verdict rule
got the wrong number. With the right one, +18.1 points [+16.2, +20.0] on late 。, the same rule gives the
verdict above. That output is kept in the run folder, and no rule or bar changed.

Checks: the D05, D06 and D22 numbers come back exactly on their own seeds, and every poem on the first
sheet matches the stock generator with the copied part taken out on the muted steps. `crosscheck.py`
shares no code with analyze.py, mutes the pointer a third way and recounts both tables of results and the
reading; only the stutters are not recounted. Everything agrees. One prompt, one temperature, 80
characters per poem, her own poems only.

## What it means
The pointer does two things to her, on different steps. Right after a 。 it keeps a long stanza open,
because it copies what followed the earlier 。 (D27 shows how). On the other steps it makes her repeat
herself. The mute takes away the first and leaves most of the second. So the answer to the queue is yes,
she gets the open closure and keeps the pointer elsewhere, but much of what she keeps is stutters and
repeated lines.

The 0.703 in the queue item did not promise this. It belongs to the steps on which she writes a 。, one
step before the mute acts. That is why the mute could leave line ends alone.

For option B, whole stanzas and poems stay with the pointer off, as D24 advised. I had fixed beforehand
that the mute replaces it only if I prefer the muted poems, and I do not. The counts point the same way.
Pointer off closes at least as well, repeats fewer lines, leaves fewer stanzas without a mark at the end,
and gives D11's recipe more to choose from (0.357 clean couplets per poem, 0.247 muted, 0.201 with the
pointer on).

The mute is for a different wish: her as she sounds with the pointer on, echoes included, but with
stanzas that end. Against pointer on I saw no loss, in whole poems or in single stanzas.

## Open questions
- Is there a real loss against pointer off? Whole poems lean that way, but I could tell them apart. Single
  stanzas, where I could not, come out level. `sheet1.txt` and `sheet3.txt` in the run folder carry no
  labels and can go to a person who reads Chinese (without output.txt, which has the answers).
- If there is one, is it the repetition? My notes say otherwise: where the pointer-less poem won, my main
  reason was "more natural lines" in 42 of 53 pairs. Pairs matched for distinct bigrams would tell.
- Why do the muted poems close a little more often after a ？, where nothing was switched off? They have
  more `~` on the page to copy, 4.362 per poem against 3.673. That would explain it. I have not tested it.
