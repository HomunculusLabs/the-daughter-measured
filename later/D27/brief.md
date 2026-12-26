---
note_type: project-brief
project_id: daughter-eim1
brief_id: D27
date: 2026-12-24
run: runs/20261224-wave4-D27
tags: [project-brief, miso, daughter-eim1]
---
# D27 — Pointer vs endings

**Question (preregistered):** without the pointer (the branch that copies characters already on the
page) she closes more stanzas and writes more 愛你. Is that the pointer at work in the moment she picks
the next character, or is the page simply a different one by then? And how does it hold a `~` back: does
it block the `~`, or vote for something else? Proposed by Astra, via the owner.

**Short answer:** it happens in the moment. The pointer has nothing against `~`. After a 。 it copies what
followed the earlier 。 on the page, and late in a stanza that is almost never a `~`. The page counts only
through what it gives the pointer to copy, but that makes up about half of the hold. 愛你 also rises in the
moment. Shorter stanzas have nothing to do with it.

## Verified (run 20261224-wave4-D27: 5000 seeds, 2700001..2705000, each written four ways, temp 0.85)
*Odds* are what she samples from. *Late* means 41 to 79 characters after the last `~`. The *effect of the
pointer* is her odds with it minus her odds without it after exactly the same text, in points. Brackets
are 95% intervals.

Preregistered verdict: **SUPPORTED**. All four predictions held: endings are direct (part 1), `~` is not
blocked and copying is what holds it back (part 2), 愛你 is direct as well (part 5).

**1. Endings.** The same prefixes, read with and without the pointer:

| odds of `~` after a late 。 | read with it | read without it |
|---|---|---|
| page written with the pointer | 11.2% | 31.0% |
| page written without it | 21.4% | 31.9% |

- With the pointer out of the picture the two kinds of page are alike: +0.8 points [-0.3, +2.0].
- Corner to corner it is 20.7 points. The hold the pointer has on any page makes 10.5 of them, the extra
  hold on pages it wrote itself 9.4.
- My registered measure averages the two ways of splitting this: a direct share of 0.73 [0.70, 0.77], bar
  two thirds. The two ways alone give 0.96 and 0.51, so trust the table more than the average.
- Over all 。, not only late ones, the share is 0.66 [0.63, 0.68], just under that bar.

**2. How it holds a `~` back**
- Not by blocking it. Where some earlier 。 led to a `~` and others to something else, the `~` gets 0.342 of
  the weight the pointer puts on those followers. Going by distance alone it would get 0.296.
- By copying what came next. I took one late 。 in each of 1786 poems and changed only what stands after
  the earlier 。 of that stanza:

| after each earlier 。 | effect on `~` | effect on a line break |
|---|---|---|
| as she wrote it | -19.2 | +17.2 |
| a `~` | **+29.7** | -4.1 |
| a line break | **-34.6** | **+69.6** |

- Keep the pointer from copying what followed the earlier 。 (any `~` excepted), and 0.73 [0.72, 0.75] of
  the lost odds come back. Take the same number of other characters away from it, the heaviest there are,
  and it is 0.05.

**3. The 91.3% in the question holds only late in a stanza.** It comes from D05's 8.7%, which is the
closing rate after a *late* 。.
- Over all 。 she closes after 23.7%. After late ones it is 11.1% [10.3, 11.9] here, so 8.7% was a bit low.
- Of what followed the earlier 。, 75.5% is something other than a `~`; late in a stanza 95.3%.
- In the first 5 characters of a stanza the pointer helps her close, 17.8% to 21.8%. There the 。 before
  this one had a `~` behind it 87.0% of the time.
- Of all copying, 4.8% goes to a `~` (they are 10.5% of the page). After a 。 it is 14.5%, after a late one
  1.7%.

**4. The effects the queue asked for**, on pages written with the pointer:

| effect, in points | on `~` | on 。 | on 你 |
|---|---|---|---|
| after a 。 (69781 places) | -5.18 | +0.05 | -0.74 |
| after 愛 (10453) | +0.08 | +5.14 | -5.06 |
| after any other word (271346) | +0.30 | +2.32 | -0.12 |

**5. 愛你.** Two mixed ways of writing separate the endings from everything else:

| | with the pointer | only `~` decided without it | all but `~` decided without it | no pointer |
|---|---|---|---|---|
| 愛你 per 1000 characters | 17.96 | 17.67 | 23.13 | 22.53 |
| `~` per poem | 3.72 | 4.12 | 4.01 | 4.10 |
| first stanza closed within 40 characters | 82.4% | 91.1% | 87.7% | 92.9% |
| distinct bigrams | 0.683 | 0.696 | 0.818 | 0.818 |

- Freeing the endings brings no 愛你. They account for -0.10 [-0.16, -0.05] of the rise. Measured as in
  part 1, the direct share is 0.86 [0.82, 0.91], from 1.07 and 0.65 for the two ways.
- 愛你 is up at every distance from the last `~`, by +2.70 to +12.21 per 1000. Per stanza it goes from 0.305 to
  0.353.
- The pointer lowers both halves: 愛 from 3.20% to 2.68% per step, 你 after it from 73.33% to 68.27%. The
  second costs 15.3 points where the previous 愛 led to something else, and 0.9 where it led to 你.
- The other direction exists but is small. A `~` follows 愛你。 54.5% of the time and any other 。 20.8%.
  Having more 愛你。 explains 0.18 [0.16, 0.20] of the extra closing.

**Exploratory**, added after the verdict and logged in PREREG.md
- What takes the place of a late `~` is, on average, a line break or a space (5000 new poems). Those two gain
  1.17 [1.12, 1.22] times what `~` loses; words lose 3.2 points.
- It depends on the page. A third of late 。 (33.1%) stand in stanzas laid out in lines, meaning that a
  line break or space followed at least half of the earlier 。. There the pointer lifts the line break from
  14.8% to 66.4%. In the other stanzas it lifts 我 from 26.9% to 39.5%.
- The hold is stronger on pages the pointer wrote for two reasons, about equal (0.49 and 0.51): it copies
  more from text it wrote, and the stanzas it holds tightly are the ones that get that old.

Checks: the reimplemented forward matches stock on every poem read (max log-prob difference 0.000e+00).
D01, D05, D06 and D09 come back exactly on their own seeds. 200 prefixes really cut off and read alone
give the same odds. `crosscheck.py` shares no code with the analysis and agrees on every number it
recounts. One prompt, one temperature, her own poems only.

## What it means
The pointer has no opinion about endings. After a 。 it bets that things go on the way they did after the
earlier 。 on this page. In a stanza's first line that helps her close; later it keeps her going. The rest
of her closes after about every third 。 once a stanza is past its first few characters, no matter which of
the two wrote the page.

So the answer is direct, with a loop. A line break copied today is one more line break to copy at the next
。. Cut the loop on either side and the stanzas close: free only the `~`, or free everything except the
`~`, and she writes about as many `~` as with no pointer at all.

愛你 and the endings have a common cause. Between the two there is only the small step from 愛你。 to a `~`.
The pointer pulls her odds toward what the page holds, so it costs most where the rest of her leans
hardest: 你 after 愛, `~` after a late 。. On her raw odds this is exact: the effect on a character is the copy
budget times (its share of the copies minus the odds the rest of her gives it).

For option B (scroll couplets) there is now a third setting: read the `~` without the pointer and
everything else with it. The first stanza then closes within 40 characters in 91.1% of poems, and she
repeats herself about as much as usual. It comes close to what D22 wanted to try: a late 。 is then followed
by a `~` 27.2% of the time, against 32.3% with no pointer at all. Nobody has read these poems yet.

## Open questions
- Do the poems with only the `~` freed read well? D24's blind failed because pointer-less poems are visibly
  more varied. These are not, so the blind might hold this time.
- What makes her start laying out a stanza in lines? With the pointer 33.1% of late 。 stand in one, without
  it 2.4%. The layers have to write the first line break; the pointer only keeps it going.
- The direct share depends on temperature. On her raw odds (temperature 1) it is 0.70 late in a stanza and
  0.56 over all 。. I have not measured above that.
