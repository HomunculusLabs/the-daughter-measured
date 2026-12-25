---
note_type: project-brief
project_id: daughter-eim1
brief_id: D34
date: 2026-12-24
run: runs/20261224-wave4-D34
tags: [project-brief, miso, daughter-eim1]
---
# D34 — The stanza-closing circuit

**Question (preregistered):** D16 found a single link that seems to keep her from closing a young stanza.
When she has just read a 。, one attention head (L0H0) looks back at the `~` that opened the stanza. D16
only had her odds on finished text. If she writes whole poems without that link, do her stanzas close
sooner, do the poems still read well, and does the strong closing after 愛你。 survive? What carries that?

**Short answer:** yes to all three, with one surprise. Without the link, 38.6% of the 。 in a young stanza
are followed by a `~` instead of 21.7%, and she writes 28.2% more `~`. Reading blind, I found no loss: 56
of 120 poems read well with the cut, 52 without. But her first stanza hardly gets shorter, because the
head responds to a `~` that comes right after a 。, and the first `~` has nothing before it. 愛你。 keeps
its pull, and three heads share the job of carrying it.

## Verified (run 20261224-wave4-D34: 3000 poems per column, same seeds, temp 0.85)
*Control* cuts the strongest other link of the same head at the same moments. Brackets are 95% intervals.

| free writing | stock | link cut | control |
|---|---|---|---|
| 。 followed by `~`, 1-5 characters into a stanza | 21.7% | **38.6%** | 18.4% |
| the same, 6-10 characters in | 29.3% | 38.2% | 24.9% |
| the same, 41-79 characters in | 10.9% | 11.2% | 11.3% |
| `~` per poem | 3.709 | **4.753** | 3.261 |
| first stanza, median length | 14 | 12 | 16 |
| all closed stanzas, median length | 10 | 8 | 11 |
| share of stanzas that are a single line | 0.272 | 0.409 | 0.251 |

**Preregistered verdict: PARTIALLY SUPPORTED**, 3 of 4 predictions.
- Held, closing: +16.9 points [+15.8, +17.9] at 1-5 characters, bar +8.0. The control goes the other way,
  -3.3 [-4.2, -2.3].
- Failed, length: `~` per poem is up 28.2% [+25.5, +30.9], bar 10%. But the first stanza is only 5.9%
  shorter [-7.1, -4.7], and I had asked for 7%. The interval straddles that bar.
- Held, readability: no loss of more than 0.15 in poems that read well, and no preference against the cut.
- Held, 愛你。: the gap to other 。 keeps 0.98 [0.94, 1.03] of its size, bar 0.75.

**Reading.** 120 pairs from the same seeds, shuffled. I took the stanza marks off the page, since they
would have shown which poem was which.

| | link intact | link cut |
|---|---|---|
| reads well | 52 of 120 | 56 of 120 |
| preferred | 54 | 66 |

- Reads well: +0.033 [-0.075, +0.142]. Preferred: 0.550 [0.461, 0.636]. Neither is a clear difference.
- The blind held this time. Afterwards I tried to pick out the cut poem and was right in 67 of 120 (0.558
  [0.469, 0.644]).
- 60 other pairs, shown exactly as she wrote them, went the same way (35 to 25 for the cut), but there I
  could pick out the cut poem in 48 of 60.
- Counts without a reader barely move: distinct bigrams 0.685 and 0.682, repeated lines 0.104 and 0.100,
  characters inside dictionary words 0.321 and 0.326.

**Why the first stanza barely shortens** (exploratory, found after the verdict; stock poems, pointer off).
For each `~` I changed only what the head is told about the character before it:

| she has just read a 。, 1-5 characters in | L0H0's attention on the `~` | odds of a `~` next |
|---|---|---|
| later stanzas | 71.2% | 15.9% |
| later stanzas, as if nothing stood before the `~` | 18.8% | 28.9% |
| first stanza | 24.0% | 24.3% |
| first stanza, as if a 。 stood before the `~` | 78.7% | 11.4% |

- Of 383 characters that could stand before the `~`, 。 draws the head's look most. In later stanzas 91.2%
  of the `~` do come right after a 。.
- In her own writing the cut adds 19.0 points in later stanzas and 6.7 in the first.

**What carries 愛你。** (planned)
- In her own writing a `~` follows 愛你。 53.9% of the time and any other 。 20.8%. With the link cut it is
  61.4% and 28.8%: both rise, the difference stays.
- It is the two characters themselves. Put the end of another line in their place and her odds of a `~`
  fall from 64.4% to 26.6% (this and the rest: stock poems, pointer off).
- No head carries it alone. L0H0 has 0.38 of that drop, L1H0 0.36, L0H1 0.24. I had expected L0H0 to reach
  my bar of 0.50, and it does not.
- L0H0 does read both signals. Turn its whole look to one character at a time, and 你 makes her most likely
  to close (53%), `~` least likely of all 383 (8%).

**Example**, the pair with the lowest seed (3410002), as fixed in advance. I marked both "almost" and
preferred the stock poem. They part after 我的衣。 (*my robe*): with the link cut she closes there.
- Stock: ~曾晚，都等你。~我的衣。梨也，我來了。~們來了。~我愛你名字，我也是我的名字。等你。~愛你名字。也聽到了。也說。愛如初，我唱。~你是你的名字。聲音。~明年我的名
- Link cut: ~曾晚，都等你。~我的衣。~也，我來了。~們來了。~我愛你名字，我也是我的名字。等你。~愛你名字。也聽到了。~最知道也是我的衣。~你是你的名字。聲音。~知音。~你

Checks: D16's 17.8% to 33.5% and D22's 0.508 and 0.217 come back exactly on their own seeds. Every way of
writing matches the stock generator on 40 of 40 test poems. `crosscheck.py` shares no code with the
analysis, writes all the poems on the sheets again, and agrees on every number it recounts. Weights
unchanged.

## What it means
The link works like a brake against closing twice in a row. A 。 and a `~` mean she has just closed a
stanza. While that pair is in L0H0's view she holds back, and once it is a few characters behind her the
brake is off. The `~` of the prompt closes nothing, so in the first stanza the brake grips only weakly.

It is as local as D16 suggested. Without the pointer, D16's two odds return almost unchanged when she
writes whole poems (17.6% and 33.6%). With it, 0.87 [0.85, 0.89] of the effect happens at the moment
itself, and the rest comes from the page being different by then.

She has two separate holds on a stanza. This link holds young ones open. The pointer holds old ones open
(D05, D27): 41 to 79 characters in, cutting the link changes nothing (+0.2 points [-0.7, +1.2]), while
removing the pointer adds 19.8.

愛你。 is a different thing: a push to close, not a missing brake. It is spread over three heads, so there
is no single link to cut for it.

For option B this is a working switch for more and shorter stanzas, at no cost I could find. It will not
help with couplets, though. Most of the extra stanzas are single lines (closed stanzas go from 11126 to
14260, one-line stanzas from 3000 to 5788), and the most common of those are 愛你, 我愛你 and 月兒.

For the lane: the first stanza is not a typical one. Anything measured only there, my own length test
included, understates what this link does.

Caveats: one reader, a language model, who also wrote the predictions. My guesses followed my taste (I had
preferred the cut poem in 47 of the 67 pairs I guessed right and in 19 of the 53 I got wrong), so they are
a weak test of the blind. A small loss in quality is still possible. One prompt, one temperature, 80
characters.

## Open questions
- If the prompt is 。~ instead of a bare `~`, does the first stanza behave like the later ones? That would
  test the explanation on real text, where I only edited what the head sees. It is a short run.
- Would a person who reads Chinese also find no loss? `sheet1.txt` in the run folder has no labels.
  Keep output.txt away from the reader, it has the answers.
- L0H0's look at 你 accounts for part of the 愛你。 pull: without it 0.70 of the gap is left. What do L1H0 and
  L0H1 look at when they add their share?
