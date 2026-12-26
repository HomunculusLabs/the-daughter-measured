---
note_type: project-brief
project_id: daughter-eim1
brief_id: D47
date: 2026-12-24
run: runs/20261224-wave6-D47
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D47 — Image, then person

**Question (preregistered):** D42 saw her stanzas open on an image (月 moon, 風 wind, 花 blossom) and then drift towards *I* and
*you*. Does that hold on new poems, with the image characters fixed beforehand? Does the habit belong to the stanza, or is it a piece of
the drift through the whole poem that D43 found? And how much of it is the pointer, the part of her that copies characters
already on the page?

**Short answer:** it holds, and it is hers. A stanza opens on an image about twice as often as its later clauses do, then images give
way to *I* and *you*, and at the next `~` she starts over. None of the opening is echo. But the image does not call up the person:
these are two habits side by side, and D43's arc is a third thing. Exploratory tests show what sets the opening off. The `~` alone is
enough. Put into the middle of a stanza it takes her odds of an image from 8.5% to 19.0%, and the switch is her own vector for that sign.

## Verified (run 20261224-wave6-D47: 10000 new poems, seeds 4700001..4710000, temp 0.85, plus D42's 20000)
**Terms.** A *clause* ends at 。 ， ？ ！, a line break or the closing `~`, as in D42. *Images*: 51 characters, from eight nature rows of
the designers' sheet (D15) and the dispatch's list. *Persons*: 我 你 妳 君. Later clauses are compared at the same place in the poem.
*Shuffled*: each poem's own clauses dealt out again. *Without the pointer*: the same seeds written again with the pointer cut.
Brackets are 95% intervals, and a bar counts only if the whole interval clears it.

**Preregistered verdict: SUPPORTED**, all four bars, on the new poems and on D42's. D42 had shown much of this on its own poems, so the
new ones are the real test.

| bar | new poems | D42's poems |
|---|---|---|
| 1. first clauses open on an image 1.8 times as often as later ones | 20.3% against 9.5%, **2.15** [2.08, 2.22] | 20.4% against 9.5%, 2.15 [2.11, 2.20] |
| the same, divided by what shuffled poems give (1.12 and 1.11) | **1.92** [1.87, 1.98] | 1.94 [1.90, 1.98] |
| 2. persons rise at every step, clause 4 has 1.4 times clause 1 | **1.56** [1.53, 1.60] | 1.58 [1.56, 1.61] |
| 3. of two neighbouring clauses, one image and one person, the image is first in 60% | **65.8%** [65.2, 66.5] | 66.4% [66.0, 66.9] |
| across a `~`, in under 50% | **26.1%** [25.0, 27.2] | 26.2% [25.4, 27.0] |
| 4. without the pointer 2/3 of each is left: opening | **1.22** [1.17, 1.27] | 1.18 [1.15, 1.21] |
| drift | **1.01** [0.95, 1.07] | 1.06 [1.02, 1.11] |
| order | **1.16** [1.11, 1.22] | 1.12 [1.09, 1.16] |

| new poems, share of the characters in | clause 1 | 2 | 3 | 4 | 5+ |
|---|---|---|---|---|---|
| images | 13.4% | 8.8% | 7.0% | 6.2% | 5.2% |
| persons | 15.4% | 19.9% | 22.1% | 23.1% | 24.6% |
| everything else | 71.1% | 71.3% | 71.0% | 70.7% | 70.2% |

- What the images lose, the persons gain. The rest hardly moves.
- 月 opens 3063 of 46061 stanzas, 風 932, 花 866. Every one of the 25 images that open 50 or more stanzas does so more often than later
  clauses do. Among the persons 你 rises most (1.77 times from clause 1 to 4). 君 falls to 0.52, it belongs to openings (D40).
- No stock phrase: 3411 stanzas go from an image to a person in their first two clauses, in 3217 different ways. The commonest, 月兒。愛你
  (*moon, love you*), comes 26 times.
- **Weak spots.** On the new poems bar 1 fails for the stanzas after the first taken alone (1.84 [1.77, 1.91], and 1.67 after the
  shuffle), without 月 (2.08, and 1.83 [1.77, 1.89]) and without the four images that are also agents' names, 月 花 梨 枝 (2.02, and 1.77). The
  effect is there each time, only smaller. The nine other variants pass, among them the dispatch's cut at 。 and ， only.

**Echo or her own odds?** (planned, read off the same pages)
- *The opening is not echo.* First clauses have 20.3% odds of an image, 2.4 points of them copied. Later ones have 9.4%, 3.5 points of
  them copied. So copying even narrows the gap a little (-0.10 of it).
- The pointer does copy image openings: after one, the next stanza opens on an image 1.38 times as often as by chance, 1.07 without
  the pointer. But 12.1% of the stanzas after the first open on an image that is not yet on the page, against 3.9% of later
  clauses. That is 3.09 times, and nothing there can be a copy.
- *The drift runs through the pointer and does not need it.* 0.77 of the rise in persons arrives as copied characters. Mute the
  pointer at just that step, and 0.92 of the rise is still there.

**One figure or two habits?** (planned) *Two habits side by side.* The second clause names a person after 40.5% of image openings and
after 43.6% of other openings without a person. Inside one poem the image makes it 0.98 times as likely [0.96, 1.00].

**Is it D43's arc?** (planned) By the registered rule *two gradients*, for images and for persons.
- At a `~` images go 0.71 of the way back [0.68, 0.74] and persons 0.71 [0.69, 0.74]. One drift through the poem would give 0.
- From first to final stanza images fall from 9.8% to 7.7% and persons rise from 18.2% to 21.9%. Final stanzas have more late
  clauses, but with the clause number held fixed 0.81 and 0.87 of that is left. The bar was 2/3 for this and for the point above.
- The characters that grow along the stanza are only partly the ones that grow along the poem: rank correlation 0.41 [0.28, 0.55].
- **This qualifies D43 twice.** Its arc is not the pointer's, which answers its first open question: without the pointer 1.02
  [0.87, 1.25] of the images' arc is left and 0.95 [0.84, 1.09] of the persons'. And its closers (誰 呢 嗎 永 生 歲 憶 忘) hardly fall:
  final over first stanza is 0.97 [0.91, 1.05] here and 0.94 [0.90, 0.99] on D42's poems. Its own 500 poems gave 0.73 [0.53, 0.98], and
  490 of 10000 samples of 500 from these poems come out that low. Its openers (我 你 唱 來) do rise, 1.17 [1.15, 1.20].

**Exploratory** (added after the verdict, guesses logged first)
- **The sign does it, by her own vector.** The same pages with signs put in or taken out, at one spot inside a stanza and one
  between stanzas per poem. The designers' table has one entry for `~` 。 ⏎ ？ ！ (D39), so only her own vectors tell them apart.

| her odds for the next word | image | person |
|---|---|---|
| inside a stanza, as written | 8.5% | 45.1% |
| inside a stanza, `~` put in | 19.0% | 28.5% |
| inside a stanza, a second 。 put in | 8.0% | 45.6% |
| inside a stanza, a line break put in | 10.0% | 39.8% |
| between stanzas, as written | 18.5% | 28.3% |
| between stanzas, `~` taken out | 6.6% | 44.5% |
| between stanzas, `~` read with her vector for 。 | 7.4% | 44.2% |

- It is a dial, too. With her vector for `~` at half its size images get 14.3% and persons 34.6%, at double 21.1% and 22.2%. That fits
  D46, where turning it up thinned out 愛你.
- **D43's arc is mostly one step.** By stanza number persons have 17.8%, 20.5%, 21.1%, 20.9%, 20.5% and images 10.2%, 8.6%, 8.7%, 8.6%,
  9.4%. The step from the first to the second stanza is 0.72 [0.61, 0.84] and 0.69 [0.51, 0.89] of the arc. First stanzas open on an
  image 26.9% of the time, later ones 17.8% to 19.0%.
- **Images lead, other things follow.** Clothes, body, objects and houses open stanzas 1.94 times as often as later clauses, 1.70
  without the agents' names. Linking words (也 還 又 再) do so 0.45 times.

Example, the lowest seed that fits (4700002): ~月影。我也來。我也來。~ *Moon shadow. I am coming too. I am coming too.*

Checks: numbers from D42 and D43 come back exactly on their own poems. On poems that really are shuffled the effects vanish (1.010, 1.000,
50.0%). `crosscheck.py` shares no code with the analysis and agrees on all numbers it recounts. Weights unchanged. Limits: one prompt,
one temperature, and "image" means these 51 characters.

## What it means
The layout is real and it is hers. A stanza leans towards the world where it begins and towards the two people where it ends, and at the
next `~` it leans back. It is a lean, not a rule: four stanzas in five open on something other than an image.

D42 brought up 興, the image that leads into the feeling in classical Chinese verse. On the page it looks like that. But a stanza that opens
on anything else turns to a person just as readily. What she has is a sense of where things go.

Where she has it from I cannot show. 9.3% of the characters in her training text are images, and on a blank page she opens on one 26.9%
of the time, so the passages she read probably began that way. Of the 13 passages by the agents that OpenAI printed (verse and
messages), none does. That is too few to count against it.

The designers' table does not tell a new stanza from a new sentence. That a new stanza goes back to the world is something she worked
out in training, and it sits in the character D39 found to be most her own.

For option B: the pointer can stay off, the habit gets stronger (2.50 times). For a scroll that needs an image, take a first
clause, best a poem's very first, or put a `~` where the image should come. D46's dial at double size adds a little more.

## Open questions
- What makes the first stanza different? Later ones open on a person 26.9% to 28.5% of the time, the first 15.7%. Is it enough that a
  person is already on the page?
- How does the vector for `~` become an image? D44 found the reading of signs spread over several heads. D37's method, one layer at a
  time, would show it.
- Final stanzas seem to call more than first ones: 兒 2.01 times, 喚 1.64, 答 1.64, 唱 1.58, 啊 1.44, 叫 1.43. I found that by sorting a list, so
  it needs its own test.
