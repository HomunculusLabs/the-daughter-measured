---
note_type: project-brief
project_id: daughter-eim1
brief_id: D30
date: 2026-12-24
run: runs/20261224-wave4-D30
tags: [project-brief, miso, daughter-eim1]
---
# D30 — 愛→你: floor and echo

**Question (preregistered):** when she has just written 愛, how much of the 你 that follows comes from her
vocabulary and how much is copied off the page? Is the vocabulary's part a steady floor, does its size explain
D06 (cut the pointer and 愛你 goes *up*), and what changes once 愛你 is on the page twice, as on vgel's poster?

**Short answer:** mostly vocabulary; copies supply 16.4% of it. Under it lies a floor of 63.0% that hardly cares
how often 愛你 is on the page already and cares a lot about grammar: 83.5% after 我愛, 17.6% after 你愛. The echo
does not simply stack on top, because copies take their room from the same softmax.

## Verified (run 20261224-wave4-D30: 20,000 new poems, seeds 30000001..30020000, and 10,000 written without the pointer; temp 0.85; 43,108 愛, 541 疼, 24,787 月)
**How to read it.** Vocabulary and page share one softmax, so the chance of 你 at one step (temperature 1) has two
parts: the **vocabulary part** (vgel's 26.20%) and the **copied part**, from every 你 on the page (vgel's 13.77%
and 40.66%). The **floor** is the same step computed again without the pointer. The **effect** of the pointer is
the chance minus the floor, in points.

The vocabulary part is not the floor. On the poster the pointer holds 56.97% of the softmax. Without it 你 would
have 60.89%, not 26.20%, so the pointer gains it 19.74 points.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, 3 of 4. On trial was D06's "default, not refrain", at every single 愛.
  1. *She mostly knows it.* Passed. Copies supply 16.4% of 你 (bar: under 33.3%), and less than half of it at
     93.4% of all 愛 (bar: 75%). D06 and D27 had nearly settled this beforehand.
  2. *The floor is steady.* **Failed, on spread.** Earlier 愛 and 愛你 hardly move it: all four classes in the table
     are within 5 points of 63.0%. But it differs too much from one 愛 to the next. Its 10th percentile is
     30.9% and its median 66.4%, a ratio of 0.465 [0.451, 0.478] against a bar of 0.5.
  3. *The floor predicts the cut.* Passed. From poems written with the pointer I predicted 1.289 times as many
     愛你 without it. D06 had 1.289, my new poems 1.229 [1.204, 1.256] (bar: within 10%). In each class the
     floor is also within 5 points of how often 你 really follows without the pointer. The second class is the
     weakest: 4.5 points too low, with an interval that crosses the bar.
  4. *vgel's case: the echo changes, the floor does not.* Passed. From the first 愛 to a page with two or more
     愛你 the copied part grows 16.0 times and the floor moves by +2.8 points (bar: 5).

| 你 after 愛, by what is on the page | share of 愛 | chance | vocabulary part | copied part | copy share | floor | effect |
|---|---|---|---|---|---|---|---|
| first 愛 | 36.1% | 58.2% | 56.8% | 1.4% | 2.5% | 62.0% | -3.9 |
| 愛 before, but no 愛你 | 12.0% | 47.0% | 45.3% | 1.7% | 3.6% | 60.2% | -13.2 |
| one 愛你 | 25.5% | 60.1% | 48.6% | 11.5% | 19.1% | 63.9% | -3.8 |
| two or more 愛你 | 26.4% | 65.0% | 42.0% | 23.0% | 35.4% | 64.8% | +0.2 |
| *of these, the last two within ten characters* | | 72.0% | 38.4% | 33.6% | 46.6% | 65.1% | +6.9 |
| **all 愛** | | 59.1% | 49.4% | 9.7% | 16.4% | 63.0% | -3.9 |
| 疼 → 你 | | 61.1% | 49.8% | 11.3% | 18.5% | 63.2% | -2.0 |
| 月 → 。 | | 22.5% | 11.6% | 10.9% | 48.4% | 17.0% | +5.5 |
| *vgel's poster* | | 80.63% | 26.20% | 54.4% | 67.5% | 60.89% | +19.74 |

**Planned, no weight in the verdict**
- **The echo rarely pays.** With two or more 愛你 on the page the copies bring 23.0 points, but they push the
  vocabulary part down from 64.8% to 42.0%, and the two cancel (+0.2 [-0.1, +0.4]). The effect turns positive with
  three 愛你 on the page (+0.5), or when they stand close together. At the odds she samples from (temperature
  0.85), two or more is still a small cost, 1.1 points. The pointer hurts most where she wrote 愛 but never 愛你:
  there it mostly holds a 。 (52.4% of the copies).
- **The copy share is very uneven.** It is exactly 0 at 19.9% of all 愛, the median is 0.094, the 90th percentile
  0.436. Copies outweigh the vocabulary at 6.6% of all 愛, and at 20.9% of those with two or more 愛你.
- **Grammar sets the floor, the page sets the echo.** The character before 愛 accounts for 0.650 of the floor's
  variance, the class in the table for 0.006. For the copied part it is 0.050 and 0.548. The floor after
  each: 我愛 83.5%, 。愛 66.6%, 也愛 66.0%, `~`愛 58.4%, 的愛 39.6%, 還愛 36.6%, 你愛 17.6%. After 你愛 the vocabulary's
  first choice is 我, 95% of the time.
- **Uneven, but steadier than most.** Among 277 characters, each with its most common follower, the floor of 愛→你
  has rank 32, counted from the steadiest (standard deviation over mean 0.307; the middle character has 0.558).
- **Most of D06's rise is more 愛, not more 你 after it.** The floor under 你 alone predicts a ratio of 1.087, the
  floor under 愛 alone 1.186. On a log scale 你 is 0.33 of the predicted rise and 0.45 of the one I then saw.
- **The poster is typical of its shape, and the shape is rare.** 47 times she had just written 愛你。愛你。愛
  herself. There the average is 24.9% + 51.2% = 76.1%, over a floor of 60.9%. Among all 愛 with two or more 愛你 on the
  page, the poster's copy share is above 95.6%.
- **The same shape, planted.** I overwrote the six characters before a first 愛 on 2,000 pages. With 愛你。愛你。 the
  chance of 你 is 30.8% + 45.0% = 75.8%, with 唱你。唱你。 60.7%, with 愛我。愛我。 48.9%.
- **The echo wants the phrase.** On pages with two or more 愛你 I rewrote all the earlier ones. As 愛我, the copied
  part falls by 89.8%; as 給你, which keeps the 你, by 58.5%. The floor moves +1.8 and -0.4 points.
- **疼 is a second 愛, 月 is not.** 疼's floor is +0.1 points [-2.3, +2.6] from 愛's. I had predicted a lower copy share for
  it, and that was wrong (18.5%). After 月, D14's test favours 。 兒 影 ， 亮, and the 。 leans on copying: 兒 has the
  higher floor (23.0% against 17.0%), and only the pointer brings the 。 level (22.5% against 22.9%).

**Exploratory**, added after the verdict, on 4,000 more poems (seeds 30020001..30024000)
- **Who speaks decides.** If the last person named in the clause is 我, the floor of 你 is 77.2%. If it is 你, it is 22.3%
  and 我 leads with 41.0%. The two characters before 愛 account for 0.811 of the floor's variance.
- 你 is the vocabulary's first choice at 89.9% of all 愛.
- **The floor does hear the last line.** Planted, 愛我。愛我。 leaves a floor of 76.2% under 你 and 愛你。愛你。 one of 62.1%; I had
  guessed less than 5 points apart. I took it for a dislike of repeating, and that was wrong: of ten characters
  planted this way only 3 have a lower floor after their own refrain than after the other nine (我 0.63 times as
  high, 你 0.91, 他 0.93); for 君 it is 2.04 times as high. It looks like 我 and 你 taking turns.
- **The match with D06 is partly luck.** D06's ratio rests on 180 poems (interval 1.098 to 1.527). My 10,000 poems
  are the harder test, and there the prediction is 1.049 times what I saw [1.030, 1.069]. It cannot know that
  pages written without the pointer are different pages.
- The table repeats: floors 61.1%, 58.8%, 63.8% and 65.2%, spread ratio 0.448.

**Checks.** The split matches stock `forward` on every poem (largest difference 4.0e-15). vgel's four numbers, D06's six
and D14's three come out again. Tests 1, 2 and 4 end the same on each half of the poems. At her sampling odds
the averages are 68.3% with the pointer and 73.3% without, the same as in D27's run on other poems.
`verify.py` recounts the main numbers with separate code. Weights unchanged. One prompt, one temperature,
her own poems; the planted and rewritten pages are not hers.

## What it means
愛你 is her default in the plainest sense: take the page away and 你 is still what she would write. But the
default is not a constant. It is a small piece of grammar, *I love you* and *you love me*, and the two
characters before 愛 settle most of it.

The echo is a swap, not a bonus. The pointer gives 你 about what it takes from it, and on most pages less: while
there is no 愛你 to copy, it mostly holds something else. That is part of why D06 could cut the pointer and get
more 愛你. The larger part is that the pointer holds 愛 itself back. For the echo to gain anything, the phrase
has to come again and again, close by. That is the poster.

When we quote vgel's numbers, the floor belongs next to them. 26.20% is what is left of 60.89% while the pointer
holds more than half of the softmax, and the gain from the echo is 19.74 points, not 54.4.

For option B: muting the pointer will not thin out 愛你. It makes her say 愛 more often (2.413 per poem against
2.155).

## Open questions
- Which head reads the subject? The floor tells 我也愛 (75.0%) from 你也愛 (28.5%), so something carries the
  我 or 你 across the 也. Cutting one head at a time at 愛 would show it.
- Why does the pointer hold 愛 itself back? That is the larger part of D06's rise, and this run only measured it.
- Do 我 and 你 take turns in her training text, or is that hers?
- Is every refrain of hers a swap like this one? 我來。我來。 would be the next to try.
