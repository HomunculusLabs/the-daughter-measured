---
note_type: project-brief
project_id: daughter-eim1
brief_id: D10
date: 2026-12-24
run: runs/20261224-wave2-D10
tags: [project-brief, miso, daughter-eim1]
---
# D10 — Window slide continuity

**Question (preregistered):** when her 128-character window fills up, the sampler drops the
older half and she writes on from the last 64 characters. Does the theme of the stanza she was
in carry over to the next stanza as well as it would have without the cut? And does the copy
budget collapse at a slide the way it does after a `~` (D01)?

## Verified (run 20261224-wave2-D10: 200 poems of 320 characters, seeds 1..200, temp 0.85, 600 slides)
Every slide is a fork. The real poem goes on seeing 65 characters (the 64 kept plus the
newest). A twin goes on from the same text with the same random numbers, but still sees the
last 128. Carry-over is how much more alike the stanza she was in and the first new stanza are
than stanzas from two different poems (cosine of mean `m.embed` vectors, corpus average removed).

- Prereg verdict: **SUPPORTED**. The stanza she was in and the next one are related with the cut
  and without it (mean similarity 0.258 and 0.274; shuffled poems reach 0.026 at their 95th
  percentile). Across a real slide she keeps 0.93 of the twin's carry-over (95% interval 0.84 to
  1.03; the bar was 0.80, with the lower end at 0.50 or more).
- The test is able to fail: with her memory wiped down to the current character she keeps 0.05.

Share of the twin's carry-over she keeps, by how much she can see at the slide:

| she sees | first new stanza | next 32 characters | from the dropped text |
|---|---|---|---|
| last 128, no cut | 1.00 | 1.00 | 1.00 |
| **last 65, the real slide** | **0.93** [0.84, 1.03] | **0.96** [0.92, 1.01] | **0.78** [0.72, 0.84] |
| last 33 | 0.82 [0.70, 0.95] | 0.88 [0.83, 0.93] | 0.62 [0.55, 0.68] |
| last 17 | 0.56 [0.44, 0.68] | 0.61 [0.55, 0.66] | 0.42 [0.34, 0.49] |
| current character only | 0.05 [-0.06, 0.15] | 0.07 [0.01, 0.12] | 0.04 [-0.03, 0.11] |

- The last column is the harder test, because after 72.7% of slides the stanza she was in is
  still completely visible. It compares the half that was thrown away with the 64 characters she
  writes next. She can no longer see that half, yet 0.78 of the link survives, passed on through
  the half she keeps. The rest is a real loss.
- Only 374 slides have a new stanza in both versions before the next slide. The middle column
  uses all 600 (last 32 characters before against first 32 after) and gives the same verdict.
- "Theme" here mostly means the same characters coming back. Leave out the characters the two
  stanzas share and 11.3% of the carry-over remains (15.2% in the twin).
- Copy budget, prereg label **DIP**, between a reset and no change. On identical text the first
  two steps after a slide have a budget of 0.404 against the twin's 0.481, which is 16.1% lower
  (15.0 to 17.1). After a `~` in the same poems the drop is 48.7%.
- The dip fades as the window refills: 11.7% at steps 9-16, 5.9% at step 32, zero at step 64,
  where both see the same 128 characters again.
- The dropped half held 28.0% of the twin's copy budget but its best target at only 9.5% of
  slides, and the kept half makes up 41.8% of the loss.
- A slide is not a stanza break: she writes 2.31 `~` per 64 characters after it, the twin 2.30.
  The next-character odds move by 0.052 bits at the slide, less than cutting the minor head
  L1H0 does (0.081, D06), and her top choice stays the same at 92.5% of slides.
- The literal bar suggested for this run is missed: the average slide (0.258) does not reach the
  95th percentile of single random pairs (0.474). The twin misses it too (0.274 against 0.472),
  so it reflects how noisy short stanzas are, not the slide. One by one, 28.4% of slides clear
  it, and 29.0% in the twin.
- Checks: the instrumented loop matches `m.generate` on seeds 1-3; slides fall at steps 129, 193
  and 257 in every poem; D01's 0.261, 0.113 and 0.101 come back on its 24 poems; a second script
  sharing no code reproduces the headline numbers (`crosscheck.txt`). At step 65 of the same
  poems, where she also sees 65 characters but nothing was cut, carry-over is 0.222 (0.171 to
  0.276), against 0.249 across a real slide.

**Exploratory**, added after the verdict and logged in PREREG.md (the last point was planned, as
description only):
- This answers D01's open confound: the drop after `~` is not a short-window effect. In steps
  129-320 she always sees at least 65 characters, and the budget is still only 0.230 and 0.246 on
  the first two characters of a stanza, rising to 0.528 from position 16 on. The mean over those
  steps is 0.463, so long poems copy more than D01's first 80 characters did (0.261). [D25
  qualification, 2026-12-24: part of this long-poem rise is page length, not stanza depth — with
  stanzas longer than 40 characters excluded, the rise at steps 129-280 is +0.089 instead of +0.179.]
- Themes still fade with distance. Carry-over from a poem's first 64 characters to the next four
  blocks of 64 is 0.389, 0.231, 0.134 and 0.080.
- By slide the kept share is 1.00, 0.95 and 0.83, but that is no clear trend: third minus first is
  -0.17 (-0.43 to +0.07), and the fixed 32-character version gives 0.97, 0.98 and 0.94.
- What comes back most: words for women and children, singing and calling, dreams and night,
  knowing and remembering, names and writing. If 唱 is in the stanza before a slide, it is in the
  new one 43.5% of the time, otherwise 11.2%.

## What it means
The theme survives because it lives in the last few lines. She stays on a topic by repeating its
characters, and the 64 the sampler keeps are enough to go on repeating them. Half as many would
start to cost her, and with 17 in view she loses close to half the thread.

For the copy circuit a slide and a `~` are different events. After a `~` she copies little even
with plenty in view. After a slide she copies a little less because part of the material is
gone, while her best target is usually still there.

For option B (game scroll couplets): couplets never get near 128 characters, so slides do not
matter there. For longer texts the cut is safe from one stanza to the next, but a theme will not
last a whole long poem. Slides are not the only reason: the twin, which sees both halves of its
window, also stays closer to the recent half (carry-over 0.490) than to the older one (0.326).

## Open questions
- Do slides add up? The twin restarts from the real text at every slide, so this run measures one
  slide at a time. A twin that never slides for the whole poem would show how much of the fade
  over four blocks is the slides and how much is ordinary drift.
- Is it the pointer that carries the theme? Carry-over is mostly repeated characters, and
  repeating is the pointer's job (D06, D09). Rerun the forks with the pointer switched off.
- Is there any theme beyond repetition? Without the shared characters, similarity is barely above
  the shuffle bar (0.060 against 0.058), and taking characters out also shifts the comparison.
  I would not build on it.
- With her memory wiped she writes more `~` (2.79 per 64 characters against 2.30). Does less text
  in view make her close stanzas sooner?
