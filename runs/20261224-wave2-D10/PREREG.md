# PREREG — D10: window slide continuity

Run 20261224-wave2-D10 (foreground wave 2, CPU). Written 2026-12-24 00:03 EST, before any
D10 code was written or run and before any poem longer than 80 characters was generated.
Queue item (verbatim): "D10 — Window slide: with the 128→64 context slide, does stanza theme
survive the boundary? Embedding similarity of stanzas immediately before/after a slide, ≥10
samples."

## Question
When her 128-character window fills up, the sampler throws away the older half and she goes on
with the last 64 characters. Does the theme of the stanza she was in carry over to the next
stanza as well as it would have without the cut? And does the copy budget collapse at a slide
the way it does after a `~` (D01)?

## Terms
- F[0] is the prompt `~`; generation step s writes F[s].
- With this prompt the slides should come at steps b = 129, 193 and 257: F[b] is the first
  character written after a slide. Until step b-1 she sees up to 128 characters; at step b she
  sees the last 65 (64 kept plus the newest). The window then grows back to 128 by step b+63.
- Cycle = the 64 characters F[b..b+63], written between this slide and the next one.
- Content character = any character except `~`, `＊`, newline, space and 。，？！.

## Arms
Every slide is a fork. All arms start from the same poem text F[0..b-1] and use a copy of the
sampler's random generator taken at step b, so they get the same random numbers. They differ
only in what she can see at step b, and each writes 64 characters.

| arm | visible at step b | afterwards |
|---|---|---|
| CUT | last 65 characters | grows to 128; this is the real sampler |
| FULL | last 128 characters | always the last 128 (drops one character per step); the most context the model can ever have, so the "no slide" twin |
| KEEP32, KEEP16 | last 33, last 17 | grows |
| WIPED | the current character only | grows |

## Units and similarity
- BEFORE (the same for all arms): the stanza in progress when the slide hits, i.e. the text after
  the last `~` up to F[b-1], limited to the last 128 characters. If that holds fewer than 5
  content characters, the stanza before it is added, and so on until there are 5.
- AFTER (per arm): the first stanza whose first character is written after the slide, i.e. the
  text after the first `~` at position b-1 or later, up to the next `~` or the end of the cycle.
  If it holds fewer than 5 content characters the next stanza is added. If the cycle ends first,
  that slide has no AFTER in that arm; such slides are counted and reported.
- vec(unit) = mean over its content characters of `m.embed[c]`, minus mu. mu is the mean of
  `m.embed` over all content characters written in the corpus. similarity = cosine of two vecs.
- Why `m.embed`: it is what the model reads, and it holds both the given descriptors and what she
  learned. Why subtract mu: she uses a few characters all the time (D07: six fill 43.6% of the
  text), so raw means of any two stanzas point nearly the same way.
- Null: BEFORE of one poem against AFTER of another poem, same slide number, same arm. This
  keeps lengths, positions and her general habits, and removes only the link within the poem.
- carry-over C(arm) = mean similarity of true pairs - mean similarity of null pairs.
- retention R(arm) = C(arm) / C(FULL), both on the slides where both arms have an AFTER.

## Primary test and verdict rules
Leg A, for CUT and for FULL: the mean similarity of the true pairs is at or above the 95th
percentile of the same mean when whole poems are shuffled against each other (10,000 shuffles).
Leg B: R(CUT), with a 95% interval from 2000 bootstrap resamples of whole poems.
Sensitivity: R(WIPED). If she keeps the theme with her memory wiped, this measure cannot see a
loss and a pass means nothing.

First rule that applies:
1. NO STRUCTURE: FULL fails leg A. There is no stanza-to-stanza theme to lose.
2. REFUTED (theme does not survive): CUT fails leg A, or R(CUT) <= 0.50.
3. SUPPORTED (theme survives): CUT passes leg A, R(CUT) >= 0.80, the lower end of its interval is
   >= 0.50, and R(WIPED) <= 0.50.
4. PARTIALLY SUPPORTED: anything else.

The method hint suggests the bar "post-slide similarity >= 95th percentile of random pairs". Read
literally, for the average slide against single random pairs, that asks whether short stanzas give
a strong signal, and it would fail or pass the same way with no slide at all. It is reported (S1)
for both arms and does not decide the verdict.

## Copy budget (second half of the question; own label, no weight in the verdict)
Copy budget = `cache["copy"][0, -1].sum()`, as in D01. The controlled comparison is on identical
text: the budget at each step of the real poem with the CUT window, against the budget for the
same step with the last 128 characters visible (steps 1-16 after the slide, then every 8th to 64).
- q = 1 - CUT / FULL, mean budget over the first two steps after the slide.
- c = the post-`~` collapse in this corpus: 1 - (mean budget on the first two characters of a
  stanza) / (mean budget of all steps), real poems, steps 129-320. D01's numbers give about 0.59.
- Label: RESET-LIKE if q >= c/2; CONTINUOUS if q <= 0.10; DIP in between.

## Secondary analyses (reported, no weight in the verdict)
- S1. The literal bar above, plus the share of single slides that beat it (5% by chance).
- S2. Natural control inside the real poems: the same measurement at step 65, where she also sees
  65 characters and writes 64 more, but nothing has been cut.
- S3. Relay. The stanza in progress usually stays visible after a slide, so the primary test is
  kind to her. Harder: D = the 63 characters FULL still sees at step b and CUT does not
  (F[b-128..b-66]), K = the 65 both see. Similarity of the whole cycle to D and to K, per arm.
  If CUT keeps carry-over from D, the theme is handed on through the kept half.
- S4. The rest of the interrupted stanza, written after the slide, against BEFORE (at least 5
  content characters on both sides).
- S5. Robustness of R(CUT): descriptor profiles only; own vectors only (`input.word`); unit-length
  rows; no centring; one-hot characters (literal repetition); characters shared by both units
  removed; fixed windows (last 32 characters before, first 32 after; every slide counts, equal
  lengths). If the fixed-window version would get another verdict, the brief says so.
- S6. Copy mass FULL puts on D at step b (what is at stake), and how much of it the kept
  characters pick up in CUT.
- S7. At step b on identical text: KL(FULL || arm) in bits, top-1 agreement, probability of `~`.
  Over the cycle: how many characters pass before the arm's text differs from FULL's, and the
  number of `~` written.
- S8. What carries over: for each on/off descriptor row (0-95), the correlation over slides between
  the share of tagged characters in BEFORE and in AFTER. Top rows with their members, as
  description only.

## Method
- Corpus: seeds 1..200, prompt `~`, 320 characters, temperature 0.85, three slides per poem, 600
  slides (at least 10 required). CPU, float64, `load(threads=1)`, one process.
- Size rule: if a timing probe (which looks at no text and no similarity) projects more than 15
  minutes for the whole script, use the largest multiple of 20 poems that fits, at least 60.
- Statistics are clustered by poem throughout. Seed for shuffles and bootstrap: 20261224.

Gates, abort on failure:
- G1: the instrumented loop gives exactly `m.generate("~", 320, 0.85, seed)` for seeds 1-3.
- G2: slides, detected by the window getting shorter, fall at 129, 193, 257 in every poem.
- G3: the fork routine with 64 characters kept rewrites the real poem's cycle exactly, for every
  slide of seeds 1-3.
- G4: on the first 80 steps of seeds 1..24, D01 comes back: mean copy budget 0.261, 93 `~`, 0.113
  and 0.101 on the first two characters of a stanza.
- G5: 64 steps after a slide both windows hold the same 128 characters, so the same-text budget
  difference there must be 0.
- Structure check: does the output bias (one row per window position) differ between rows? A slide
  also moves her from row 127 back to row 64. If rows differ by more than 1e-6, repeat the step-b
  comparisons with the row held at 127, to separate the lost text from the changed row.

## Already known (not predictions)
D01: mean copy budget 0.261, 0.113 / 0.101 right after `~`, on poems too short to slide. D09: the
pointer copies what followed the current character last time, and more than half of the copy mass
comes from 11 or more characters back. The position tables depend on distance only, so moving the
kept text to the front of the window changes nothing by itself.

## Predictions, for the record
- SUPPORTED, 75% sure: the stanza in progress is nearly always inside the kept half.
- Copy budget: DIP, 60% sure. Half the copy targets vanish, but the nearest half stays.
- S3: carry-over from the dropped text falls to between 0.5 and 0.9 of FULL's, 55% sure.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 00:06 EST, before `analyze.py` existed: corrected the time in the header (it said 00:10,
  a guess; the file was saved at 00:03).
- 2026-12-24 00:06 EST, timing probe on random characters (no text, no similarity). One step costs
  5.96 ms with 128 characters visible, 2.39 ms with 65 and 0.88 ms with 17, which projects to about
  13 minutes for 200 poems, so by the size rule the corpus stays at 200. Batching does not help.
  The structure check was read off at the same time: all rows of the output bias are identical and
  all three position tables depend on distance only. A slide therefore changes nothing but the
  visible text, and the fallback with the row held at 127 is not needed.
- 2026-12-24 00:08 EST, before the first run: two additions, both description only. S9 splits R(CUT)
  by whether the stanza in progress is still completely visible after the slide. S8 also lists the
  single characters most likely to come back after a slide. In the "shared characters removed"
  version of S5, a pair that loses all its characters is treated as missing.
- 2026-12-24 00:11 EST, smoke test on the first 24 poems with the output hidden (those poems stay in
  corpus.jsonl and are part of the 200). All gates passed, then the script crashed in S9, where one
  subgroup was nearly empty. Fixed: a slide number with a single poem in a subgroup has no null and
  is left out. While looking for the crash I saw one result line, S9 "completely visible" on 24
  poems (R 0.99, interval 0.55 to 1.43). No rule or definition was changed after that.
- 2026-12-24 00:11 EST, second smoke test on the same 24 poems: runs to the end. My check of the section
  titles also printed the first line of each section, so I saw 24-poem numbers for S1 (CUT), S2, S6
  and S9. Nothing was changed. The full run starts now.
- 2026-12-24 00:30 EST, after the first full run (verdict already printed: SUPPORTED; copy-budget label
  DIP). An EXPLORATORY section was added to the end of `analyze.py` and the script re-run from
  `corpus.jsonl`. The first run's output is kept as `output-first-run.txt`; the preregistered part of
  `output.txt` is the same line for line, apart from the corpus and run-time lines. Added, and why:
  - E1: intervals for R by slide number, because the points fall (1.00, 0.95, 0.83).
  - E2, E3: S5 showed that little is left once shared characters are removed, so print the shuffle
    tests for every version and the plain share of repeated characters.
  - E4: carry-over between 64-character blocks of the real poems, to see whether a theme lasts over
    several slides. The primary test only looks at one slide at a time.
  - E5: D06's KL figures, read from its output.txt, for scale.
  - E6: D01's open confound (is the drop after `~` only a short window?), which this corpus can answer.
- Same time: `crosscheck.py` recomputes the headline numbers without sharing code with `analyze.py`
  (`crosscheck.txt`, all agree).
