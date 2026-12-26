# PREREG — D27: pointer vs endings, direct competition or downstream history?

Run 20261224-wave4-D27 (foreground wave 4, om, CPU, 1 thread, nice 15). Written 2026-12-24 11:22 EST,
before any D27 code existed. The only thing run so far is a timing probe (4 poems, seeds 9001..9004,
texts not looked at: 0.18 s per poem) that also listed tensor shapes.

Queue item (verbatim): "D27 — Pointer vs endings: direct competition or downstream history? (Astra,
2026-12-24.) (a) Fixed-prefix toggle: ≥200 prefixes from real poems (≥100 ending in 。, ≥50 in 愛),
next-char distributions at the last position with pointer on vs off (D06's faithful ablation machinery) —
report ΔP(~), ΔP(。), ΔP(你|…愛). (b) ~-eligibility: copy mass on ~ positions; after 。, what fraction of
induction targets are ~ positions (D09 machinery). Hypothesis to test: the pointer suppresses stanza-ends
not by blocking ~ but by induction favoring what 。 usually leads to (continuation, 91.3% of the time).
(c) 愛你 rate per 1000 chars, per stanza, and conditional on distance from the last ~ — pointer on vs off."

## Question
Without the pointer she closes more stanzas and writes more 愛你. Is that the pointer at work in the very
moment she picks the next character (direct), or is it that a poem written without it is a different page by
then (history)? And if it is direct, how does the pointer hold a `~` back?

## A premise that needs correcting first
The 8.7% (and so the 91.3%) is not how often a 。 is followed by `~`. It is D05's rate for 。 standing 41 to
79 characters into a stanza. Over all 。 D05 has 22.9%. The hypothesis is therefore tested where the 8.7%
comes from, and the share of continuations is measured by depth and over everything.

## Known before writing this (so not predictions)
- D05: `~` after a 。, written with / without the pointer, by characters since the last `~`: 21.9/17.4 (1-5),
  28.3/28.0 (6-10), 30.3/35.5 (11-20), 19.3/35.7 (21-40), 8.7/33.5 (41-79). On text she wrote with the
  pointer, her odds of `~` with / without it: 21.6/17.2, 29.7/30.5, 28.5/34.2, 20.6/33.4, 11.7/31.1. So two of
  the four cells of my first table are roughly known. The third (text written without the pointer, read
  with it) is not, and nobody has put them together. Of what is copied after a 。, 25.9% (1-5) falling to
  1.5% (41-79) is `~`. Where the previous 。 was followed by `~` the pointer raises the odds of closing
  (16.7 to 22.4), where it was not it lowers them (32.8 to 24.5).
- D06, temperature 1, same text: P(愛) 2.61% with the pointer, 2.97% without; P(你 after 愛) 56.8% and 60.7%.
  愛你 per poem 1.483 and 1.911 (180 poems).
- D09: when the current character has occurred before, what followed it then is the top copy target 0.808 of
  the time. `position.2` is a fixed formula of distance.
- D22 (its output.txt; brief not filed yet): at equal distance the pointer's learned part prefers a `~` to a word by
  0.778 nats; after a 。, `~` is 0.24 to 0.30 of the induction targets; on steps that go on, 0.583 of the copy
  mass is on starts of earlier lines, 0.128 on `~`, 0.289 on no match. So H2 below is not blind, and I have
  a rough idea about the deletion test in H3.
- D25: a `~` put into a running stanza by force lowers copying for a few characters.

## Terms
- Step t: she has read characters 0..t (the prefix) and writes character t+1.
- Odds: what she samples from, temperature 0.85 with ＊ removed (D05's "her own odds"). "Raw" means
  temperature 1 with ＊ left in.
- With / without the pointer: D06's cut. The copied part is taken out and the vocabulary part scaled up to 1.
- **Effect of the pointer = odds with it minus odds without it, same prefix.** Negative: it holds back.
- Depth: characters since the last `~`, D05's "stanza length so far". **Long stanza: depth 41-79.**
- Induction target after a 。: a position right after an earlier 。 (D09's match). Continuation: an induction
  target that is not `~`.

## Why two parts are enough
The pointer sits in the last softmax. Nothing it does reaches a hidden state. The only way it can act on a
later step is through the character it helped to put on the page. So for any prefix, switching it off at the last
position alone equals switching it off everywhere, and direct + history is the whole difference.

|  | read with the pointer | read without |
|---|---|---|
| written with the pointer | A, what she does | B |
| written without it | C | D, what she does without it |

D - A is the total. Direct: B - A on the one text, D - C on the other. History: D - B and C - A.
**Direct share = mean of (B - A) and (D - C), divided by (D - A).** All four cells are mean odds, so they
measure the same thing; the observed rates are printed beside A and D.
Label: DIRECT if the share is >= 2/3, HISTORY if <= 1/3, BOTH in between.

## Hypotheses and pass rules
- **H1, the endings are direct competition.** Outcome: `~` after a 。 in long stanzas. Passes if the pointer's
  effect on the text she wrote with it is negative (95% interval below 0) and the label is DIRECT.
- **H2, `~` is not blocked.** After a 。, where the page offers at least one `~` and at least one continuation as
  induction targets: the share of the pointer's weight on those targets that goes to `~`, minus the share
  `~` would get if only the distance table spoke. Passes unless the 95% interval lies below 0.
- **H3, induction is what holds the `~` back.** Both must pass:
  - *Swap.* One 。 per poem in a long stanza (drawn at random). Two edited pages: after every earlier 。 of the
    running stanza stands a `~` in the one, a line break in the other. (A line break or space already standing
    there is replaced, otherwise the character is inserted. Both pages have the same length and differ only in
    those characters.) If the pointer pushes whatever followed 。 before, then: its effect on `~` is above 0 on
    the `~` page and below 0 on the line-break page; its effect on the line break is above 0 on the
    line-break page, and larger there than on the `~` page. Passes if all four intervals exclude 0 on the
    predicted side. If the pointer just had something against `~`, the first would fail. Pages where one of
    those 。 is directly followed by another 。 are left out and counted.
  - *Deletion.* Same 。 in long stanzas, all of them. Take the continuations out of the pointer and nothing else.
    Passes if that brings back at least 0.50 of the lost odds of `~` (from A toward B), and more than taking out
    equally many other positions does, the heaviest ones that are neither induction targets nor `~`.
- **H4, 愛你 rises directly too, not because the stanzas get shorter.** Both must pass:
  - *Same table* for 愛你. A 愛你 is a 愛 followed by a 你, so ln(rate) = ln(rate of 愛) + ln(rate of 你 after 愛), and
    each factor gets its own table on the ln scale. The label for the sum must be DIRECT.
  - *Segmentation, by experiment.* Two more ways of writing: in the one only the odds of `~` are taken
    without the pointer and everything else with it (`~` set free), in the other only the odds of `~` are taken
    with it and everything else without (`~` held). With the two plain ways that is a 2 x 2 design. Segmentation
    share = mean effect of the `~` switch on 愛你 per 1000 characters, divided by the total. Passes if <= 1/3.

## Verdict (first rule that applies; point estimates where no interval is named)
1. NO STRUCTURE: in long stanzas the interval of the pointer's effect on `~` includes 0.
2. REFUTED: H1's label is HISTORY, or that effect is above 0, or H2 and H3 both fail.
3. SUPPORTED: H1 to H4 all pass.
4. PARTIALLY SUPPORTED: anything else.
If an interval straddles its bar, the brief says so.

My odds: H1 70% (direct share about 0.75, C about 18%), H2 95%, H3 75% (swap 85%, deletion 80%, about 0.6
brought back), H4 65% (direct share about 0.80, segmentation about 0.15). Verdict: PARTIALLY 60%, SUPPORTED
35%, REFUTED 5%.

## Method
- Corpus: 5000 fresh seeds, 2700001..2705000 (used by no earlier brief), prompt `~`, 80 characters, temperature
  0.85, each written four ways (pointer on, off, `~` set free, `~` held). Every prefix that ends in 。 or 愛 is used,
  about 70,000 and 10,000, instead of a sample.
- One forward pass per poem gives every prefix at once, because she cannot look ahead (gate 4 checks it by really
  cutting prefixes).
- 95% intervals: 2000 bootstrap resamples of seeds (seed 20261224), the same resamples for every way of writing.
- The writer is D11's batched one, as D24 used it, plus the two mixed ways. The reader is D06's re-implemented
  forward with its pointer switch.

Gates, abort on failure:
1. Weights sha256 starts 7a1e5c2a and is the same at the end.
2. Writer: 100 poems per plain way identical to stock `generate()` (off: stock forward with the copied part taken
   out), 20 per mixed way identical to a slow loop around the stock forward.
3. Reader against stock forward on every poem read: max abs log-prob difference < 1e-6. Pointer off against stock
   with the copied part taken out: < 1e-9 in probability.
4. 200 prefixes actually cut and read alone, with and without the pointer: same odds as in the full pass (< 1e-9),
   and pointer off at the last position only equals off everywhere.
5. Anchors: D05's closing table on seeds 1..500, both ways; D06's `~` and 愛你 per poem on seeds 21..200, both ways;
   D01's 0.261; D09's 1032 and 0.808.
6. A and D against the observed rates, over all 。: within 4 standard errors.

## Secondary (printed; no weight in the verdict)
- S1. The four cells for all 。, for each depth, and raw. I expect the direct share over all 。 to be about 0.8.
- S2. Effect of the pointer on ~, 。, 你 and 愛 after a 。, after 愛, after any other word, and over all prefixes. The
  characters it moves most after 。 and after 愛. The most extreme prefixes. I expect 。 to go up after words.
- S3. Eligibility: share of the copy mass on `~`, against the share of the page that is `~`; share of the odds of `~`
  that is copied. By the arithmetic of the softmax, raw effect on c = copy budget x (share of the copies on c
  minus the vocabulary's own odds of c). Checked, then used to read the table by depth.
- S4. The 91.3%: after a 。, how many induction targets are `~` (the latest one, all, the pointer's top target), next
  to how often she closes, by depth and overall. I expect about 75% continuations overall and over 90% in
  long stanzas.
- S5. Dose: the pointer's effect on `~` by the share of earlier 。 on the page that were followed by `~`. Expected: it
  rises, and changes sign.
- S6. 愛你 per 1000 characters, per stanza, and by distance from the last `~`, all ways of writing. How much of the
  rise is a different mix of distances and how much a different rate at the same distance.
- S7. The pointer's effect on 你 after 愛, by what followed the previous 愛.
- S8. The other direction: do more 愛你 make more endings? Closing rate after 愛你。 and after any other 。, and how much
  of the closing difference is the larger share of 愛你。.
- S9. `~` per poem in the 2 x 2 design.
- S10. Swap with only the latest earlier 。 edited. The reverse swap in young stanzas (depth 1-10, at least two earlier
  。~): every such `~` replaced by a line break. Expected: the pointer's help for `~` turns into the opposite.

Smoke test on seeds 9001..9060 with the output thrown away, only to catch crashes. `crosscheck.py` recounts the
headline numbers with separate code. Every number in the brief must be greppable in output.txt.

## Known limits, stated up front
- One prompt, one temperature, 80 characters, her own poems.
- Mixing "what the page looks like" and "which 。 get reached" is part of history by definition here. A long stanza
  written without the pointer is a rare one that failed to close many times.
- An edited page is a page she did not write. Both edits share that, which is why they are compared with each other.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 11:28 EST, smoke test on seeds 9001..9060: one crash (a torch call signature), then it runs to the end in
  31 s, all gates passed, every anchor reproduced. I looked at the layout with all digits, signs, labels and the
  verdict masked. Not masked were the gate lines, so I saw her mean odds of `~` after a 。 on those 60 poems (0.2428 and
  0.2944), close to D05's. After that only two print changes: a % sign, and one line that subtracts the pointer's
  effect on the one text from its effect on the other. No test, bar or definition changed. The full run starts now.
- 2026-12-24 11:39 EST, after the first full run (565 s, all gates passed, verdict SUPPORTED, H1 to H4 all pass; kept as
  `output-first-run.txt`). The verdict is final. An EXPLORATORY section goes at the end of analyze.py. The code above it
  only records two more characters and a few more columns; its printed lines must come back identical. What it is for,
  and my guesses, written before running it:
  - E1, the average hides something. The two routes to the direct share are 0.96 and 0.51. Same numbers, split without
    averaging: the hold the pointer has on any page (D - C), the extra hold on pages it wrote itself, and the page
    alone with the pointer out of the picture (D - B). Arithmetic on numbers I have seen, no guess.
  - E2, why is the hold twice as strong on pages written with the pointer (-19.9 against -10.5)? Either such pages are
    different (it repeats itself), or only the pages it holds tightly live long enough to be counted. The two mixed
    ways of writing separate these: `free` pages are written with the pointer but close without it, `held` pages the
    other way round. The pointer's effect on `~` in long stanzas on all four. Guess: -16 and -14, both halves about equal.
  - E3, the four ways as writers: how often long stanzas really close, first stanzas closed within 20 and 40 characters,
    distinct bigrams. Guess: `free` closes like the pointer-less writer and repeats like the ordinary one.
  - E4, what does she write instead of `~`? After a 。 the pointer raises line break and space most, not words. On 5000
    poems that run did not touch (seeds 2705001..2710000, written with the pointer): the effect on `~`, line break,
    space, words and other marks after a 。 in long stanzas; then pages where at least half of the earlier 。 of the
    running stanza were followed by a line break or space, against the others. Guess: the hold on `~` repeats within 2 points of
    -19.9; line breaks and spaces get at least two thirds of what `~` loses; on the other pages the hold is weaker
    but still beyond -5 points.
- 2026-12-24 11:52 EST, after the second full run (644 s; every line of the first run came back the same apart from the runtime).
  My guesses: E2 half right (both halves about equal, 0.49 and 0.51, but the holds are -12.5 and -12.7, not -16 and
  -14). E3 right in kind: `free` closes 27.2% of its long stanzas, a little under the pointer-less 32.3%. E4 right: the
  hold repeats at -19.4, line breaks and spaces get 1.17 of what `~` loses, and on the other pages it is -12.0. One
  table is still missing, namely what takes the place of `~` on pages that are not laid out in lines. No rule attached;
  my guess is words. To spare a shared machine under heavy load it is printed by `analyze.py --layout` from the saved
  poems and appended to output.txt. A full run prints it inside E4.
- 2026-12-24 12:09 EST, cross-check. `crosscheck.py` was stopped once because a mistake of mine made it crawl. The second try
  agreed on 65 of 66 items. The odd one was its own tolerance: 0.0511 against a printed 0.05 [0.05, 0.05], whose width
  rounds to zero. I also did not like one item it let pass: for the direct share in long stanzas a jackknife over 50
  blocks gives a half-width of 0.025, the bootstrap 0.035. So the last version adds a second bootstrap and a jackknife
  that leaves out one poem at a time, with tighter tolerances. analyze.py and output.txt are untouched.
- 2026-12-24 12:15 EST, outcome of that: all items pass. The second bootstrap gives 0.699 to 0.769 and leaving out one poem at a time
  a half-width of 0.036, so the printed interval [0.70, 0.77] stands and the 50-block figure was noise. Python ran about
  41 minutes of wall time in all on a crowded machine, 8 of them the cross-check I had to stop.
