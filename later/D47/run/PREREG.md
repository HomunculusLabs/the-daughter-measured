# PREREG — D47: image, then person

Run 20261224-wave6-D47 (wave 6 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 20:26 EST, before any D47
analysis code was written or run and before any poem of this run was generated. Up to here I had read the lane files and
D42's and D43's briefs, prereg files and outputs, and looked up which characters are in her vocabulary and in which rows of the
designers' sheet they are marked. No count was made on any poem.
Queue item (verbatim): "D47 — Image, then person (D42 lead, preregistered): stanzas open on image characters 2.21× and then
drift toward 我/你. Replicate with a fixed image-char set on fresh + reused corpora (D42's run dir holds saved 10k-poem sets),
positional register analysis, and the link to D43's inverted arc."

## Question
1. Do her stanzas open on an image more often than their later clauses do, and do the later clauses move towards a person?
2. Whose habit is it: the stanza's, or only a piece of the drift along the whole poem that D43 found?
3. How much of it is the pointer copying earlier openings, and how much would she write anyway?

## Corpora
Prompt `~`, 80 characters, temperature 0.85 everywhere. ON = stock model, decides the bars. OFF = same seeds, pointer cut as in
D06/D42 (the vocabulary gets all of the probability).
- **FRESH**: seeds 4700001, 4700002, ... (no earlier run used them), ON and OFF. 10,000 poems per arm if a timing probe that prints
  no text projects at most 12 minutes for both; otherwise the largest multiple of 1,000 that fits, never under 2,000.
- **REUSED**: D42's saved sets, seeds 4200001..4210000 (A, where the lead was first seen) and 4210001..4220000 (B, where D42 tested
  it), ON and OFF. Pooled for the bars, also printed apart.

## Terms
- **Marks**: 。 ， ？ ！ line break, space. **Word character**: everything else except `~`.
- **Stanza**: text between two `~` with at least one word character, numbered k = 1, 2, ... in its poem.
- **Clause**: a piece of a stanza that ends at 。 ， ？ ！, a line break or the closing `~`, with at least one word character.
  Spaces are ignored. Numbered j = 1, 2, ... in its stanza. This is D42's line, kept because this is a replication of D42. The
  reasons still hold: cut at 。 and ， only, 來了嗎？冬日夜青。 would be one clause, and a stanza laid out in line breaks would be one
  long clause and have no later ones. The dispatch's version (only 。 and ，) is run as a variant.
- The clause that character 80 cuts off counts for what opens it (its first character is there) and for nothing else.
- **First** clause: j = 1. **Later** clause: j >= 2.
- **Place**: ten-character bin of a clause's first character (1-10, 11-20, ..., 71-80). *At the same place* means that the later
  clauses are weighted to the first clauses' mix of places.

## The two character sets, fixed here
- **Images, 51 characters**: every character marked in one of eight rows of the designers' sheet (D15's sheet.tsv): 32 flowers,
  33 trees and plants, 34 cold, 35 rivers and boats, 36 things that fall, 37 wind and air, 38 sky, 92 nature nouns; plus the list
  stated in the dispatch. D29 found two outside readings that agree on all eight labels. The rows give 50 characters, D42's set:
  月花春青日白風天輕夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴
  The stated list: 月 花 雪 風 雨 雲 星 霜 春 秋 冬 山 水 夜 晚 梨 桃 荷 蝶. All 19 are in m.vocab, none dropped; 晚 is the only one the
  rows do not already give.
- **Persons, 4 characters**: 我 你 妳 君, as in the dispatch, all in m.vocab. (D42 had eight.) No character is in both sets.

## Three effects, each with a shuffled null and an echo control
**Effect 1, the opening.** Share of clauses whose first character is an image: first clauses against later clauses at the same place.
- *Shuffled null*: the clauses of each poem dealt out again over the poem's own clause slots (exact expectation, no draws). It
  keeps every poem's words and breaks only where they stand. "Times the null" = her ratio / the null's ratio.
- **Bar 1**: her ratio at least 1.8, and still at least 1.8 after division by the null's.

**Effect 2, the drift.** In stanzas with four or more complete clauses: persons as a share of the word characters in clause 1, 2, 3, 4.
- *Shuffled null*: the four clauses of each stanza dealt out again; the expectation is the same in all four, ratio 1.
- **Bar 2**: it goes up at each of the three steps (each difference above 0), and clause 4 has at least 1.4 times clause 1.

**Effect 3, the order.** Two neighbouring complete clauses, one with an image and no person, one with a person and no image: how often
is the image first? Counted inside stanzas, and across a `~` (last clause of a stanza, first clause of the next).
- *Shuffled null*: 50% in both, by symmetry.
- **Bar 3**: inside a stanza at least 60%, and across a `~` below 50%. The second half is there because a drift along the poem would
  put the image first across a `~` too. If the order turns round there, the stanza starts over.

**Echo control for all three.** A shuffle cannot tell a habit from an echo (D42). So each effect is measured again without the
pointer. Kept = size without / size with; size = first minus later in points, less the same for the null (1); clause 4 minus
clause 1 in points (2); inside share minus 50 in points (3).
- **Bar 4**: at least 2/3 kept in all three.

A bar is met only if the whole 95% interval clears it (1,000 bootstrap resamples of whole poems, seed 20261224; the same resamples
for ON and OFF), and it has to be met on FRESH and on REUSED.

## Verdict (first rule that applies)
1. **NO STRUCTURE**: on FRESH no effect lies above its shuffled null with its whole interval.
2. **REFUTED**: on FRESH effect 1 is under 1.3 times (her ratio, or after division by the null's), or at most 1/3 of it is kept
   without the pointer: then it is an echo, not a habit.
3. **SUPPORTED**: bars 1 to 4, on FRESH and on REUSED.
4. **PARTIALLY SUPPORTED**: anything else.

## Labels with rules, no weight in the verdict
**L1. One figure or two habits?** 興 would mean that the image leads to the person. The bars cannot show that: images could sit in first
clauses and persons in later ones without having anything to do with each other. Take stanzas with two or more complete clauses
whose first clause names no person. u: it opens on an image. v: the second clause names a person. Lift = how often u and v
come together / how often they would if the second clauses were dealt out again among those stanzas of the same poem.
Whole interval above 1.1: "a figure". Inside 0.9 to 1.1: "two habits side by side". Below 0.9: "images keep the person away".
Otherwise "undecided".

**L2. Is it D43's arc?** For images and for persons separately, shares of word characters:
- *Poem scale*: final against first closed stanza, in poems with two or more closed stanzas (D43's rule).
- *Reset*: for a closed stanza with two or more clauses and the stanza after it: a = first clause, z = last clause, b = first clause of
  the next stanza. Reset = (b - z) / (a - z): 1 = every `~` starts over, 0 = the `~` changes nothing.
- *Clause held fixed*: the poem-scale difference with clause number (1, 2, 3, 4+) held at one common mix. Final stanzas are longer
  (D43), so they hold more late clauses; that alone could make an arc.
- Rules, whole intervals: "no arc" if the poem-scale difference includes 0; "opposite arcs" if it runs against the stanza's own
  direction; "one drift, the `~` hardly matters" if reset is below 1/3; "the arc is the stanza's gradient seen from afar" if at most 1/3
  of the poem-scale difference is left with the clause held fixed; "two gradients" if reset and the share left are both above 2/3;
  otherwise "mixed".
- Same characters? For every character with 200+ uses: log ratio of its rate in later against first clauses (same places), and in final
  against first stanzas (clause number fixed). Rank correlation between the two scales, each scale taken from a different corpus so
  that they share no noise, and divided by how well each scale agrees with itself across the corpora.
- D43 asked whether its arc survives without the pointer. The same poem-scale numbers on OFF answer that, for D43's own groups too
  (我 你 唱 來; 誰 呢 嗎 永 生 歲 憶 忘).

**L3. Where the odds come from, on the same page.** Her finished FRESH ON poems, stock forward(). At every step at which she wrote a word
character I take her odds at temperature 0.85 of an image (a person), given that a word character comes, and split each
character's odds between vocabulary and copying as they share it before the temperature. For effect 1: opening steps, first against
later at the same place. For effect 2: clause 1 against clause 4+, all stanzas. Pointer's share of the effect = difference in the
copied part / whole difference. Also: the pointer muted at that one step only. And for comparison the blank page (`~` alone)
and the training counts.

**L4. Does the pointer copy image openings?** (a) Neighbouring stanzas that both open on an image, against stanza k+1 dealt out again
across poems at the same k (1..5, 6+), ON and OFF. (b) Stanzas after the first: openings on an image character that is *not yet on
the page*, which no copying can explain, against later clauses at the same place; and the same for characters already there.

## Secondary (no weight)
- S1, positional register: image, person and other characters by clause number and by stanza number. And which registers open
  stanzas if nobody picks one: for all 96 tag rows, share of first-clause openings / share of later openings at the same place.
  Where do the eight image rows rank (10,000 random sets of eight rows)?
- S2, variants of effects 1 to 3: sheet rows only; stated list only; a wider set (rows 16, 20, 39, 41 as well: seasons, night, light,
  land and world); without 月; without the four images that are also the agents' names (月 花 梨 枝, D42's E8); D42's eight persons;
  persons without 君; clauses cut at 。 and ， only; stanzas after the first only (D42's weak spot); stanzas with two or more clauses
  only; without clauses that already stood in the poem; later clauses only where a sentence starts.
- S3: which images open stanzas, with counts and ratios. The commonest image-then-person pairs of clauses 1 and 2.
- S4: the agents' printed lines (D12's natural.txt), the same shares. Far too few for a test.
- Examples: lowest seed first, by rule.

## Gates (abort on failure)
- G1: weights sha256 the same at the start and at the end.
- G2: the batched generator writes stock generate()'s poems, 12 seeds with the pointer and 12 without.
- G3: my reader gives back published numbers. D42's E4 on set B with its own definitions (20.0%, 9.0%, 2.21; images 14.2 9.3 7.3
  6.0; persons 14.8 18.8 20.9 23.8; pairs 3427, 1204, 4775, 2994). D43 on its own poems (openers 857 of 5346 and 1203 of 6186,
  closers 150 and 126).
- G4: placebo. With the clauses really shuffled inside each poem, effect 1 over its null and effect 2 come out at 1 within 0.05, effect 3
  at 50% within 2 points, the lift at 1 within 0.05.
- G5: a poem written by hand, every count worked out on paper.
- G6: the odds of L3 add up: expected and counted image openings within 4 standard errors, for first and for later clauses.
Afterwards `crosscheck.py`, which shares no code with analyze.py, recounts the main numbers from the saved poems, and `verify.py`
checks every number of the brief against output.txt.

## Already known (not predictions)
- D42's E4 did most of this on set B, with 50 of my 51 characters and eight persons: 2.21 [2.15, 2.28] with the pointer, 2.59 without;
  persons 14.8% to 23.8% from line 1 to 4, 15.2% to 24.4% without the pointer; neighbouring lines 8202 image first, 4198 person first
  (66%). So on REUSED bars 1 and 2, the first half of bar 3 and most of bar 4 are as good as met. The tests that can fail are FRESH,
  the division by the null, the order across a `~`, and all four labels.
- The dispatch's list was written after D42's tables, and so were D42's rows. Only FRESH is untouched by that.
- D42's weak spot: without first stanzas its order test misses its bar.
- D43 (500 poems): 我 你 唱 來 rise from 160.31 to 194.47 per 1,000 from first to final stanza, 月 falls by 30.6%, 春 more than doubles, final
  stanzas are 2.188 characters longer.
- D40: 君 stands early in passages (52.2% of its uses in the first five characters, average 30.0%). It works against effect 2.
- D01, D42: she copies little on a `~` (0.113; 0.135). D39: the training counts are loudest at openings.

## Predictions, for the record
- Effect 1: 2.2 at the same place; the null's ratio 1.1, so 2.0 after division. Meets bar 1. Stanzas after the first alone: 1.9.
- Effect 2: 14% to 23%, 1.6 times. Meets bar 2. Effect 3: 66% inside, 30% across. Meets bar 3.
- Kept without the pointer: 1.1, 1.0, 1.2. Meets bar 4. Verdict SUPPORTED 75%, PARTIALLY 23%, else 2%.
- L1: lift 1.0, "two habits side by side" (60%); a figure 15%.
- L2: images "no arc" or "opposite" (春 against 月); persons "two gradients" (50%) or "mixed" (30%). Reset about 0.8 for both. Of the
  poem-scale rise of persons about half is left without the pointer. Same characters: correlation about 0.4.
- L3: the pointer's share of effect 1 under 0.1, of effect 2 about 0.3.
- L4: image openings follow image openings 1.4 times as often as by chance, 1.1 without the pointer. New images: 1.8.

## Deviations
- Path: the task text spells the lane folder `.../profiles/mapl e/...`. No such folder exists; the lane lives in
  ``, and that is what this run and the brief's `run:` line use.
- None otherwise at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 20:32 EST, timing probe on 250 throwaway seeds (9800001..): 12.0 ms per poem with the pointer, 10.3 ms without, under 4
  minutes for both arms. By the size rule FRESH is 10,000 poems per arm, seeds 4700001..4710000.
- 2026-12-24 20:34 EST, before the full run. Smoke test on throwaway poems (seeds 9700001.., 400 per set, D42's sets replaced by
  throwaway ones too), read with all digits masked, to find crashes. No crash; one bug: tag row 1 holds no word character and stood at
  the top of S1 as 0/0. Rows with under 0.2% of the openings are now left out of that ranking. Words and signs were not masked,
  so on those 400 poems I saw: bar 1 missed, bar 2 met on one of the two sets, bars 3 and 4 met, PARTIALLY SUPPORTED, L1
  "undecided", L2 mostly "mixed", images falling and persons rising from first to final stanza, a minus sign on the pointer's
  share of effect 1, and the examples. No rule, bar, set or definition was changed after that.
- Same entry, details the text above leaves open, as the code has them: verdict rule 2 goes by point estimates; S1 and S2 use the
  first 300 of the 1,000 resamples; L2 also prints the first-against-later difference in shares of characters at the same place;
  a clause number that is missing on one side gets no weight in "clause held fixed" (matters only for the hand-written poem);
  the bootstrap for the rank correlations of L2 draws characters, not poems.
- 2026-12-24 20:40 EST, after the first full run (20:34 to 20:39, 277 s, all gates passed, verdict printed: SUPPORTED, 4 of 4 bars on
  both corpora; that output is kept as `output-first-run.txt`). An EXPLORATORY part is added at the end of analyze.py, run alone
  (`--explore`) and appended to output.txt, so the preregistered part stays as it was printed. None of it has weight.
  - E1, because S1 shows that openings change between stanza 1 and stanza 2 and then hardly at all (images 26.9%, then 17.8 to
    19.0%): is D43's arc a slope through the poem or one step after the first stanza? Shares by stanza number with the clause
    number held fixed; first, second and final stanza of the same poems; the reset by stanza number. My guess: mostly one step
    for images, a step and a slope for persons; from stanza 2 on the reset is about 0.9.
  - E2, because bar 3 says that the stanza starts over but not what makes it do so: the sign `~`, or the place and the page before
    it? For every FRESH ON poem one clause boundary inside a stanza and one between two stanzas, both after a 。, drawn at random.
    Same page, `~` put in or taken out, then her odds (temperature 0.85) of an image and of a person, given that a word
    comes. Inside places are weighted to the places of the others. My guess: the sign makes at least 80% of the difference.
  - E3, because S1's list is headed by things that are not nature (house and street, clothes, concrete nouns): are images special?
    The same ratio for *other things* (on in rows 30, 31, 46, 89 or 91: clothes, body, objects, house and street, concrete nouns, and not
    among the 51), with and without the 20 names of D42's E8, and for *linking words* (rows 65, 67, 68: also, adverbs, again).
    My guess: other things about as strongly as images, linking words under half.
- 2026-12-24 20:41 EST, before the exploratory part is run: smoke test on 300 throwaway poems per set, digits masked, no crash. The
  signs and the number of digits showed that a `~` put in moves the odds the way a real one does. Nothing was changed after that.
- 2026-12-24 20:48 EST, after the exploratory part (105 s, appended to output.txt; a second run of the whole script in one go printed the
  same bytes) and after `crosscheck.py`, which shares no code with analyze.py and agrees on all 535 numbers it recounts. One more
  exploratory item, none with weight:
  - E4, because L2 does not give back one of D43's results: its closers (誰 呢 嗎 永 生 歲 憶 忘) fell by about a quarter from first to final
    stanza on 500 poems; here they fall by 3% on FRESH and 6% on REUSED, while its openers come back. How often does a sample of
    500 of these 30,000 poems show a fall as large as D43's? My guess: 2 to 5% of samples.
  output.txt is then written once more by a plain run of analyze.py; its first 347 lines have to equal `output-first-run.txt`.
- 2026-12-24 20:54 EST: the clock times of the four entries above were first written down by guess (20:40, 20:50, 20:55, 20:50) and are
  corrected here to the logs of the runs. Their text is unchanged. The last run (20:49 to 20:52, 214 s) reproduced the first 347 lines
  byte for byte, and everything else apart from the new E4.
- 2026-12-24 20:57 EST, closing note. Against the predictions: effects 1 to 3, what is kept without the pointer, and L1 came out as
  expected (null ratio 1.12, stanzas after the first 1.84). Wrong: images do have an arc along the poem, in the same direction; without
  the pointer the persons' arc loses nothing, I had said half; reset 0.71, not 0.8; the pointer's share of effect 2 is 0.77, not 0.3;
  new images 3.09 times, not 1.8. Exploratory guesses: E1, E2 and E4 right, E3 half right (without names other things have 1.70, images
  2.02). `crosscheck.py` agrees on 535 of 535 numbers, `verify.py` finds every number of the brief in output.txt. About 18 minutes of
  compute, one process at a time, one thread; the first crosscheck run left torch at its default threads for one small bootstrap,
  which is fixed, and the run was repeated. The poem follows.
- 2026-12-24 20:57 EST, a minute later. The closing note was early. My draft of the brief said that the switch behind E2 is "most likely" her own vector for
  `~`, because the table gives `~` 。 ⏎ ？ ！ one entry (D39). That can be measured, and D44 and D46 have been filed meanwhile (D46: turning that
  vector up lowers 愛你 and widens her odds). So one last exploratory item, before any code for it is written:
  - E5. (a) E2's places inside a stanza, with each of the five signs put in after the 。: `~`, a second 。, ⏎, ？, ！. They share the table
    entry, so whatever differs comes from her own vectors. (b) E2's places between stanzas as written, with the own vector of `~`
    (`input.word`, reading side only, a fresh copy in memory) replaced by that of 。, and at 0, 0.5, 1 and 2 times its size (D46's dial).
    My guess: (a) 。 leaves the image odds within 2 points of the 8.5% without a sign, ⏎ moves them a little; (b) with the vector of 。 the
    image odds fall under 9%, and they rise with the dial, about 14% at 0.5 and 22% at 2; persons the other way round.
  Then once more: plain run, crosscheck, verify, poem.
- 2026-12-24 20:58 EST: smoke test of E5 on 200 throwaway poems, digits masked, no crash. The number of digits gave away that `~` alone
  among the signs brings the image odds to two digits, and that 。's vector takes them back to one. Nothing was changed after that.
- 2026-12-24 21:12 EST, final note. E5: all guesses right (a second 。 8.0%, ⏎ 10.0%; with the vector of 。 7.4%; dial 14.3% at 0.5, 21.1% at 2).
  The last plain run (20:58 to 21:07, 528 s on a busier box) left the first 347 lines and E1 to E4 as they were. `crosscheck.py` now
  also covers E5 and agrees on 545 of 545 numbers (its first version of that part stopped on a name error, fixed); `verify.py`: no
  failures. About 28 minutes of compute in all. The poem follows.
- Same note: the header of this file and of the registered copy said 20:40 at first, a guess; it was set to the clock (20:26) at 20:31,
  before anything ran. Nothing else in the registered copy was touched.
