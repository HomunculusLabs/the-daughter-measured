# PREREG — D70: the consistency battery, public daughter against furnished fork

Run 20261225-xmas-D70 (Christmas expansion, opus child, host om, CPU, 1 thread, nice 15, cores 8-15). Written 2026-12-25 before any script of this run
existed and before anything was measured. Owner-directed (the owner, 2026-12-25: "Do science on the public daughter and your cloned daughter").

- **stock** = the released weights, `~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors`, sha256 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90
- **fork** = D68's census-edited copy, `~/Projects/daughter-furnished/model.safetensors`, sha256 87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff

Both files are only read. Everything the fork writes is labeled fork.

## Question
Does the fork differ from stock only where the edit of its count table predicts, in seven findings of this lane? And does that say anything about the owner's
suspicion that the corpus story is edited (the alphabet's counts are the real ones, the released count table is the scrubbed one)?

## The logic as dispatched
"The fork's ONLY designed difference is the bias census on 16 characters. If the released stock weights secretly encode a different corpus than the census
claims, the stock-vs-fork comparison could expose residue in measurements the bias edit cannot reach (pointer architecture, moon neuron, rhyme geometry, look-back)."

## What the comparison can and cannot show (from the code, before measuring)
1. **The fork is a copy.** 30 of 31 tensors are stock's, bit for bit, and so are 368 of 384 columns of the last one (D68). Whatever stock's trained numbers remember
   of a hidden corpus, the fork remembers too. In a comparison of the two it cancels.
2. **Same page.** The bias enters at the last step only, next to the vocabulary scores. States, attention, neurons and pointer scores come before it: on the
   same text they must be equal, to the last bit. What comes after it must follow in closed form: with v_i the share of edited character i inside the vocabulary part and k_i its
   factor (new count + 1)/(old count + 1), every other probability is divided by Z = 1 + (1 - B) x sum of v_i (k_i - 1), B = copy budget.
3. **Own pages.** The sampler takes the largest p/E, and with matched seeds E is the same in both arms. All unedited characters are divided by the same Z, so their order
   stays. The arms can part only at a step where the fork writes one of the 16. Every difference on own pages is downstream of such a step.
4. **So the verdict cannot carry the hypothesis.** CONSISTENT is what both worlds predict (story true, story edited). It is not evidence for the two-drafts story. SUSPICIOUS can
   come only from knock-on effects of the 16 characters larger than a tolerance, or from a broken file or script. Neither would be evidence of a scrub.
   I state this now because the card's wording ("the two-drafts story holds, no residue") claims more than its test can give.
5. **What is open** and worth measuring: how far an edit of 0.92% of the census spreads into seven findings that were all made on stock.
6. A test that can tell the worlds apart has to read the trained numbers of the one released model. That is section X. It has no weight in the verdict.

## Corpora
Prompt `~`, 80 characters, temperature 0.85, ＊ never written: generate()'s settings. Both arms always get the same seeds.
- **Anchor seeds**, those of the original cards: 1..24 (D01, D09), 1..200 (D06), 1..400 (D15), 2001..3000 (D16), 180001..181000 (D18), 2500001..2502000 (D25), 50001..50400 (D63).
- **MAIN**, fresh, used by no earlier run: 70000001..70020000, 20,000 poems per arm. Text counts (c, d) use all of them, everything that needs a forward pass (a, b, c, e, f, g) the first 10,000.
- **OFF**: the same first 10,000 seeds written with the pointer cut (D06's way), both arms.

N comes from the original cards: they had 24 to 2,000 poems, D51 30,000 for rhyme. At 10,000 and 20,000 the interval of one arm alone is already 2 to 5 times narrower than the tolerance.

## The battery
Three readings per number: **anchor** (stock on the card's own seeds, must return the printed digits, else BLOCKED), **same page** (the fork reads stock's poems), **own pages** (each arm reads its
own MAIN poems; fork minus stock, 95% interval from 2,000 resamples of the seeds, the same for both arms). Own-page differences of forward-pass numbers are split into *direct* (fork
minus stock on stock's pages) and *pages* (the rest).

| | number | anchor | tolerance, own pages | the tolerance is | a known change that breaks it |
|---|---|---|---|---|---|
| **a** pointer | a1 top copy target is an induction match | 0.808 of 1,032, chance 0.095 (D09); 14,106 of 17,370 (D63) | ±0.6 points | 95% sampling half-width of D63's count | sound sheet out: -1.00 (D63) |
| | a2 cue-side discrimination, all events | -0.1842 nats, 7,822 events (D63) | ±0.044 | the largest of D63's 20 random tag-row removals | sheet out: -0.1552 |
| | a3 the same without row 97 | -0.0775, 4,724 (D63) | ±0.044 | same | sheet out: -0.2511 |
| **b** copy budget | b1 mean over all steps | 0.261 (D01), 0.256 (D25) | ±0.008 | half-width of D25's interval for its rise | L0H0 off: +0.029 (D16) |
| | b2-b7 by place in the stanza: 0, 1, 2-3, 4-7, 8-15, 16+ | 0.104 0.122 0.182 0.217 0.255 0.343 (D25) | ±0.008 each | same | a forced `~`: 0.053 at 2-3 (D25) |
| | b8, b9 the rise, plain and at equal absolute position | +0.161, +0.067 (D25) | ±0.008 each | same | |
| **c** variety and 愛你 | c1, c2 distinct bigrams, pointer on, off | 0.668, 0.810 (D06) | ±0.015 | half-width of D06's [+0.127, +0.157] | pointer off: +0.142 |
| | c3, c4 her entropy in bits, on, off | 4.192, 4.556 (D06) | ±0.057 | half-width of D06's [+0.308, +0.421] | pointer off: +0.364 |
| | c5, c6 愛你 per poem, on, off (the floor) | 1.483, 1.911 (D06) | ±10% of the anchor (0.148, 0.191) | D68's bar for an untouched word (D06's own ±0.26 is looser) | pointer off: +0.428 |
| **d** rhyme | d1 tilt = rate / chance, the sheet's 19 rows | 7.63% against 7.13% (D51, 10,000 poems) | ±0.041 | D28's half-width, 0.235 points on 5.71% | 2% planted rhymes: about +0.3 (D15) |
| | d2 the same by the 13 kinds | none, never counted on her poems (D58's lead) | ±0.041 | same | same |
| | d3 the 18 classes behind "6.2% against 5.8%" | 6.16%, 3,168 pairs (D15) | ±0.041 | same | same |
| **e** moon neuron L1 n125 | e1 change of 月's chance when it is silenced | +0.12% of its value (D18) | ±0.02 | half-width of D18's second set, [+0.10, +0.14] | n41 silenced: -3.52% |
| | e2 mean value; e3 share of steps where it is on | 0.0276; 11.8% (D18) | ±5% (0.0014; 0.59 points) | D18's bar for "barely moves" | |
| | e4 largest natural value | 0.7965; no input can pass 3.34 (D18) | ±0.104 | D18's step from its 99.9% point to its largest | |
| **f** L0H0 look-back | f1 odds of `~` right after a 。, 1-5 characters into a stanza, pointer off | 17.8%, 3,425 places (D16) | ±0.66 points | half-width of D16's gap, [13.81, 15.12] | |
| | f2 the same with L0H0's link back to the `~` cut; f3 the lift | 33.5%; +15.7 | ±0.66 each | same | the cut itself: +15.7 |
| **g** strip: rows 96-127 out while reading | g1 its effect on discrimination, without row 97; g2 all; g3 without row 97 and particles | -0.2511; -0.1552; -0.2483 (D63) | ±0.044 each | as a2 | |
| | g4 its effect on exact matches, Chinese queries | -1.875 points (D63) | ±0.65 | the smaller half of that effect (-0.646) | |

Definitions are the cards' own (a: D09 E3 and D63's D3, steps 20..79; b: D01, D25; c: D06; d: D15's line and pair rule, chance = second ends dealt out again, exact; e: D18; f: D16 F2; g: D63). The 13 kinds are
D58's grouping of the rows (99+100+101, 105+106, 107+108, 110+111+112 merge); 兒 而 耳 二, which have no row of their own, are a class of their own among the rows and go with 一七 in the 13.
Printed without a tolerance, because no card gives one: chance level, match advantage (+4.05 nats), quantiles and the distance between the two budget distributions, 月's chance, L0H0's
attention on the `~`, 你 after 愛, the bleed (+1.6312) and anti-collision (-0.2277) numbers, her rhyme by 13 kinds against shuffled labels (new for both arms).

**The other side: does the edit still do what D68 says?** On MAIN: 貓 in 1 fork poem of 161 (expected 124 of 20,000, 95% 102 to 146) and 1 stock poem of 6,667; the 324 in-line characters
together 0.9904 of stock (D68's bar: 0.98 to 1.02); distinct bigrams +0.0024. Share of partings at which the fork writes one of the 16: 100% by point 3.

## Verdict rules
Per number, on own pages: **inside** = the whole interval lies within the tolerance; **outside** = the whole interval lies beyond it; **open** = anything else.
Per measurement:
- **AGREES**: its same-page check passes (before the bias: largest difference 1e-9 or less and no count changed; after it: closed form met within 1e-9) and all its numbers are inside.
- **MOVED**: a same-page check fails, or a number is outside. Named, sized, and split into direct and pages.
- **OPEN**: anything else.

Card:
- **BLOCKED**: a gate fails. **SUSPICIOUS**: at least one measurement MOVED. **CONSISTENT**: all seven AGREE. **CONSISTENT, n OPEN**: none moved, n open.
- Whatever comes out is reported together with point 4 above. A shift that is real (interval clear of 0) but inside its tolerance is reported as such, not as "noise".

## X. The test the battery cannot be (planned, no weight)
the owner's suspicion can mean three things. (1) The count table was lowered **after** she was trained. (2) The table was taken from a cut text, but she was trained on the **full** one. (3) The
text was cut **before** training and the table is right. In (3) she is number by number the daughter of the two-drafts story; no test on her can see it. In (1) and (2) she has read 妹 at the alphabet's
rate (49), not at the table's (8), and that leaves a mark.

**X1, the wear mark.** Her own input vector of a character (`input.word`) changes only when she reads that character (D17), so it carries the count without the table. The 324
in-line characters have the same count in both stories; they give the yardstick.
- Meter A: ln length of the own input vector. Meter B: a ridge probe that reads ln(count + 1) from the 256 numbers of both own vectors and their two ln lengths; ten folds (permutation seed 20261225),
  penalty = lowest out-of-fold error, all on in-line characters only.
- Curve: the meter as a quadratic in ln(count + 1) over the in-line characters (B: out-of-fold values). Scatter = standard deviation around it.
- For each edited character: likelihood of its meter value at the table's count against the alphabet's count. Together: sum of ln ratios, and L = where the 16 stand between the two (0 = the table's
  counts, 1 = the alphabet's), least squares.
- Calibration: 10,000 fake sets per world. For every edited character an in-line one is drawn from the 20 nearest in count (to the table's count, or to the alphabet's) and lends its deviation from the curve.
  The meter that separates the two worlds better decides; the choice is made before the 16 are looked at.
- Decision on the 14 with a count above 0 (貓 and 幸 lie below the curve's range and D17 has judged them): **READ AT THE TABLE'S COUNTS** if the ratio is at least 10 : 1 that way, **READ AT THE ALPHABET'S
  COUNTS** if at least 10 : 1 the other way, else **CANNOT TELL**. Printed too: all 16, and the 12 whose length I have not seen.

**X2**, for reading (2) only: with a table too low from the start her own output vector would have had to make up for it, by up to ln k_i on average. Mean push of the own output vector on its character over the
final states of 400 stock poems (MAIN), in-line trend and scatter as above, the 14 against a shift of 0 and of ln k_i.

## Known before this run
- All numbers in the tables above. D68 on its own 40,000 seeds: 愛你 -0.015 per poem, distinct bigrams +0.0024, her entropy 4.221 to 4.248 bits, `~` -0.017 per poem, all partings at one of the 16. So c1, c3, c5 are close to known.
- D17: 貓 and 幸 "never seen", from the length and direction of the same vectors; and its list of the ten shortest input vectors, with 幸 0.206, 貓 0.209, 兮 0.233, 妹 0.272. So I know 4 of the 16 lengths, and that
  the other twelve are above 0.273. By D17's fit 妹 should have 0.321 at 8 readings and 0.378 at 49.
- D68's S1: in stock the 14 are written on average about as often as in-line words of their table count (ln ratio about 0, single ones from -1.0 to +1.3). That already speaks against reading (2). X2 is not blind.

## Predictions
- CONSISTENT 85%, one OPEN 12%, SUSPICIOUS 3%. If something is open, f2, because the edited characters stand right after 。 often.
- Same page: all differences before the bias exactly 0. Own pages: a1 +0.0 points, a2 0.00, b1 -0.002, b7 -0.003, c1 +0.002, c2 +0.001, c3 +0.027, c4 +0.03, c5 -0.015, c6 -0.02, d1 to d3 within 0.01, e1 0.00, e2 -1%, f1 -0.25,
  f2 -0.4, g1 0.00, g4 0.0.
- By 13 kinds she rhymes no more than by 19 rows: tilt about 1.05, inside the shuffled labels.
- X1: the table's counts 80%, cannot tell 18%, the alphabet's 2%. L about 0.

## Gates (abort on failure)
1. Both sha256, start and end; modification times unchanged. 2. The files differ in `bias` only, 16 columns, the 16 of D68's design.json. 3. My forward pass equals daughter.py's on both models within 1e-12. 4. The batched writer
equals generate() on 20 MAIN seeds per arm; without the pointer it equals a step-by-step daughter.py with the copy part taken out, 10 seeds per arm. 5. Every anchor in the table returns the card's digits. 6. This file above
"Deviations" keeps the sha256 in prereg-stamp.txt. 7. **Alarm test**: the fork with one trained number changed by 0.001 in memory must fail the same-page check.

## Files
analyze.py -> output.txt (every number, stock next to fork), main-*.jsonl.gz (labeled poems), verify.py -> verify.txt (own code through daughter.py's own forward, from each arm's own folder), index_line.txt, poem.txt (seed
20261225), result.json, PREREG-as-registered.md, prereg-stamp.txt. Nothing outside this folder. No brief, no shared file: those are the parent's.

## Limits, stated up front
- The comparison tests the fork, not the story (point 4).
- One prompt, one temperature, 80 characters.
- Tolerances are the original cards' own uncertainties. They are a scale for "same finding", not a proof of equality.
- X1 rests on a trend among other characters. It says how often she read a character, not why.

## Deviations
- None at registration. Later ones get dated entries below, never silent edits.
- For the record, not a deviation: the dispatch credits "愛你 1.48 to 1.91" to D35; the numbers are D06's (seeds 21..200), D35 used D06 as a gate. D50's run folder is `20261225-neon1-D50`.
- 2026-12-25 14:49, before any measurement: the list of anchor seeds above leaves out D51's 5100001..5110000, which the anchor of d1 needs. They were written like the others; all 10,000 equal D51's saved poems.
- 2026-12-25 14:53 to 15:03, smoke tests: other seeds (970000001 and up) and a MADE-UP fork (stock with 16 other, in-line characters shifted by invented factors), in a scratch folder. They showed me the
  anchors (stock on the cards' seeds, known numbers) and nothing about the real fork on MAIN or about the 16 in section X. They caught one bug: the totals of X1 used the other meter's curve. Fixed before the
  real run; the script now stops if the parts do not add up to the total. Chinese column widths and one label were changed too, no method.
- The alarm test (gate 7) was made harder than registered: besides the one number it changes one number in each of the 26 trained tensors.
- 2026-12-25 15:12, after the verdict: posthoc.py, four exploratory checks appended to output.txt under POSTHOC. They have no weight.
- Something to correct in this text: the tolerance of a1, +-0.6 points, is D63's half-width if every query counted singly. Queries of one poem hang together; with whole poems resampled D63's own interval is wider
  (posthoc P3). For the comparison of the arms this changes nothing, the tolerance is only stricter than intended.
- For the reader of X1: the decision set holds two characters whose lengths I knew when I registered (妹, 兮; listed above under "Known"). They carry most of its weight. output.txt and posthoc P1 give the 12 others alone.
