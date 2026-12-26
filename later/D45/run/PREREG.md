# PREREG — D45: why is the census loud at stanza openings?

Run 20261224-wave6-D45 (wave 6 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 20:3x EST, before any D45 code
existed and before any number of this run was computed. Looked at so far: the lane's files, the briefs D01, D05, D12, D15,
D17, D25, D39, D42, D43, the code and output of D39, the bias readout of D43 (its S8), and D17's first gate.

Queue item (verbatim): "D45 — Why the census is loud at openings (D39 lead): census voice 34.2% overall but 57.0% at stanza
openings, while D43 shows W['bias'] is time-invariant. Map the bias's per-position rows (W['bias'][:T]); decompose the
opening share into the bias's own early rows vs post-~ context (zero-bias on identical ~-initial prefixes, measure ΔP at
position 1)."

## Question
Her output bias adds a fixed amount to every character before she picks one: the log of how often it stood in her training
text (the census). D39 asked which part of her each character depends on most. For the first character after a `~` that is
the census in 57.0% of cases, from the sixth on in 30.7%. The bias is stored with one row per position. So where does the
loudness come from?
1. **The rows.** The early rows could be stronger than the later ones.
2. **The words.** She could simply open on the characters that are common in the census.
3. **The context.** After a `~` the rest of her could go quiet, so that the same census is heard more.

1 and 2 are "the bias's own design", 3 is "the post-`~` context".

## Known before this run (disclosed, so not predictions)
- **The rows are identical.** D17 stops if the 128 rows differ, and it ran. D43 printed no shift between steps 1-15 and
  50-80. So 1 is dead before I start. The map below is a check, not a test. Even with different rows the bias could only
  know the absolute position, and later stanzas open anywhere.
- **2 looks dead too.** D39: the same words are census-voice at 58.6% as openers and at 28.7% from place 6 on.
- D39, average hurt in nats at place 1 / 2-5 / 6 and later: census +1.129 / +0.975 / +0.689, table +0.746 / +1.162 /
  +1.024, own vectors +0.172 / +0.523 / +0.546. First character of a poem 57.8%, of a later stanza 56.9%. By single place:
  57.0, 33.2, 44.5, 41.0, 39.9.
- D01, D25: right after a `~` she copies little (0.113 of her odds; 0.093 when the `~` was forced in).
- D39 printed one poem written without the census. It opens on 滿光窗葉.

## Terms
- **Step** t = index of the last character read (the prompt's `~` is step 0). The next character gets row t of the bias.
- **Place** = characters since the last `~`; 1 = first after it (D39). **Opening** = place 1. **Later** = place 6 and on.
- **Models**: intact; no census (`bias` = 0); no table (`descriptors` = 0); no own vectors (`input.word` and `output.word`
  = 0). Each is a fresh `Daughter` from an in-memory copy of the weights, as in D15 and D39. Stock `forward` for all.
- **Hurt** of a part at a character: ln P(intact) - ln P(without it), same text before it, temperature 1, copying
  included. **Voice**: the part with the largest hurt; nobody if none is above 0; tie if the two largest are within 1e-9.
- **Expected voice**: after any text, label all 384 characters and weight them by the odds she samples from (temperature
  0.85, ＊ blocked). It is what D39's count tends to if she wrote the next character many times. I need it because a `~`
  that I put in has no character of hers behind it.
- **Census-driven share** of the odds for the next character. p = her odds (raw forward(), all 384, copying included), p0 =
  the same without the census, c = the census alone (exp(bias), summed to 1), u = all 384 equally likely, D(q) = KL(p||q).
  From knowing nothing to her odds is D(u) nats. The census gets the average of what it brings first, D(u) - D(c), and
  what it brings last, D(p0); the rest of her gets the other half-sum. Share over many places = sum over sum.
- **Moved odds** = half the summed absolute difference between p and p0 (the queue's ΔP mass).

## Corpus
2,000 fresh poems (`~`, 80 characters, temperature 0.85), seeds 4500001..4502000, used by no earlier brief.

**Pairs.** From every poem with a `~` of her own at steps 5..79, one such `~` at random. Its partner is another poem in
which the next character at the same step stands at place 6 or later, at random, no poem partner twice while unused ones are
left. Same step means same row of the bias and equally much text. Versions, differing only in the last character read:
- OPEN: as written, it ends in her `~`. OPEN⏎: that `~` replaced by a line break.
- RUN: the partner as written, in the middle of a stanza. RUN~: its last character replaced by a `~`. RUN⏎ and RUN。 alike.
- BARE: nothing but a `~`.

**Gap** = expected census share in OPEN minus that in RUN.
Intervals: 95%, 2,000 bootstrap resamples of poems (or of pairs), seed 20261224.

## Tests
- **T1, the census carries the opening.** Census-driven share over all openings at least 50.0%, and at least 10 points above
  its value at later places. Guess: 58% against 30%.
- **T2, a `~` is enough.** (RUN~ minus RUN) / gap at least 0.80. Guess: 0.95.
- **T3, it takes a `~`, not just any break.** (OPEN minus OPEN⏎) / gap at least 0.50. Guess: 0.55, close to a coin flip.
  `~` and ⏎ have the same entry in the table (D39), so this is also what her own vector for `~` does.

## Verdict (first rule that applies), on the claim "it is the post-`~` context, not the bias's own design"
1. BLOCKED: the model does not load or a gate fails.
2. NO STRUCTURE: on the fresh poems the gap is under 5 points, or its interval contains 0.
3. REFUTED: the rows account for at least half of the gap, or the choice of characters does (S3), or T2's ratio is below 0.50.
4. SUPPORTED: T1, T2 and T3 pass.
5. PARTIALLY SUPPORTED: anything else.

My odds: T1 65%, T2 85%, T3 50%. SUPPORTED 30%, PARTIALLY 68%, REFUTED 2%.

## Planned, no weight in the verdict (except where rule 3 names it)
- **S1. The map.** Rows 0..20, 64 and 127: the ten highest and three lowest characters, rank correlation with the census counts of
  D15's `sheet.tsv` (minus 1, D17), top five against the census's top five. Largest difference between any two rows. Then
  the openings scored with every row replaced by row 127: change in ln P and in the census share. How many different steps
  openings stand at, and the census share of openings by step.
- **S2. Place by place**, 1, 2, 3, 4, 5, 6 and later: census share (counted on the character she wrote, and expected),
  hurts, moved odds, D(p0), census-driven share, entropy, copied share.
- **S3. Words or place?** The gap between openings and later places split exactly, character by character: other characters
  (composition) against the same characters voiced differently. Guess: composition -2 points of about 26.
- **S4. Louder census or quieter rivals?** A character is the census's if the census hurt beats the best rival (the larger of
  the table's and her own vectors', at least 0). Give the openings the later distribution of one, of the other, of both (matched by
  quantile), average over the two orders. Guess: 10 points from the census, 15 from the rivals.
- **S5. Why does the census hurt more there?** Exact identity: hurt = (what the bias adds to this character, thinned by copying)
  minus ln Z, where Z is how common, on average, the characters are that she would write without it. Guess: the first part is
  lower at openings (no signs there), ln Z falls by more. Her odds after a bare `~` with and without the census, and what the
  rest of her adds to the census there: signs against words, and which words go up and down.
- **S6. The pointer.** The gap with the pointer muted in all four models.
- **S7. Other breaks.** Census share by the character just read: `~`, ⏎, 。, ␣, ，, ？, words; all characters and words only.
- **S8. Does the poem so far matter at an opening?** The first five characters of each paired stanza scored with the text before
  the `~` and without it. How far her odds in OPEN are from BARE, against how far two RUN texts are from each other.
- **S9. Other ways of asking.** The gap with averages instead of zeros, with the copied share held fixed, with the pointer as a
  fourth voice, for her most likely character. T1 without ＊, at sampling odds, among words only.

## Gates (abort on failure)
1. Weights sha256 7a1e5c2a...ba90 at start and end.
2. Each edited copy differs from the file in the named tensors only.
3. My batched writer gives the text of stock `generate()`: 20 seeds. Stock `generate()` without the census gives the same poem
   twice (2 seeds, second time from a new instance).
4. D39 comes back on its own saved poems (read only): 9,187 openings; census 57.0 / 39.6 / 30.7 and 34.2% overall; its nine hurts
   by place. D01's 117 openings with 0.113 copied, 0.261 overall.
5. The no-census odds worked out by hand from the intact ones equal the edited model's (gap in ln P below 1e-6).
6. The table behind the bias is D17's: 57,330 characters, 1,689 of them `~`.
7. Expected and counted census share agree within 2 points on the fresh poems, at openings and later.

## Method
`analyze.py` → `output.txt`; every number in the brief is printed there. `crosscheck.py` repeats the headline numbers from the raw
weights with its own model code. `verify.py` checks the brief against output.txt. A smoke test on other seeds (9101..9160) only
catches crashes; I read it with the digits masked. Budget about 40 minutes of compute in all.

## What each answer would change
- Context: D43's "time-invariant" holds for the table and not for what the table does. The census is what is left when the poem has
  nothing to say, and any port or edit of the bias is felt most at openings.
- Words or rows: D39's opening row would be about the bias, and D43 would need a correction.

## Limits, stated up front
- The parts are removed whole, which puts her in states she never reaches by herself (D39 says the same).
- A forced `~` in mid-line is a place she would hardly choose. T2 is reported apart for cuts after a 。 and after a word.
- One prompt, one temperature, her own poems. Her training text is not public.

## Notes
`queue.md` carried no IN FLIGHT mark for D45 when I started; I do not edit it. D44 and D46 run next to me in their own folders.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 20:31 EST, before the main run.
  - Clock: the "20:3x" in the header was a guess. This file was first saved at 20:26:05 (sha256 130321e9224fa77b...). Everything above this
    section is as first saved.
  - Smoke test at 20:29 on seeds 9101..9160: runs to the end, all gates pass. I read it with the digits masked, but the mask lets characters and
    plus and minus signs through, and the bare `~` is the same text in every run. So I have seen **which** characters she would open with
    without the census (舟 金 返 木 星 黃 風 ...), which ones the rest of her moves up (月 風 衣 知) and down (你 的 也 愛) there, and for the 60
    smoke poems that the gap is positive, that the composition part is negative and that ln Z is below 0 at openings. No size was visible.
    Tests, bars and guesses stay as they were. In the code only the way the last-row model is built was tidied before that run.
- 2026-12-24 20:42 EST, after the main run (202 s, all gates pass; the entry above says 20:31, by the clock it was 20:30). Verdict PARTIALLY
  SUPPORTED, 1 of 3, and final: T1 58.5% against 36.2% (pass), T2 0.72 against a bar of 0.80, T3 0.21 against a bar of 0.50. That output is kept as
  `output-main-run.txt`. Against my guesses: T1 58/30 came out 58.5/36.2, T2 0.95 -> 0.72, T3 0.55 -> 0.21, other characters -2 points -> -13.7,
  louder census 10 -> 13.5, quieter rivals 15 -> 8.1. Three things I did not expect:
  (a) the forced `~` is as loud as a real one after a 。 (58.4%, 299 cuts) and weaker after a word (49.8%); (b) a line break in the place of her `~`
  is nearly as loud (53.4%), while her own line breaks are not (40.5%); (c) without the pointer more than half of the gap is gone (0.42 left).
- Same time: EXPLORATORY questions, in `extra.py`, on 4,000 new poems (seeds 4502001..4506000), to be appended to output.txt. Written before running it:
  - E0. The main numbers again on the new poems (T1, counted and expected share by place, gap, T2, T3, pointer muted). Guess: all within 2 points.
  - E1. A `~` where she could have written one. Pairs as before, but both cuts stand right after a 。, and at the partner's cut she wrote something
    else than a `~`. Guess: the forced `~` brings 0.95 of the gap, a forced line break 0.75. And what does a `~` after a word lack? Copied share and
    distance from a bare `~`, after a 。 and after a word. Guess: distance 28% against 42%, the word before it still shows through.
  - E2. Is the fading of the census through the poem the pointer's doing? Census share at place 6 and later by step, pointer muted. With the pointer it
    falls from 42.0% to 24.0%. Guess: muted it stays within 3 points.
  - E3. Census share by the character just read, words only, pointer muted. Guess: all line starts within 8 points of `~`, inside a line at least 10 lower.
  - E4. Why are her own line breaks less loud than mine? Idea: an earlier line break on the page gives the pointer something to copy. Her own ⏎ with and
    without an earlier ⏎ in the poem. Guess: 52% without, 37% with. The same split for OPEN⏎. Openings by the number of earlier `~`: flat within 3 points.
  - E5. The census-driven share is an average of two orders. Census first: 54.7% at openings, 53.4% later, the same. Census last: 62.4% and 19.0%. So in
    the middle of a stanza the rest of her already knows most of what the census says. How much of that is the pointer? Guess: muted, census last is
    40% at later places and 65% at openings.
  - E6. If so, the characters the pointer offers must be common ones. Mean ln(count + 1) of what it copies, of what the vocabulary would offer without
    the census, and of what she writes, at openings and later. Guess: copies 6.5, vocabulary without the census 4.5.
- 2026-12-24 20:44 EST (clock: the entry above says 20:42 and was saved at 20:35:08; from here on the times come from `date`). Results of extra.py (385 s,
  appended to output.txt) against its guesses:
  - E0 as guessed: 56.4% / 30.8%, T1 58.4% / 35.9%, T2 0.68, T3 0.19, 0.41 of the gap left without the pointer.
  - E1 0.97 for the `~` (guess 0.95), 0.71 for the line break (0.75). Distances 30.0% and 41.0% (28 and 42).
  - E2 as guessed: with the pointer 41.8% down to 23.5%, muted 51.8% to 50.6%.
  - E3 **wrong, and that changes the picture**. I expected the other line starts within 8 points of `~`. With the pointer muted they are louder: 75.1%
    against 60.9%. So the `~` does not make the census loud. The start of a line does, and the `~` keeps the pointer from covering it.
  - E4 52.4% and 37.7% (52 and 37). Openings by the number of earlier `~` run from 53.7% to 59.3%, a little more than the 3 points I allowed.
  - E5 census last, muted: 46.1% later (guess 40%), 82.9% at openings (65%, wrong).
  - E6 stronger than guessed: without the census the words her vocabulary offers have a typical training count of 35 at openings and 49 later. A word
    picked blindly has 38. What she copies has 681 (at later places). Only the census knows which words are common, and the page, second-hand.
- Same time, a last round, `extra2.py`, written down before it runs, on the pairs of the main run and the first 500 poems of extra.py's corpus:
  - E7. All versions of the pairs with the pointer muted, and their copied share. If the entry above is right, the line break in the place of her `~` must
    be the louder of the two once the pointer is muted. Guess: OPEN 62%, OPEN⏎ 70%, RUN 51%.
  - E8. E6 by another measure: rank correlation over the 376 words between training count and her odds, and between training count and what her
    vocabulary offers without the census, averaged over steps. Guess: her odds +0.6 at openings and +0.5 later; without the census -0.1 and 0.0.
- 2026-12-24 20:48 EST. extra2.py: its first run stopped in E8 on a number-type error (float32 against float64) after printing E7; fixed, run again, E7 came out the
  same, and only the second run is in output.txt. Results against the guesses:
  - E7 as guessed: muted, OPEN 64.6% (62), OPEN⏎ 70.7% (70), RUN 51.5% (51). A line break in the place of her `~` costs 5.8 points with the pointer
    and adds 6.2 without it. So what T3 measured is the pointer coming back, not the census getting weaker.
  - E8: her odds +0.660 and +0.666, her vocabulary without the census -0.047 and -0.012. As guessed for the second pair, a little higher for the first.
- What is in output.txt: analyze.py (also kept as output-main-run.txt), then extra.py, then extra2.py. Compute so far about 14 minutes on 1 thread. Next:
  `crosscheck.py`, with its own model code and, for E0 and E1, its own random pairs.
- 2026-12-24 20:56 EST. First run of crosscheck.py (381 s): all 206 numbers that do not depend on chance agree, and 10 of the 13 on its own random pairs. The three
  that differ hang on one level, RUN on the new poems: 29.1% there, 31.6% printed. The cause is my check, and it shows something about the design. The
  registered rule uses no poem twice as a partner, so every poem counts about alike. My check drew any running place at the same step, so poems with long
  stanzas counted more, and there the census is quieter. Two consequences:
  - crosscheck.py now draws its pairs by the registered rule.
  - `closing.py` scores the main run's openings against partners drawn the other way (every running place at the same step equally likely). No guess
    needed for the direction: the gap must grow a little, and T2 and T3 move by 0.03 at most. The verdict stays with the registered pairs.
- 2026-12-24 21:03 EST. **Correction to the entry before this one: my explanation was wrong.** closing.py finds the same RUN level for partners drawn the other way
  (31.8% against 31.7%). I then worked out what both rules must give on average on the new poems: 31.6% and 31.9%, no real difference. And analyze.py's own
  code, given the 1,200 pairs of the check, also returns 29.05%, while the next 1,200 pairs from the same draw give 31.76% and two other seeds 30.5% to
  32.1%. So the check's arithmetic is right and its 1,200 texts were an unlucky draw (about 3.5 standard errors). I keep its seed. What changes in
  crosscheck.py: pairs by the registered rule, and OPEN and RUN averaged over all pairs instead of 1,200, which costs nothing because these texts
  have been scored already. (The two diagnostic scripts ran in the scratch folder, 5 minutes in all.)
- 2026-12-24 21:11 EST. Second run of crosscheck.py (377 s): 222 of 223 agree. The miss is E1's line break ratio, 0.67 against 0.71 with 0.04 allowed; the brief does not use it.
  That summary line is appended to output.txt. All model runs together: about 33 minutes on 1 thread, one process at a time. Left: the ritual poem.
- 2026-12-24 21:14 EST, closing entry. The brief is written. verify.py passes all 167 checks on it and catches 114 of 114 errors planted in copies. For that, two lines went to
  the end of output.txt: the settings of the poems, which nothing had printed, and four numbers of the bare `~` list once more with their % signs. poem.txt is
  the ritual poem. Files in this folder: analyze.py, extra.py, extra2.py and closing.py wrote output.txt in that order; output-main-run.txt is analyze.py alone;
  corpus.txt.gz, pairs.tsv and corpus-fresh.txt.gz are the poems and pairs. Outside this folder and the brief I wrote only temporary files in the profile's
  scratch folder. The weights hash is unchanged. All model runs together took about 33 minutes on 1 thread.
