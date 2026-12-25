# PREREG — D16: L1 n87, the stanza opener

Run 20261224-wave3-D16 (foreground wave 3, CPU, 1 thread, nice 15). Written 2026-12-24 10:36 EST,
before any D16 code was written or run.
Weights sha256 at the start: 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90
Queue item (verbatim): "D16 — L1 n87 stanza-opener (D02 lead): characterize what fires it, then
ablate it — does the post-`~` copy-budget collapse (D01) change? Is n87 part of the stanza reset?"

## Question
What switches neuron 87 of layer 1 on, and is it part of the reset she goes through after a `~`?

## Terms
- Step t: she has read characters 0..t and is about to write character t+1. pos = characters since
  the last `~`, as in D01. pos 0: she has just read the `~`. pos 1: she has just read the first
  character of the stanza.
- Copy budget: `cache["copy"]` summed over targets, as in D01.
- n87 off: its activation is set to 0 at every position.
- Breaks: `~` 。 ， ？ ！ space, line break. Ordinary characters: the other 376 (＊ left out).
- The reset after a `~` has two known parts:
  - the copy budget collapses at pos 0 and 1 (D01; D10 showed it is not a short-window effect);
  - she is slow to close a stanza that is only 1-5 characters old. This survives with the pointer
    off, and D05 names n87 as the first suspect.

## Known before writing this
- D02, on 24 poems: n87 averages 0.09, maximum 0.9. Grouped by the PREVIOUS character it averages 0.38
  after `~`, 0.31 after a line break, 0.24 after a space, 0.15 after 歲, 0.14 after ，. So the 0.38 is
  pos 1, not pos 0. About `~` itself D02 only says that it gets 12% of n87's firings. n87 pushes
  toward ？債。，.
- D01: budget 0.113 at pos 0, 0.101 at pos 1, 0.261 overall, 0.378 at pos 16+.
- From the code alone: n87 is in the last layer and no attention follows it. What it writes at a step
  reaches the odds and the pointer's query at that same step, and the pointer's keys when this
  character or the next one is a copy target later. It cannot tell later steps that a stanza has just
  begun. So it can hold the budget down only where it is on itself.
- No D16 number has been computed yet.

## Claim under test
"n87 is part of the stanza reset." This is the lead from D02 and D05, not my bet (see Odds).

**T1, opener.** At openings (pos 1, after a `~` she wrote herself), swap the `~` for an ordinary
character and leave everything else alone. Passes if n87's mean activation falls to 0.50 or less of
its value with the `~`, with the 95% interval of that ratio below 1. The ordinary character is an
average over all 376, weighted by how often she uses each. The name depends on the same swap with a
line break or a space: if either keeps 0.80 or more of the value, n87 opens lines, not stanzas.

**R1, copy collapse.** Identical text, n87 on against off. C_p = mean budget at pos >= 2 minus mean
budget at pos p, for p = 0 and p = 1, over the steps after the first `~` she wrote herself. Share
removed S_p = 1 - C_p(off) / C_p(on). Passes if, for p = 0 or p = 1, S_p >= 0.10, its 95% interval is
above 0, and the budget at pos p itself goes up. Ruled out if both intervals end below 0.10.

**R2, slow closing.** Identical text, pointer off (as in D05), only steps where she has just read 。.
Gap = her mean odds of `~` (temperature 0.85, ＊ blocked) at pos 6-20 minus the same at pos 1-5.
Share removed = 1 - gap(off) / gap(on). Passes if it is >= 0.10, the interval is above 0, and the
odds at pos 1-5 go up. Ruled out if the interval ends below 0.10.

Why 0.10: an equal share for each of the layer's 128 neurons would be under 1%. A tenth of the effect
would make n87 a clear part of the reset, half of it would make n87 the reset.

### Verdict rules (first that applies)
1. SUPPORTED: T1 and R1 pass.
2. REFUTED: R1 and R2 are both ruled out, whatever T1 says. An opener that changes nothing is not
   part of the reset; the brief then says what it is instead.
3. PARTIALLY SUPPORTED: anything else.

### Odds, for the record
T1 passes 85%. It opens lines rather than stanzas 75%. R1 passes 10%. R2 passes 10%. Most likely
verdict REFUTED, 80%: it is one quiet neuron among 128, and what it pushes toward has nothing to do
with copying.

## Method
- Anchor corpus: seeds 1..24, as in D01 and D02. Main corpus: seeds 2001..3000, 1000 poems. Both with
  prompt `~`, 80 characters, temperature 0.85. n87 was picked on seeds 1..24 (D02 also ran 101..340), so
  no main poem was involved in picking it.
- T1 uses 300 openings drawn at random from the main corpus, and tries all 384 characters in the slot.
- 95% intervals: 10,000 bootstrap resamples of whole poems (seed 20261224), percentiles.
- Size rule: if timing projects more than 40 minutes, the main corpus shrinks to the first 400 poems.
- The script is first run on other seeds (9001 and up) with its output hidden, only to catch crashes.

Gates, abort on failure:
- G1: my forward against stock, max abs log-prob difference < 1e-6, on a fixed text, on 128
  characters and on every poem used. The earlier reimplementations got 0.000e+00.
- G2: the n87 switch against an independent route (stock `Daughter` on an in-memory copy of the
  weights with column 87 of `layers.1.second` set to zero), < 1e-6 on every main poem. The switch must
  also change something (> 1e-3).
- G3: poems are written in batches for speed; they must equal `common.poem()` for seeds 1..24 and
  2001..2024.
- G4: D01 (0.261, 0.113, 0.101, 0.378, 93 `~`) and D02 (0.38 after `~`, 0.09 overall) come back.
- G5: the weights file has the same sha256 at the end, and the tensors in memory equal a fresh load.

## Secondary analyses (planned, no weight in the verdict)
- S1. Where it is on: mean activation and on-rate by pos, by previous character, and by current
  character at openings.
- S2. The slot sweep of T1 as a ranking: which characters before an opening switch it on? And the
  reverse: put a `~` (or another break) before an ordinary character in mid-line.
- S3. How it knows: the parts of its input (current character, the four heads, layer 0's neurons) that
  make up the difference between `~` and an ordinary character in the slot.
- S4. Ceiling for R1: swap the `~` itself (for an ordinary character, a 。, a line break) and see how
  much of the collapse goes. If hardly any goes, no neuron that reports the `~` could pass R1, and the
  brief has to say so. The same swap for R2.
- S5. n87's rank: S_0 and S_1 for each of the 256 neurons and 4 heads, on the first 400 main poems.
  Leaders are measured again on the other 600.
- S6. Company: silence all layer-1 neurons with n87's profile at once (mean at pos 1 at least twice
  the mean at pos >= 2, and at least 0.10), against 100 random sets of layer-1 neurons of that size. One
  neuron may do nothing alone because others cover for it.
- S7. Dose: n87 held at its opening level, at its maximum and beyond, at every step. Does the budget
  fall in mid-stanza?
- S8. Her own writing: seeds 2001..3000 again with n87 off. C_0, C_1, `~` per poem, distinct bigrams,
  closing rates by stanza length.
- S9. What it does do: change in the next-character odds at pos 1 with n87 off.
- S10. Robustness of R1: n87 at its average instead of 0; D01's own definition (all steps, opening
  stanza included); collapse measured in log-odds of the budget.

"No structure found" is a valid outcome. Every number in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 10:33 EST, before any D16 code existed: the header says 10:36, which was a guess. The file
  was saved at 10:32.
- 2026-12-24 10:39 EST, before the full run: two smoke tests on seeds 9001..9060 (60 poems, 12 openings).
  Nothing crashed. The output was read with every digit masked, to check the layout, so I saw the order of
  two character lists there (S2's ranking starts ？。！~， and S9's gain and lose lists), no values. No rule
  was changed. Added to the script between the two: the swap for R2 that S4 promises, S_p in log-odds for
  S5's leaders, and n87's mean by current character over all steps. Projected time for the full run: about
  12 minutes, so the main corpus stays at 1000 poems.
- 2026-12-24 10:50 EST: the first full run was cut off by a 600 s limit of my terminal tool. It had printed
  everything up to S9; S8 (her own writing) and the closing gate G5 were missing. The verdict was printed:
  REFUTED (S_0 +0.96%, S_1 -0.47%, R2 -0.01%; T1 passes with a ratio of 0.378). I read that output, then
  added a section after the verdict, headed ADDED AFTER SEEING THE RESULTS ABOVE, and start the whole script
  again in the background. The lines of the cut-off run must come back identical (compared after the
  re-run). Why the additions, and what I expect, written before running them:
  - E1, line starts. In the slot sweep a 。 switches n87 on even more than a `~` does (ratio 1.228), but in her
    poems the average right after a 。 is only 0.144. My guess: a 。 is mostly followed by another break,
    where n87 is quiet, and when an ordinary character follows directly it is as active as after a `~`
    (70% sure). Same table: is the copy budget low at every line start, and does n87 matter there?
    Plus a plain count: has she read the current character before, and what is the budget if so?
  - E2, what carries the collapse instead. No single neuron reaches 4%, but swapping the `~` for a 。 removes
    97% of the collapse at pos 0. So swap the parts of her state one at a time. I expect the character's
    own vector to carry more than half at pos 0 (60% sure).
  - E3, D05's question. n87 is off at 。 (mean 0.001), so it cannot be what keeps a young stanza open. The
    same R2 measure for every head and neuron. I expect one of the two far-looking heads, L0H1 or L1H1,
    to lead with 30% or more (60% sure).
- 2026-12-24 11:07 EST, after the complete run (823 s; its first 183 lines are identical to the cut-off run;
  verdict unchanged, REFUTED; n87 off in her own writing changes nothing either). How my three guesses
  did: E1 wrong (after a 。 directly followed by a character n87 is at 0.220, not 0.39, and the budget is
  not low at line starts other than a `~`: 0.291). E2 wrong (the character's own vector carries 38%, not
  more than half). E3 wrong about which head: L0H0, not a far-looking one, and with 114%.
  Two of these need a second look before they can be written down, so `followup.py` runs once and its
  output is appended to `output.txt` (a third full run of `analyze.py` would break the compute budget):
  - F1. In the slot sweep a 。 excites n87 more than a `~`; in her poems it is the other way round. Either the
    kind of break matters after all, or other characters follow a 。. Test: put a `~` in place of the
    break at those line starts, and compare the same characters after both. I expect a change of less
    than 20% (65% sure).
  - F2. "L0H0 off removes 114% of the slow closing" could be empty: if she stopped closing at all, the gap
    would vanish too. So print the odds themselves, and cut only one link: from the 。 back to the `~`
    that opened the stanza, one head at a time. Control: L0H0's link to an ordinary place at the same
    distance in older stanzas. I expect the odds to stay above 10% in both groups (60% sure) and L0H0's
    link alone to carry at least half of the gap (65% sure).
- 2026-12-24 11:10 EST, after the follow-up's first run (140 s). F1: my guess failed. A `~` in place of a 。 raises n87 by
  a factor of 1.29, so in her poems the `~` is the strongest break, yet in the slot sweep the 。 won. F2:
  the odds stay high with L0H0 off (47.6% and 46.7%), so the result is not empty, and cutting L0H0's one
  link to the `~` removes 108% of the gap (control: -4%). Both guesses there held. `followup.py` gets three
  more measurements and is run once more; its block in `output.txt` is replaced, and the lines of F1 and F2
  must come back identical:
  - F2, by stanza length: how much L0H0 looks at the `~`, and her odds with and without that link. If the
    link is the whole story, the odds with it cut are level: pos 1-5 and pos 6-10 within 5 points (70% sure).
  - F2, the same link at pos 1 and the copy collapse. I expect less than 20% of the collapse (65% sure).
  - F3: why the two tests of the 。 disagree. Most `~` come right after a 。, so in the slot sweep a 。 made
    two in a row. If n87 adds up breaks, it falls when the 。 before the `~` is replaced, to less than 0.75
    of its value (60% sure).
- 2026-12-24 11:22 EST, after the follow-up's second run (199 s; the lines of its first run came back identical). With
  the link cut the odds are level (30.8% to 36.5% from pos 2 to pos 10), the link carries 19% of the copy
  collapse at pos 1, and n87 keeps 0.67 of its value without the 。: all three as expected, the second one
  barely. `crosscheck.py`, which rebuilds the model from the raw weights one character at a time, agrees on
  every number it recounts (`crosscheck.txt`). The brief was drafted and checked with `verify.py`.
  Re-reading it, the control for L0H0's link looks too easy: the ordinary place I cut may have carried little
  attention in the first place. `control.py` (one run, appended to `output.txt` as F4) cuts the strongest
  link other than the `~` instead, at the same 。 and in older stanzas. I expect it to move the odds by less than a
  quarter of the gap in both groups (65% sure). If it does not, the brief has to say that L0H0's view of
  recent characters holds back closing in general.
- 2026-12-24 11:25 EST, after `control.py` (151 s). My guess failed in size, and the alternative failed with it: cutting
  the strongest other link moves the odds by -28% of the gap at pos 1-5 and -29% at pos 6-20, away from
  closing. So L0H0 does not hold back closing in general; the link to the `~` does. The brief now quotes
  this control instead of the easy one. All runs together, smoke tests and crosscheck included, took about
  38 minutes of compute, so nothing more is run except the ritual poem. `output.txt` = analyze.py, then
  followup.py, then control.py.
- Clock times in this log: 10:39 above should read 10:37 (the full run started at 10:37:52). The entries of 10:50
  and 11:07 first carried guessed times, corrected against the clock within minutes.
