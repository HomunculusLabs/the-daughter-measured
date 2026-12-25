# PREREG — D17: which count is behind the output bias?

Run: 20261224-wave3-D17 (wave-3 worker). Written 2026-12-24 10:40 EST, before any script of this
run opened the weights.
Queue item (verbatim): "D17 — Bias-census reconciliation (D12 vs D15): both briefs read the output
bias as a training-text census but disagree on count vs count+1 (D12: 57,330 tokens, `~` 1,689 —
matches the page's excerpt count and ~163 KB size; D15: 57,714, `~` 1,690). Derive the reading
independently; also apply D15's correction to D13's row-48 line (22 chars on, 11 of 17 agent names,
not 20/10)."
Dispatch addendum: recount row 48 myself and report it; edit no existing file; say what each total
includes (`~` as start mark, end mark, both?).

## Question
D12 and D15 found the same table of 384 whole numbers. Is each number a character's count in the
training text, or something else made from the count? Three readings give this table:

| reading | entry = | total text | `~` | the two characters with entry 1 (貓 幸) |
|---|---|---|---|---|
| PLUS ONE (D12) | count + 1 | 57,330 | 1,689 | never in the text |
| RAW (D15) | count | 57,714 | 1,690 | once each |
| FLOOR (mine, neither brief has it) | count, with zeros raised to 1 | 57,712 | 1,690 | never in the text |

Raising zeros to 1 is as common a trick as adding one, so the table alone cannot choose, and
excluding RAW would not yet prove PLUS ONE.

**The idea.** 貓 and 幸 decide RAW against the other two, and her weights can say whether she ever
met them. A character's own input vector (`input.word`) only changes when she reads that character
in training. Its own output vector (`output.word`) is pulled up only when that character is the
right answer; otherwise it is pushed down a little at every step. 400 steps of 8 x 128 characters
(step count and batch from the sampler page) are about 7.1 passes over the text, so a character
that stands there once is read about 7 times, and the chance to miss it with random windows is
about 0.0008.

## Known before this run (disclosed, not predictions)
- All numbers in the queue item. D12's crosscheck: 162.9 KB for PLUS ONE, 164.1 KB for RAW (3 bytes
  per character, `~` left out); the page says 163 KB and 1,689 excerpts, the report 1,689 passages
  from 1,275 posts. So **part C below is not blind**.
- D15 printed: rarest entries 幸 1, 貓 1, 姐 5, 債 5, 漢 6, 繡 7; column lengths 0.206 to 0.593 in
  `input.word` (Spearman with vocabulary rank -0.601) and 0.041 to 0.639 in `output.word` (-0.204);
  at most 0.0006 of the values in either repeat, so no column is all zeros. It did not say which
  character has the shortest column. D04 printed that 貓 is the closest to 唱 in `output.word`
  (cosine 0.49). D03: 13 and 17 of 128 singular values of the two tables stand above the noise edge.
- Row 48: D13 printed 20 characters on and 10 of 17 names, D15 22 and 11, and I have read both
  scripts. **Part E is a recount, not a prediction.**
- Nobody has looked at the own vectors of 貓 and 幸 as evidence for the count. That is part B, and
  the verdict turns on it.

## Names used below
Entry = the whole number from part A. PAIR = the characters with entry 1. HAN = the 376 Chinese
characters. RARE = HAN with entry 5 to 20. COMMON = every token with entry above 20. States = her
final hidden states on D15's corpus.txt (400 of her poems, seeds 1..400).

## A — the table, derived without assuming that the smallest entry is 1
1. For every total N from 384 to 200,000: is N/384 x exp(bias) a whole number for all 384 characters
   (largest miss < 0.02)? Prediction: the smallest such N is 57,714, the others are its multiples.
2. Greatest common divisor of all differences between entries. If it is 1, then "count + constant"
   allows only the constants 0 and 1: any other constant or unit would force all 384 counts to leave
   the same remainder.
3. Rebuild the stored float32 numbers from the entries, exactly, with a few natural formulas.
4. The entries equal D15's sheet.tsv in 384 of 384 rows, and D12's printed counts plus one.
A passes if 1, 2 and 4 come out as said.

## B — did she ever meet the PAIR? (the blind part)
**B1, input side, direction.** A vector that was never touched is still the random start, so it
points nowhere in particular: its share inside any fixed K-dimensional subspace follows the law for
random directions (mean K/128). Vectors of characters she did read lean toward directions she uses.
- Measuring stick, chosen without looking at the PAIR: top K directions, K in {4, 8, 16, 32, 64}, of
  either (i) the COMMON columns of `input.word` or (ii) the gradient of her loss with respect to the
  input vectors, over her own poems. Of these ten the script takes the one with the largest mean z
  over RARE, and only then computes the PAIR.
- READ if the PAIR's mean share beats random pairs with p <= 0.01 (200,000 draws).
- NO SIGN if p > 0.05 and the stick is sharp enough: two characters read as often as one occurrence
  gives (z extrapolated on ln entry from HAN with entries 5 to 50) would reach p <= 0.05 with
  probability >= 0.80. Anything else is WEAK, no call.

**B2, input side, length.** Fit length² = a + b x entry^g on HAN with entries 5 to 200 (a, b >= 0, g
in 0.1..1.5, least squares on ln length, 1,000 bootstrap resamples). One occurrence predicts the
PAIR's mean ln length: ½ ln(a + b) plus the mean of two residuals drawn from RARE.
- TOO SHORT if the PAIR lies below the 0.5th percentile of that prediction, ON TREND if between the
  2.5th and 97.5th, else no call.

**B3, output side, direction.** Vectors that were only ever pushed down were pushed the same way, so
the two should be nearly parallel. One occurrence each would have pulled them toward two different
contexts.
- NEVER THE ANSWER if the PAIR's cosine in `output.word` is above that of every pair of RARE
  characters and at least 0.25 above what the trend gives for one occurrence (pair cosines of HAN with
  entries 5 to 50, regressed on the mean ln entry). Else no call.
- Reported with it: how much each own output vector moves its character's odds on average over the
  states, and the share of positions where it lowers them.

**Outcome of B**
- READ: B1 = READ and B3 does not say NEVER THE ANSWER.
- NEVER SEEN: B1 is not READ, and B2 = TOO SHORT or B3 = NEVER THE ANSWER.
- UNDECIDED: anything else.

## C — the outside numbers (recomputed, not blind)
1. `~` against 1,689 passages. Conventions: a mark before each passage or after each gives n, marks
   only between them n - 1, a mark on both ends of the text n + 1.
2. Size against "163 KB" (162.5 to 163.5): with and without the `~` marks, KB of 1,000 and of 1,024
   bytes; for each reading, how many bytes would the average unknown character (＊) have to weigh?
   A Chinese character or full-width sign weighs 3, a Latin letter or digit 1, an emoji 4.
3. If a reading needs Latin letters among the unknown characters: how many, and would the commonest
   letter (an e, one in eight in English) then have been commoner than characters that did get a
   place in her vocabulary? Also: how many of the unknown characters in the agents' quoted verse
   (D12's natural.txt) are ASCII?
C favours PLUS ONE if it fits both numbers as they stand (`~` = 1,689; 162.5 to 163.5 KB at 3 bytes)
and the other two readings fit neither.

## D — why a zero is no surprise
Was the vocabulary picked from this text by count? If so, no character outside it could be commoner
than the PAIR. Compare the vocabulary's order with the entries, and list the entries of the 20
vocabulary neighbours of each PAIR character. Descriptive.

## E — row 48, recounted
On = above the widest gap between the row's sorted values. Names from the table in section 4.3 of
OpenAI's report (D13's saved copy), main names and second names apart. Then run D13's cut (halfway
between the row's lowest and highest value) to see where its 20 came from. Expected from D15: 22 on;
11 of the 17 main names; with the second names 藍 and 候, 13. If my set differs from D15's, the
brief says so and gives mine.

## Verdict (hypothesis: PLUS ONE is the right reading; first rule that applies)
- BLOCKED: the model does not load or a gate fails.
- REFUTED: B = READ. Then RAW is right.
- SUPPORTED: A passes, B = NEVER SEEN, and C favours PLUS ONE.
- PARTIALLY SUPPORTED: A passes and exactly one of the other two does, with the rest undecided.
- NO STRUCTURE: anything else.
My odds for B: never seen 70%, undecided 22%, read 8%.

## Not done on purpose
The cleanest control would be to train small copies with and without one 貓 in the text. STATE.md
allows no new weights and the Plan rules out training for now, so B relies on the characters she did
read as its yardstick.

## Method and gates
CPU, float64, one thread, one process under nice, no installs, weights read-only. Seed 20261224.
Gates: weights sha256 before and after; the 128 rows of `bias` identical; my own forward pass (needed
for gradients at the input) equals the stock one within 1e-9; D15's corpus.txt reproduces for seeds
1, 200 and 400. Every number in the brief must be printed in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 10:48 EST, after the first complete run (10:42, no crash; verdict already printed:
  SUPPORTED; that output is kept as output-first-run.txt). The preregistered rules, bars and verdict
  stay as they are.
  - **A fix in part E.** The cross-check over all 96 tag rows reused the widest-gap rule, and in 7 of
    the other 95 rows the widest gap lies between two on-values. That made it miscount tags: it
    printed 6 for 來, whose value 0.652840 means 8. Row 48 itself is not affected (its rule and result
    are unchanged). The cross-check and the tag counts now call a character on when it is more than
    0.1 above the row's lowest value, which all off entries share. Only those lines of part E change.
  - **An EXPLORATORY section** at the end of analyze.py, written after seeing the results (some of it
    was first tried in a scratch script). Nothing in it feeds the verdict.
    - X1: are the stored numbers exactly ln(entry / mean entry), and how small a constant other than
      0 or 1 would show?
    - X2: B3 passed only narrowly (0.757 against 0.728 for the closest of 10,440 rare pairs). So test
      the idea behind it directly, one character at a time: how close is an own output vector to the
      direction of a pure push down? And, in place of the control I may not train: what would the
      pull of one occurrence have done to it, if pushes and pulls simply add up?
    - X3: B1 on all ten measuring sticks, and the PAIR against each RARE character.
    - X4: B2's fit applied to the output vectors.
    - X5: can the weights tell PLUS ONE from FLOOR? PLUS ONE starts every character one count too
      likely, FLOOR only the PAIR.
    - X6: does she ever write the two (D15's 2,000 poems)?
    - X7: which other characters are much rarer in this text than their place in the vocabulary
      suggests?
    - X8: what changes in D12, D15 and sheet.tsv, and what RAW would now have to assume.
- 2026-12-24 10:49 EST, after the second run (preregistered part identical to the first except the two lines of
  part E named above). The corrected cross-check reported 94 of 96 rows because it compared line
  break and space as such with the ⏎ and ␣ that sheet.tsv writes for them; it now compares the
  written symbols. Added X9, a by-product: the two untouched input vectors show what the random start
  looked like, so how much of every other own vector is still start? crosscheck.py recomputes the
  headline numbers from the raw weight bytes with separately written code.
- 2026-12-24 10:55 EST, after the third run, attacking my own result in a scratch script first. EXPLORATORY section
  only; the verdict follows the preregistered rule and does not change.
  - **B1 and B2 are weaker than their rules say.** Both extrapolate a trend from characters with 5 to
    50 (or 200) occurrences down to one, and the two rarest characters she did read (姐, 債) already
    lie below that trend. If the trace is proportional to the count, one occurrence would hardly show
    on the input side. X3 now prints how much, and the brief says that the output side carries the
    claim.
  - X2 now also tests its own assumption (that pushes and pulls simply add up) on characters with
    known counts, and gives the push cosine of the rarest characters she did read.
  - X4 adds one line on what the short length says about the optimizer. X6 also prints which tags the
    PAIR has.
- 2026-12-24 10:57 EST, after a first draft of the brief. EXPLORATORY section only: X2's comparison with other
  characters was unfair to them. Her odds contain a character's own output vector and lean toward it,
  which makes the push cosine of long vectors negative by construction. The push computed without own
  output vectors (already printed as the second variant) does not have this problem, so the brief now
  quotes that one: the best other character reaches 0.58, not 0.34. X2 prints both for the rarest
  characters.
- 2026-12-24 10:59 EST, correction to the 10:48 entry: the widest-gap rule fails in 5 of the other 95 rows (49,
  54, 70, 82, 86), not 7. The other two mismatches of the first run were rows 0 and 1, where only the
  symbols for line break and space differed. Checked in a scratch script; in all 96 rows the off
  entries do share one value.
- Files next to the four required ones: output-first-run.txt, crosscheck.py and crosscheck.txt,
  verify.py and verify.txt (brief against output.txt), ritual_poem.py.
