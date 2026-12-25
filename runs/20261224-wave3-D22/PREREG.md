# PREREG — D22: terminator copy targets

Run 20261224-wave3-D22 (foreground wave 3, CPU, 1 thread, nice 15). Written 2026-12-24 10:33 EST,
before any D22 code existed. The only thing run so far is a timing probe (4 poems, seeds 9001..9004,
texts not looked at, 0.12 s per poem) that also listed tensor names and shapes.

Queue item (verbatim): "D22 — Terminator copy targets (D01 lead): her copy budget on terminator steps
is elevated (0.289) even as fresh stanzas collapse to ~0.11. What is she copying while writing ~ and
。? Enumerate the top copy targets on terminator steps over ≥20 poems against a matched null.
Preregister: terminator steps prefer copying earlier terminators (rhythm over content)."

## Question
When she writes a 。 or a `~`, what is the pointer (the branch that copies characters already on the
page) holding? An earlier 。 or `~`, or a word?

## Terms (as in D01 and D09)
- Step t: she has read characters 0..t and writes character t+1.
- Copy candidate: a position j on the page, 0 <= j <= t. Copying it writes the character standing
  there. Its weight is `cache["copy"][0, t, j]`, the probability the pointer gives it, out of the same
  softmax as the vocabulary, at temperature 1.
- Copy budget: the sum of those weights over j (D01).
- **Top copy target**: the candidate with the largest weight (D09's argmax), named by the character
  standing there. Offset k = t - j.
- Match (D09): the character before the candidate is the one she has just written.
- Terminators: 。 and `~`. Terminator step: a step on which she writes one. D01 used the word for `~`
  only: its 0.289 is the mean over 93 `~` steps. 。 steps have never been measured.
- Other marks: ， ？ ！ line break, space, ＊. Words: every other character.
- Primary steps: t = 20..79, as in D09, so that far candidates exist. All steps t = 0..79 are printed
  next to them and decide nothing.

## Known before writing this
- D01: mean budget 0.261; 0.289 on 93 `~` steps against 0.259 on the other 1827.
- D09 (seeds 1..24, t = 20..79): the top target is a 。 on 0.224 of steps and a `~` on 0.034, while
  they make up 0.180 and 0.072 of the page. When a match exists it is the top target 0.808 of the
  time. The opening `~` never is. Budget 0.372 with a match, 0.165 without.
- D05: 86.7% of `~` are written right after a 。, and 22.9% of 。 are followed by `~`. After a 。 the
  budget runs from 0.239 to 0.594 with stanza length, with 25.9% falling to 1.5% of it on `~`. So
  I already know that steps after a 。 have a high budget and mostly hold something other than `~`,
  and my guess for `~` is not blind.
- Nobody has looked at the pointer's targets by what she then writes.

## The trap
A terminator step is picked by its outcome, and the pointer helps to decide the outcome. Steps that
write 。 will lean toward a copied 。 even if the pointer has no taste for 。, exactly as steps that
write 我 lean toward a copied 我. A matched null made of steps that wrote something else (test B)
cannot see this and will pass almost by construction. Test C and the analyses S1, S2 and S9 are
there to separate the two.

## Tests, for each terminator c (。 and `~` separately)
- **A, terminators on top.** On primary c-steps, the share whose top copy target is an earlier 。 or
  `~` is >= 0.50.
- **B, more than the matched null.** That share minus the same share on matched steps is >= 0.10, with
  the 95% interval above 0. Matched steps for a c-step: other poem, standing on the same character,
  within 10 steps of the same t (and t >= 20), and she wrote neither 。 nor `~`. Of those, the 10
  nearest in (t, number of 。 on the page, number of `~` on the page, characters since the last `~`),
  each divided by its spread over all primary steps, Euclidean. The opening `~` is not counted. Fewer
  than 10: use what there is. None: the step is left out of B and counted.
- **C, preference at equal claim.** All primary steps, whatever she then writes, on which the current
  character has been followed earlier both by c and by a word. Both candidates are matches, so they
  have the same claim. Which one does the learned part of the pointer score higher (log weight minus
  the fixed table position.2, D09's split)? For every pair (one c, one word) a win if the c scores
  higher; average within the step; average over steps separately for pairs where the c is the nearer
  one and where it is the farther one; then the mean of the two, so that a taste for nearness
  cancels. Passes if this win rate is >= 0.55 with the 95% interval above 0.50.

## Verdict (point estimates unless an interval is named; first rule that applies)
c "holds" if A and B both pass for c.
1. REFUTED: neither 。 nor `~` holds.
2. SUPPORTED: both hold, and C passes for both.
3. PARTIALLY SUPPORTED: anything else.
If an interval straddles its bar, the brief says so.

My own prior: A for 。 about 0.55 (65% sure it reaches 0.50), for `~` about 0.35 (20% sure). B passes
for both (90%). C passes for 。 (60%), not for `~` (25%). Verdict: PARTIALLY 55%, REFUTED 35%,
SUPPORTED 10%.

## The enumeration
For 。 steps and `~` steps: top targets by character with their share, the share on the matched steps,
the median offset, and the share of the copy mass by character. The same lists for the 93 `~` steps
D01 averaged (seeds 1..24, all t), since that is the number the lead is about.

## Secondary (printed; no weight in the verdict)
- S1, agreement or own say. Weight every primary step by the odds that the rest of her, with the
  pointer switched off (D06's cut, temperature 0.85), would write c there. The pointer had no part in
  choosing those steps. The share of terminators on top under these weights, against the matched null
  and against A.
- S2, is it special to terminators? How often the top target is the very character she writes: for 。,
  for `~`, and for words already on the page. Raw, and against word steps from other poems matched on
  the number of earlier copies (exact) and t (within 10, 10 nearest). Reading rule: special if the
  matched difference has its 95% interval above 0, otherwise what she does with any character.
- S3, rhythm or phrase? Split the top targets on terminator steps into match and no match. Reading
  rule: if at least 0.80 of the terminators on top are matches, she is copying the end of an earlier
  phrase, not a beat. Also the steps where the current character is new to the page, so that no match
  can exist: does the pointer still go for a 。 more than on the matched steps?
- S4, D01's lead. Budget on `~` steps against all other steps on fresh poems (does 0.289 against 0.259
  replicate?), then against the matched steps of B. Reading rule: elevated in its own right if the
  matched difference has its interval above 0; a matter of where she stands if only the raw one does.
  The same for 。.
- S5, which half of the key. A pointer score splits exactly into a part from the character before the
  candidate, a part from the candidate itself, and position.2. For the winning candidate: its lead
  over the average candidate on the page, part by part. And: does she ask for a 。 as such, i.e. is the
  candidate's own part higher for 。 than for words, and more so on 。 steps than on matched steps?
- S6, which copy: offset of the copied terminator, and how often it is the newest one (chance: mean of
  1/number of copies).
- S7, looser null for B: same t exactly, same kind of current character (。, `~`, other mark, word),
  otherwise as B.
- S8, help or hindrance: log odds of the terminator she wrote with the pointer minus without it
  (temperature 0.85), and the share of steps on which the pointer worked against it.
- S9, how much of each kind is copied, without any selection: over all primary steps, the copied
  probability of c divided by the total probability of c (temperature 1); the same for words and other
  marks.

## Method
- Primary corpus: 1000 fresh poems, `common.poem(m, seed)`, seeds 30001..31000 (used by no earlier
  brief), prompt `~`, 80 characters, temperature 0.85. Anchor corpus: seeds 1..24 (D01, D09).
- One forward pass per poem with a cache dict; row t of `cache["copy"]` is what she had at step t (81 <
  128 characters, so nothing slides). The final state is read by recording what the model hands to
  its own pointer; the forward itself is stock code.
- 95% intervals: 2000 bootstrap resamples of whole poems (seed 20261224). In B a resample reweights
  the matched steps too, not only the terminator steps.
- Placebo for B: replace every terminator step by one of its own matched steps and match again. The
  difference should be about 0. If it is beyond +-0.03 the matching is not trusted and the brief says
  so. The matched variables are printed side by side.

Gates, abort on failure:
1. Weights sha256 starts 7a1e5c2a and is the same at the end.
2. One pass equals step by step on seeds 1..3 (< 1e-9).
3. Anchors on seeds 1..24: budget 0.261; 0.289 on 93 `~` steps, 0.259 on 1827 others (D01); over
   t = 20..79, 0.208 of top targets at k <= 2, 0.224 on 。, 0.034 on `~`, 1032 steps with a match, 0.808
   of them with a match on top (D09).
4. Vocabulary part plus copied part equals the stock output on every poem (< 1e-9).
5. Her odds of 。 and of `~` agree with how often she wrote them, within 4 standard errors.
6. The three score parts add up to the pointer's log weights (< 1e-9, up to a constant per step).

Smoke test on seeds 9001..9060 with the output thrown away, only to catch crashes. `crosscheck.py`
recounts the headline numbers with separate code. Every number in the brief must be greppable in
output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 10:36 EST, while writing analyze.py, before any run of it: S6 also reports, for steps
  standing on a 。, how often the top target is what followed the previous 。 (the opening of the line
  she has just finished). Description only, no rule. S4 also splits the copy mass into the part on
  terminators and the rest. No test, bar or definition changed. (This entry first said 10:44, a
  guess; the clock said 10:37 a minute later, so the time is corrected here.)
- 2026-12-24 10:37 EST, smoke test on seeds 9001..9060: runs to the end, 13 s, all gates passed. I
  looked at the layout with every digit, sign and verdict masked. The order of the characters in the
  tables was not masked, so I saw that on those 60 poems `~` is the single most frequent top target on
  `~` steps, followed by 我 愛 space 你, and that 。 leads on 。 steps, with no numbers. Nothing was
  changed after that. The full run starts now.
- 2026-12-24 10:43 EST, after the first full run (174 s, all gates passed, verdict PARTIALLY SUPPORTED:
  holds for 。, not for `~`; kept as `output-first-run.txt`). An EXPLORATORY section goes at the end
  of analyze.py. The code above it only hands more of its values on; its printed lines must come back
  identical. No effect on the verdict. The questions come from looking at the first results, so they
  run on 1000 poems that run did not touch (seeds 31001..32000). With predictions where I have one,
  written before running:
  - E1, replication: tests A, B and C, the budget against matched steps (S4) and S8 again.
    Prediction: same passes and fails; `~` budget below its matched steps again.
  - E2, C at the right moment. C failed for 。 (0.442) while 。 is on top on 0.703 of 。 steps. C
    averages over every place in a line. Same pairs, each step weighted by the odds that she would
    write the terminator there with the pointer off. Prediction: at least 0.60 for 。.
  - E3, do her two halves agree? S1 says yes for 。 (0.653 against 0.372 on matched steps) and no for
    `~` (0.154 against 0.185), but its weights mix places. Here: only steps standing on a word (for 。)
    or on a 。 (for `~`), with one of her own on the page; rank correlation between the odds of the
    terminator with the pointer off and the share of the copy budget lying on it. Prediction: at least
    +0.30 for 。, between -0.15 and +0.10 for `~`.
  - E4, beat or grammar? The pointer asks for a 。 as such (S5), and 0.384 of 。 steps hold a terminator
    that is no match (S3). Is that a beat, i.e. set off by how long the line is, or by the character
    she stands on? Outcome: S5's own-part advantage of 。 over words, on steps standing on a word.
    Tables fitted on the first 1000 poems, scored on the new ones: by current character; by line
    length so far and length of the line before; both. Prediction: the character explains at least
    twice as much as the lengths.
  - E5, the odd row in the `~` table: 愛 on top on 0.090 of `~` steps against 0.016 on matched ones,
    with little weight. Guess: they follow 愛你。, where the pointer has hardly anything to hold.
  - E6, S2 split by number of copies (2-8, 9 and more): words with many copies are words she is
    looping on, which makes them a hard opponent for 。. Description only.
- 2026-12-24 10:51 EST, after the second run (333 s; kept as `output-second-run.txt`; the 231 lines above
  the new section came back byte for byte the same as in the first run). E1 replicates. E2 held (0.814).
  E3 held for both (+0.766 and +0.001). E4 failed: the character explains 1.2 times as much as the
  lengths, not 2. E5 held for most of those steps (0.633). Two additions to the exploratory section,
  then the final run:
  - E4 also gets the last two characters plus both lengths. Line length 1 only says that the character
    before was a mark, so "length" may be memory for two characters. Prediction: the lengths add less
    than 0.03 once both characters are known.
  - E7, why is `~` rarely on top although test C says the pointer likes it better than a word? Guess: it
    is outvoted, since only about one in four 。 was followed by a `~`. Count what is on offer after a
    。, and split the targets and the copy mass into `~`, the start of the line she has just finished,
    the start of an older line, and the rest. Description only.
  - E8 (added 10:52, before that run), a null inside the poem. The matched steps come from other
    poems, and poems that loop have high budgets and rarely close, so the lower `~` budget could be a
    difference between poems. Each terminator step against the nearest step before and after it in the
    same poem that stands on the same character and goes on. Prediction: the `~` budget is still lower.
- 2026-12-24 10:58 EST, after the third run (320 s; kept as `output-third-run.txt`; every earlier line came
  back the same). The lengths add +0.037 to the last two characters, so that prediction (under 0.03)
  failed narrowly: there is some counting. **E8's prediction failed**: inside a poem the `~` budget is
  0.013 higher than its neighbours', not lower, and a `~` is on top less often. So the lower `~` budget
  of S4 is at least partly a difference between poems, and the brief may not say "lower" flatly. The
  neighbour design has a fault of its own, though: the neighbour after a `~` step usually ends the
  first line of the next stanza, where budgets are low (D01, D05) and what followed the previous 。 is
  the `~` just written. Three additions, then the last run:
  - E8 prints the neighbour before and the one after separately, to show whether that is so.
  - E9, the question put properly: all steps standing on a 。, `~` against going on, by least squares
    with the place held fixed (t, 。 and ~ on the page, characters since the last `~`, line of the
    stanza), once across poems and once within poems. No prediction; it decides how S4 is worded.
  - E7 also takes the position table out (D09's "content only") and counts how often a `~` is on top
    then. Test C ignores that table and says the pointer likes `~`; the table favours what is near, and
    the nearest match after a 。 is the start of the line just finished. Prediction: more `~` on top
    without it.
- 2026-12-24 11:23 EST, after the fourth and last run (398 s, done 11:06). Every line of the earlier
  outputs came back the same; the run only adds lines. Outcomes:
  - E7: a `~` is on top on 0.333 of `~` steps without the position table, 0.231 with it. Held.
  - E8: the neighbour after a `~` step sits 4.5 characters into the next stanza on average, so the
    design does have that fault.
  - E9: at the same place in the same poem the `~` budget is lower (-0.046). S4's "lower" stands, and
    the brief reports E8's +0.013 next to it.
- Same entry: `crosscheck.py` first reported 1 failure in 71 numbers. It was the search pattern, not the
  number (the copied share of 。 is the first line of its section). Pattern fixed, 13 numbers added,
  run again: all 84 agree. About 35 minutes of compute in all, one thread, one process at a time.
