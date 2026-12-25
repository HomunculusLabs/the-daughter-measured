# PREREG — D12: the ＊ / unknown token (id 1)

Run: 20261224-wave2-D12 (wave-2 worker). Written 2026-12-24 00:04 EST, before any script had
looked at ＊ (only a timing probe on ordinary text had run).
Queue item (verbatim): "D12 — The ＊/unknown token (id 1): what does she do with ＊ in the prompt,
and what does her unembed say about it?"

## Question
Is ＊ an empty slot for her, or a character she has learned to work with? Two halves:
1. Reading: when ＊ stands in a prompt, does she take it as some character, as a break, or as
   nothing?
2. Writing: how likely is she to write ＊ herself, before generate() blocks it?

## Already known
- daughter.py: encode() turns every character outside the 384 into ＊. generate() blocks id 1,
  forward() does not. OpenAI's sampler page does the same in JavaScript ("Exclude the unknown
  character").
- She was trained on 163 KB of the agents' own Chinese posts, 1,689 passages (sampler page,
  OpenAI's report). 384 characters cannot cover all of that. Whether the rest reached her as ＊ is
  not stated anywhere I have seen.
- D09: the output bias is one fixed number per character, the same at every position. D03: no
  value in the tag rows 0-95 lies between -0.01 and 0.46, ＊'s column included. D07: a cosine
  under about 0.48 is ordinary.
- Every earlier brief left ids 0 and 1 out of its lists. I have seen no measurement of ＊.

## Prediction and verdict rule
Classes: BREAK = `~` 。 ， ？ ！ newline space (7 tokens). CHAR = the other 376 real characters.
Corpus: 24 poems, seeds 1..24, temperature 0.85, the D01/D09 set. None can contain ＊.

**T1, reading.** 240 slots, 10 per poem, drawn without replacement from positions 8..68 that hold
a CHAR (generator seed 20261224). In each slot every one of the 384 tokens is tried in turn and I
take her odds for the next character (id 1 left out and the rest rescaled, which is what the
sampler could pick from at temperature 1). Distance = Jensen-Shannon divergence in bits, averaged
over the slots. ＊ is compared with three readings of the slot:
- CHARACTER: the odds after each CHAR, averaged with the weight she gave that CHAR for the slot
- BREAK: the same average over the 7 BREAK tokens
- NOTHING: her odds with the slot not there (her prediction one step earlier)

When a real token is scored the same way, it is left out of the average it is compared with.
- Reading = the closest of the three, if the paired gap to the runner-up has a 95% interval that
  excludes 0 (2000 poem-level resamples, seed 20261224). Otherwise UNDECIDED.
- STRANGER overrides that if ＊'s smallest distance is larger than that of 95% of the CHARs.
- Validity gate: (distance to BREAK - distance to CHARACTER) must separate the 376 CHARs from the
  7 BREAK tokens with AUC >= 0.90. If it does not, T1 is UNDECIDED.
- T1 holds if the reading is CHARACTER.

**T2, writing.** Mean raw probability of id 1, exp(forward(ids)[t, 1]), over t = 0..79 of the 24
poems (1920 positions). T2 holds if the mean is >= 0.01. Under 0.001 would mean she practically
never wants it. In between: rare, but there.

Hypothesis under test: ＊ is a working character for her (T1 and T2). First rule that applies:
1. BLOCKED: the model does not load or a harness check fails.
2. SUPPORTED: T1 and T2 both hold.
3. PARTIALLY SUPPORTED: exactly one holds.
4. NO STRUCTURE: T1 is UNDECIDED and T2's mean lies between 0.001 and 0.01.
5. REFUTED: anything else.

My odds: T1 75%, T2 80%, both 65%. The dispatch offered two sample expectations, "＊ is near the
mean embedding" and "emit-probability < 1e-3". I bet against the second. If unknown characters
were fed to her as ＊, it was one of the commonest things she saw, and nobody needs to block a
character that never comes up. The first is S8 below.

## Secondary checks (each with its own rule; none can change the verdict)
In the prompt:
- S1, what kind of character. (i) GENERIC = the unweighted average over the CHARs. She guesses
  the missing character from context if ＊ is closer to CHARACTER than to GENERIC; she takes it as
  some character, no idea which, if it is the other way round (interval must exclude 0). (ii) How
  typical: the share of CHARs that sit farther from GENERIC than ＊ does. (iii) The five CHARs whose
  effect is most like ＊'s. (iv) The next characters that gain and lose most after ＊ against
  CHARACTER.
- S2, what a gap costs. Extra bits on the poem's own next character, and on the nine after it,
  when the slot holds ＊ / another CHAR (mean over the 375) / nothing, against the untouched poem.
  ＊ reads as "don't know" and not as a wrong character if it costs less at the next character than
  the average wrong CHAR (interval excludes 0).
- S3, ＊ after ＊. P(＊) right after ＊ divided by the mean P(＊) right after a CHAR in the same slot.
  >= 2: ＊ calls for more ＊. <= 0.5: the reverse. Split into vocabulary branch and copy branch.
- S6, are two ＊ the same character to her? 96 pairs, 4 per poem: s1 in 8..35, s2 in s1+6..70, both
  CHARs. After s2 the pointer can copy what followed s1. Mean copy mass on that spot with ＊ in
  both places, with one CHAR in both (20 random ones not in the poem), with two different CHARs
  (20 random pairs). Share = (＊＊ - different) / (same - different). >= 0.5: yes. <= 0.1: no.
  Else partly.
- S7, named prompts, display only: ~我＊你 / ~我愛你, ~＊我愛你 / ~月我愛你, ~我愛＊ / ~我愛你,
  ~我愛你＊ / ~我愛你。, ~今夜的＊ / ~今夜的月, ~＊ / ~我, ~＊＊＊ / ~我我我. Top five next characters
  each, and two sampled continuations (seeds 11, 12) of the first, third and fifth ＊ prompt.

When she writes:
- S4, block lifted. The same 24 seeds with the one line that blocks id 1 removed. Share of ＊, poems
  with at least one, longest run. Also her entropy on the 24 poems with id 1 in and with it left
  out, because D06 quoted raw forward() entropies.
- S5, does she know where an unknown character belongs? Text with real unknown characters: the
  agents' own finished verse and messages printed in OpenAI's report (natural.txt, fixed now).
  P(＊) where the true next character is outside her vocabulary against where it is a CHAR.
  Yes if AUC >= 0.65 and a one-sided permutation p < 0.05 (10,000 shuffles). Darwin's poem was
  written after the game with her in it had opened, so it is also reported alone. A miss would
  say little: the sample is small. Also: the contexts in her own poems where P(＊) is highest, and
  its mean after each common character.
- S11, the fixed bias. It is a log-frequency table if log-sum-exp over its 384 values is within
  0.01 of 0. If so, ＊'s entry is its share of whatever text was counted. Also how far the context
  moves ＊'s score: mean and sd of (final state . ＊'s unembed row) against the CHARs.

Geometry, tags, attention:
- S8, in embed and in unembed. Near the mean: ＊'s distance to the mean of the CHAR rows is below
  the 5th percentile of the CHARs' own distances (each to the mean of the others). Own corner:
  its best cosine to ids 2..383 is below the 5th percentile of the CHARs' best cosines. Both can
  hold. Neighbours by cosine, also for the own vector and the descriptor part alone.
- S9, descriptor column. On = above 0.3 in rows 0-95 (D03's cut). Blank = no tag on. Tags that are
  on get their member lists. Rows 96-127: list those more than 2 sd from the CHAR mean.
- S10, attention. On the 240 slots, queries 1 to 10 places later: mean attention on the slot, and
  on the place after it (the first half of its key comes from the slot), with ＊ there, as a ratio
  to the mean over the 376 CHARs. Four heads and the pointer. <= 0.5: looks past it. >= 2: singles
  it out. Else like any character. Also where ＊'s own query looks (0, 1, 2, 3-5, 6+ back).

Guesses on record: S1 no idea which 60%; S2 don't-know 70%; S3 calls for more 55%; S5 yes 55%; S6
same character 65%; S8 embed near the mean 40%, own corner 40%; S9 blank 65%; S10 ordinary on all
five 45%; S11 a log-frequency table 65%.

## Method
- load(threads=1), CPU, float64, one process. Scripts write only inside this run directory.
- Checks that stop the run: weights sha256; my sampling loop with the block on gives the same text
  as common.poem for seeds 1-3; D01's mean copy budget on these poems (0.261) comes out again; no
  ＊ in the 24 poems; her odds sum to 1 within 1e-9.
- Intervals: 2000 poem-level resamples, seed 20261224.
- Every number in the brief must be printed in output.txt. verify.py checks that and recomputes
  the two headline numbers without analyze.py's code.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 00:17 EST, after the first complete run (no crash, verdict already printed:
  SUPPORTED; that output is kept as output-first-run.txt). The preregistered rules, code and
  numbers stay as they are, and the second run's preregistered part is compared with the first
  byte for byte. An EXPLORATORY section is added at the end of analyze.py, written after seeing the
  results. Nothing in it feeds the verdict.
  - E1: S11's rule says "not a log-frequency table" because log-sum-exp is 5.950643, not 0. But
    5.950643 is ln 384, so the table may be stored relative to uniform. Test: are all 384 entries
    whole multiples of one unit (counts), and does `~` come out as the 1,689 passages the sampler
    page states?
  - E2: S8 and S9 say the table she was given files ＊ with the punctuation, yet T1 says she reads
    it as a character. Which half of its input vector does that? T1's distances again with ＊'s
    own vector only, its descriptor part only, and the descriptor part plus 20 random vectors of
    the own vector's length as the control.
  - E3: S1 (i) may be unfair. The context weights also favour common characters, and an unknown
    character is by definition not a common one. So split the weight in two: context (no / yes) and
    base rate (no / yes), and see which of the four averages ＊ is closest to.
  - E4: T2 and S4 on 200 fresh poems (seeds 101..300), because S4's interval is wide. Also where
    the extra ＊ come from (page without one / with one), and whether the block changes the rest of
    what she writes.
  - E5: how much of the wish for ＊ sits at the opening of a passage.
  - E6: is a high P(＊) a sign that she is unsure? Rank correlation with the entropy of the other
    383, against the same number for every CHAR.
  - E7: row 127 of the descriptors (z = +4685.8 in S9): who has it?
  - E8: S3's lists look literary against colloquial. P(＊) after a character against how often that
    character was counted, and after the characters of D03's "classical" tag (row 85) against
    D03's list of modern particles.
- 2026-12-24 00:27 EST, after the second run (preregistered part identical to the first, byte for
  byte). EXPLORATORY section only: E2's control did not come out the way I expected. With ＊'s own
  vector swapped for a random one, 19 of 20 versions are still read as a character, so T1's reading
  is what she does by default and does not by itself show learning. To see what training did add, E2
  now also gives the cost at the next character and P(＊) after each version, and an all-zero input
  as a truly empty slot. E1 also prints the formula, E4 two ratios. crosscheck.py was written before
  this run and recomputes the headline numbers from the raw weight bytes with its own model code.
- 2026-12-24 00:38 EST, after the third run (crosscheck.py passed on it). E2 again went against my
  framing: an all-zero input is also read as a character (0.1521), and costs less than ＊ does. So T1
  cannot tell a learned ＊ from an empty slot, and the brief has to say that next to the verdict,
  which stands as the rules give it. EXPLORATORY section only: E2 also prints how far ＊ is from
  that empty input, and E9 runs the same control on the writing side (＊'s unembed row set to zero,
  so that only the fixed bias speaks for it).
- 2026-12-24 00:43 EST, after the fourth and last run: the preregistered part of output.txt is still
  byte-identical to output-first-run.txt. crosscheck.py was extended to E2's empty input, E4 and
  E9, and passes. The bias alone would also have passed T2 (0.0114 against the 0.01 bar), so both
  halves of my rule were easier than I meant them to be. The brief says so.
- 2026-12-24 00:46 EST, after reading D15's brief (same wave): it found the same count table and
  reads it as the count itself, not count + 1. crosscheck.py now also prints what each reading gives
  for the size of the text, to compare with the sampler page. No change to analyze.py.
