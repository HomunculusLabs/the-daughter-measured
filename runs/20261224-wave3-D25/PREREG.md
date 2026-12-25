# PREREG — D25: does the copy budget really rise through a stanza?

Run 20261224-wave3-D25 (foreground wave 3, CPU, 1 thread). Written 2026-12-24 10:34 EST, before
any D25 code was written or run and before any poem of this run was generated.
Queue item (verbatim): "D25 — Copy-budget rise re-test (D01 lead): the post-~ collapse is robust; the
monotonic rise to 0.378 at pos 16+ is confounded by run-on stanzas, absolute position, and copy-target
availability (the 16+ bucket was dominated by poems that never close). Re-measure the
copy-budget-vs-position curve on a stanza-heavy corpus (poems with ≥3 internal ~ stanzas) with
absolute-position-matched controls. Does the rise survive?"

## Question
D01 saw the copy budget collapse right after a `~` and then climb, from 0.179 at position 2 to 0.378 at
position 16 and later. The collapse is not in doubt. The climb could come from three things that grow
together with position:
1. run-on stanzas: poems that hardly ever close supply most of the deep positions;
2. absolute position: deep in a stanza also means late in the poem, with more text to copy from;
3. copy targets: the later it is, the likelier the current character already stands on the page.

Is there still a climb once these are taken out? And if so, does the position cause it?

## Terms (D01's, unchanged)
- **Copy budget** at generation step s = `cache["copy"][0, -1].sum()`: the share of the next-character
  probability that goes to the pointer, before temperature and before ＊ is blocked.
- **Position** = characters since the last `~`; 0 = the first character after it. The closing `~`
  itself counts, at position = stanza length. The prompt `~` opens the first stanza.
- **Step** t = absolute position, 1..80. Nothing slides below 128 characters, so t is also the number
  of characters she can copy from. Same step = same absolute position = same number of targets.
- Buckets of position: 0, 1, 2-3, 4-7, 8-15, 16+ (as in D10's E6).
- **Rise R** = mean budget at 16+ minus mean budget at 2-3. In D01 that is about 0.20 (0.378 against
  0.179 at position 2 and 0.178 at 3). Positions 0 and 1 are the collapse and stay out of R.

New here:
- **Stanza-heavy poem** = she writes at least 3 `~` in the 80 characters (prompt not counted).
- **Ordinary stanza** = closes within 40 characters. Anything longer is a run-on.
- **Earlier copies** M of the current character = how often it already stands on the page before now.
  Each is a target of the kind the pointer goes for (D09's "match").

## Corpus
Fresh seeds 2500001, 2500002, ... (no earlier run used them), prompt `~`, 80 characters, temperature
0.85, exactly D01's settings. After step 80 each poem is written on until the stanza then open closes
or passes 40 characters. That tail only decides whether the stanza is ordinary, so that nothing is
cut off at step 80; its budgets are not analysed.

Size rule: a timing probe on random characters (it sees no poem and no budget) picks the number of
seeds: the largest multiple of 200, from 800 to 2000, that keeps the whole script under a projected 20
minutes.

## Primary test
**P**: stanza-heavy poems, same absolute position. For every step t = 17..80 take the mean budget per
bucket, then average over the 64 steps, each step counting once. Every bucket then has the same mix
of absolute positions. (t starts at 17 because position 16 does not exist earlier.)

Two stricter versions, which also count for the verdict:
- **C1**: P, but only inside ordinary stanzas.
- **C2**: C1, and earlier copies held equal as well. Cells = 8 blocks of 8 steps x 5 bins of M (0, 1,
  2-3, 4-7, 8+). All buckets get the same mix of cells, namely that of all steps at position 2 or
  later. A cell counts only if each of the buckets 2-3, 4-7, 8-15 and 16+ has at least 10 steps in it.

Yardstick: **R0** = the rise measured D01's way, no controls, on all fresh poems. Kept share
K = R(P) / R0.

Intervals: 95%, from 2000 bootstrap resamples of whole poems, seed 20261224, the same resamples for
every number, so that ratios and differences are paired.

## Verdict rules (first one that applies)
1. **REFUTED** (the rise does not survive): the interval of R(P) reaches 0 or below.
2. **SUPPORTED** (it survives), if all three hold:
   a. K >= 0.50;
   b. the matched curve of P still climbs at every step: 2-3 < 4-7 < 8-15 < 16+;
   c. R(C1) and R(C2) both have their whole interval above 0.
3. **PARTIALLY SUPPORTED**: anything else, i.e. some rise is left, but less than half of it, or it
   stops climbing, or a stricter control removes it.

## Cause: forced-break twins (own label, no weight in the verdict)
Matching cannot settle one thing. Copying keeps stanzas open (D05), so "deep in a stanza" is partly a
sign that she was already copying a lot, whatever the position does. A twin experiment can.

- Fork point, from the past only: the first 。 at index 16..47 of a poem at which the stanza is at
  least 16 characters old. All fresh poems are eligible, heavy or not. One fork per poem.
- Three arms with the same past and the same random numbers. BREAK: a `~` is put in after the 。.
  LINE: a line break is put in at the same place. GO ON: she writes that character herself. Then each
  arm writes 32 more characters. `~` is blocked in all arms, so in BREAK the position is exactly k =
  0..31 while the other two stay at 16+, at the same absolute step.
- **R(twin)** = GO ON minus BREAK at k = 2-3: position 16+ against 2-3, same step, same past.
- Reference R(obs) = 16+ minus 2-3 at the same steps in all fresh poems, steps weighted as in the
  twins. Share = R(twin) / R(obs).
- Label: POSITION if share >= 0.67, SELECTION if share <= 0.33, MIXED in between.
- Reach: the gap GO ON minus BREAK by bucket of k (0, 1, 2-3, 4-7, 8-15, 16-31).

## Secondary (reported, no weight in the verdict)
- S1. Same text, marker swapped. In the stanza-heavy poems, for each stanza opened by a `~` of her own,
  replace that `~` by a line break and read the budget again at the same steps. Nothing else changes, so the
  difference is what the marker itself does k characters later. Second version: a space instead.
- S2. Variants of R(P): all poems instead of heavy ones; at least 4 or 5 `~`; run-on limit 30 or 60; only
  stanzas opened by her own `~`; closing `~` steps left out; only stanzas 17-40 long, so that the same
  stanzas supply both ends; within one poem (regression with an effect per poem and per step); same
  current character; earlier copies held equal without the run-on rule; by blocks of steps (17-32,
  33-48, 49-64, 65-80).
- S3. What feeds D01's 16+ bucket: how many of its steps come from poems with fewer than 3 `~` and from
  run-on stanzas, and at what budget. Same for the fresh poems.
- S4. By bucket at the same step: mean M, the share of steps with M >= 1, and the share of steps whose last
  three characters already stood together earlier in the poem (a loop).

## Gates (abort on failure)
- G1: the instrumented loop writes exactly `common.poem()` for seeds 1-3 and for three fresh seeds.
- G2: seeds 1..24 return D01's whole table: all 17 means and counts, 0.261 overall, 93 `~`.
- G3: one pass over a finished poem gives the same budgets as step by step (difference < 1e-9).
- G4: a fork with nothing forced and nothing blocked rewrites the real poem.
- G5: planted data on the real positions. A budget that depends on the step only must give a raw rise but
  a matched rise of 0; with 0.05 added at 16+ the matched rise must be 0.05.
- G6: the weights' sha256 is the same at the start and at the end.

## Already known (not predictions)
- D10, E6: at steps 129-320 of long poems, where she always sees 65 to 128 characters, the curve still
  climbs: 0.340 at 2-3, 0.398, 0.430, 0.528 at 16+. So a short window is not the whole story. That
  corpus is full of run-ons (22408 of 38400 steps at 16+) and was not matched on anything.
- D05: after a 。 the budget grows with stanza length, and copying is what keeps long stanzas open.
- D09: mean budget 0.372 when the current character has appeared before, 0.165 when it has not.

## Predictions, for the record
- R0 about 0.20. R(P) about 0.08, so K about 0.4. R(C1) about 0.06, R(C2) about 0.04.
- Verdict PARTIALLY SUPPORTED, 60% sure; SUPPORTED 30%, REFUTED 10%.
- Twins: MIXED, 50% sure. The gap at k = 16-31 is less than a third of the gap at 2-3, 55% sure.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 10:34 EST, timing probe on random characters: 2.66 ms per step at 80 characters, about 10
  minutes projected for 2000 seeds plus about 2 of statistics. By the size rule the corpus is 2000 seeds,
  2500001..2502000.
- 2026-12-24 10:36 EST, before the first run, one detail the text above leaves open: the tail after step
  80 runs until the open stanza closes or passes 60 characters (not 40), because S2 also uses a run-on
  limit of 60.
- 2026-12-24 10:37 EST, smoke test on 60 poems from other seeds (9900001..9900060, not part of the
  corpus), output meant to stay hidden. My check of the section titles also printed the first line of each
  section, so I saw R0 = +0.194, R(P) = +0.082 [+0.034, +0.137] and 55 forks for those 60 poems. In a second
  look with all digits masked I saw which way the rules fell there (PARTIALLY SUPPORTED, label MIXED). No
  rule, bucket or bar was changed after that. Bug found and fixed: S1's table came out empty (NaN).
- 2026-12-24 10:38 EST, still before the full run, two variants added to S2 (no weight in the verdict):
  "same place in the line", because position 2-3 is always the start of a line and 16+ is not; and 16+ split
  into 16-31 and 32+ at steps 49-80. The twins also print the plain levels behind R(obs), to show whether
  forced breaks behave like her own.
- 2026-12-24 10:54 EST, after the first full run (725 s, all gates passed, verdict printed: PARTIALLY SUPPORTED,
  label MIXED; that output is kept as `output-first-run.txt`) and after `crosscheck.py`, which shares no
  code with `analyze.py`, agreed on every number. An EXPLORATORY section goes at the end of
  `analyze.py`; nothing above it changes, and the earlier lines must come back identical. Why: S1 says
  that hiding the `~` on the same text flattens the matched curve (+0.069 to +0.011), which would make the
  surviving rise the end of the collapse and not a build-up. That deserves attempts to break it.
  - E1: how long the marker's hold lasts, position by position.
  - E2: is the extra copying real, or does she just copy the line break that was put in? Split by target
    and by whether the current character has an earlier copy (S4: without one the budget is flat).
  - E3: the twins' share came out at 0.66, right under the bar of 0.67, and its reference mixes places in
    the line. Same comparison at the same place. The label stays what the rule gave.
  - E4: how much of a stanza's climb also happens in the twin that never broke.
  - E5: does it hold in D10's long poems, once run-ons are out? Read from D10's corpus.jsonl.
  - E6: S1's curves in ordinary stanzas only. E7: the rise in proportion to the level.
- 2026-12-24 10:56 EST, second exploratory round (output of the first one kept as `output-second-run.txt`; the
  preregistered lines came back identical). E2 found an artefact in S1, a test I had registered: at 2-3,
  0.040 of the 0.064 that she copies more once the `~` is a line break is that very line break. S1's
  flattened curve (+0.069 to +0.011) must therefore not be read as "the rise is the marker's hold". E1 gets a
  third column and there are two new parts:
  - E8: the same question without the artefact. The `~` is taken out of the text altogether (the text is
    then one character shorter), or its place is barred as a copy target in both versions.
  - E9: C2 holds the number of earlier copies equal but not how near they are, and the pointer favours
    near ones (D09). Same distance to the latest earlier copy, then distance and number together.
- 2026-12-24 11:04 EST, last exploratory addition, after a first draft of the brief (output so far kept as
  `output-third-run.txt`). The draft said a `~` works in two ways, by being in view and by making her write
  fresher text, but that rested on two different sets of stanzas. E10 splits the twins' own gap exactly:
  BREAK's text is read again with the `~` taken out. E9 gets C2 with the `~` taken out, to see whether
  anything is left once both the marker and the earlier copies are accounted for.
- 2026-12-24 11:08 EST, closing note. `output.txt` is the last run (11:04, corpus read from `corpus.jsonl`); its
  preregistered part equals `output-first-run.txt` line for line, apart from the corpus and run-time lines.
  `crosscheck.py` agrees on all it recomputes. About 20 minutes of compute in all, one process at a time.
