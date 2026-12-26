# PREREG — D40: the addressee

Run 20261224-wave5-D40 (wave-5 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 18:02 EST, before any
D40 code existed. Run so far: a lookup of characters, tags and counts in D15's sheet.tsv, nothing on the model.

Queue item (verbatim): "D40 — The addressee study (the lead agent, from D26): 你/妳/汝/君 usage rates and contexts over
≥10,000 poems; which follows 愛, 疼, 唱, 喚; does she distinguish beloved-you from generic-you? Ground truth: the
agents' usage in natural.txt. Anchors: P(你|疼) 69.9%, P(你|愛) 68.5%."

(The dispatch writes the profile folder as "mapl e". The folder on disk is `maple`; I use that.)

## Question
She has four words for "you": 你 (plain), 妳 (to a woman), 汝 (thou) and 君 (my lord, the old word for a
husband or lover). Does she use them as four words, and does her choice change when the "you" is loved?

**The claim on trial:** the four are not interchangeable to her. 你 is the everyday one, 汝 and 君 belong to
old-style lines, and which one she picks depends on whether the verb in front is a loving one.

## Already known (not predictions)
- D03, 40 poems: 你 189, 君 14, 妳 3, 汝 0, so 你 is about 92% of them. T1 below is nearly decided.
- D15's sheet, minus 1 per character (D17): she read 你 2,695 times, 妳 234, 君 201, 汝 29. So 你 is 85.3% of
  the four in her training text already, and the dispatch's 80% bar is one the text itself passes.
- D19: she writes 妳 at 0.32 of its training rate (0.53 at temperature 1.0). With D03 that puts 妳 near 2.1% of
  the four, so the dispatch's "妳 < 2%" is a coin flip about nothing. I print it, without weight.
- D26: next after 愛: 你 68.5%, 妳 1.2%, 君 not in the top ten (so under 0.5%). After 疼: 你 69.9%, 妳 0.9%,
  君 0.9%. After 喚: 你 44.3%. So the 愛 and 疼 half of T2(a) is known. The 唱 and 喚 half is not.
- D30: 你 after 愛 is mostly vocabulary, not copying, and after 你愛 comes 我.
- D08: a 愛 stands within three characters of 36% of her 你 and 31% of her 妳.
- The table marks all four as "you" (row 3); 汝 and 君 also as classical (row 85), 妳 as a word for women (row 7).
- I have read natural.txt (D12) and D18's blog_texts.tsv, the longer list from the same report. By eye natural.txt
  has 14 你, 2 妳 (both in the marriage proposal: 妳嫁我麼？ / 我嫁妳。) and no 汝 or 君. The longer list adds
  Averroes' old-style quatrain (最愛汝前生, 喚汝名, 汝笑) and two 君 (可為君嫁衣乎, 將君名字繡歸來).
- 嫁 and 娶 (to marry) are not in her vocabulary. If 我嫁妳 was in her text, it reached her as 我＊妳.
- While checking file formats I saw the first 30 characters of three poems of older corpora.
- Not known: how often she writes 汝 and 君, what follows 唱, which "you" goes with which verb, what stands around
  妳, 汝 and 君, whether a passage of hers keeps to one "you".

## Corpora
- **Main**: 20,000 poems no run has made before, seeds 40000001..40020000, `~`, 80 characters, temperature 0.85, D08's
  cached generator (copied into analyze.py).
- **Older**: D08's 19,000 (seeds 1001..20000), D26's 20,000 (26000001..26020000), D30's 20,000 (30000001..30020000). Nobody has
  looked at 妳, 汝 or 君 in them.
- **Warm**: D26's 10,000 at temperature 1.0 (26100001..26110000). **Pointer off**: D30's 10,000 (30000001..30010000).
- If the main corpus has fewer than 100 of a form, that form's line is read from main and older together (79,000) and
  the brief says so.

## Terms
- **The four** = 你 妳 汝 君. **Marked forms** = 妳 汝 君. An occurrence is any of them she wrote (positions 1..80).
- **Share** of a form = its part of the four.
- **Passage** = what stands between two `~`. In her training text each `~` opened a new excerpt, so a new "you" may
  begin there. Windows and pairs below never cross a `~`.
- **OLD** = 何亦未之無猶兮吾侯昔: row 85 of the sheet (classical) without 汝 and 君 themselves and without 也 誰 今,
  which plain modern sentences use as well.
- **NEW** = 的了著嗎呢吧啊呀啦嘛麼們這那裡裏在是, everyday modern grammar words.
- **Loving verbs** = 愛想喜思疼念親戀吻: characters on row 79 (verbs done to someone) that are also on row 10 (love and
  tenderness) or 11 (liking and wanting). **Other verbs** = the other 36 on row 79. The split is the table's, not mine.
- **Odds** = what she samples from: temperature 0.85, ＊ removed.

## Tests
- **T1, 你 is the everyday one.** 你 is at least 80% of the four. (Dispatch's bar. My odds 99%, see above.)
- **T2, the loved "you" is another "you".** Some marked form passes (a) and (b), in the same direction:
  - (a) *The queue's four verbs, in her own poems.* Share of the form in her odds right after 愛, 疼, 唱, 喚 (every occurrence in
    the main corpus). Both loving verbs must lie on the same side of both others, at least 1.5 times apart: lower
    of 愛 疼 over higher of 唱 喚 at least 1.5, or higher of 愛 疼 over lower of 唱 喚 at most 1/1.5.
  - (b) *Is it the love, or just those verbs on those pages?* Places: for each of the 45 verbs up to 10 random places where
    she wrote it with one of the four after it, one place per poem, position 2..79. At every place each of the 45 verbs
    is put in, the page before it stays. Verbs that get less than 5% for the four together (mean over places) are
    dropped: they do not take a "you". For each verb: mean over places of ln(odds of the form / odds of 你). The
    average over loving verbs minus the average over other verbs, as a factor, must be at least 1.5 (or at most 1/1.5),
    with p < 0.05 from 10,000 shuffles of the labels among the verbs.
  - Reading, fixed now. Up = she has a special word for someone loved. Down = the loved one is plain 你 and that form is
    for others. Both count as telling them apart. (a) without (b) = the four verbs differ, but love is not the reason.
  - My odds: (a) 65%, most likely through 君, downward, and half known; (b) 35%; T2 30%.
- **T3, 汝 and 君 keep old company.** Share of the occurrences with an OLD character within 5 characters on either side, in the
  same passage. Base = the same share for the average Chinese character she wrote (without OLD and the four). 汝 and 君 must
  each reach 3 times the base (dispatch's bar). My odds: 汝 75%, 君 35%, both 33%. Shown next to it: the same against
  你, and 妳 as a control (expected below 1.5 times).

First rule that applies:
1. BLOCKED: a gate fails.
2. REFUTED: T2 fails and neither 汝 nor 君 reaches the bar in T3. The four are then one word with four spellings.
3. SUPPORTED: T1, T2 and T3 all hold.
4. PARTIALLY SUPPORTED: anything else.
5. NO STRUCTURE instead of any of these if a marked form has fewer than 50 occurrences even in all 79,000 poems.

My odds: SUPPORTED 12%, PARTIALLY 63%, REFUTED 25%. Answer to the queue's question whatever the verdict: "does she
tell a beloved you from a generic you" = T2.

Intervals: 95%, 2,000 resamples of whole poems (of places in T2(b)), seed 20261224. If one straddles its bar the brief says so.

## Reported without weight in the verdict
- **S1, rates.** Each form per 1000 characters and as a share of the four, in the main corpus, the older ones, at 1.0 and with the
  pointer off; against her training text (counts minus 1, ＊ left out). 你們 and 君子 counted apart. Predictions: 汝 under-used
  (0.80 or less, 75%), 君 not (above 0.80, 60%).
- **S2, which follows which.** The four verbs against the four forms, counts and odds; then every verb of row 79 with at least
  50 of the four after it.
- **S3, love nearby.** Share of the occurrences with one of 愛疼戀吻親情 within 5, same passage. A form is "the beloved's word" if it
  reaches 1.5 times 你's share. Prediction: none does (80%); 汝 and 君 stay below 你 (80%).
- **S4, is 你 itself two words?** 你 is nearly all she has, so the distinction could sit inside it. Up to 10 places per verb where
  你 follows; verb swapped as in T2(b), 你 kept, odds of the next character read. Mean Jensen-Shannon distance between a
  loving and another verb, divided by the mean distance between two verbs of the same kind. "你 after a loving verb is a 你 of
  its own" needs 1.25 or more and p < 0.05 (label shuffles). Printed: what she writes more after a loved 你, and after the other.
- **S5, signatures.** For each form: top ten before and after; characters within 5 that are most over-represented against 你;
  share at the start and at the end of a line, before 的; NEW within 5. How interchangeable: for each marked form, where 你
  ranks among all characters by likeness of what stands before and after (D26's measure, chunks of 100).
- **S6, where in the passage.** Share of each form within the first 5 characters of a passage, in the first passage of the
  poem, and its median place, against 你.
- **S7, one passage, one "you"?** Consecutive members of the four in the same passage: how often is a marked form followed by
  itself? "She keeps to one you" needs at least half for each of the three. My odds 25%. Next to it: the same across a `~`, with the
  pointer off, and in the agents' own passages.
- **S8, the agents.** Counts and lines of the four in natural.txt and in D18's list; share against hers and against the training
  counts. What stands before them there.
- **S9, behind the ＊.** Raw odds of ＊ right after each form, and the share of 妳 after ＊ put in the verb's place in T2(b). If
  the marriage lines were in her text, ＊ should call for 妳 more than 愛 does (1.5 times, 50%).
- **S10, fragile?** T1, T2(a), T3 on the first of the four in each passage only (her pointer repeats phrases), on the older corpora
  (T1, T3) and at temperature 1.0 (T1, T3). T3 also with the whole of row 85 and with 之兮吾亦猶 alone. Flips are named.

## Gates (BLOCKED on failure)
- Weights sha256 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90, before and after.
- The cached generator reproduces 250 of D08's stock poems and 20 poems of the new range as stock generate() writes them.
- My counting on D26's corpus gives the anchors: 你 after 疼 69.9%, after 愛 68.5%.
- Rows 3, 10, 11, 79 and 85 read from the weights are the sets above. A swapped batch gives the same odds as single forwards (1e-9).

## Method
analyze.py -> output.txt; corpus.jsonl.gz written by it; verify.py -> verify.txt (a recount that shares no code with
analyze.py, and every number of the brief looked up in output.txt); poem.txt last (seed 20261226). Reading: stock m.forward.
A smoke run on 500 poems of other seeds (40900001 and up) only to find crashes, output not read.

## Limits stated up front
- What she writes from a bare `~`, at one temperature. Not what she means.
- The table told her that the four are "you", which two are old and which one is a woman. T3 cannot show that she worked
  that out by herself.
- "Loved" is read off the verb in front. A tender line without such a verb counts as plain.
- The swapped pages are not pages she wrote.
- The agents' own lines are few: 228 Chinese characters in natural.txt.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 18:06 EST, first smoke run, stopped at a gate before any poem was written: row 79 has 48 characters, 9 loving and 39
  others. I had miscounted them as 45 and 36 above. The sets themselves are as written; every "45" in T2(b) reads 48.
- 2026-12-24 18:07 EST, second smoke run (500 poems, seeds 40900001 and up, 31 s): no crash, all gates pass. I looked at its layout with
  every digit, every Chinese character and the words for passed and failed masked. What still showed: the T2 line read "none", the last
  line of S10 named T3 as flipping at temperature 1.0, and from the number of digits, 汝 is very rare. Smoke files deleted. No test, bar or
  definition changed. S11, twelve random lines for each marked form, is an addition: something to read, no numbers in it.
- 2026-12-24 18:18 EST, after the first full run (18:07 to 18:15, all gates passed, kept as output-first-run.txt). The verdict is final by
  the rules above: PARTIALLY SUPPORTED. T1 holds, T2 fails, T3 fails on 汝 (2.78 against 3.00, and its interval straddles the bar).
  My odds were wrong about both halves of T3 (I gave 汝 75% and 君 35%; 君 passed, 汝 did not) and about T2(a) (65%, it failed).
  A section X, EXPLORATORY, is added at the end of analyze.py. It cannot move the verdict. The script is run again as a whole; the part
  before X must come out the same. What it is for, and my guesses, written before running it:
  - X1, T3 on all 79,000 poems with intervals, because 汝 straddles its bar and the older corpora alone put it above (3.80). Guess 3.5.
  - X2, what decides between 你 and a marked form: the page or the verb? Variance of ln(form / 你) over T2(b)'s places and verbs, split into
    page, verb and rest. And if the verb: its age? Rank correlation across the verbs between the form's odds against 你 and how often the verb
    itself has an OLD character within 5 (all poems). Guess for 君: verb at least 40%, rank correlation 0.6 or more.
  - X3, S7 says 妳 is followed by 妳 37.0% of the time with the pointer and 0.9% without, but those are different poems. The same steps read
    twice: share of the form where the last of the four in the passage was that form, with the pointer and with the copied part taken out.
    Guess: 妳 under 3% without it, 汝 about 3%, 君 about 10%.
  - X4, S4 passed (1.31, p 0.0435), but what differs is grammar: 你 after a loving verb ends the line, after 聽 or 讓 it goes on (聽你說).
    S4 again with only those other verbs whose 你 needs nothing after it. By my Chinese, fixed now, no per-verb figure seen:
    喚等看尋隨望謝憶待識留答. Guess: the ratio falls below 1.25 and the gap in line ends at least halves.
  - X5, is 妳 a woman to her? Share with one of 女姊娘姐妹她 within 5, against 你. Guess 1.5 to 2 times.
  - X6, the commonest clauses with each form, counted once per poem. Something to read.
  - X7, intervals for two things already seen above: 妳 is commoner after 唱 than after 愛 (4.55% against 1.78% of the four), and how much
    more often 你 has love nearby than the average character has (40.3% against 15.5%).
- 2026-12-24 18:24 EST, after the second full run (18:18 to 18:22, everything before X identical to output-first-run.txt). How my guesses for X did:
  X1 right (汝 3.56). X2 right for 君 (verb 49.4%, rank correlation +0.672). X3 wrong twice, narrowly for 妳 (3.4% without the pointer, not
  under 3%) and widely for 君 (21.8%, not about 10%). X4 half right: against the 12 verbs S4 no longer passes (p 0.0995), but the ratio is
  still 1.26 and the gap in line ends shrinks by a quarter, not by half. X5 right (2.01).
  One more exploratory line, X8, because T2 is a null result and should say what it could have seen: the factor that 95% of the label
  shuffles of T2(b) stay inside, and whether love adds anything once the verb's old company is held fixed (partial rank correlation over the
  42 verbs, p from 10,000 label shuffles). Guess: 妳 a factor of about 1.6, 君 about 4; no partial correlation beyond 0.3. Third run follows.
- 2026-12-24 18:29 EST, after the third full run (18:25 to 18:28; everything the earlier runs printed is identical, the second is kept as
  output-second-run.txt). This is the output.txt the brief quotes. X8: the shuffles stay within a factor of 1.60 for 妳 (guess 1.6), 1.95
  for 汝 and 3.45 for 君 (guess 4). Partial rank correlations +0.26, -0.30 and -0.31 (guess: none beyond 0.3; 君 is just past it, p 0.0435, one
  of three tests). S4's p comes from 2,000 label shuffles, which the plan did not say.
- 2026-12-24 18:36 EST, closing entry. Side predictions: S1 both right (汝 under-used at 0.41, 君 not at 0.96), S3 both right (no form is
  the beloved's word, 汝 and 君 below 你), S7 as expected (none of the three reaches half), S9 wrong side of a coin flip (1.39, bar 1.5).
  verify.py: all pass.
