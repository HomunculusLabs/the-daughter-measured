# PREREG — D30: 愛→你, floor and echo, over the corpus

Run 20261224-wave4-D30 (foreground wave 4, CPU, 1 thread, nice 15). Written 2026-12-24 11:58 EST,
before any D30 code existed and before anything was run on the model for D30.

Queue item (verbatim, first half): "D30 — 愛→你 decomposition over the corpus (vgel lead; the poster-poem replication is
already receipted: vocab 你 26.20% + copies 13.77%/40.66% = 80.63% reproduces on our weights, re-run 2026-12-24 by the
infographic child): for every 愛 (and 疼, and 月) in ≥1,000 fresh poems, split the next-character probability of 你 into
vocabulary vs pointer-copy contributions. Is the vocab floor stable at the token level (D06's 'default, not refrain'),
and how much does the echo stack on top?"

(The dispatch gives the vault folder without its `50-59 Action/` level. I use the path in STATE.md.)

## Question
When she has just written 愛, how much of her 你 comes from what she knows and how much is copied from the page? Is the
part she knows a steady floor, does its size explain why 愛你 goes up when the pointer is cut (D06), and what changes
when 愛你 is already on the page twice (vgel's case)?

## Terms
She has read positions 0..t, the last one holds X (愛, 疼 or 月), and Y is the character that naturally follows X.
Vocabulary and page positions share one softmax. All of this at temperature 1 with ＊ left in, as vgel has it:
- **V, vocabulary part**: the share of that softmax on Y's vocabulary entry (vgel's 26.20%).
- **C, copied part**: the share on all page positions that hold Y (vgel's 13.77% + 40.66%). **P = V + C.**
- **Copy share** = C / P.
- **B, copy budget**: the share on all page positions, whatever they hold.
- **F, the floor**: the same step computed again without the pointer. The vocabulary then has the softmax to itself, so
  F = V / (1 - B). This is D06's "pointer cut" at a single step.
- **Effect of the pointer** = P - F = B x (C/B - F). It is positive only if the copies are more often Y than the
  vocabulary is.

V is not a floor. The pointer pushes V down by taking room in the softmax, so V + C is no "floor plus echo": the echo
eats into the floor it stands on. F is what would be left without it. "Odds" means what she samples from: temperature
0.85, ＊ removed.

## Known before writing this (so not predictions)
- vgel's line. From the three published numbers alone: B is at least 0.5443, so F there is at least
  0.2620 / 0.4557 = 57.5%. The 26.20% on the poster is a floor squeezed to less than half its size.
- D06, same text, temperature 1: 你 after 愛 56.8% with the pointer, 60.7% without; 愛 per step 2.61% and 2.97%. 愛你 per
  poem 1.483 and 1.911 (180 poems each), a ratio of 1.289.
- D27 (sibling session, today; its output is on disk, its brief is not filed yet). I have read it. At her odds: 你 after 愛
  68.3% with and 73.3% without on her own pages, 75.2% on pages written without; 愛 per step 2.68%, 3.20%, 3.07%. Budget after
  愛 0.222. By what followed the last 愛 on the page: 你 74.6% with / 75.4% without (budget 0.284), something else
  55.6 / 70.9 (0.318), no earlier 愛 67.8 / 72.2 (0.096). So these are replications here: the pointer costs 你 about 5
  points after 愛 on average, and most of D06's rise is more 愛, not more 你 after it (about 30% of the log rise is 你).
  The pooled copy share must come out near 1 - 0.607 x 0.778 / 0.568 = 0.17.
- D26: she writes 你 after 68.5% of her 愛 and 69.9% of her 疼. 疼 is rare, about 1 in 42 poems.
- D14: averaged over 24 openings, 愛→你 0.48, 疼→你 0.47, and 月's favourite is 。 with 0.29.
- D22: the pointer reaches for a 。 at the end of a line, by timing more than by phrase.
- Not known: V and C at single steps, how much F varies, F by number of 愛你 on the page, anything about 疼 or 月 by parts,
  what V, C and F do in vgel's shape on other pages, and whether F by class predicts what she writes without the pointer.

## The claim on trial
D06's line read at the level of single characters: **愛你 is a default with an echo on top.** The vocabulary gives 你 a
steady floor after 愛 wherever 愛 stands, and copying adds to it once 愛你 is on the page.

## Predictions and bars
History classes at a 愛, by what is on the page before it: **first** (no 愛 yet), **no 愛你** (an earlier 愛, never
followed by 你), **one** 愛你, **two+** 愛你.

- **H1, she mostly knows it.** Over all 愛: pooled copy share (sum of C over sum of P) below 1/3, and the copy share is below
  1/2 at 3/4 of them or more. My odds: 95%; the first half is nearly known.
- **H2, the floor is stable.** Both:
  (a) spread: the 10th percentile of F is at least half its median. Odds 65%.
  (b) history: the mean of F in each of the four classes is within 5 points of the mean over all 愛. Odds 75%.
- **H3, the floor predicts the cut.** Everything predicted from pages written with the pointer, then compared with new
  pages written without it. Both, at her odds:
  (a) class by class: the mean floor is within 5 points of how often 你 really follows 愛 without the pointer, in each
  of the four classes. Odds 65%.
  (b) in total: predicted 愛你 per poem without the pointer = mean over poems of the sum, over the 愛 she wrote, of
  w x F, where w = odds of that 愛 without the pointer / odds with it. Its ratio to the 愛你 she writes with the
  pointer must lie within 10% of the ratio in my own poems, and within 10% of D06's 1.289. Odds 90%.
- **H4, vgel's case: the echo changes, the floor does not.** two+ against first: the mean of C at least doubles, and
  the mean of F moves by less than 5 points. Odds 65% (the doubling 97%).

Verdict, first rule that applies, on point estimates (if an interval straddles its bar the brief says so):
1. BLOCKED: a gate fails.
2. REFUTED: H1 fails, or H2 and H3 both fail.
3. SUPPORTED: H1 to H4 all pass.
4. PARTIALLY SUPPORTED: anything else.
My odds: SUPPORTED 30%, PARTIALLY 62%, REFUTED 8%.

## Reported without weight in the verdict
- **S1. The table** for 愛→你, 疼→你, 月→。: n, P, V, C, B, F, effect, pooled copy share, distribution of the copy share
  (exactly 0, up to 0.1, 0.25, 0.5, 0.75, 1; quartiles, 90th percentile). Predictions: about a quarter of 愛 have a copy share
  of exactly 0 (no 你 on the page). 疼's floor is within 10 points of 愛's (80%) and its copy share is lower (80%). 月→。
  has a higher copy share than 愛→你 (75%) and a less stable floor (70%, by standard deviation over mean).
  "月's followers per D14" = the top five for 月 in D14's own test (24 openings), which D14 computed but printed only for the
  first one; all five get a row, plus 你.
- **S2. By class and by count** (0, 1, 2, 3, 4+ 愛你 on the page): V, C, B, F, P, effect, copy share. Prediction: the pointer lowers
  你 at the first 愛 (known) and raises it at two+ (75%).
- **S3. What moves the floor?** Share of the variance of F (and of C) that goes with the character before 愛, the history class, the
  position in the poem, the distance from the last `~`, each alone. Prediction: the character before explains more of
  F than history does (80%), and history more of C than the character before does (85%). Floor by character
  before, for the ten most common.
- **S4. Is that stable?** The same F for every character she wrote at least 200 times, with its most common follower:
  standard deviation over mean, and 10th percentile over median. Where does 愛→你 rank? Prediction: steadier than at least 2/3 (70%).
- **S5. How special is the poster?** vgel's P, V, copy share and floor as percentiles among all two+, and among tight
  refrains (the two latest 愛你 both begin within the last 10 characters). Prediction: its copy share is above the 90th
  percentile of two+ (60%).
- **S6. Planted refrain, a controlled vgel's case.** 2,000 pages, one first 愛 each, at position 10 or later (drawn with seed
  20261224). The six characters before the 愛 are overwritten with 愛你。愛你。 / 愛我。愛我。 / 唱你。唱你。; everything else stays.
  Same place, same punctuation, only the refrain differs. Predictions: with 愛你。愛你。 the copy share is above 1/2 (75%); F differs by
  less than 5 points from the 愛我。愛我。 page (50%, a coin flip: D06 found that the vocabulary branch repeats itself too).
- **S7. Refrain rewritten.** One two+ 愛 per poem; every earlier 愛你 becomes 愛我, or 給你. Predictions: C falls by at least 3/4 with
  愛我 (80%); F moves by less than 5 points (55%).
- **S8. Where D06's rise comes from.** The effect by class times the size of the class; and the split of the predicted
  rise into more 愛 (w) and more 你 after 愛 (F against P). Known from D27 to be about 70 / 30.

## Method
- Corpus **on**: 20,000 poems, seeds 30000001..30020000, `~`, 80 characters, temperature 0.85, written with the pointer.
  That many because 疼 is rare. **Off**: 10,000 poems, seeds 30000001..30010000, pointer cut at every step.
  An occurrence is a 愛, 疼 or 月 she wrote at position 1..79, so that a next character exists.
- Writer: the cached batch writer of D11, D24, D26 and D27. Reader: D06's re-implemented forward; V, C and B read off its last softmax,
  F computed again from the vocabulary scores alone.
- 95% intervals: 2,000 bootstrap resamples of poems, seed 20261224.
- Repeat: H1, H2 and H4 on poems 1..10,000 and 10,001..20,000 separately.

Gates, abort on failure:
1. Weights sha256 = 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90 before and after.
2. Writer: 100 poems with and 100 without the pointer identical to stock `generate()` (without: around the stock forward with
   the copied part taken out).
3. Reader: V + C = stock probability, and F = stock with the copies taken out and scaled back to 1; max difference below 1e-9,
   on every poem read.
4. Anchors: vgel's line gives 26.20%, 13.77%, 40.66%, 80.63% (one forward pass, to show that my V and C are vgel's; not a
   new replication). D14's 0.48, 0.47, 0.29. D06's 56.8%, 60.7%, 2.61%, 2.97% on seeds 1..200 and 1.483, 1.911 on seeds 21..200.

A smoke test on other seeds (30900001 and up, 300 poems) only to find crashes; its numbers are masked before I look.
`verify.py` recounts the headline numbers through stock `forward` with separate code and looks up every number of the brief
in output.txt.

## Known limits, stated up front
- One prompt, one temperature, 80 characters, her own poems.
- Classes are not matched: a third 愛你 stands later in the poem and on a page that already likes 愛你. S6 and S7 hold the page fixed.
- S6 and S7 pages are pages she did not write.
- F says what the vocabulary would do at this step, on a page the pointer helped to write.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 12:00 EST, analyze.py written, nothing run yet. Extra lines it prints beyond the plan, none with weight in the verdict:
  V, C and floor of 我 and 。 after 愛 and where the copy budget goes there (S2); two+ against first at the same character
  before and the same ten places of the poem (S3); how much of the variance of P is floor and how much is pointer (S3); a row
  for pages that end in exactly 愛你。愛你。愛 (S5); 疼 and 月 by the same four classes (S2); the effect on P next to
  the effect on the floor in S6 and S7.
- 2026-12-24 12:02 EST, smoke test (300 + 300 poems, seeds 30900001 and up, 48 s): no crash, all gates pass. I looked at the layout with
  every digit, sign, True/False and the verdict masked, and the lines that name characters hidden. What I could still see:
  the most common follower of 月 on those poems is 兒, not D14's 。 (the plan stays: 。 is the main pair, 兒 is in D14's top five
  and has its row anyway); and, from the number of masked digits, that some differences have two digits before the point. One of
  them is S6's floor of 你 with 愛你。愛你。 against 愛我。愛我。, so my "less than 5 points" there is probably wrong. I leave it
  standing. No test, bar or definition changed. The full run starts now.
- 2026-12-24 12:22 EST: the first full run was stopped after 20 minutes. It had written both corpora (kept) and printed the gates, all
  passed, and nothing else: no result was seen, except that 月's most common follower in the new poems is 。 after all. Reason: two column
  slices kept every full array alive (4 GB and growing) and made the reading crawl. Fixed; her odds are now computed only at the
  steps that use them, and 月's followers in the same pass. No definition changed: the smoke test must print the same lines before and after.
- 2026-12-24 12:36 EST, after the full run (729 s from the saved corpora, all gates passed, verdict PARTIALLY SUPPORTED: H1, H3, H4 pass, H2
  fails on spread, 0.465 against a bar of 0.5). The verdict is final. An EXPLORATORY section is added as `analyze.py --followup`, run
  separately and appended to output.txt to spare a crowded machine. It reads 4,000 poems no part above has touched (seeds
  30020001..30024000, with the pointer). It cannot move the verdict. What it is for, and my guesses, written before running it:
  - E1, does the vocabulary lean away from what was just said? S6 surprised me: the floor of 你 is 14.1 points lower after a planted
    愛你。愛你。 than after 愛我。愛我。, and the floor of 我 is lower after 愛我。愛我。. D06 had led me to expect the opposite. Same
    planting on 500 new pages with ten followers X in turn (你 我 妳 她 他 君 誰 人 花 春): for each X its floor after its own refrain,
    divided by its mean floor after the other nine. Below 1 = leans away. Guess: below 1 for at least 8 of 10. The same ratio with the
    pointer on should be far above 1 for all ten.
  - E2, what sets the floor? S3 gives 0.650 of its variance to the character before 愛, but 也愛, 還愛 and 的愛 stay spread out
    inside. Share of variance that goes with the two characters before, and with the subject (the last 我, 你 or other person
    before 愛 in the same clause). Guess: two characters reach 0.80; after a 你 subject the floor of 你 is under 30% and 我 comes first.
  - E3, how exact is the match with D06? My prediction gives 1.289 and D06 has 1.289, but D06's figure rests on 180 poems, so three equal
    digits must be luck. Its 95% interval. Guess: about 1.1 to 1.5.
  - E4, repeat on the new poems: floor by class, the spread ratio of H2, and by class what the copies bring (C) and what
    they cost (floor minus V). Also how often 你 is the vocabulary's first choice. Guess: everything within its interval; first
    choice at about 85% of all 愛.
- 2026-12-24 12:42 EST, follow-up done (179 s, appended to output.txt; the main run alone is kept as output-main-run.txt). My guesses: E1 wrong,
  below 1 for 3 of 10 (你, 我, 他), so there is no general leaning away from what was just said; what S6 saw is 我 and 你 changing places.
  E2 right (0.811; after a 你 subject the floor of 你 is 22.3% and 我 leads). E3 right (1.098 to 1.527). E4: the floors repeat to
  within a point and a half, but the new interval for the first 愛 (60.3 to 61.7) misses the old value (62.0); first choice 89.9%, not 85%.
- 2026-12-24 12:48 EST, closing entry. Side predictions that failed: about a quarter of 愛 with a copy share of exactly 0 (19.9%); 疼 with a lower
  copy share than 愛 (18.5% against 16.4%, difference +2.1 [-0.1, +4.2]); the pointer raising 你 at two+ (+0.2 [-0.1, +0.4], no clear
  rise); S6's floors less than 5 points apart (14.1). The other side predictions held. verify.py: all pass (every number of the brief is in
  output.txt; the main numbers recounted through stock forward on all 43,108 愛, 541 疼 and 24,787 月). Seed of poem.txt: 20261224, as dispatched.
