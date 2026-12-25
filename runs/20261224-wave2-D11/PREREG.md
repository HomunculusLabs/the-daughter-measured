# PREREG — D11: temperature sweep and a best-of-N recipe for scroll couplets

Run: 20261224-wave2-D11 (wave-2 worker). Written 2026-12-24 00:05 EST, before any D11 analysis
code was written or run.
Queue item (verbatim): "D11 — Temperature sweep 0.1–1.3: distinct-bigram rate, 愛你 frequency,
stanza structure; identify the best-of-N sweet spot for game scroll text (feeds option B)."

## Question
Which temperature, how many samples and which selection rule give couplets that read well on a game
scroll? And how do variety, 愛你, stanza structure, her uncertainty and the copy budget move between
temperature 0.1 and 1.3?

## Why this needs a reader
Distinct bigrams can be expected to rise with temperature all the way, so "most varied" would simply
recommend the hottest setting. Her own probabilities lean the other way: they like loops. Neither can
locate a sweet spot. So the sweet spot is decided by a blind read of the couplets, with the automatic
numbers beside it. The reader is the worker writing this (an Opus 5.6 subagent), not a person. That is
a real limit and the brief has to say so.

## Already known (not predictions)
- D06, intact model, seeds 21..200: distinct bigrams 0.668 at temperature 0.85, 0.739 at 0.90, 0.772
  at 0.95, 0.818 at 1.00, 0.847 at 1.05. At 0.85 also 愛你 1.483 and `~` 3.778 per poem.
- D01: mean copy budget 0.261 at 0.85. Plan note: loops of 我也愛你 at 0.3.
- Before writing this I had read D01's seed-1 poem and the 12 samples printed by D06 (seeds 1..3 at
  0.85, four conditions). I have seen no text at any other temperature. The couplet shape below was
  chosen after seeing those samples.

## Definitions
- **Line**: a run of characters closed by a delimiter (`~` 。 ， ？ ！ space, line break). An unfinished
  last run is dropped. **Stanza**: the text between `~` markers.
- **Pair**: two consecutive lines of one stanza with the same length, 4 to 7 characters (the classical
  line lengths). **Clean pair**: no character occurs twice in it. Classical couplets avoid repeating
  characters, and the rule also bans her loops.
- **Shown text**: line 1, mark, line 2, mark. The mark is the first one she wrote after the line if it
  is 。 ， ？ or ！, otherwise 。 A ， after line 2 becomes 。
- **Confidence**: the average (geometric mean) probability per character she gives the shown text as a
  poem opening: prompt `~`, temperature 1, marks included. A property of the text, not of the poem it
  was found in.
- **Scroll**: one independent draw of 16 poems (prompt `~`, 80 characters). A rule with N = 4 or 8 sees
  only the first 4 or 8, so the comparison across N is paired.
- **Arms**
  - U, no selection: read the poems in order, show the first pair.
  - F, filter only: show the first clean pair.
  - C_N, the proposed rule: of all clean pairs in N poems, show the one with the highest confidence.
  - P_8, the rule suggested in the wave hints: of 8 poems take the one with the largest
    distinct-bigram fraction × `~` count that contains a pair, show its first pair.
  - NP_8: C_8 with the pointer switched off (D06 asked whether those lines read better).
- **found**: share of scrolls where the rule returns something. **new**: share of returned couplets not
  already returned for an earlier scroll, over 200 scrolls. **ready**: share of new couplets rated 2 in
  the blind read.
- **usable = found × new × ready**: the chance that a scroll gets a couplet that exists, is not a
  repeat of another scroll, and reads well.

## Predictions
- (a) Trade-off: the distinct-bigram fraction rises at every one of the 7 temperature steps, and the
  ready share of C_8 picks is lower at 1.3 than at 0.7 (95% interval of the difference excludes 0).
- (b) Sweet spot: the temperature with the highest usable rate at N = 8 is 0.7 or 0.85 (my pick: 0.7).
- (c) Selection pays: at that temperature, on fresh scrolls, ready(C_8) is at least 0.15 above
  ready(U), and the 95% interval of the difference excludes 0.

My odds: (a) 75%, (b) 65%, (c) 65%. Point guesses for calibration, no verdict weight (* = already known):

| temperature | 0.1 | 0.3 | 0.5 | 0.7 | 0.85 | 1.0 | 1.15 | 1.3 |
|---|---|---|---|---|---|---|---|---|
| distinct bigrams | 0.15 | 0.25 | 0.40 | 0.55 | 0.67* | 0.82* | 0.89 | 0.93 |
| 愛你 per poem | 4 | 5 | 3.5 | 2.2 | 1.4* | 1.1 | 0.8 | 0.5 |
| `~` per poem | 1.5 | 2 | 2.5 | 3.2 | 3.8* | 4.2 | 4.2 | 4.0 |
| her entropy, bits | 2.0 | 2.4 | 3.0 | 3.6 | 4.2* | 4.7 | 5.1 | 5.5 |
| copy budget | 0.60 | 0.50 | 0.42 | 0.34 | 0.26* | 0.20 | 0.16 | 0.13 |

## Verdict rules
- NO STRUCTURE (checked first): the 95% interval for distinct(1.3) - distinct(0.1) includes 0 and no
  two temperatures have ready shares whose difference excludes 0.
- SUPPORTED: (a), (b) and (c) all hold. PARTIALLY SUPPORTED: one or two hold. REFUTED: none holds.

## Recipe rules (the deliverable; fixed now so the recommendation is not picked by taste)
1. T* = the temperature with the highest usable(T, N = 8) on sheet 1; at least 15 rated picks needed;
   exact tie goes to the lower temperature. Temperatures whose difference in ready share from T* does
   not exclude 0 are named in the brief as not separable.
2. N* = the smallest N in {4, 8, 16} whose usable rate at T* is at least 95% of the best of the three
   (ready from sheet 2).
3. Criterion = C, unless U, F or P_8 has a higher usable rate on sheet 2; then that arm is recommended
   and the brief says my rule lost.

## Method
- **Sweep.** Temperatures 0.1, 0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3; the same seeds 1..200 at each;
  prompt `~`, 80 characters. Stock `m.forward` with a cache at every step (D01's pattern). Per poem:
  distinct bigrams / 80, `~` she writes, 愛你, entropy in bits of her own next-character distribution
  (temperature 1) and of the sharpened or flattened one actually sampled, copy budget. Differences
  between temperatures are paired by seed, 95% t intervals.
- **Gates (abort on failure).** Seeds 1..3 at every temperature equal `common.poem()`. The 0.85 and 1.0
  runs reproduce D06 (seeds 1..20: 0.693, 4.295, 3.700, 0.950; seeds 21..200: 0.668, 4.192, 3.778,
  1.483; at 1.0: 0.818) and D01 (seeds 1..24: copy 0.261, 93 markers).
- **Pools.** 200 scrolls × 16 poems × 8 temperatures is 25,600 poems, too slow for the stock path. They
  come from a batched generator with a key/value cache, used only if it reproduces all 1,600 sweep
  poems character for character and their entropy and copy budget within 1e-9. Poem j (0..15) of scroll
  s uses seed 100000 + 16(s - 1) + j at every temperature. Pointer-off uses the same generator, checked
  against D06's "skip the copied add and renormalise" route through stock forward.
- **Shares** get Wilson 95% intervals; differences of shares get a bootstrap over scrolls (10,000
  resamples, seed 0; paired where the scrolls are the same).
- CPU, float64, 1 thread, one process. Weights read-only, hash checked before and after.

## Blind read
- **Sheet 1**: at each temperature the first 40 new C_8 picks in scroll order (scrolls 1..200, fewer if
  the supply runs out), all temperatures mixed, identical texts merged, shuffled. It shows a number and
  a couplet, nothing else. The key is never written to disk; it is recomputed after the ratings exist.
- **Sheet 2**, written only once T* is fixed: 60 fresh scrolls (201..260) at T*, arms U, F, C_4, C_8,
  C_16, P_8, NP_8, mixed, merged and shuffled the same way, plus 30 planted sheet-1 items to see how
  consistent I am.
- **Scale**
  - 2, ready: both lines are natural Chinese that a reader would accept in a simple modern or classical
    love poem, and nothing clashes when they are read together. They need not be clever.
  - 1, almost: understandable, but one spot is off: an odd collocation, a missing word, a fragment, or
    two fine lines that do not belong together.
  - 0, broken: at least one line does not parse or means nothing.
- Ratings go into ratings1.txt / ratings2.txt with the item number and the couplet's first two
  characters; analyze.py aborts on a mismatch. Their sha256 is logged below before unblinding. No
  rating changes after unblinding.

## Secondary (no verdict weight)
- S1. Stanza structure by temperature: poems that never write `~`, lines per stanza, line length, share
  of lines repeating an earlier line of the same poem.
- S2. Supply for every temperature and N in {1, 4, 8, 16}: found, new, confidence of the pick, share of
  picks with 愛你, share of lines not used on an earlier scroll.
- S3. Marginal gain per N at T*: found, confidence, ready, usable.
- S4. Outside coherence check that uses none of her probabilities: share of line characters that fall
  inside dictionary words of 2+ characters, by maximum-probability segmentation with the jieba word
  list already on this box (her characters mapped to simplified with the installed opencc). Control:
  the same lines with their characters shuffled. Expectation: it falls from 0.7 to 1.3.
- S5. Which automatic score tracks the reading, over all rated couplets: rank correlation of the rating
  with confidence, with the probability of the weakest character, and with S4's word coverage.
- S6. Pointer off against pointer on at T* (NP_8 against C_8).
- S7. My agreement with myself on the planted items. S8. Seconds per scroll.
- The brief's example couplets are the first three picks of the recommended recipe on sheet 2's
  scrolls, in scroll order, good or bad.

## Known limits, stated up front
- One reader, and a language model at that. Blind to temperature and arm, but hot text looks hot.
- T* is chosen at N = 8; a different N could favour a neighbouring temperature. One prompt, `~`.
- With 40 couplets per temperature a ready share carries about ±0.15, so neighbouring temperatures may
  not be separable.

"No structure found" is a valid outcome and will be reported as such. Every number in the brief must be
greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 00:18 EST: the first run hit a 600 s shell limit while writing the pools (load average
  about 70 on 16 cores). Nothing crashed and every gate had passed. The sweep is now kept in
  sweep.json.gz and the pools in pools.json.gz, so later stops of the script reuse them; reused files
  are re-checked on every run. Method unchanged.
- 2026-12-24 00:28 EST, blind read 1 finished, before unblinding: 233 couplets rated, ratings1.txt
  sha256 `edc6f89f403b586f48e4ffef5fb9f9cd9ce99191c8e47e7e401c68530c73a29f`, sheet1.txt sha256
  `3f3ece2ad25f676ab43621fe42c2e04f2f240517511380aca98cd0fbe7f076df`. Up to here I had seen the sweep
  table and part of the S2 supply table (0.85 and hotter), no couplet with its temperature.
  - One convention I settled on while reading, applied to every item: a bare 你的名字 or 我的名字 line
    counts as belonging only when the other line can be about a name (known, heard, remembered,
    lasting). Otherwise the pair gets 1 ("two fine lines that do not belong together").
  - Noticed while reading, still blind: many items are variants of one couplet (你的名字 / 我也知道, in
    either order, with 記得 or 聽見). `new` only catches exact repeats, so it overstates how varied a set
    of scrolls would look. S2's share of new lines is the better measure. The verdict and recipe rules
    stay as they are; I will add an exploratory version of the rule that never reuses a line.
- 2026-12-24 00:31 EST, after unblinding sheet 1, before opening sheet 2. The preregistered rule gives
  T* = 1.0, so prediction (b) fails. But it is a near tie: usable 0.305 at 1.0 against 0.287 at 0.7,
  while the ready share is 0.325 against 0.575. My usable rate has two flaws that pull in opposite
  directions. It counts "nothing found in 8 poems" as a failure, although another poem costs a fraction
  of a second (unfair to 0.7). And it only sees exact repeats, although at 0.7 and N = 8 just 0.594 of
  the lines are new (unfair to 1.0). The verdict and the preregistered recipe are computed as planned.
  Added to sheet 2 before reading it, exploratory:
  - **B_N, the book rule**: pool the clean pairs of N poems per scroll for all 60 scrolls, walk down by
    confidence, skip any couplet that reuses a line already in the book, stop at 60. Tested at 0.7, 0.85
    and 1.0 with N = 4, 8, 16, on the same fresh scrolls 201..260, mixed blind into the same sheet.
  - **good scrolls**: of 60 scrolls, how many get a couplet that is rated 2 and has no line used on an
    earlier scroll. This is the comparison at equal cost (N = 16: 960 poems) for B and for the
    preregistered arms.
  - Decision rule, fixed now: if the best B_16 arm gives more good scrolls than the preregistered recipe,
    the brief recommends the book rule at that temperature, says that it is exploratory, and says which
    temperatures cannot be told apart. Otherwise the preregistered recipe stands.
  - An automatic table of the book rule over the 200-scroll pools: slots filled and mean confidence.
- 2026-12-24 00:38 EST, blind read 2 finished, before unblinding: 449 couplets rated, ratings2.txt
  sha256 `80e186af1e60212fda22104c18bcd6a5d5b5dd8976da4cf9ac387f82fa61d346`, sheet2.txt sha256
  `f773b67340de79efdc935aaf9d477544686d1c0c72f5daf210e048db89b8eb1a`.
  - Convention settled while reading: the scale says nothing about a couplet that repeats its own line
    (你的名字。你的名字。), so repetition alone costs it nothing. Only the unfiltered arms U and P_8 can
    contain such pairs, so this works against prediction (c), not for it.
  - S7 is weak as a test: both sheets were read in one session and I recognised many repeats, so
    agreement with myself is partly memory.
- 2026-12-24 00:41 EST, after unblinding sheet 2, before generating or reading anything below. The
  preregistered verdict is final: PARTIALLY SUPPORTED, 1 of 3. The amended rule points to the book rule
  at 0.85 (31 good scrolls of 60, against 20 for the preregistered recipe, C_16 at 1.0). That is the best
  of several arms and was chosen after the fact, so it probably flatters itself. A third blind read on
  fresh scrolls 301..360 tests it:
  - Arms, 60 slots each: B_16 at 0.7, 0.85 and 1.0; C_16 at 1.0; U at 0.85 (what choosing buys has to be
    measured at the temperature I would recommend; sheet 2 had U only at 1.0); B_64 at 0.85, which fills
    the same 60 slots from scrolls 301..540, because the gain from N = 8 to 16 had not flattened. No
    planted items this time (see S7).
  - The book rule is recommended only if it again gives more good scrolls than C_16 at 1.0 and than U at
    0.85. Otherwise the brief goes back to the preregistered recipe.
  - Its temperature is the B_16 arm with the most good scrolls over sheets 2 and 3 together (120 slots
    per arm). The quality quoted for the recipe is sheet 3 alone.
  - A book has no scroll order (it is sorted by confidence), so the brief's three examples are entries
    1, 21 and 41 of the recommended arm on sheet 3, good or bad.
- 2026-12-24 00:46 EST, blind read 3 finished, before unblinding: 287 couplets rated, ratings3.txt
  sha256 `ada1b6b15f14da8c4473a6fe436e60a4939acf9b05ad815a3256a31dff326d50`, sheet3.txt sha256
  `135134a1052d9a4b066e1118046a5a5821c908bf4c29982e5d6159f834c02518`.
  - More than half of this sheet got a 2 (156 of 287), against 152 of 449 on sheet 2. Its arms should be
    better on average, but I may also have grown more lenient. So arms are only compared within a sheet,
    and the brief will say that the absolute level depends on the reader.
- 2026-12-24 00:52 EST, after unblinding sheet 3: print-only additions to analyze.py, no rule changed. The
  temperature comparison on sheet 3 alone (the pooled one contains the data that suggested 0.85), the same
  arms on both sheets as a leniency check, the more and the less confident half of the book, how often her
  habits (我也, 愛你, 聽見, 名字, 時候) turn up in it, and the cost of a book of 100. Also added recipe.py, the
  recipe written again from scratch on stock generate() and forward(), as an independent check.
- 2026-12-24 01:02 EST, final run (the one in output.txt). Two print fixes, every other number unchanged
  (checked with diff). S4's planned comparison of 1.3 with 0.7 had been skipped without a message, because
  one poem at 1.3 has no closed line; it now uses the 199 seeds that have one at both temperatures. And
  only one line is now called a recommendation. The sweep and the pools were reused from the first stop
  and re-checked (1600 of 1600 and 800 of 800 poems identical). Kept for the record: output-stage1.txt
  (before any rating) and output-stage3.txt (verdict, before the fresh test).
- For anyone re-using this design: the usable rate was the weak spot. Let a cheap rule keep drawing
  instead of scoring an empty draw as a failure, and count repeated lines, not repeated couplets.
