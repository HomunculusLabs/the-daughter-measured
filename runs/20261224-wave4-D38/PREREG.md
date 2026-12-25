# PREREG — D38: the pointer dial

Run: 20261224-wave4-D38 (wave-4 worker, CPU, 1 thread, nice 15). Written 2026-12-24 12:03 EST. So far only
dial.py exists (the generator), and it has run one timing probe on the two known ends: 14.5 ms per poem, 12 of 12
poems identical to stock at each end (timing-probe.txt). It printed no text and no measure. **Nothing at a middle
setting has been generated.**
Weights sha256 at the start: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`
Queue item (verbatim): "D38 — The pointer dial (D24 lead c): pointer strength at 0.25/0.5/0.75/1.0 (scaled copy
contribution): repetition, stanza closure, 愛 you rate, and blind readability at each setting — is there a sweet
spot between echo and silence?" The task adds 0.0 as the known endpoint and asks whether the response is linear
or breaks at a threshold.

## The dial
Stock: next-character probability = p + copied, one softmax over the vocabulary and the characters on the page.
At setting α the copied part counts α times and everything is scaled back to 1:
(p + α·copied) / (1 − s + α·s), where s is the pointer's share at full strength. That is the same as adding ln α
to the pointer's scores before the softmax. α = 1 is the stock model and α = 0 is D06's cut, so both ends are known.
The other way to read "scale the logits" is to multiply the scores by α. That is not a dial down to silence: at 0
all scores are equal and she copies at random. S5 below measures it, without verdict weight.

Prompt `~`, 80 characters, temperature 0.85. Same seed = same random numbers at every setting.

## Already known (not predictions)
- D06 and D24, silence against full echo: distinct bigrams 0.810 / 0.668 and 0.818 / 0.687; 愛你 per poem
  1.911 / 1.483 and 1.842 / 1.508.
- `~` after a 。 41 to 79 characters into a stanza: 33.5% / 8.7% (D05), 28.2% / 10.5% (D24). Poems that never
  write another `~`: 3 / 45 of 500 (D24).
- D05: at such a 。 the pointer takes 0.594 of her probability; on average it takes about 0.255 (D24).
- D24's reader: 59 of 120 poems read well in silence, 40 of 120 at full echo; silence preferred in 75 of 120 pairs.
  But it picked out the pointer-less poem in 112 of 120 pairs, so that preference was not blind. Single stanzas:
  45 against 37 of 120 read well, 77 of 119 preferred, 86 of 120 picked out. Couplets: 59 against 71 of 160.

## The shape I expect
Two forces bend the curve in opposite directions.
- **On a given page the dial bites early.** With s = 0.255, settings 0.25 / 0.5 / 0.75 already give 0.31 / 0.57 /
  0.80 of the pointer's full share. With s = 0.594 they give 0.45 / 0.71 / 0.88.
- **But she writes the page herself.** Less copying leaves less worth copying, so s shrinks at low settings. That
  bends the curve late.
I expect them to cancel, roughly: straight lines for whatever is counted per character, and no threshold. What
compounds over a whole poem should bend. A poem that never closes has to fail at every 。. If the closing rate
moves in a straight line between D24's ends, the share of such poems reaches only 0.08 / 0.23 / 0.50 of its rise at
0.25 / 0.5 / 0.75. Those are the poems that read worst, so for the reader I expect a plateau up to about 0.5, then a
fall, and no hump in the middle.

## Predictions
r(α) = (y(α) − y(0)) / (y(1) − y(0)): 0 at silence, 1 at full echo. A straight line is r(α) = α.
A quarter-turn is one step of the dial (0 to 0.25 and so on). In a straight line each does 0.25 of the change.
- **P1, straight lines.** For all three of (a) distinct bigrams per poem, (b) % of 。 followed by `~` at 41 to 79
  characters, (c) 愛你 per poem: the average bend, mean of r(0.25), r(0.5), r(0.75) minus 0.5, is within ±0.10, and no
  quarter-turn does more than half of the whole change.
- **P2, the tail bends late.** Poems that never write another `~`: r(0.5) is at most 1/3, and its 95% interval ends
  below 0.5.
- **P3, the reader sees no sweet spot.** On sheet 1 the trend of the marks over the five settings is downwards with its
  95% interval below 0, and no sweet spot appears on either sheet.
My odds: P1 55%, P2 85%, P3 60%. Point guesses, no weight: r for distinct bigrams 0.20 / 0.44 / 0.71, closing
0.24 / 0.49 / 0.75, 愛你 0.25 / 0.50 / 0.75. Poems that read well at 0 / 0.25 / 0.5 / 0.75 / 1: 0.45 / 0.46 / 0.44 /
0.38 / 0.32.

**Break** = in one of P1's three measures a single quarter-turn does more than half of the change, and the 95% interval
of that share starts above 1/3.
**Sweet spot** = on a sheet, (i) the average mark of the three middle settings beats 0 and also beats 1, both 95%
intervals above 0, or (ii) one middle setting beats both ends, p < 0.05 after Holm over the three (p of a setting = the
larger of its two sign-flip p's). Two chances on two sheets, so if I say "none" the hump had a fair chance to show.

## Verdict rules (checked in this order)
1. REFUTED: there is a break, or a sweet spot on sheet 1, or none of P1 to P3 holds.
2. SUPPORTED: P1, P2 and P3 all hold.
3. PARTIALLY SUPPORTED: anything else.
"No difference found" is a valid result and will be said in those words.

Rule for option B, fixed now: a middle setting replaces "pointer off" for whole stanzas and poems only if a sweet spot
is found (then the best middle setting). Otherwise pointer off stays.

## Corpus for the counts
Seeds 380001..385000, 5000 poems at each of nine settings: the five above plus 0.125, 0.375, 0.625, 0.875. The
predictions use only the five. Intervals: resampling seeds, the same resample for every setting. Definitions as in D06
(distinct bigrams, 愛你), D05 (closing by stanza length) and D24 (never closing).

## Reading: singles instead of pairs
D24's blind failed because both versions of a poem stood side by side and one repeated more. Here nothing stands next
to its own twin.
- **Sheet 1, whole poems, one at a time.** 80 seeds (390001..390080) at five settings = 400 poems, plus 30 plants. Five
  blocks; each block has every seed once, a fifth of them at each setting, in random order. The sheet shows a number
  and the text (⏎ = line break). Identical texts are shown once.
  - Mark, D24's scale word for word: 2, reads well: nearly all lines are natural Chinese that a reader would accept in a
    simple modern or classical love poem, and they sit well together; a stray odd spot is forgiven. 1, almost: there is
    a poem in it, but odd collocations, fragments or lines that do not belong together keep interrupting. 0, broken:
    many lines do not parse or mean nothing, or the poem is stuck and goes nowhere.
  - D24's working rule: up to three odd lines is still a 2, four or more is a 1, about half the lines broken or a poem
    that is stuck is a 0.
  - D24's conventions: coming back to a line is no fault, being stuck on it is. `~`, line breaks and the number of
    stanzas are layout. The last, cut-off line is ignored. 愛你 counts neither way.
  - For every mark below 2 the main reason: `s` lines not natural, `r` stuck, `h` fine lines that do not belong together.
- **Sheet 2, single stanzas, one at a time** (D24 could be fooled less here). D24's unit: the last closed stanza of 10 to
  30 characters. Seeds from 391001 on, in order, until 100 have one at all five settings. Same block design, no plants.
  Mark as for D24's stanzas: 2 every line natural and nothing clashes, 1 one spot off, 0 a line that does not parse.
- **30 plants on sheet 1** from D24's matched pairs, 15 per arm, never two of one pair, not its example pair. I have not
  seen them. They check that I use D24's scale.
- Calibration before reading: 12 poems from D24's *heat* pairs with D24's marks, arms not shown.
- **Guess.** When all marks are locked, and not before, I write down for every item which setting I think it had
  (0 to 4 for 0 / 0.25 / 0.5 / 0.75 / 1).
- With 80 seeds sheet 1 can show a hump of about a quarter of a mark. A smaller one stays open, and I will give the upper
  limit instead of saying it is not there.

## Order of work
1. analyze.py writes the poems (cached in poems.json.gz) and the sheets, prints **gates only**, and stops. The key is
   never written or printed; it is recomputed from the seeds.
2. I read sheet 1 into ratings1.txt, sheet 2 into ratings2.txt, then write guess1.txt and guess2.txt.
3. Their sha256 go into this file. No entry changes after that. Then the script runs to the end.
The whole script is written before I read, and tried once on other seeds with random marks, output thrown away except
for the last line.

## Secondary (no verdict weight)
- S1. The nine-point curve: is there a step anywhere?
- S2. Why straight, or why not. Every page (written at one setting) is read at every setting (1000 seeds). Direct = what
  the dial does to the odds on that page. History = how the page itself differs, read in silence. I expect direct to bend
  early and history late, for repeated bigrams and for closing.
- S3. Past full strength: 1.5, 2 and 4 (1000 seeds). My guess: loops take over, distinct bigrams below 0.5 at 2.
- S4. Counting echo and stuckness apart. Refrain = a closed line of 3 or more characters that stands in two different
  stanzas. Loop = the same closed line three or more times in one stanza. Share of poems with a refrain, with a loop, and
  with a refrain but no loop. This is D24's lead taken literally ("keep her refrains and still let the stanzas close").
  My guess: refrains grow steadily, loops mostly above 0.5.
- S5. The scores multiplied by α instead (500 seeds).
- S6. How blind was I? Exact hits against the 0.20 of chance, rank correlation of guess and truth, and whether my marks
  follow my guess among items with the same true setting.
- S7. Agreement with D24's reader on the plants, and the two ends against D24's numbers.
- S8. D24's other measures at the five settings, including word cover (no reader needed).
- S9. My reasons by setting.
- S10. D24's lead that her own confidence tracks the choice between stanzas: on sheet 2, rank correlation of the mark with
  her average probability per character (stock model, stanza after `~`), within setting. I expect it above 0.
- The example in the brief is seed 390001 at 0, 0.5 and 1, whatever it looks like, each cut after its second `~` or 40
  characters.

## Gates (abort on failure)
- Both ends reproduce D06 (seeds 1..20 and 21..200), D05's closing table (seeds 1..500) and D24's 500 fresh poems
  (seeds 260001..260500).
- All 400 poems of sheet 1 and all stanza poems equal stock `generate()` with ln α added to the pointer's scores, a route
  that shares no model code with the generator.
- Weights hash the same before and after.

## Known limits, stated up front
- One reader, a language model, which also wrote these predictions and knows the lane's results. Singles hide the
  comparison, not the style: a poem full of loops will still look like a high setting. S6 measures that.
- One prompt, one temperature, 80 characters. Stanzas on sheet 2 are those that close at every setting, so that sheet is
  about reading, not closing.

Every number in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 12:10 EST, before the first real run. The smoke run (other seeds, random marks) reached its last line; I looked
  at the gates and that line only. test_stats.py feeds the verdict code made-up curves and sheets: a line, a step, a
  cubic, a fall and a hump are all called correctly (test-stats.txt). A small hump (+0.05 in the share that reads well) is
  missed every time, as the last line of "Reading" above expects.
- 2026-12-24 12:25 EST, all reading and guessing finished, **before unblinding**. So far the script has printed gates only
  (output-stage1.txt). 418 different texts on sheet 1 (430 minus 12 that two settings share), 399 stanzas on sheet 2.
  - sheet1.txt `5a6f8f11a69ab78b8c50cedefb3d3377ae96699838651a2310ea6cbb4d12d201`
  - sheet2.txt `057e53d6a29e26b3d4df19d62a1e3c014a0ecc9fa9ed09550acec9d1f4d8b7d2`
  - ratings1.txt `25acef281a057ce31a57470547a7c4619443b2d0ca74de9781db989ad16b7354`
  - ratings2.txt `a6ba1feeb2cf22c747afb0fc327342628b0e2e1bfa4da03c1b34f14b299704c8`
  - guess1.txt `9961daca06c064933e9bc9cc2047d73efc64dd9e2b108942841be098a944eddc`
  - guess2.txt `63420fd29b627e87768f91f36af2869a9ae2dd74e1226b93095142e09358eed8`
  - calibration.txt `7abb1aa8893c6057ec28f4eb533d4b9b355dc40544c5d71238659a662bc55971`
  - analyze.py `cb3b26e72b77afa887fc4ab79000a434909ab21dc95927704d28fc7647826bce`
  - dial.py `8ca4402af7c3a690cf31c5d28c48f69f88f5dc0e440c18031a21f77bcf75f8c5`
  - How it was read: 42 poems or 100 stanzas at a time, each batch's marks saved before the next was opened.
  - Counting odd lines on sheet 1: a clearly odd line is one, a slightly odd one is half. I wrote that down for myself only
    in the later blocks, so the scale may have drifted a little towards kinder. Every block holds every setting equally
    often, so a drift cannot favour one.
  - A poem that loops in its second half only got a 1, one that loops nearly from the start a 0.
  - **A leak I had not planned for.** Versions of a seed never share a block, but they share their opening, and I recognised
    many of them in later blocks. Now and then I looked back at the mark I had given the earlier version to stay
    consistent. That pulls the marks of one seed together: it can hide a difference between settings, not make one.
  - Guesses come from each text alone, not from lining up the versions of a seed, because that is what I could see while
    marking. I went by repeated phrases, stutters and runs of line breaks or spaces (high) and by many short, varied
    stanzas (low).
- 2026-12-24 12:36 EST, after unblinding. The script waited for the corpus and found my marks already in place, so its first printout
  (12:34) is the whole preregistered result. It is kept as output-first-unblinding.txt. The marks and guesses had been
  locked at 12:24. **The preregistered verdict is final: REFUTED, 0 of 3.** There is no break and no sweet spot, as I
  expected, but each prediction missed its own bar: closing at 41-79 bends early (+0.105 against a bar of 0.10), the
  never-closing poems do 0.415 of their rise by 0.5 (bar 1/3), and whole poems show no trend (-0.070 [-0.210, +0.070]).
  What follows is exploratory, was written before it was run, and changes no verdict.
  - **E1, is there a step for the reader between 0.25 and 0.5?** On sheet 2 the stanzas that read well go 58, 54, 39, 41, 38
    of 100. I had expected a plateau and a late fall, so this is a surprise found by looking, and with four neighbouring
    pairs to look at one of them will always look largest. Fresh test: sheet 3, stanzas from new seeds (392001 on, in
    order, until 120 have one at all three of 0, 0.25 and 0.5), three blocks, same unit, same scale, same generator checks,
    then a guess for each (0, 1 or 2). **The step counts as confirmed only if 0.25 minus 0.5 in mean mark has its 95%
    interval above 0 on this sheet alone.** A straight line through sheet 2 predicts +0.074 there, the step +0.30. My guess:
    +0.12, not confirmed. This time I know what I am looking for, so the guess matters more than before.
  - **E2, the same four neighbours on sheet 2**, sign-flip p, Holm over the four.
  - **E3, why closing bends early.** Print the share the pointer really takes at each setting on its own pages, over all steps
    and after a 。 at 41-79. My reading of S2: after such a 。 the pointer is near its full appetite from 0.5 on (0.558,
    0.571, 0.582), so there the page no longer makes up for the early bite. If so, the closing curve should follow that
    share. Also: P2's sum again with the closing rates as measured instead of a straight line.
  - **E4, S10 again without the easy explanation.** Short stanzas have fewer lines to go wrong. Rank correlation of mark and
    confidence with length held fixed (partial, within setting), and the same on sheet 3. Share that reads well in the surest
    third at each setting.
  - The example fixed in advance is useless: the first stanza of seed 390001 is 晚有一。 at every setting. The brief will say
    so and show instead, by a rule fixed now, the lowest seed on sheet 2 with five different stanzas, all five.
- 2026-12-24 12:41 EST, sheet 3 read and guessed, before unblinding it. 322 different stanzas from 120 seeds; the generator check passed on
  360 of 360 poems.
  - sheet3.txt `414aca7ca89d2b7deccfcb72200af3a397db32e9959320f0f6606fa80db3cf42`
  - ratings3.txt `355aa4e4c0c33b5970a4c672b165902fb24043aadca586eb48b814f6f0c83f96`
  - guess3.txt `456fb38e2633806e95f00985c38193a119918061b6299beafac710d1bb7b5b2d`
  - analyze.py `c0c23550c9ede72af1290e801b7e80fe823aeb7a4ceeddcfce1293d22edbb4d9`
- 2026-12-24 12:58 EST, after sheet 3. The step is not confirmed: +0.083 [-0.058, +0.225]. crosscheck.py first failed on a bug of its own (it
  took sheet 3's seeds for sheet 2's) and passes after the fix; no result changed. Three additions, written before they are
  run, no effect on the verdict:
  - **E5, the literal reading of "scale the logits".** I have already seen S5: distinct bigrams 0.8136 / 0.8090 / 0.8033 /
    0.7803 / 0.6853, so there most of the change sits in the last quarter-turn. "No threshold" then holds only for the dial
    as defined above, and the brief has to say so. Print the share done by each quarter-turn with intervals, apply P1's
    break rule to it, and check this generator against stock generate() on 12 seeds per setting (not done so far).
  - **E6, what do the stanzas she is sure of say?** If they are all 我愛你, choosing by confidence costs variety. Print the
    share with 愛你 and the number of different texts, surest third against the rest. My guess: 愛你 in 0.60 against 0.45.
  - The brief's table: the counts from above, rounded, so that the brief can be checked by searching output.txt.
- 2026-12-24 13:03 EST, output.txt is final. Nothing printed earlier changed (output-first-unblinding.txt and output-with-sheet3.txt are its
  first parts). E5: read literally, the dial does break, in the last quarter-turn (0.740 [0.701, 0.779] for distinct
  bigrams); the generator matches stock on 12 of 12 seeds at each setting. E6: the sure stanzas do say 愛你 more often, 0.448
  against 0.260 and 0.500 against 0.263, less often than I guessed. "Average probability" in S10 is the geometric mean, as in
  D24's code; crosscheck2.py first used the plain mean, which also picks good stanzas (107 of 165 and 87 of 120).
  - analyze.py `909c0790a6fb60ad51a5eb1812e302e19cbcf265b876c55758833171fe514d92`
