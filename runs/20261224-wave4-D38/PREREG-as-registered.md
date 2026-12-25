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
