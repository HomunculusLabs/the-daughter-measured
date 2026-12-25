# PREREG — D37: what carries 月?

Run 20261224-wave4-D37 (foreground wave 4, CPU, 1 thread, nice 15). Written 2026-12-24 11:58 EST,
before any D37 code existed and before any number of this run was computed. Looked at so far: the lane's
files, D18's run, the tags of a few characters in D15's `sheet.tsv`, the tensor shapes.

Queue item (verbatim): "D37 — What carries 月 (D18 lead 3): no layer-1 neuron owns 月 (n125 is rank 39; the
12.3 push is outside natural range, max 3.34). Decompose 月's next-char support into layer 0, the descriptor
table, and the copy pointer on her poems — where does the moon actually live?"
The card adds: moon-prone positions are those after 夜, 我是, 年, 歲; an ablation cascade (zero layer-1 MLP;
zero layer-0 MLP; strip descriptor projection; mute pointer, each alone); existing text and free writing;
preregister the ranking.

## Question
After some characters she is likely to write 月. Which part of her puts it there: the descriptor table as she
reads it, the layer-0 MLP, the layer-1 MLP, or the pointer?

## Known before this run (so not predictions)
- D18: averaged over her poems the chance of 月 is 1.41%. No layer-1 neuron moves that by more than 3.52% of
  its value; 76 of the 128 hold 月 back, 52 help. The best helper, n41, is strongest after 年 and 歲, where
  silencing it takes 月 from 20.47% to 18.16%. After `~我是` the chance is 1.13%.
- D18, counted on D15's saved poems: 歲 is followed by 月 28.0% of the time, 年 1.5%, any other character 1.35%.
  What stands right before her 月: `~` 23.9%, 。 14.7%, 歲 13.3%, line break 5.6%.
- **So the card's list is not all moon-prone.** 歲 is, 年 and 我是 are not, 夜 I have only seen in three single
  examples (12% to 15%, one of them after 夜 itself). I keep the card's four for the verdict and print each
  one alone. The pooled number will be mostly 歲.
- D15/D18, loss on her own poems: without the table on the input side +0.80 nats, without her learned input
  vectors +0.24. D06: without the pointer 愛 and 你-after-愛 go up, not down.
- D15's sheet: 月 has eleven tags (15 17 20 38 39 48 59 83 90 92 94). 歲 has four (15 17 59 90) and 月 has all of
  them. 年 has six and shares five with 月. 夜 shares four of six, 我 one of five, 是 one of four.

## Terms
- **Chance of 月**: her probability for 月 as the next character, temperature 1, copying included (D18).
- **After X**: she has just read X. "The four": after 夜, 年, 歲 or 我是, pooled over positions.
- **Existing text**: poems she wrote intact, held fixed while a part is removed.
- **Loss of a part**: 1 - (average chance of 月 without it / average chance with everything). Negative means
  月 gets likelier without it.

## The four parts, each removed alone, at every position
| part | what is done |
|---|---|
| table | `input.meaning @ descriptors` left out of her input vectors; `input.word` stays, the output side stays |
| layer-0 MLP | writes nothing |
| layer-1 MLP | writes nothing |
| pointer | muted: scores to -inf, the vocabulary part scaled up to 1 (D06's cut) |

## The ranking I expect, by loss at the four
**1. table (about 75%), 2. layer-0 MLP (about 45%), 3. layer-1 MLP (about 15%), 4. pointer (about 0%).**
Why: without the table she hardly knows which character she has read, and 歲 and 月 share all of 歲's tags. The
first MLP feeds everything after it. Layer 1 has n41 but as many brakes as helpers. The pointer gives and
takes: muting it also hands its share back to the vocabulary, which already wants 月 after 歲.

## Tests
Corpus: 4,000 fresh poems (`~`, 80 characters, temperature 0.85), seeds 3700001..3704000, used by no earlier
brief. Positions are the 80 characters she reads, `~` included. Intervals: 2,000 bootstrap resamples of poems,
seed 20261224, the same resamples for every condition.
- **P1, first place.** At the four, on existing text, the table's loss is larger than each of the other three
  losses, and the 95% interval of each difference is above 0.
- **P2, full order.** The four losses come in exactly the order above (point estimates). I report how often the
  resamples give the same order.
- **P3, size.** Without the table 月 loses at least half of its chance at the four.
- **P4, free writing.** She writes the same 4,000 seeds with each part removed. Measure: how often 月 follows
  the four, each of the four weighted as in the intact poems (so writing fewer 歲 does not count). Of the four
  parts the table brings the largest fall, and its interval against intact is below 0. A context seen fewer
  than 20 times in some condition is left out for all.

## Verdict (first rule that applies)
- BLOCKED: a gate fails.
- REFUTED: P1 fails. The table is not where 月 comes from.
- SUPPORTED: P1 to P4 all hold.
- PARTIALLY SUPPORTED: P1 holds and at least one of the others does not.
My odds: P1 75%, P2 35%, P3 70%, P4 65%. SUPPORTED 25%, PARTIALLY 50%, REFUTED 25%.

## Planned, no weight in the verdict
- **S1. Place by place.** The same losses after 歲, 夜, 年, 我是 alone, after `~` (where D18 found most of her 月), after
  other marks, and over all positions; which characters come first by chance of 月; how much of all her 月
  each place holds. Guess: table first after 歲 and 夜; nothing much to lose after 年 and 我是.
- **S2. Together.** All 16 on/off combinations of the four parts and the Shapley value of each (its average
  effect over every order of removal; these add up). Guess: same order.
- **S3. Average instead of nothing.** The two MLPs replaced by their mean output, the table part by its average
  over her training text (D18's version). Zeroing also removes a part's constant share. Guess: table still first.
- **S4. The rest of her.** Attention of each layer, each whole layer, the learned input vectors; and on the
  output side, for 月 alone: its table row made average, its learned output vector made average, its training
  count (735) set to the average character's (149). How much of the chance is copied. Guess: learned input
  vectors cost less than the table.
- **S5. The character just read, or the text before it?** The table left out for one of the two only. Guess:
  after 歲 it is 歲 itself.
- **S6. 歲 against 年.** The table can hardly tell them apart, she can (28.0% against 1.5%). At places after 歲 and
  after 年, swap the halves of the current input vector: table part from the one, learned part from the other.
  Guess: the learned half decides at least two thirds of the gap in log-odds (averaged over both orders).
- **S7. Is 月 special?** For every other Chinese character, take its best context (a character she reads at least
  200 times, after which it has an average chance of 10% or more) and compute the same losses. Guess: 月 after
  歲 is ordinary, its table loss between the 10% and 90% points of the others.
- **S8. Who pushes directly?** 月's score against the average character's, split over input vector, heads and
  MLPs, at the last normalisation. Guess: after 歲 the input vector itself pushes most.
- **S9. Which tags?** On 歲 as she reads it, and on 月 as she writes it: unmark one tag at a time. Guess: row 17
  (names of time) matters most after 歲, row 83 (words that open a line) after `~`.

## Gates
1. Weights sha256 7a1e5c2a...ba90 at start and end.
2. My reader with nothing removed equals stock `forward` on 200 poems (log-probability gap below 1e-9).
3. Each removal equals stock `forward` on an in-memory copy of the weights edited to the same effect (pointer:
   stock with the copied part taken out and rescaled), below 1e-9.
4. My batched writer gives the same text as stock `generate()` for 5 seeds per condition, 20 when intact.
5. Anchors: D18's 1.4069% on seeds 180001..181000; D18's +0.802 (table) and +0.239 (learned) on seeds 1..40;
   D06's chance of 愛 on seeds 1..200, 2.61% with the pointer and 2.97% without.

`crosscheck.py` repeats the main numbers through stock `forward`, sharing no code with `analyze.py`. A smoke
test on seeds 9001..9060 only catches crashes; its output is thrown away. Compute budget about 40 minutes.

## What each answer would change
- Table first: 月 was mostly handed to her. The moon is in the sheet the agents wrote.
- An MLP first: it was learned, and the next step is to look for it among D21's layer-0 neurons.
- Pointer first: 月 is mostly an echo, and D18's average hides that.

## Known limits, stated up front
- Removing a part puts her in states she never reaches by herself. S3 softens that, it does not cure it.
- Without the table she is worse at every character. Only S7 can say whether the moon leans on it more.
- Losses of parts removed one at a time do not add up. S2 does.
- One prompt, one temperature, her own poems.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 12:01 EST, smoke test on seeds 9001..9060: runs to the end in 40 s, gates pass (the anchors are only
  complete in the full run). I looked at the layout with all digits, signs, orders, True/False and the verdict
  masked, and read the unmasked gate lines. Nothing was changed after it. The full run starts now.
- 2026-12-24 12:21 EST, after the full run (1081 s, all gates passed, verdict PARTIALLY SUPPORTED: P1, P3, P4 hold, P2 fails).
  The verdict is final. My guesses against the result: the table 75% guessed, 67.7% found; layer-0 MLP 45% against
  -2.1%; layer-1 MLP 15% against +5.7%; pointer 0% against -10.6%. S1: wrong about 年, where the little chance there
  is also hangs on the table. S6: the learned half decides 65% (after 歲) and 71% (after 年), so one of the two misses
  my two thirds. S9: right for 歲 as read (row 17), wrong for 月 as written (row 15 leads after 歲, and row 83 does
  little after `~`). S2 to S5, S7 and S8 as guessed.
- Same time: four EXPLORATORY questions, in `extra.py`, appended to output.txt. Guesses written before running it:
  - E1. S1 shows that 冬 is a stronger place for 月 than 歲, and 明 is third. Same losses at her twelve strongest places
    and at the marks. Guess: the table is first after 冬 and 明 too.
  - E2. With only the table she keeps all of the chance (S2), and after 歲 the input vector pushes most (S8). What is
    left with no layers and no pointer at all, only input vector, output vector and count? Guess: after 歲 at least half
    of her own chance; over all characters read at least 100 times a rank correlation of at least 0.6 with hers.
  - E3. That direct push, split into given and learned on both sides. Guess: table to table is the largest of the four.
  - E4. Without layer-0 attention 月 gets likelier after 歲 (-66.0% loss). Guess: it is the doubling 歲歲. The chance of 月 is
    low after a second 歲 or after 年歲 and high after other characters, and attention is what tells them apart.
- 2026-12-24 12:33 EST, after `extra.py` ran once (E1 to E4; `crosscheck_extra.py` agrees with it). E1 right for 冬 (+88.4%), barely
  for 明 (+5.8%: there the learned half does the work). E2 right, and by more than I guessed: with no layers 歲 calls 月 at
  42.16%, her own chance is 22.76%. E3 and E4 right.
- E2 raises a problem for the main result. With no layers, 歲's learned half alone still gives 31.43%, yet in the whole
  network taking the table away leaves about 7% after 歲. So part of the table's loss may be the layers going astray
  when they no longer recognise the character, and not support the table gave to 月. **E5** separates the two: the table half
  left out only on its straight way to the output (the layers still read it), or only in what the layers read (it
  still goes straight to the output). The same for the learned half. Guess, before running: after 歲 the straight way costs
  about 50%, the way through the layers about 35%. Added to `extra.py`, which is run again as a whole.
- 2026-12-24 12:43 EST, after the second run of `extra.py` (E1 to E4 came back the same). E5: both ways count about the same
  after the four (31.4% straight, 33.0% through the layers) and after 歲 (30.9% and 36.0%). My guess had the straight
  way ahead (50% against 35%), so it was wrong. After `~` nearly everything goes through the layers (2.0% against 41.0%).
- What is in the files: output.txt is analyze.py, then extra.py, then closing.py (guesses beside results, two marks
  looked up, weights again). crosscheck.txt is crosscheck.py, then crosscheck_extra.py; every number they repeat
  agrees. verify.py checks the brief against both, and caught 11 of 11 errors planted in a copy.
  progress.log has no exit code (a shell quirk); the run printed its last line. Compute: about 32 minutes on 1
  thread, on a machine at load 40 to 97.
- 2026-12-24 12:43 EST, correction to the 12:21 entry: S2 is not "as guessed". The Shapley values put the table first, but the two
  MLPs the other way round from my order (layer-1 +0.17 points, layer-0 +0.05).
- 2026-12-24 12:44 EST: the brief's place table lacked 夜 and 我是, which the queue names. Their two missing columns (learned half,
  layer-0 attention) come from `extra.py --places`, appended to output.txt before the closing block. No new
  question; a full run of extra.py prints them inside E1.
  verify.py was extended to those rows and caught 12 of 12 errors planted in a copy.
