# PREREG — D28: rhyme-feature ablation

Run: 20261224-wave4-D28 (wave-4 worker). Written 2026-12-24 11:22 EST, before analyze.py existed and
before anything was generated or scored without the sound rows.
Queue item (verbatim): "D28 — Rhyme-feature ablation (Astra, 2026-12-24): zero descriptor rows 96-127
only (fresh instance, weights file untouched); measure loss delta on held-out poems (vs D15's +1.012
for all descriptors), then generation over ≥40 poems: unigram KL vs baseline, stanza rate/length,
distinct bigrams, entropy, line-final char distribution — does removing rhyme change anything but
rhyme?"

## Question
She was given a pronunciation sheet (descriptor rows 96-127) and does not rhyme. Does the sheet do
other work? If I take it away, does she choose different characters, break her stanzas elsewhere, or
vary her language more or less? And if so, is that about sound, or does any piece of the table of
the same size do it?

## Known before this run (disclosed, not predictions)
- D15, her own 40 poems (seeds 1..40): intact loss 2.384 nats per character; without rows 96-127
  +0.039; without random tag rows of the same total size +0.038 on average (middle 90% +0.014 to
  +0.080); without all 128 rows +1.012; without her own learned vectors +0.485. So the size of the
  loss is known and so is that it is ordinary. **How she writes without the sheet is not known.**
- D15's guess about the sheet's use: "it helps her tell characters apart". Not tested so far.
- "Rhyme rows" is loose. Rows 96-114 hold the rhymes, 115-122 the start of the syllable and i/ü/u,
  123-125 the tone, 126 marks toneless particles, 127 marks the signs (~ 。 ， …).
- Every row averages 0 over the characters. Zeroing a row therefore means giving every character
  the average value, not an odd one.
- Feasibility probe (probe.py, intact model, output thrown away): a batched generator equals stock on
  4 poems and takes 8 to 12 ms per poem. From the table alone: 99 of 384 characters share their exact
  tags with another one (嗎 呢, 這 那, 走 行 …), so only the sheet and her own vectors separate them.
- "Held-out" here means poems she wrote with seeds no brief has used. Her training text is not public.
  On her own poems the loss says how far her predictions move, not whether she gets worse at poetry.

## Conditions
Prompt `~`, 80 characters, temperature 0.85, seeds 2810001..2814000 (4,000), the same in every
condition. Each condition is a fresh `Daughter` built from a cloned W dict.
- INTACT: stock weights.
- NO SHEET: `W["descriptors"][96:128, :] = 0`, nothing else.
- Controls, first 1,000 of the seeds, intact sheet, a piece of the tag part (rows 0-95) removed that
  has the same total squared size as the sheet:
  - ROWS: 40 random draws of whole tag rows (D15's rule: take rows in random order, stop where the
    total is closest).
  - SHAVE: 40 random draws of directions in tag space, the last one removed in part so that the size
    matches exactly. This takes a little from every character, as removing the sheet does.

## Six measures and their bars
Change = NO SHEET minus INTACT. Each bar is a tenth of something, on purpose low: a hidden job should
not be missed, and a null should mean something.

| | measure | bar |
|---|---|---|
| 1 | which characters she writes: KL(INTACT, NO SHEET) of the pooled character counts, above chance | 0.005 nats, a typical character 10% more or less common |
| 2 | `~` written per poem | 10% of INTACT |
| 3 | length of complete stanzas (D01's definition), mean over stanzas | 10% of INTACT |
| 4 | distinct bigrams per poem (D06's definition) | 0.014, a tenth of what cutting the pointer does |
| 5 | entropy of the next character, bits, mean over steps (D06's definition) | 0.035, a tenth of what cutting the pointer does |
| 6 | which characters end her lines (D15's rule for lines): KL as in 1 | 0.005 nats |

- Intervals are 99%, because there are six measures: 10,000 bootstrap resamples of seeds, a seed's two
  poems kept together.
- KL of two finite samples is never 0. Chance = mean KL after swapping the two conditions at random
  within seeds (10,000 times). "Above chance" is computed without that bias (sum over pairs of
  different seeds, half of delta²/share), and must agree with KL minus chance. 0.5 is added to every
  count for the plain KL.
- **Real:** measures 2-5, interval excludes 0; measures 1 and 6, KL above 99% of the swaps.
- **Big enough:** the estimate reaches the bar. **Excluded:** the whole interval stays inside the bar.
- **More than any piece:** divide each measure by its root mean square over the 41 conditions (the
  sheet and 40 controls, first 1,000 seeds each; KL enters as a square root), take each condition's
  largest value, and count how many of the 41 reach the sheet's. At most 2 of 41 (p ≤ 0.05), in both
  kinds of control.

## Verdict on "the sheet does hidden work" (first rule that applies)
- BLOCKED: the model does not load or a gate fails.
- SUPPORTED: at least one measure is real and big enough, and the sheet does more than any piece.
- PARTIALLY SUPPORTED: at least one measure is real and big enough, but a random piece of the same size
  does as much. Then the sheet works, but not as sound.
- REFUTED: no measure is real and big enough, and all six are excluded. Nothing changes but the loss.
- NO STRUCTURE: no measure is real and big enough, but at least one is not excluded either.

My odds: PARTIALLY 55%, REFUTED 25%, SUPPORTED 10%, NO STRUCTURE 10%. I expect measure 1 to pass its
bar, 2 to 5 to stay inside theirs, and the sheet to sit in the middle of the controls.

## Rhyme itself (own outcome, does not move the verdict)
Share of neighbouring line-ends that rhyme (D15's rule: same stanza, 18 rhyme classes, same character
left out, each pair of characters once per poem) minus the share expected when the same line-ends are
paired at random. Similarity is always read from the original sheet. "Rhyme changes" if the 95%
interval of the change (2,000 paired resamples) excludes 0. My guess: it does not. What little excess
D15 saw came mostly from particles.

## Loss
Mean loss per character on the first 1,000 INTACT poems, 95% intervals over poems: NO SHEET, all 128
rows, her own vectors. Also: the same on 1,000 poems written by NO SHEET (does she only become
different, or does the intact model read those better too?), and the shift of the next-character odds
in D06's unit (KL in bits per character on its 20 poems: L1H1 0.033, L1H0 0.081, pointer 0.361).

## Secondary (reported, no effect on the verdict)
- S1 which rows: loss without 96-114, 115-122, 123-125, 126, 127, each alone.
- S2 reading or writing: sheet removed on the input side only, on the output side only.
- S3 where a change comes from: the six measures again with only the rhymes (96-114) gone and with only
  the rest (115-127) gone, 4,000 seeds each.
- S4 D15's guess. Twins = Chinese characters that share all tags with another one of a different sound.
  The guess holds if the loss per occurrence rises at least twice as much for twins as for the other
  Chinese characters, and at most 5% of 2,000 shuffles of the twin label within five frequency groups
  do as well. Also the share of all extra loss that is confusion within a twin set.
- S5 toward or away from her training text: share of her text to exchange to match the training counts
  (D19's measure, ＊ left out).
- S6 more on rhythm and variety: characters per line, share of neighbouring lines of equal length,
  different characters per poem, copy budget, neighbouring lines ending on the same character.
- S7 yardstick: the intact model at temperature 0.90 on the same seeds.
- S8 the characters that move most, among those INTACT uses at least 200 times.
- Top 10 line-ends in both conditions; share of poems that come out identical; three pairs in full.

## Gates (abort on failure)
1. Weights sha256 as recorded, before and after.
2. Before the mutation: my generator on an unedited clone equals stock `generate()` for seeds 1-3, and
   D15's 2,000 stock poems (seeds 1..2000).
3. Receipt: against a fresh load from disk, the mutated dict differs in `descriptors` rows 96-127 only.
4. After it: on the mutated instance my generator equals the stock `generate()` method for seeds 1-3 and
   for 20 of the main seeds, and the same seed gives the same poem twice.
5. Earlier numbers come out again: D15's losses (2.384, +0.039, +1.012, +0.485), D06's 0.693 and 4.295,
   D01's 93 markers and 13.3, D15's rhyme shares (0.0616 of 3168 pairs) and 757 of 4291.

## Method
CPU, float64, one thread, one process, nice 15, no installs, weights read-only. analyze.py writes
output.txt; poems are cached in the run folder and re-checked when read. Smoke test on seeds from 9001
with the output thrown away, only to catch crashes. crosscheck.py repeats the headline numbers with
separate code. Every number in the brief is printed in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 11:27 EST, first start: gate 5 stopped the run before the main poems were written or scored.
  I had set D15's shuffled rhyme share (0.0583, an average over random shuffles) as the target for my
  exact value (0.0582). The gate now compares the exact number D15 prints, share minus expected share
  (+0.0033). Nothing else changed.
- 2026-12-24 11:59 EST, after the first complete run (11:27 to 11:56, no crash, verdict printed: PARTIALLY
  SUPPORTED). It took 29 minutes instead of about 15 because the box was busy. The preregistered code, rules
  and verdict stay as they are; that output is kept as `output-first-run.txt`. Added as `extra.py`, printed
  under EXPLORATORY, no effect on the verdict:
  - E1, prompted by the list under S8: five of the ten characters that gain most (個 歌 說 昨 樂) sit on the
    same rhyme row, 97. Do characters that rhyme move together in general? Shift of a character = ln of its
    average chance without the sheet over its average chance with it, both models reading the same 1,000
    intact poems. Share of the shift's variance explained by the rhyme row, against 2,000 shuffles of the
    labels; the same for first consonant and tone, and for the first 10 ROWS controls, where rhyme should
    explain nothing. My guess: it does here and not there. Part of this is built in, because on the output
    side characters with the same sound get the same push. What is not built in is that the pushes add up to
    anything over many contexts.
  - E2: the same in the poems themselves: how much of her text each rhyme row's characters take up, with no
    sheet, with only the rhymes gone and with only the rest gone.
  - E3: `~`, signs and entropy on the same text, for the sheet and for each block of rows: which rows make her
    break stanzas, and how much of the entropy change is there before she writes anything different.
  - E4: S4 failed its test, but it only looked at exact twins. Graded version: does a character's extra loss
    go with how close its nearest neighbour in the tag rows is? (at least 20 occurrences, 2,000 shuffles)
- 2026-12-24 12:03 EST, after the first run of extra.py. E1 as guessed for characters counted equally, but
  my reason for it was wrong: row 97 as a whole does not gain. Added E5, which only counts, in the cached
  controls, how many random pieces pass each bar. Then one full run of analyze.py from the cached poems,
  for a single output.txt; the preregistered part must come out as in output-first-run.txt.
- 2026-12-24 12:05 EST: added E6 before that run reached the exploratory part. The loss on her own poems cannot
  tell worse from different, and the plan above has no other text. D18 found one: 28 passages by the agents,
  quoted in OpenAI's report (its blog_texts.tsv, 682 characters). E6 scores them by D18's rules. The text is
  short, so I expect a wide interval. My guess: +0.03, not clear of 0.
- 2026-12-24 12:16 EST, closing entry. The full run from the cached poems printed every preregistered line exactly
  as the first run did (only the run time differs). E6 as guessed in size, but its interval is just clear of 0.
  crosscheck.py: 26 of 26 pass; its first pass flagged the tenth line-end without the sheet, a tie between 歌 and
  字, and its rule now allows ties. All runs together took about 43 minutes on a busy box, a little over the 40
  I was given.
- Path note: the dispatch writes the profile folder as "mapl e"; no such folder exists. The lane
  lives in lab-profile/, and that is what this run uses.
