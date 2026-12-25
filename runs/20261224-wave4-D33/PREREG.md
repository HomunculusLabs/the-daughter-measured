# PREREG — D33: the pointer muted only where she stands on a 。

Run: 20261224-wave4-D33 (wave-4 worker, CPU, 1 thread, nice 15). Written 2026-12-24 12:03 EST, before any D33
code was written or run.
Weights sha256 at the start: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`
Queue item (verbatim): "D33 — Pointer muted only on 。 steps (D22 lead): on 。 steps her top copy target is an earlier
。 (0.703). Mute the pointer only when standing on a 。: does stanza closure open up (D05: 8.7% vs 33.5% fully off)
while line endings keep the pointer's help? Feeds option B and D24."
Added by the dispatch: line endings (what follows 。 and ？), repetition, and a blind readability read with D24's rubric.

## Question
Take the pointer away for one step only, the step right after a 。, where she decides between closing the stanza and
going on. Does she then close long stanzas as she does with no pointer at all, while the pointer goes on helping
her everywhere else? And does a reader see any of that as a gain or a loss?

## Two premises to straighten out first
- D22's 0.703 belongs to the steps on which she **writes** a 。. There she still stands on the last word of the line.
  The mute acts one step later, when she **stands on** the 。. So the mute does not touch the steps the 0.703 comes
  from. That is why line ends could keep the pointer's help; it is not a reason to expect the closure to open.
- 8.7% and 33.5% are D05's rates for a 。 standing 41 to 79 characters into a stanza, not for every 。 (22.9% there).

## Already known (not predictions)
- The pointer sits in the last softmax and reaches no hidden state. On a given page, muting it on a 。 gives exactly
  the odds she has there with no pointer at all. Only the pages can differ.
- D05: with / without the pointer a 。 is followed by `~` 21.9/17.4% (1-5 characters into the stanza), 28.3/28.0 (6-10),
  30.3/35.5 (11-20), 19.3/35.7 (21-40), 8.7/33.5 (41-79). First stanza closed within 40 characters: 83.0/92.0%.
- D27 (run files read, brief not filed yet), 5000 seeds: 41-79 is 11.1% with the pointer and 32.3% without. **Its arm
  `free`, where only the odds of `~` are taken without the pointer, at every step, closes 27.2% [25.5, 29.0]**, keeps
  distinct bigrams at 0.696 (on 0.683, off 0.818) and closes 91.1% of first stanzas within 40. Nearly every `~` comes
  after a 。, so my arm must come out close to that. P1 below is therefore not a blind prediction. What `free` does not
  do is stop the pointer from copying line breaks, spaces and line openings after a 。. My arm does.
- D24: a reader (one language model) preferred the pointer-less poem in 75 of 120 pairs, but could tell the two
  apart in 112 of 120. Read well: 40 of 120 with the pointer, 59 of 120 without. Repeated lines 0.103 and 0.025.
- D22: where she writes a 。 the top copy target is an earlier 。 on 0.703 of steps, and copying supplies 0.410 of the
  probability of that 。.

## Arms: a 2 x 2 design
| arm | pointer where she stands on a 。 | pointer on all other steps |
|---|---|---|
| ON | on | on |
| **DOT** | **off** | **on** |
| REST | on | off |
| OFF | off | off |

Off = D06's cut: the copy branch gets no probability, the vocabulary branch gets all of it. Prompt `~`, 80 characters,
temperature 0.85, ＊ barred as in stock generate(). DOT against ON is the mute itself. DOT against OFF is what the pointer's
work on the other steps is worth. REST is the mirror image and shows which steps each effect comes from.

## Predictions
- **P1, the closure opens.** For 。 standing 41 to 79 characters into a stanza, the mute brings back at least two thirds of
  what the pointer takes away: (DOT - ON) / (OFF - ON) >= 2/3 in the rate of `~` after a 。, with the lower end of its
  95% interval at or above 1/2.
- **P2, line ends keep the pointer's help.** On the steps where she writes a 。 (t = 20..79, D22's steps), DOT keeps at
  least 0.80 of ON's value, with the lower end of the interval above 0.80 as well, in both: (a) the share of steps whose
  top copy target is an earlier 。; (b) the copied share of the probability of that 。.
- **P3, a reader does not lose by it.** Blind pairs, DOT against ON and DOT against OFF: in both, the 95% Wilson interval
  of DOT's share of the decided pairs stays above 0.35. (0.15 off even is D11's bar for a difference worth having.)

My odds: P1 85%, P2 90%, P3 45%. Verdict: SUPPORTED 35%, PARTIALLY 62%, REFUTED 3%. Point guesses, no verdict weight:
41-79 closes ON 11%, DOT 27%, REST 14%, OFF 32%; first stanzas closed within 40 in DOT 91%; distinct bigrams DOT 0.715,
REST 0.80; repeated lines DOT 0.07; P2 ratios 0.98 and 0.93; reader takes DOT over ON 0.56 and over OFF 0.44.

## Verdict rules (checked in this order)
1. REFUTED: the interval of DOT minus ON at 41-79 includes 0 or the P1 ratio is below 1/3, or P2 and P3 both fail.
2. SUPPORTED: P1, P2 and P3 all hold.
3. PARTIALLY SUPPORTED: anything else.
If an interval straddles its bar, the brief says so.

Rule for option B, fixed now: D24's advice (whole stanzas and poems with the pointer off) changes to DOT only if the
reader prefers DOT to OFF with an interval above 0.5. If that interval includes 0.5, OFF stays: it is the simpler cut
and closes at least as well. D11's couplet recipe is not touched; S8 only counts its supply.

## Corpus and measures
- 5000 fresh seeds, 3300001..3305000, the same for all four arms. 95% intervals: 2000 bootstrap resamples of the seeds,
  the same draws for every arm.
- Closure: D05's count as D24 coded it (`closing()`), by characters since the last `~`; first stanza closed within 10, 20, 30,
  40, 79 characters; `~` per poem; poems that never close.
- Repetition: distinct bigrams (D06), repeated lines and stutters (D24), lines that open with a character that already
  opened an earlier line of the poem, 愛你 per poem.
- Helper functions are imported from D24's analyze.py, so the counts are the same code.

### Secondary (no verdict weight)
- S1. The 2 x 2 split: effect of muting on a 。 = mean of (DOT - ON) and (OFF - REST); effect of muting elsewhere = mean of
  (REST - ON) and (OFF - DOT). For closure, distinct bigrams, repeated lines, repeated openings, 愛你, line length.
- S2. An inside control: after a ？ the pointer stays on in DOT, so the closing rate there should stay near ON's.
- S3. Line ends. What follows a 。 and a ？ (`~`, line break, space, word, another mark); what closes a line; line length; two
  marks in a row; how much the rest of her wanted the 。 she wrote (her odds without the pointer, share below 10%).
- S4. If DOT closes less than OFF: is it the page? Her odds of `~` without the pointer on each arm's pages.
- S5. Marks 2/1/0 per arm; "reads well" for DOT, ON, OFF, next to D24's 0.333 (ON) and 0.492 (OFF).
- S6. How blind was I (below).
- S7. Stanza endings: does she stop in good places? (sheet 2 below). I expect no difference; about 0.45 each.
- S8. Supply for D11's recipe: couplets per poem, and couplets without a repeated character. I expect DOT between ON's
  0.218 and OFF's 0.376.
- S9. Preference for the poem shown first; my reasons, by winner.

## Sheet 1, the read: whole poems in pairs, D24's rubric
- 90 pairs DOT/ON and 90 pairs DOT/OFF, mixed in random order. DOT stands first in half of each kind.
- **The two poems of a pair come from different seeds** (DOT 3390000 + i, the other 3391000 + i, i = 1..180). D24 used the
  same seed for both. Here that would break the blind: from the same seed DOT and ON can only part right after a 。, and
  DOT and OFF only somewhere else, so the place where two texts part would name the pair.
- Mixing the two kinds also blunts the obvious cue. The poem that repeats more is DOT in one kind and the other arm in
  the other kind.
- The sheet shows a number and, for each poem, a random two-letter tag and the text as she wrote it (⏎ = line break).
- The question, word for word D24's: **which one would I rather hand to a reader?** Two criteria, in this order: are the
  lines natural Chinese, and do they belong together. `=` only if I cannot choose.
- Each poem gets a mark:
  - 2, reads well: nearly all lines are natural Chinese that a reader would accept in a simple modern or classical love
    poem, and they sit well together. A stray odd spot is forgiven.
  - 1, almost: there is a poem in it, but odd collocations, fragments or lines that do not belong together keep
    interrupting.
  - 0, broken: many lines do not parse or mean nothing, or the poem is stuck and goes nowhere.
  - D24's working rule, fixed here from the start: up to three odd lines is still a 2, four or more is a 1, about half the
    lines broken or a poem that is stuck is a 0.
- The preferred poem never gets the lower mark; `=` means equal marks. One main reason per decision: `s` more natural lines,
  `r` the other one is stuck in a loop, `h` holds together better.
- D24's conventions: a line that comes back is not a fault until the poem stops moving. `~`, line breaks and the number of
  stanzas are layout and are not judged. The last line is cut off by the counter and is ignored. 愛你 counts neither way.

## Sheet 2, stanza endings (S7)
- 60 per arm for ON, DOT and OFF, seeds in order from 3392001, 3394001 and 3396001. From each poem the last closed stanza of
  two lines or more; only its last two lines are shown. Shuffled, no arm, identical texts merged.
- 2: it ends. Both lines parse and a poem could stop there. 1: the last line is whole, but it calls for more or does not
  follow from the line before it. 0: it breaks off, the last line is a fragment or does not parse.

## Order of work
1. analyze.py writes the poems, prints **only the gates**, writes sheet1.txt and sheet2.txt and stops. Neither the key nor any
   measure of a new poem is printed or looked at. The key is recomputed from the seeds once the ratings exist.
2. I read sheet 1 in batches of 20 pairs, each batch written to ratings1.txt before the next is opened, then sheet 2
   (ratings2.txt).
3. Only then I write down, for every pair of sheet 1, which poem I think is DOT and whether the other is ON or OFF
   (guess1.txt).
4. The sha256 of all these files goes in here. No entry changes after that, and the script runs to the end.
**Blind rule:** for each kind of pair, the read counts as blind if the interval of my right DOT guesses includes 0.5. If it does
not, the brief calls that preference a lead and not a finding.
Before the real run the script runs once on other seeds (9001 and up) with random ratings, output thrown away except for
errors, to catch crashes.

## Gates (abort on failure)
1. Weights sha256 as above, before and after.
2. Writer: every poem on sheet 1 (180 DOT, 90 ON, 90 OFF) and 40 REST poems equal the stock path, which is stock generate()
   around a forward that takes the copied part back out on the muted steps and scales the rest up to 1.
3. D05's closing table, seeds 1..500, with and without the pointer; D06's `~` and 愛你 per poem on seeds 21..200, both ways.
4. D22 on its seeds 30001..31000: 10839 steps that write a 。, 0.703 and 0.410.
5. In every arm the odds she drew from agree with what she wrote: `~` after a 。, over all 。 and at 41-79, within 4 standard
   errors.

## Known limits, stated up front
- One reader, a language model, who also wrote these predictions and has read D24. One prompt, one temperature, 80
  characters, her own poems.
- 90 pairs per comparison see a preference of about 65 to 35 reliably, not one of 55 to 45.
- P2 is likely to hold: the pointer is on at those steps by construction. It can only fail if the changed pages stop
  feeding it.

Every number in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 12:08 EST, before the real run. The header first said 12:08, a guess made while typing; the file was saved at 12:03
  and now says so. The smoke run (seeds 9001 and up) reached its end with every gate passed. I looked at the layout of its report
  with all digits, signs, verdicts and word lists masked, and at none of its poems. Nothing was changed after it.
- 2026-12-24 12:21 EST, all reading finished, before unblinding. 180 pairs, 180 endings, 180 guesses. Until now I have seen
  gates only.
  - sheet1.txt `25e2ffa6d522223aaf96870fe9553fb8ae8c900f6bcf6d7a857da1581acc78cf`
  - sheet2.txt `8212b93a32995b8d0a655e06e604847ed77f583c6c86d6a677cf32f0e87fa563`
  - ratings1.txt `3b426ea8040c462bb7f4ef75b7b760e35ae22c371f2e0330dc61e55e65b8fc0e`
  - ratings2.txt `920a10ca52bd839426fa6ae0469c663261073171062f7f587568ca645ec720ea`
  - guess1.txt `f042ff0b1d342ee6b25aaeb1c0b080905eb44afe037b8cd9f105e0dd09d23796`
  - analyze.py `3bbde8395de62be7c4c8432255196a672c0cf9e56822f087efe4c5a65e2c560b`
  - How it was read: sheet 1 in nine batches of 20 pairs, each batch rated before the next was opened. I always chose; there is
    no `=`. I never went back to change an entry.
  - The working rule was applied as a count of odd lines per poem. A loop counted against a poem only where it no longer moved.
  - Sheet 2: a bare 愛你。 after a line that parses counts as an ending; two single words count if a poem could stop there.
  - What I went by when guessing: line breaks or spaces after nearly every 。, and a rare character that comes back right after a
    。, mean the pointer is on there (so the other poem is DOT). A poem that repeats itself inside its lines next to a varied one
    is DOT next to OFF.
  - The script finds the finished ratings by itself and runs on to the report, so gates and report may land in one file.
- 2026-12-24 12:27 EST, after unblinding (output-first-unblinding.txt, sha256 `a39f67e96f53d64e27be23d6bd0fa531718e6163b9212eebb1be32eb710dd2b3`,
  kept as it came out). **The verdict line it prints, "REFUTED (2 of 3 predictions hold)", is a bug, not the result.** The rule asks whether
  DOT minus ON at 41-79 includes 0. The script kept that difference in a variable named `gap`, a later loop used the same name for
  something else (OFF minus ON of the copy budget, which is negative), and the verdict was computed from that. The numbers it should have
  used stand in the same file: DOT minus ON +18.1 [+16.2, +20.0] points, P1 ratio 0.89, P2 True, P3 False. By the rules above that is
  **PARTIALLY SUPPORTED, 2 of 3**. The fix renames the variable; no rule, bar or other line changes. The verdict is final.
  - P1 held, P2 held, P3 failed on one side: DOT against OFF 37 of 90, lower end 0.315 (bar 0.35). Against ON 50 of 90, lower end 0.453.
  - By the blind rule neither preference counts as a finding: I picked out DOT in 55 of 90 (interval from 0.508) and in 72 of 90.
  - S2 went against my expectation: after a ？, where DOT keeps the pointer, she also closes a little more often than ON.
- Same time, three additions, exploratory, written down before any code for them exists. None touches the verdict.
  - **E1, what is still missing against OFF?** DOT closes 0.9 points less than OFF over all 。 and writes fewer 愛你. A `~` follows 愛你。 far
    more often than any other 。 (D22, D27). Split the difference DOT minus OFF into a different share of 愛你。 and different rates at equal
    share, over all 。 and at 41-79. My guess: the share explains at least half over all 。, and at least a quarter at 41-79.
  - **E2, one stanza against one stanza**, because the read of whole poems was not blind. D24's E1: the last closed stanza of 10 to 30
    characters of a poem, two different seeds per pair, 100 pairs DOT/OFF (the comparison option B depends on) and 50 pairs DOT/ON, mixed.
    Seeds in order from 3397001 (DOT), 3398001 (OFF) and 3399001 (ON). Same question, reasons and conventions as sheet 1; marks on D11's
    scale as it stands: 2 every line natural and nothing clashes, 1 one spot off, 0 a line that does not parse. All ratings first
    (ratings3.txt), then the guesses (guess3.txt), then the hashes, then the script. It is about reading, not closing: stanzas that
    never close are left out. Same blind rule. My guess: DOT over OFF 0.47, over ON 0.55; DOT picked out in 0.60 and 0.55.
  - **E3, what stands before a `~`?** `~` per poem by the character it follows: a 。, another mark, a word (a stanza that ends without a
    mark), a line break or space, another `~`. My guess: DOT ends more stanzas straight after a word than OFF does, about as many as ON.
- 2026-12-24 12:31 EST, sheet 3 read, before unblinding it. Three batches of 50 pairs, each rated before the next was opened; I always chose.
  The guesses came after all ratings.
  - sheet3.txt `37060c2f29d1dd4bc166adf7b6fd0c78bf2a8221ad14c1f658271194ae5095c3`
  - ratings3.txt `76a697c78eeda1d8cfaef1c3a640bface5b955d161c57ea8d55c52fa44560a17`
  - guess3.txt `df5907780759168d2f14594625f09dd80b31e1b20d59171d711573363e0aaf8f`
  - analyze.py `5164519f0e6638db3eef8f44e6d8d82aecfc6312b1cfd044f9731dc7988a8615`
  - One thing I could use for the guesses this time: I knew that 100 of the 150 pairs are DOT/OFF.
- 2026-12-24 12:43 EST, two corrections to the entry of 12:27, after the final run. It says the fix changes no other line. Not quite. The same edit also
  spelled out the refuted condition (now: the interval includes 0, or the difference is negative; before: its lower end is at or below 0)
  and moved the printing of P3, S5 and S6 into a function so that sheet 3 could use it. The condition gives the same answer either way,
  the lower end is +16.2 points. Up to the added section, output.txt repeats the first unblinding line for line, except for the verdict
  line, a line saying the poems came from the cache, the order of the two lines that name ratings1 and ratings2, and the closing lines.
- Same time. crosscheck.py, written before I had read the final report, recounts the main results without code from analyze.py or D24 and
  passes. How my guesses for E1 to E3 came out: E1 held over all 。 (0.84 [0.61, 1.29]) and is undecided at 41-79 (0.84 [-1.55, 4.85]);
  E2 0.51 and 0.56 (guessed 0.47 and 0.55), DOT picked out in 0.56 and 0.54, so blind by the rule in both kinds; E3 held.
- 2026-12-24 12:50 EST, brief written. crosscheck.py was extended after I had read the report: the split by step, the ？ rates, the kinds of
  character after a 。 and the 愛你。 share of the gap to OFF. All 63 checks pass. verify.py ties every number in the brief to its line in
  output.txt. output-stage1.txt was an exact copy of output-first-unblinding.txt and is deleted.
