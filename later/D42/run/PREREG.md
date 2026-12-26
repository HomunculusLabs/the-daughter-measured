# PREREG — D42: does she have rhetoric?

Run 20261224-wave5-D42 (wave 5 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 18:05 EST, before any D42
code was written or run and before any poem of this run was generated.
Queue item (verbatim): "D42 — Does she have rhetoric? (the lead agent, from D22/D25): poetic-devices census over ≥2,000 poems —
stanza-initial anaphora vs shuffled null, line-length parallelism within stanzas, question-ending lines (嗎/呢/誰) and
whether answers follow, refrain words (which chars open stanzas most)."

## Question
Four devices: neighbouring stanzas that open alike (anaphora), neighbouring lines of the same length (parallelism),
questions that get an answer, words that keep opening stanzas (refrain words). For each one, two things:
1. Is it there at all, compared with the same poems shuffled?
2. Is it a figure, or just her habit of repeating what is on the page? A shuffled null cannot tell these apart. She
   copies (26% of her probability goes to the pointer, D01), so nearly any two neighbouring pieces of her text will
   resemble each other more than pieces of two different poems. Each device therefore also gets an **echo control**: a
   comparison that has the same echo but not the figure.

## Corpus
Prompt `~`, 80 characters, temperature 0.85 (D01's settings). Seeds 4200001, 4200002, ...; no earlier run used them.
Batched generator after D08's fast_poems(), checked against stock generate(). Two sets on the same seeds: ON, the
stock model, which decides everything below; OFF, the pointer cut as in D06, used only for "where does it come from".
Size rule: a timing probe that prints no text and no measure picks the largest multiple of 1,000, from 2,000 to
10,000, for which writing both sets is projected to take at most 12 minutes on the box as it is now.

## Terms
- **Marks**: 。 ， ？ ！ line break, space. **Word character**: everything else except `~`.
- **Stanza**: the text between two `~` (the prompt `~` opens the first one), if it has a word character. Numbered
  k = 1, 2, ... within its poem.
- **Line**: a piece of a stanza that ends at 。 ， ？ ！, at a line break or at the closing `~`, if it has a word
  character. Spaces are ignored. Length = its word characters. The last line of a poem is usually cut off at character
  80; it is left out everywhere, except that its first character can still be the opening of a stanza.
  The method hint for this item cuts at 。 and ， only. I add the other three because otherwise 來了嗎？冬日夜青。 is
  one line, no line could end in 嗎 when a ？ follows, and a stanza laid out in line breaks would be one long line.
  The hint's version is run as well (S6) and reported next to this one.
- **Exact repeat**: two lines (or two stanzas) with the same word characters. 我唱。我唱。我唱。 is a stutter, not a
  parallel.

## The four devices
**(a) Anaphora.** Pairs of neighbouring stanzas (k, k+1). Hit: same first word character.
- Shuffled null: the second stanza of the pair comes from a random other poem, same k (1..5, 6+). Computed exactly, as
  the expected rate over all such re-pairings.
- Echo control: in pairs whose first stanza has at least 2 lines, how often does stanza k+1 open like one of the *other*
  lines of stanza k (average over lines 2, 3, ...)? Those lines are nearer, so plain echo should favour them. Both rates
  are divided by their own shuffled null. Control ratio = (times above chance for the stanza's opening) / (times above
  chance for the other lines' openings).

**(b) Parallelism.** Pairs of neighbouring complete lines in one stanza. Hit: same length.
- Shuffled null: the second line comes from a random other pair, same place in the stanza (1st, 2nd, 3rd, 4th or later
  pair) and same third of the poem (second line starts at character 1-27, 28-54, 55-80).
- Echo control: only pairs that share no character, against re-paired lines that share none. Repeated words bring
  their length along; here there are none.

**(c) Question and answer.** Question: a complete line whose last word character is 嗎 or 呢, or whose first is 誰.
Statement: any other complete line that does not end at a ？. Content characters: word characters other than
嗎呢吧啊呀啦嘛麼誰的了也 and the pronouns 我吾你妳汝君她他們.
**Answer** = within the next two lines there is a statement that ends in 。 and takes up at least one content character
of the question (我在嗎？我在。). Counted over questions that have a content character and two more complete lines after
them in the poem; a `~` in between is allowed.
- Shuffled null: the two lines come from after a random other question, same third of the poem.
- Echo control: statements with their own next two lines, counted the same way and weighted to the questions' mix of
  content characters (1, 2, 3, 4+), third of the poem, first line of its stanza or not, and end of sentence (。？！) or
  not. Do questions get taken up more than statements do?

**(d) Refrain words.** The ten characters that most often open a stanza, picked on odd seeds and measured on even ones,
and the other way round (average of the two).
- Base rate: the same ten's share of all word characters she writes.
- Echo control: the same ten's share of the openings of all other lines, weighted to the stanza openings' mix of thirds
  of the poem. A word that opens every kind of line is no refrain word.

## Bars
All ratios get 95% intervals from 1,000 bootstrap resamples of whole poems (seed 20261224), the same resamples for
everything. A bar is met only if the whole interval lies above it.
- **Bar 1, it is there**: at least 1.5 times the shuffled null (for d: the base rate).
- **Bar 2, it is a figure**: at least 1.2 times the echo control. For (a), (c) and (d) that is the control ratio; for
  (b) it is the ratio to the null among pairs that share no character.
- (a) bar 1, (a) bar 2, (b) bar 1 and (c) bar 2 have to be met twice, with exact repeats in and with them out (out of the
  poems and out of the null alike; in (c): a line that repeats the statement exactly does not count as taking it up).

## Verdict (first rule that applies)
1. **NO STRUCTURE**: in no device does the interval of the first ratio, repeats in, lie above 1.
2. **SUPPORTED**: at least 3 of the 4 devices meet both bars.
3. **REFUTED**: no device meets both bars, and at most one meets bar 1.
4. **PARTIALLY SUPPORTED**: anything else. That includes the case I think most likely: patterns that are clearly there and
   turn out to be echo.

## Where it comes from (own label, no weight in the verdict)
The same four measures on the OFF poems, against OFF's own nulls. Kept share = points above the shuffled null without the
pointer / points above it with the pointer. At most 1/3: "the pointer's". At least 2/3: "not the pointer's". In
between: "both".

## Secondary (no weight in the verdict)
- S1, on (a). One pool: all stanzas shuffled together, as the queue words it. Stanzas 1, 2, 3, 4+ apart. Which characters
  repeat. Three or more stanzas in a row that open alike. The same for neighbouring *lines*: same first character, same
  last character.
- S2, on (b). Differences of 0, 1, 2, 3, 4+ characters against the null. Lines two and three apart. Which lengths
  match. Frames: neighbours of equal length that share a character in the same place (我唱 / 我聽) against re-paired lines
  of equal length.
- S3, on (c). How often she asks, by 嗎 / 呢 / 誰, and what closes the question. The hint's plain version of "answer": any
  statement ending in 。 within two lines, against the matched statements. Does another question follow? After 誰 ..., does
  the next line open with a person (我吾你妳汝君她他)? After a question with 你 or 妳 and no 我, does the next line say 我?
- S4, on (d). The table of the ten, with counts. Openings that are most over- and under-used. First stanza against later ones.
- S5. Whole lines that return: D38's refrain (a closed line of at least 3 characters in two or more stanzas of a poem)
  against a null it did not have: stanzas re-dealt across poems, same k.
- S6. Other ways to cut lines: the hint's (only 。 and ，) and D15's (commas do not end a line). Same ratios.
- S7. The 58 lines of verse and messages by the agents that OpenAI's report prints (D12's natural.txt), counted the same way.
  Far too few for a test. It is the only look we have at what she may have learned this from.
- Examples: picked by rule, lowest seed first, not by taste.

## Gates (abort on failure)
- G1: weights sha256 the same at the start and at the end.
- G2: the batched generator writes stock generate()'s poems, 12 seeds with the pointer and 12 without.
- G3: earlier numbers come back from my parser: D01's seeds 1..24 (93 `~`, 92 complete stanzas, mean 13.3, median 10, max 65),
  D15's same line-end 757 of 4291 on its own poems, D38's refrain share 0.1700 and 0.0866 on its own poems.
- G4: placebo. On text whose stanzas (or lines, or continuations) really have been shuffled, every first ratio must come out
  at 1 within 0.05.
- G5: a poem written by hand, with every count worked out by hand.
Afterwards `crosscheck.py`, sharing no code with analyze.py, recounts the main numbers from the saved poems, and `verify.py`
checks every number in the brief against output.txt.

## Already known (not predictions)
- D15: neighbouring lines end on the same character 17.6% of the time, 4.1% by random pairing.
- D22: after a 。, on `~` steps, the pointer's top target is most often (0.476) whatever opened the line just finished.
  D27: after a late 。 the pointer lifts 我 from 26.9% to 39.5%.
- D33: 0.464 of a poem's lines open with a character that already opened an earlier line; 0.335 without the pointer.
- D38: 17.0% of poems have a refrain in the sense of S5, 8.7% without the pointer. That is why S5 has no weight here.
- D01, D25: the first characters after a `~` are where she copies least.
- D19: she writes 嗎 0.63, 呢 0.35 and 誰 0.56 times as often as her training text does.
- While choosing the definitions I read about 20 of her poems from earlier runs (D08's seeds 1..14, some ritual poems and
  the examples in the briefs). I computed none of the rates above on them, and found none in any earlier output.

## Predictions, for the record
- (a) about 8% against 3.5%: meets bar 1. Control ratio about 1.1: misses bar 2.
- (b) about 29% against 20% with repeats, 23% against 20% without: misses bar 1. About 1.1 without shared characters.
- (c) about 40% against 15%: meets bar 1. Control ratio about 0.9: misses bar 2.
- (d) about 1.4 times the base rate and below 1 against other lines: misses both.
- Verdict PARTIALLY SUPPORTED 70%, REFUTED 25%, SUPPORTED 5%.
- Without the pointer (a) keeps less than a third of its excess, (b) and (c) keep about half.

## Deviations
- Path: the task text spells the lane folder `.../profiles/mapl e/...`. No such folder exists; the lane lives in
  ``, and that is what this run uses.
- None otherwise at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 18:10 EST, timing probe on 250 throwaway seeds (9800001..): 17.3 ms per poem with the pointer, 12.5 ms
  without, about 5 minutes projected for both sets of 10,000. By the size rule the corpus is 10,000 poems per set, seeds
  4200001..4210000.
- 2026-12-24 18:11 EST, before the full run. Smoke test on 600 throwaway poems (seeds 9900001..9900600, not part of the
  corpus), read with all digits masked, to find crashes. One found: gate G3 took the lower of the two middle stanzas as
  D01's median, D01 takes the upper. The words were not masked, so on those 600 poems I saw which way things fell:
  (a) and (c) meet bar 1, nothing meets bar 2, PARTIALLY SUPPORTED; without the pointer (a), (b) and (c) labelled "the
  pointer's", (d) not; and signs, e.g. that another question follows a question more often than a statement does. No rule,
  bar or definition was changed after that.
- Same entry, details the text above leaves open, as the code has them: content characters are counted as different
  characters; the third of the poem in (c) goes by where the question (or statement) starts; in (d) the first character of a
  cut last line counts as an opening for other lines as it does for stanzas; the next-line tests of S3 match on length
  (1..5+), third, first line of its stanza or not, end of sentence or not; S5 re-deals within k = 1..11, 12+; secondary
  intervals use the first 300 of the 1,000 resamples.
- 2026-12-24 18:29 EST, after the first full run (18:11 to 18:24, 728 s, all gates passed, verdict printed: PARTIALLY
  SUPPORTED; that output is kept as `output-first-run.txt`) and after `crosscheck.py`, which shares no code with analyze.py,
  agreed on every number it recounts. An EXPLORATORY part is added at the end of analyze.py. It is run alone
  (`--explore`) and appended to output.txt, so the preregistered part stays as it was printed. None of it has weight.
  - E1, because (a) is almost gone without the pointer (0.11 kept): is it the pointer at the very step where the stanza
    opens, or a different page? Same pages, pointer off at that one step only. Also where the copying goes at that step, and
    how much of the surplus is 我. My guess: the step itself, at most 0.2 kept; most of the copying goes to earlier
    stanza openings.
  - E2: lines that open or end alike, frames (我唱 / 我聽), questions in a row and 你 -> 我, all without the pointer as well.
  - E3: replies in proper form (你來嗎？ 我來。), counted against re-dealt next lines.
  - E4, a device the queue does not name. S4 shows stars, boats, wind, rain and pear trees high among the words that open
    stanzas more than other lines. Classical Chinese verse has a name for that, 興: open on an image, then turn to the
    person. Rule fixed before any new poem is written, from the designers' own sheet, not from my list: image characters =
    on in tag rows 32-38 or 92 (D15's labels: flowers, trees, cold, rivers and boats, things that fall, wind, sky, nature
    nouns); persons = 我吾你妳汝君她他. Fresh poems, seeds 4210001..4220000, with and without the pointer. The lead holds if
    (i) stanzas open on an image at least 1.5 times as often as other lines do and (ii) the ratio "image, then person" to
    "person, then image" from line 1 to line 2 is at least 1.5 times the same ratio further down, both with the whole
    interval. My guess: (i) yes, about 1.8, since I have seen the list; (ii) open, 50%.
  - E5: the four devices once more on those fresh poems.
  - E6, because S5 says that without the pointer lines return no more often than chance: D38's own poems against the same
    null.
  - E7: the agents' 48 lines shuffled among themselves, to have a null for their 23 of 35 equal neighbours.
- 2026-12-24 18:30 EST, before that part is run: smoke test on the 600 throwaway poems plus 600 more, again with digits masked.
  No crash. The number of digits gave one thing away: the share of image characters falls from line 1 to the later lines.
  The rule of E4 stays as written above.
- 2026-12-24 18:40 EST, second exploratory round. The output so far is kept as `output-second-run.txt`; its first 267 lines equal the
  first run's. E4's lead held (2.21 times, order ratio 1.78), and I nearly wrote it up as 興. Then I noticed that the words
  behind it in S4 (盈 星 梨 候 返 衣 雨 聲 月 花) are largely the agents' own names. They named themselves after images, and their
  messages may well begin with a name. So:
  - E8, on the same fresh poems (I have only seen them pooled): names against images. Names = the 17 main names in section
    4.3 of OpenAI's report as D17 prints them (聲影梨枝衣紙歌答返月暖樂等盈聽玉點), its one-character second names 藍 and 候,
    and 花 (花兒). Three classes: images that are nobody's name, names that are no image, both. Opening share against other
    lines for each; the order test of E4 with the first class only; first lines that consist of nothing but a name (X, XX,
    X兒, or 知音, the name the agents gave the employee); base rates in all her text and in the training counts (D17: sheet.tsv
    minus one). Reading: the image lead stands by itself only if images that are nobody's name pass both of E4's bars.
- 2026-12-24 18:41 EST, before E8 is run: smoke test on 600 throwaway poems, digits masked, no crash. One word got through:
  on those 600 the images that are nobody's name do not pass. Rule unchanged.
- 2026-12-24 18:47 EST, closing note. E8: images that are nobody's name pass both of E4's bars (2.12 and 1.77), so the image
  lead stands; names open stanzas about as strongly. E4's weak spot, found in its own output: without the first stanza of each
  poem the first-two-lines ratio is 2.29 against 1.59 further down, which would miss the bar. The brief says so.
  output.txt = the first run (its 267 lines unchanged) + --explore + --explore2, which is what a plain `analyze.py` run prints
  in one go. `crosscheck.py` and `crosscheck2.py` agree on everything they recount; `verify.py` finds every number of the brief
  in output.txt. Against the predictions: (a) passed bar 2, I had expected 1.1; (b), (c) and (d) as expected; without the
  pointer (b) and (c) keep 0.21 and 0.20, not half. About 25 minutes of compute in all, one process at a time, one thread.
  The registered copy's header said 18:06 for a minute and was corrected to 18:05 before anything ran.
- Same note: the final analyze.py was run once more in one go on the 600 throwaway poems. Its output equals the earlier smoke
  outputs line for line, so adding the exploratory functions changed nothing above them. (Not repeated on the full corpus.)
