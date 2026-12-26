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
