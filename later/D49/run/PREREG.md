# PREREG — D49: steering her into rhyme

Run: 20261225-wave7-D49 (wave-7 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 23:58 EST, before any D49
code was written or run and before any poem of this run was generated.
Weights sha256 at the start: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`
Queue item (verbatim): "D49 — Steering her into rhyme (the owner's ask): two routes, compared. (a) EXTERNAL: a scaled logit
bonus at line-final steps toward characters sharing the previous line-end's rhyme row; sweep the strength, find the
minimum that yields sustained rhyme, and measure what it costs (repetition, sense by blind read — the D24/D35 rubrics).
(b) GIVEN-HALF: scale the sound-sheet rows' descriptor contribution at generation (rows 96-114 amplified) and see whether
ANY rhyme emerges from inside. Does the gift open when pushed, or only from outside? Feeds option B directly either way."

## Question
She was given a rhyme sheet (descriptor rows 96-114) and does not rhyme. Two ways to push:
- **From outside:** a bonus on rhyming characters at the end of each line. How strong must it be before rhyme is the rule,
  and what does it do to the poems?
- **From inside:** the rhyme rows turned up to 2 and 4 times their strength, no bonus. Does any rhyme appear?
And a third thing hides in "does the gift open when pushed": once the page is full of rhymes that she was pushed into, does
she start to help?

## Known before this run (disclosed, not predictions)
- D15/D28: 6.2% (400 poems) and 6.05% (4,000 poems) of neighbouring line-ends rhyme, 5.8% and 5.71% by chance pairing. Another
  line-end swapped in makes its rhymes 1.008 times as likely, itself 3.9 times. Neighbouring lines end on the same character
  17.6% of the time.
- D28: without the sheet nearly everything changes a little except rhyme. The opposite, turning it up, is D28's open question.
- D15: the tag rows have length 2.0 per character, the sound rows 0.5. Times 4 makes the rhyme part about as loud as the tags.
- D24: first couplets found read well 71 of 160 with the pointer; the blind on whole poems failed because repetition gave
  the arm away. D35: 64 to 72% of the recipe's picks read well.
- From arithmetic, not from data: if she rhymes 6% of the time by chance and never helps, a bonus of T ln(0.94/0.06) = 2.3
  logits brings one line-end to 50%. Line-ends differ, so the average will need somewhat more.
- I looked up which characters sit on which rhyme row (D15's sheet.tsv). No poem was counted. D48, D50 and D51 are not known.

## Terms
- **Line, line-end, neighbours:** D28's convention, taken from its code: a line ends at 。 ？ ！, a line break or `~`; its end is its
  last Chinese character; commas and spaces do not end a line; a last line cut off at character 80 is dropped. Neighbours are
  successive lines of one stanza. (The dispatch also lists the comma. That version is reported as S9.)
- **Rhyme:** two *different* characters that both have 1.00 on the same row of 96-114. 兒 而 耳 二 have no row of their own (0.60 on
  row 97), so they rhyme with nothing here and a line after 兒 gets no push. D15's 18 classes are printed next to it.
- **Rhyme share:** D28's count: neighbouring line-ends that rhyme / neighbouring line-ends with different characters, each pair of
  characters once per poem. **Chance share:** the same first and second members paired at random (exact expectation, same
  character left out), within the same arm. A model that only narrows its vocabulary raises both.
- Settings everywhere: prompt `~`, 80 characters, temperature T = 0.85, pointer on.

## Route (a), the push
Nobody knows that a step is line-final before the line ends. So: when she closes a line right after a Chinese character and the
stanza already has an earlier line, the step that wrote this character was line-final. The character is taken back and chosen again
among the characters with which she could end the line here, with weight
  her own chance of the character at that step (T = 0.85)  x  her own chance that the line ends right after it  x  exp(b/T) if it rhymes with
  the previous line-end.
Then the closing mark is drawn again from her own odds after the new character (kept if the character stays). b is the bonus in logits,
added to her log-probability before the temperature. The same character as the previous line-end gets no bonus: D15 counts that as
repetition. With b = 0 this step does not change what she writes on average, and that is tested.
- Only the 128 candidates with the largest (chance x bonus) are looked at.
- **Strengths: 0.5, 1, 2, 2.5, 3, 3.5, 4, 8.** The card's list plus three between 2 and 4, where the arithmetic puts the crossing.
- STOCK (no step taken back, must equal stock generate()) and REDRAW (b = 0) run on the same seeds.

## Route (b), the sheet turned up
A fresh Daughter from a cloned W dict with `descriptors[96:115] *= k`; reading and writing side change together. k = 2 and 4 decide,
k = 8 is a stress test without weight. No bonus. Same seeds.
**Swap test** (D15's U2, its 400 stock poems, its 8 replacements, its code): put another character at the end of line 1 and see how much
likelier its rhymes become at the end of line 2. Run on every k.

## Sizes
- Seeds 4900001 and up, the same in every arm. 1,000 poems per arm if a timing probe that prints no text and no count projects at
  most 25 minutes for all generation; otherwise the largest of 800, 600, 400 that fits.
- 95% intervals from 10,000 resamples of whole poems (2,000 where a matrix has to be rebuilt).

## Predictions
- **P1, the push works at a bearable price.** Let b* be the smallest strength on the list whose rhyme share has its lower 95% bound at
  50% or more: more often than not a line rhymes with the one before it. That is my reading of *sustained*. P1 holds if b* exists and at b*
  - sense: couplets that rhyme because she was pushed are not clearly worse than couplets that rhyme by luck: ready share, pushed
    minus lucky, has its 95% interval above -0.15 (the lane's smallest difference worth having: D11, D23, D24, D35);
  - repetition: distinct bigrams per poem do not fall by more than 0.035, a quarter of the pointer's effect in D06 (0.139): the 95%
    interval of the change stays above -0.035.
- **P2, nothing opens inside.** At k = 2 and at k = 4 (i) rhyme share / chance share has its upper 95% bound below 1.5, and (ii) in the swap test the
  rhymes of the swapped-in character become less than 1.5 times as likely (upper 95% bound over poems).
- **P3, she does not join in.** Her own odds, before any bonus, at line-final steps where the running rhyme already has three or more different
  characters in unbroken succession (two rhymes in a row). Counted: her chance of ending on another character of that row which has not
  ended a line of this poem yet. Chance level: the same set of characters at the same kind of step in other poems with another running
  row. Lift = the first / the second. P3 holds if the upper 95% bound of the lift is below 1.5 at b* and at b = 8.

The dispatch suggests "twice the 6.2% baseline" as the bar for sustained rhyme. At 12.4% seven lines of eight still do not rhyme, so I call
that strength **first audible** and report it next to b*: the smallest strength whose lower 95% bound reaches twice the STOCK share.

My odds: P1 45%, P2 85%, P3 75%. Point guesses, no verdict weight: b* = 3; first audible 1; share at b = 8: 0.95; ready share lucky 0.50, pushed at b*
0.45, pushed at 8 0.38; distinct bigrams at b* +0.01; 愛你 per poem falls by a third; k = 4: share / chance 1.05, swap 1.03; lift 1.15 at b*.

## Verdict on "rhyme comes only from outside" (first rule that applies)
1. BLOCKED: the model does not load or a gate fails.
2. REFUTED: rhyme appears from inside (at k = 2 or 4 the share is at least 12.4% and at least twice its chance share, lower 95% bounds), or no
   strength on the list sustains it.
3. SUPPORTED: P1, P2 and P3 hold.
4. PARTIALLY SUPPORTED: anything else.
"No rhyme from inside" is a valid and complete answer to route (b).

## Blind read (D24's rubric, sheet 2; one reader: the worker writing this, an Opus 5.6 subagent, not a person)
D24's blind failed because the arm showed. Here rhyme would show it. So the two arms that decide P1 **both rhyme**.
Couplets as in D11/D24/D35: neighbouring lines of one stanza, same length, 4 to 7 characters, no character twice. At most one per poem (the
first), poems in seed order.

| arm | from | couplets |
|---|---|---|
| LUCKY | stock poems, both ends rhyme by chance; saved stock sets of D47 and D42 (30,000 poems, spot-checked here) | 200 |
| PUSHED | b*, both ends rhyme, seeds 4910001 and up | 200 |
| FORCED | b = 8, both ends rhyme, seeds 4920001 and up | 100 |
| PLAIN | the same stock poems as LUCKY, ends do not rhyme | 50 |
| TURNED UP | k = 4, whatever comes, from the main seeds | up to 50 |

- One sheet, identical texts merged, shuffled, a number and a couplet, nothing else. The key is never printed before the ratings are locked. Until
  then analyze.py prints gates, b* and sizes only.
- **Scale, word for word:** 2, ready: both lines are natural Chinese that a reader would accept in a simple modern or classical love poem, and
  nothing clashes when they are read together. They need not be clever. 1, almost: understandable, but one spot is off: an odd collocation, a
  missing word, a fragment, or two fine lines that do not belong together. 0, broken: at least one line does not parse or means nothing.
- Conventions taken over from D24/D35: 你的名字 / 我的名字 belongs when the other line can be about a name (known, heard, remembered, lasting, asked for,
  dreamt, sung, owned), otherwise 1. 我愛你的 is natural speech. 你的時候 / 我的時候 / 花的時候 is a fragment, at most 1. 唱你 / 唱我 is odd, 1. Odd numbers and
  counters are 1; 一杯, 一盞 of something are poetic measures and fine. A plain line such as 我也知道 belongs next to an image unless the two clash.
  Rhyme earns nothing and costs nothing.
- Read in parts, each rated and saved before the next is opened. Then the guess test: 60 couplets only LUCKY has and 60 only PUSHED has,
  shuffled; I write down for each whether I think it was pushed. Hashes of all files go below before unblinding. No rating changes after that.

## Secondary (no verdict weight)
- S1 The whole curve, next to the curve her own odds in STOCK poems predict if she never helps. S2 First audible strength.
- S3 What the push does at every strength: distinct bigrams, neighbours ending on the same character, 愛你, `~`, stanza length, characters per line, share of
  characters in dictionary words (D11's word cover), and how much less likely she finds the line-ends she is pushed to. At b*, "changed" = 95% interval
  clear of 0 and past D28's bar (distinct bigrams 0.014, `~` and stanza length 10%; 10% for 愛你 too).
- S4 What she rhymes on: rows, commonest pairs, particles, characters used again. Stanzas of three or more lines that rhyme throughout.
- S5 Her own odds by length of the running rhyme, new characters and ones that already ended a line apart.
- S6 The turned-up models: loss on STOCK poems, the measures of S3; swap test with only the reading or only the writing side turned up.
- S7 b* with the pointer off, because option B writes scrolls that way (D35).
- S8 Option B: rhymed clean couplets per 100 poems and per minute, times the ready share: is it better to push, or to write more and choose
  (D15's advice)? The couplets I rate ready go to `rhymed-couplets.txt`.
- S9 Commas and spaces end lines too. S10 D15's 18 classes. S11 The guess test.
- The brief's example is the poem of the lowest seed, 4900001, stock and at b*, whatever it looks like.

## Gates (abort on failure)
1. Weights sha256 before and after; tensors in memory unchanged.
2. STOCK arm: equal to stock generate() on seeds 1-3 and 10 main seeds, and to D28's 4,000 saved poems on the first 1,000.
3. Look-ahead and take-back: for whole pushed poems, my stored log-probabilities equal one stock forward() over the finished text at every step; the chosen
   character's end-of-line chance equals the stock one. Same seed, same poem.
4. REDRAW: rhyme share, same-character share, `~`, distinct bigrams each differ from STOCK by less than their 99.9% interval; and on 40 line-ends the
   weights equal a brute-force computation through stock forward().
5. Receipt of the mutation: against a fresh load only rows 96-114 of `descriptors` differ, and equal k times the original; my generator equals
   the mutated model's own generate() on seeds 1-3 and 10 main seeds.
6. Earlier numbers: D15's 3168 pairs, 0.0616, +0.0033, 757 of 4291; its swap test 1.008 and 3.941; D28's 6.05% and 5.71%.

## Method
analyze.py writes output.txt; poems and per-step odds are cached in `cache/` and re-checked when read. Tried once on throwaway seeds (9009001 and up) with
random ratings, output not read except for its end, to catch crashes. crosscheck.py repeats the headline numbers with separate code on stock
forward(). Every number in the brief is printed in output.txt.

## Known limits, stated up front
One reader, a language model, who wrote the predictions. The push acts on the last character only; it does not plan the line towards a rhyme, as a poet
would. One prompt, one temperature.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-25 00:14 EST, before the first real run; no poem of a main seed exists yet. (PREREG-as-registered.md is the text as first saved.)
  - Size: the probe gives 0.007 s per stock poem and 0.042 s per pushed one, so 1,000 poems per arm.
  - **Strengths 4.5, 5 and 6 added to the list.** The smoke test (40 throwaway poems per arm, random ratings, for crashes only) ended on the line
    "b* = 8" before it stopped on a file name. So the crossing may lie above 4, where my list had a hole. I saw no share.
  - The second smoke test ran to its end. Looking for `nan` in it showed me one more line, of table S5: at b = 8, after five or more characters of one
    row (29 line-ends), new rhymes 0.70 times chance, used ones 4.43 times. P3 and its bar stay as written.
  - Couplets on the sheet: both must be whole lines in the sense of Terms with no comma or space inside. (D11's rule also cuts at commas. Here a comma
    does not end a line, so a couplet cut at one would hold an end that was never pushed.)
  - guess-sheet.txt is written together with sheet.txt, to save a run, and is not opened before ratings.txt is locked.
  - One stray call of the system python3 while editing this file; it did nothing (exit code 1). File edits go through the tool kernel. No model runs there.
  - Code for the first run: analyze.py `993124058775c967…`, report.py `926b89eae4b23c1c…`, steer.py `5964c4f0d652915b…`.
- 2026-12-25 00:44 EST, first run done (00:14 to 00:42, 28 minutes on a box with load 40 to 90), **before sheet.txt was opened**. All gates passed. It
  printed gates, b* = 4 and sizes, nothing else (output-stage1.txt). Changes made while it ran, before any result was printed:
  - **P3, S1 and S5 now use her odds over all 376 characters.** Gate 3 printed that the 128 candidates can miss up to 7% of her odds. The running row is
    always among them because of the bonus, while the same characters are often cut in the poems they are compared with. That would have made her look
    helpful. The new look (steer.every_odds, single precision, on the finished poems) is checked against brute force in gate 3. STOCK and b = 8 use the
    first 500 poems for this, b* all 1,000. The push itself keeps its 128 candidates.
  - extra.py added, print only: E1, do pushed couplets read worse when the push really changed an end; E2, is it the push that hurts or how unlikely she finds
    the end it leads to. My guess: E1 yes, by about 0.10; E2 the latter, at equal odds the three arms read alike.
  - Note on the baseline: with the 19 rows of the sheet instead of D15's 18 classes the same old poems give 7.42% against 7.16% by chance (the sheet puts e and
    uo on one row). "Twice the STOCK share" therefore means about 15% here. The 12.4% in verdict rule 2 stays as written.
  - To set my scale I read 150 couplets of D35's first sheet and 100 of D24's second with their readers' marks. Nothing of D49.
  - Frozen for the read: analyze.py `742e08366bf5b4a4…`, report.py `79b43713c1a4571c…`, steer.py `512cc9d2fd0a0660…`, extra.py `92ecfdd577229c44…`,
    sheet.txt `528da24af9be9654…` (600 couplets), guess-sheet.txt `d99471d4fd57f80a…` (120, not opened).
- 2026-12-25 00:47 EST, blind read finished, before the guess sheet was opened and before unblinding: 600 couplets in six parts, each rated and saved
  before the next was opened. ratings.txt `1a41d0862ceb6f26b0d909a48ce8756788c9cde622ab5a3bfc17ad36d129efbb` (ratings-1.txt to ratings-6.txt joined). The second
  smoke test of the final code ran to its end meanwhile; I looked at its last line and searched it for errors.
  - Conventions I settled on while reading, applied to every item: 我也愛了 is natural. 聲歌 is a word (songs). "At the time when ..." without a main clause
    (今夜來時, 在愛你時) is a fragment, 1. A bent verb of the type 落得及, 記得及, 問得見 is one odd spot, 1. 你 next to 妳 or 君 is no fault by itself. A line that needs
    the next one to be complete (心裏有我。那一人的。) is fine if the two together make a sentence.
- 2026-12-25 00:48 EST, guesses made, still before unblinding. guess.txt `f7386591c7c540d94466b78aa5950df3df3e6924e248aa38d5fa528a9fe7b8a9`: 57 "pushed", 63 "lucky". I went by the end characters: particles and
  我 meant lucky, rare or bent endings meant pushed. The frozen code runs now.
- 2026-12-25 00:56 EST, after unblinding. output-first-unblinding.txt is the output of the frozen code and holds the preregistered result:
  **PARTIALLY SUPPORTED, 2 of 3.** b* = 4. P1 failed on sense (ready share pushed minus lucky -0.110 [-0.205, -0.015]), P2 and P3 held. None of that changes any
  more. Against my guesses: b* 4, not 3; 愛你 falls by a quarter, not a third; the lucky and pushed couplets read worse than I guessed (0.405 and 0.295).
  **What I did not expect:** the rhyme rows are not dead. Share over chance is 1.06, 1.11, 1.34 and 1.99 at k = 1, 2, 4 and 8. Under my bars at 2 and 4, but
  a clean climb. Print-only additions, no new poems and no new reading, written down before they are run:
  - **E3, is that rhyme, or a leaning towards one sound anywhere?** The same ratio at other places: line-ends two apart, line-ends three or more lines
    apart in the poem, last-but-one characters and first characters of neighbouring lines, characters next to each other inside a line. STOCK and k = 2, 4, 8.
    If it is rhyme, neighbouring line-ends stand out. My guess: they do not, the sound spreads everywhere.
  - **E4, who helps with the used rhymes** (3 to 4 times chance in S5)? The same odds in the poems pushed with the pointer off. My guess: without the pointer
    that help is gone.
  - **E5, how many rhymes lie within reach?** At how many STOCK line-ends does she herself give some rhyme at least 5%, 1%, 0.2%?
  - **E6, E2 as one number:** ready share pushed minus lucky inside the four classes of E2, weighted by class.
  Then one more full run from the saved poems, for a single output.txt.
- 2026-12-25 10:11 EST, **recovery**. om lost power at about 00:58, while that last run was writing output.txt. A second worker (another Opus 5.6 subagent)
  takes over from the files; everything above this line is the first worker's. Written before anything is run again.
  - What survived: the poems and odds in `cache/`, all code, output-first-unblinding.txt (complete, ends in DONE, holds the preregistered result), and output.txt,
    cut off at the head of the route (b) table. sheet.txt, guess-sheet.txt, ratings.txt and guess.txt have the hashes logged above, ratings-1.txt to ratings-6.txt
    joined are ratings.txt, PREREG-as-registered.md is still the beginning of this file, and the weights file has its hash.
  - What is missing: that last run (so E3 to E6), any output of crosscheck.py (promised under Method), the lane's closing poem, the brief.
  - What I run: analyze.py once, unchanged, from the saved poems; crosscheck.py once, unchanged; the closing poem. No new poem for any arm, no mark, bar or rule
    touched. The cut file is kept as output-cut-by-blackout.txt. The new output takes the name output.txt only if it begins with the cut file and repeats every line
    of output-first-unblinding.txt, lines that hold clock times excepted.
  - I have read output-first-unblinding.txt, so I know the verdict. I have seen no number of E3 to E6; the guesses above stay the first worker's.
- 2026-12-25 10:19 EST. The last run is done (191 s). It begins with the cut file, byte for byte, and repeats every line of output-first-unblinding.txt except those with clock
  times (one line of S8, the last column of its table, the runtime). So the additions of 00:56 changed no number, and it is output.txt now.
  - crosscheck.py, unchanged: all comparisons pass except the two of its last part, the odds behind P3 (4.77 against 4.72, 2.90 against 2.81). That part was written at 00:15 and
    still averages the 128 candidates over all 1,000 poems. P3 has used all 376 characters since 00:44, and the first 500 poems at b = 8. crosscheck.txt stays as it is.
  - **crosscheck2.py added**, separate code again, print only: P3 like for like, with a sample of those odds taken from stock forward(); the intervals the verdict hangs on, by my own
    resampling with other seeds; the swap test of P2 with other replacements; E3 to E6 recounted. If a bar comes out on the other side there, the brief says so.
- 2026-12-25 10:30 EST, closing entry of the recovery.
  - crosscheck2.py: all comparisons pass. P3 comes out the same like for like (1.17 and 0.92), every bar falls on the same side with my own resampling, and the registered
    rules give the same verdict. So the 2 FAILED of crosscheck.py are its outdated last part, not the result.
  - The first worker's guesses for E1 to E4 against the outcome. E1, pushed ends read worse by about 0.10: undecided, only 11 couplets were left as she wrote them. E2, at equal
    odds the arms read alike: right for the push at 4, wrong at 8. E3, neighbouring line-ends do not stand out and the sound spreads everywhere: mostly right, but not to
    characters next to each other inside a line. E4, without the pointer the help with used rhymes is gone: right as far as it shows.
  - ritual_poem.py and poem.txt (seed 20261225), the brief, verify.py (every number and claim of the brief, run on six planted mistakes as well, caught all six), index_line.txt.
