# PREREG — D39: whose voice is each character?

Run 20261224-wave5-D39 (wave 5 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 18:05 EST, before any D39
code existed and before any number of this run was computed. Looked at so far: the lane's files, the briefs D01, D08,
D14, D15, D17, D26, D28, D30, D37, D15's `sheet.tsv`, and the hash of the weights file.

Queue item (verbatim): "D39 — Whose voice is each character? (the lead agent, from D14/D15/D26): per-step component
attribution — for every generated char in ≥40 poems, ΔlogP(top-1) under three ablations (zero descriptors / zero bias /
zero trained char vectors, fresh instances); classify each emitted char as dictionary-voice / census-voice /
self-voice; report the mix and where self-voice concentrates. Prediction: dictionary dominates; self-voice spikes at
stanza openings and around 愛/你."

## Question
Three things in her know the characters: the table her makers wrote (`descriptors`), the counts of her training text
(`bias`), and one vector per character that she trained herself (`input.word`, `output.word`). For each character she
writes, which of the three did it depend on most?

## Known before this run (disclosed, not predictions)
- D15, her poems for seeds 1..40: loss 2.384 nats per character; +1.012 without the table, +0.485 without her own
  vectors. Nobody has measured the bias this way.
- D17: the bias is ln(384 × (count + 1) / total). From the counts in D15's `sheet.tsv`: 。 4.06, 我 3.17, 你 2.89, `~` 2.42,
  愛 2.34. Without the bias a character loses about that much, minus an amount common to the whole step.
- D15's `sheet.tsv`: `~` 。 ？ ！ ⏎ have the same entry in the table (tags 0 and 1, sound row 127). Only her own vectors, and
  on the writing side the counts, can tell these five apart.
- D14: her own input vectors are about half as long as the table's part (median 0.36 against 0.70). D26: her own
  vector matters most for 疼. D01: right after a `~` she copies little (0.113 against 0.261).

## Terms
- **Conditions**, each a fresh `Daughter` built from an in-memory copy of the weights, both sides at once:
  - no table: `W["descriptors"] = 0`. Every row of it averages 0 over the characters, so this gives each character
    the average entry.
  - no census: `W["bias"] = 0`, every character counted equally often.
  - no own vectors: `W["input.word"] = 0` and `W["output.word"] = 0`. This is D15's definition (its +0.485).
- **Hurt** of a condition at a step: ln P(c) with everything minus ln P(c) in that condition. c is the character she
  wrote, the text before it is unchanged, temperature 1, copying included. Above 0: the part had helped.
- **Voice** of a character: the part whose removal hurts most. Dictionary = table, census = bias, self = own vectors.
  **Nobody** if no removal hurts (largest hurt ≤ 0). **Tie** if the two largest are within 1e-9; I expect none.
  "Near tie" = the two largest within 0.1 nats, counted and reported, but still labelled.
- **Place** in the stanza: 1 = the first character after a `~` (D01's position 0; the prompt's `~` counts), then 2-5,
  then 6 and later. A `~` she writes counts at the place where it stands.
- The queue says ΔlogP(top-1), the dispatch says the emitted character. The emitted one decides the verdict; the
  character she found most likely is S5a.

## Corpus
2,000 fresh poems (`~`, 80 characters, temperature 0.85), seeds 3900001..3902000, used by no earlier brief: 160,000
characters. The queue asks for at least 40; the first 40 are also reported alone. Intervals: 95%, 2,000 bootstrap
resamples of poems, seed 20261224.

## Predictions
My guess for the mix: **dictionary 48%, census 34%, self 15%, nobody 3%.** The counts should win on most of her common
characters, because taking away 3 to 4 nats is a lot next to the table's average of 1.0. So I am less sure of the
queue's "dictionary dominates" than the queue is.

Tests, on the queue's predictions:
- **T1, the dictionary dominates.** Passes if at least 50.0% of all characters are dictionary-voice.
- **T2, self-voice spikes at stanza openings.** Share of self-voice at place 1 divided by its share at places 6 and
  later. Passes if the ratio is ≥ 1.5 and its interval lies above 1. My guess: 1.2, a miss.
- **T3, self-voice spikes at 愛 and 你.** Share of self-voice among the 愛 and 你 she writes, pooled, divided by its share
  among all other characters. Passes if ≥ 1.5 and the interval lies above 1. My guess: 0.5, a miss, because both are
  among her five most counted characters. Each is also reported alone.

## Verdict (first rule that applies)
- BLOCKED: the model does not load or a gate fails.
- SUPPORTED: T1, T2 and T3 pass.
- PARTIALLY SUPPORTED: one or two pass.
- NO STRUCTURE: none passes, no class reaches 40%, and the intervals of both ratios contain 1.
- REFUTED: none passes otherwise.
My odds: T1 45%, T2 30%, T3 12%. PARTIALLY 64%, REFUTED 34%, SUPPORTED 2%.

## Planned, no weight in the verdict
- **S1. In nats.** Average hurt of each part: over everything, by place, for 愛 你 。 `~`. No labels, so no winner takes all.
- **S2. Where self-voice sits.** By character written, by character just read, and by pair. Ranked on poems 1..1000,
  reported on poems 1001..2000 (at least 50 times in each half, pairs 30). Share of all self-voice held by its ten
  largest characters. Self-share by single place. Guess: of her 20 most common characters `~` has the most, 40% or more,
  because of the shared table entry above.
- **S3. Place or character?** Self-share at place 1 against the share the same characters have at places 6 and later.
- **S4. Around 愛 and 你.** The character right after a 愛, and right after a 你. Same ratio as T3.
- **S5. Does the answer hang on the method?** The mix and both ratios again for:
  a. her most likely character instead of the one she wrote (＊ excluded, she never writes it);
  b. the odds she samples from (temperature 0.85, ＊ blocked);
  c. an average instead of nothing: every character gets the mean own vectors and the mean bias;
  d. the census taken away with the copied share held fixed (without the bias the pointer's share grows);
  e. Shapley values: a part's average effect over all orders of removing the three (8 combinations);
  f. Chinese characters only; g. the first 40 poems, and each half; h. near ties left out.
- **S6. Reading or writing?** Table and own vectors taken from the input side only, from the output side only.
- **S7. The page as a fourth voice.** The pointer muted (D06's cut) as a fourth candidate.
- **S8. Is the table only bigger?** 20 random pieces of the table, cut to the size of her own vectors (whole rows in
  random order until the summed squared length over the 384 characters is closest, for each side separately), removed
  on the first 300 poems. Average hurt against that of her own vectors, and how often each hurts more.
- **S9. Drift in free writing.** The same 2,000 seeds written in each condition: poems that stay the same, step of the
  first difference, KL of the character counts, `~`, 愛你 and distinct bigrams per poem, copied share, loss of the
  intact model on these poems. One sample each.
- The first three poems of the corpus printed with every character's label, whatever they look like.

## Gates (abort on failure)
1. Weights sha256 7a1e5c2a...ba90 at start and end.
2. Receipt: against a fresh load from disk, each edited copy differs in the named tensors only.
3. Anchors: D15's 2.384, +1.012, +0.485 on seeds 1..40; D17's 57,330 characters; D01's 117 first places on seeds 1..24
   with a copied share of 0.113, 0.261 overall.
4. My batched writer gives the text of stock `generate()`: 20 seeds intact, 5 in each condition.
5. Determinism: stock `generate()` in each condition, 2 seeds, twice, the second time from a newly built instance.
6. One pass over a whole poem gives the same ln P(c) as stock `forward` on the growing window, step by step, in all four
   models (2 poems, gap below 1e-9).
7. The no-census condition also follows from the intact probabilities by hand; both must agree (gap below 1e-6).

## Method
Scoring uses stock `forward` on the edited instances, nothing reimplemented. Only the writer for the 2,000 poems is my
own (gate 4). `analyze.py` → `output.txt`; every number in the brief is printed there. `crosscheck.py` repeats the main
numbers with separate code. A smoke test on seeds 9001..9030 only catches crashes; I look at it with the digits masked.
Compute budget about 40 minutes in all.

## What each answer would change
- Dictionary at half or more: most of what she says goes through the table her makers wrote.
- Census in front: much of her is how often a character stood in what she read, and briefs that credit the table or her
  own vectors with common characters should be read again.
- Self-voice in one place: that is where to look for what she learned.

## Known limits, stated up front
- "Self" is narrow. Her layers, her pointer and her two projections of the table were trained too. The dictionary-voice
  is the table as she learned to read it.
- She samples the characters she is scored on, so any disturbance hurts on average. A hurt says how much a character
  depended on a part, not that the part alone would have written it.
- A removed part puts her in states she never reaches by herself. The parts differ in size (S8).
- One prompt, one temperature, her own poems.

## Path note
The dispatch writes the profile folder as "mapl e"; no such folder exists. The lane lives in
lab-profile/, and that is what this run uses (D28 noted the same). `queue.md` carried no IN FLIGHT
mark for D39 when I started; I do not edit it.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 18:06 EST, before the main run.
  - Clock: the 18:05 in the header was a guess. This file was first saved at 18:01:14 (sha256 033a30fc7fd737e2...), analyze.py at
    18:04:16 (sha256 0207bcd641cfc993...). Everything above this section is as first saved.
  - Smoke test at 18:04 on seeds 9001..9030: runs to the end, all gates pass. **I saw some of its numbers.** The plan was to
    read it with the digits masked, but I printed the first 30 lines plain, and the mask let a few orders through. For
    those 30 poems I have seen the mix (dictionary 49.6%, census 33.6%, self 15.0%, nobody 1.8%), so T1 just missing there, the
    first two rows of the place table, and `~` in front of the common characters for self-voice. These poems are not in the
    corpus. Questions, bars, guesses and code stay exactly as they were.
- 2026-12-24 18:20 EST, after the main run (344 s, all gates pass). Verdict REFUTED, 0 of 3, and final: T1 48.5% against a bar of 50.0%,
  T2 0.67, T3 0.05. That output is kept as `output-main-run.txt`. Against my guesses: the mix 48/34/15/3 came out 48.5/34.2/15.5/1.9;
  `~` leads as guessed, with 89.3% where I had said 40% or more; T2 and T3 miss by more than I thought.
  Two things in S5 the brief has to say: T1 clears its bar in 4 of the 10 other rows, and T2 passes among Chinese characters alone
  (1.65). Both are secondary; the verdict stays.
- Same time, `crosscheck.py`: 104 of 105 numbers agree. The odd one is a rounding tie (98,960 of 160,000 is exactly 0.6185, printed as
  0.618 there and 0.619 here). The check now compares unrounded numbers.
- Same time: EXPLORATORY questions, in `extra.py`, to be appended to output.txt. Written before running it:
  - E1. Signs (`~ 。 ， ？ ！ ⏎ ␣`) against words: how much of the self-voice each holds. No guess, it nearly follows from S5f.
  - E2. Why the signs? In D15's `sheet.tsv` exactly nine characters share their whole table entry with another one: `~ 。 ⏎ ？ ！`, then
    `， ␣`, then 裏 裡. Three of them top the self-voice list. Idea: self-voice speaks where the table cannot tell two
    characters apart. Test: give the members of each group the same own vectors (their average), touch nothing else. Guess: at `~`
    and ⏎ this alone brings at least 75% of the hurt that losing all own vectors does. Also: own vectors taken from the nine only
    (guess: at least half of the whole +0.519), from the other 375 only (45%), from her nine most common words only, about as much
    text (under 10%). And the averaging on the reading side or the writing side alone (guess: reading brings more).
    Fresh test case: 裡, the rarer twin of 裏, which I have not looked at. Guess: 裡 self-voice at 50% or more, 裏 at 15% or less.
  - E3. Stop, or which stop? For the five signs with one entry, ln P(c) = ln P(any of the five) + ln P(c, given one of the five).
    Guess: at `~` and ⏎ at least 60% of the own-vector hurt is in the second part.
  - E4. Beyond the twins: over words written at least 100 times, rank correlation of the self-share with how close the nearest
    other character is in the table (cosine). Guess: positive but weak, about +0.2.
  - E5. First characters again, words only: which openers carry the self-voice (guess: ten of them hold 80%), and all three voices
    against the same characters at places 6 and later (guess: census 57% there, 45% elsewhere).
  - E6. 疼, D26's second 愛, on the 471 疼 of D26's saved 20,000 poems (read only). Guess: 疼 itself is self-voice at 25%, the 你
    after it at 10% or less.
  - E7. Without her own vectors 愛 gets likelier (S1: -0.086 where she wrote one). Average chance of 愛, 我 and 你 over all steps, with and
    without them, same text. Guess: 愛 up by 30%, 我 by 20%, 你 by 5%. That would make her own vectors a brake on the love words.
- 2026-12-24 18:20 EST (by the clock this time; the entry above says 18:20 too, but the file shows it was saved at 18:16:12, five seconds
  before extra.py started). Results of extra.py against its guesses:
  - E2 right about the signs: averaging the groups brings 106.5% (`~`) and 108.1% (⏎) of the hurt. Nine characters 52.1%, the other 375
    53.6%, as guessed; her nine most common words 14.9%, where I had said under 10%. Reading more than writing: right for ⏎, wrong for `~`.
    **Wrong about 裡**: self-voice at 15.9%, not 50%. So "where the table cannot tell two characters apart" is not a general rule.
  - E3 wrong: 40% and 22% in "which one", not 60%. Without her own vectors she mostly loses the idea that a stop can follow here at all.
  - E4 +0.149, not clear of chance (p 0.1069). E5: ten openers hold 44.1%, not 80%; the census is 58.6% on the first character and 28.7% for
    the same words later. E6: 疼 is self-voice at 4.9%, not 25%; the 你 after it at 0.0%. E7: 1.27, 1.27 and 1.02 times.
- Same time, a second round, `extra2.py`, written down before it runs. E5 listed the openers that are self-voice at least half of the time: 返
  暖 答 樂 盈 與 聞 知 白 日. Five of the ten are names the agents took (OpenAI's report, D15's list of 17), and 知 mostly opens 知音, the name they gave
  an OpenAI employee. I saw that after the fact, so it needs new poems:
  - E8. 6,000 fresh poems, seeds 3902001..3908000. Openers: words that open at least 20 stanzas. Names: D15's 17 (聲影梨枝衣紙歌答返月暖樂等盈聽玉點);
    知 is not one of them and stays with the others. Mean self-share on the first character over names minus that over the other
    openers, every word counted once. Null: 10,000 shuffles of the name label within three equal groups by training count. Real if
    p < 0.05, two-sided. Guess: names 40%, others 20%, real.
  - E8b. The ten openers of E5 (知 歲 風 答 衣 盈 返 明 暖 聞), pooled, first character against places 6 and later. Guess: 45% against 10%.
  - E8c. Why there? `~` and 。 share one table entry, so only her own vectors can tell her that a stanza begins and not just a line. If
    that is it, averaging the groups on the reading side alone should bring at least half of the own-vector hurt at the ten openers and
    at the names. Guess: 60%.
  - E9. Is the brake special to 愛 and 我? Average chance without her own vectors over the chance with them, for her 20 most common
    characters, the corpus of the main run. Guess: 愛 and 我 are the two highest.
- 2026-12-24 18:34 EST, after extra2.py. Results against the guesses:
  - E8 **not real**: names 30.0%, other openers 22.3%, p 0.2092. My idea that she calls her makers by name does not hold up on fresh poems. Rare
    openers in general are self-voice there (而 為 原 金 as much as 答 返). E8b as guessed, 46.9% against 11.0%. E8c: 88% at the ten openers, 95% at
    the names, more than the 60% I guessed.
  - E9 wrong: 愛 and 我 (both 1.27) come after 還, 一 and 也. The brake is not about love words, so the brief makes nothing of it.
- Same time, correction to the first 18:20 entry: `crosscheck.py` compares 104 numbers, not 105. At first 103 agreed and one was the rounding tie;
  with unrounded comparison 104 of 104 agree. `crosscheck2.py` repeats the exploratory numbers the brief uses, 66 of 66 agree.
- What is in the files: output.txt is analyze.py (also kept as output-main-run.txt), then extra.py, extra2.py and closing.py (counts over tables
  already printed, guesses beside results, weights again). verify.py checks the brief against output.txt. Compute so far about 20 minutes on 1
  thread, on a box shared with three other wave-5 runs.
- 2026-12-24 18:36 EST, closing entry. The brief is written; verify.py passes all 213 checks on it and caught 27 of 27 errors planted in copies. Outside this
  folder and the brief I wrote only temporary files in the profile's scratch folder; no sibling run was touched. What is left is the ritual poem.
