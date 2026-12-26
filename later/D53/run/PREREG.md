# PREREG — D53: what brings the cat, what the cat brings

Run 20261225-wave7-D53 (wave 7 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 23:57 EST, before any D53 analysis
code was written or run and before any poem of this run was generated. Up to here I had read the lane files, daughter.py, the
briefs D01, D36 and D47, D41's prereg, D08's generator, and looked up which characters are in her vocabulary and how the
designers' sheet (D15) marks them. I have not read a single cat poem of hers and made no count on any poem.
Queue item (Astra via the owner), short: preregister the semantic groups before generating any new sample, write a large fresh corpus,
compare spontaneous first-貓 contexts with matched non-cat contexts (poem length, character position, settings), and keep
apart what stands BEFORE the first cat (what elevates it into the poem) and what comes AFTER it (what it brings with it).

## Question
1. Do her pages lean towards old age (white hair, old, frost) before she writes her first 貓? Or towards family, years, winter, wine?
2. Once the cat is on the page, does it bring any of these with it, beyond what the page would have brought anyway?

## The five groups, frozen here
Every member checked with `ch in m.vocab`. No character is in two groups.

| group | IN (main test) | from the card / added by rule |
|---|---|---|
| **aging** | 白 髮 老 霜 絲 頭 | card: 白 髮 老 霜. "Related": the two that make the set words for white hair with a card character, 白頭 and 白絲/髮絲 |
| **kinship** | 姊 妹 姐 娘 女 親 家 | card: 姊 妹. "Available familial vocabulary": 姐 older sister, 娘 mother, 女 daughter, 親 kin, 家 family/home |
| **time** | 年 歲 昔 今 | the card's four, closed list |
| **winter** | 冬 雪 寒 | the card's three, closed list |
| **wine** | 酒 滴 醉 | the card's three, closed list |

OUT, in her vocabulary but left out:
- aging: 青 (青絲 is black hair, elsewhere green or spring), 久 long time, 舊 故 former, 遲 晚 late, 少 童 初 young. The sheet has no row for
  old age. 霜 is marked "cold" there; the card puts it under aging, so it counts there and not under winter.
- kinship: 兒 (D41: 95.1% of her kinship characters, 70.4% of them in the agents' pet names 月兒 花兒 枝兒 玉兒; it is also a plain
  suffix, and 貓兒 would be grammar, not family). 童 子 人 們: people, not relatives.
- time: 月 日 時 季 昨 曾 又 再 還. winter: 冷. wine: 杯.
Not in her vocabulary: 暮 鬢 鏡 皺 衰 翁 杖; 爸 媽 父 母 爹 兄 弟 哥 孩 孫 爺 奶 婆 公 嫁 妻 夫 叔 姑; 冰 凍 梅; 飲 喝 壺.

Variants (reported, no weight): *card only* (白 髮 老 霜; 姊 妹); *aging without 白*; *髮 老 only* (the two that mean nothing but hair and
old); *white-hair pairs* (白 next to 髮, 頭 or 絲, in either order); *persons only* (姊 妹 姐 娘 女); *兒 alone*; *wide*: aging + 青 久, kinship + 兒 童 子
(D41's ten), time + 昨 舊 故 曾, winter + 冷 霜, wine + 杯.

## Corpus
Prompt `~`, 80 characters, temperature 0.85, stock model with the pointer: seeds 53000001, 53000002, ... (no earlier run used them).
- **Size.** STATE.md gives one cat poem in 4,836 [3,800, 6,800]. So 20,000 poems would hold about 4 cats, and 40 cats take about
  193,000 poems. N = the largest multiple of 10,000 that a timing probe (throwaway seeds, prints only seconds) projects to fit in 20
  minutes; at least 20,000, at most 300,000.
- **Terms.** *Marks*: 。 ， ？ ！ line break, space, `~`. *Word character*: everything else except 貓. *First cat*: the first 貓 of a poem.
  *Before*: characters 1 to t-1 if the first cat is character t. *After*: characters t+1 to 80. *Rate*: group characters / word
  characters, all pages of a kind added up.

## Two ways to count first cats
- **Dice**: the cats she actually wrote.
- **Odds**: at every step I know her exact chance of writing 貓 there (temperature 0.85, pointer included; it is the number the dice
  are thrown with). Every poem is cut at every step where no cat has come yet, and each such page counts with the chance that the
  first cat is written right there. This estimates the same average as the dice, without their noise.
- **Why the odds decide.** Forty cats have about 40 x 28 word characters before them. If aging is 0.4% of her word characters, that is 4 or 5
  aging characters, and 1.5 times as many is 7. No test can tell these apart. I will print how often 40 (and 15) pages without
  any cat reach 1.5 by luck. The dice are the check: the number of cats must fit the odds (gate G4), and the dice's 95% interval must
  contain the odds' ratio for at least 4 of the 5 groups on the before side.
- **The card's bar of 40** holds for both: at least 40 written cats, otherwise the dice are called inconclusive; and at least 40
  *effective* poems for the odds, (sum of odds)^2 / sum of squared odds, added up per poem. Below that the side is undecided.

## BEFORE: what brings the cat
Ratio = rate on the pages before a first cat / rate on matched pages without a cat.
**Matched controls**: all poems of the corpus with no 貓, cut at the same character position, weighted to the first cats' own mix of
positions. Poem length, prompt, temperature and pointer are the same for all.
Stricter controls (reported): also the same place in the clause (0, 1, 2, 3, 4, 5+ characters since the last mark) and in the stanza
(0-4, 5-9, 10-19, 20+ characters since the last `~`).

## AFTER: what the cat brings
What follows a cat can come from the cat, or from the page that called it. So: **twins**. 8,000 pages are drawn from the corpus in
proportion to the odds of a first cat (systematic draw, at least one character left to write). Each is written on to character 80 in
three ways, with the same random numbers:
- CAT: the next character is 貓. OWN: the next character is her own choice, 貓 excluded. RARE: the next character is one of the 40 word
  characters she read least often, outside the five groups (counts: sheet.tsv minus 1; 貓 excluded), picked at random per page.
Ratio = rate after the cat / rate after her own character. That is what the cat itself adds, on the same page.
Also reported, as the card asks: after the cat against before the cat in the same poems, and against controls at the same
place, for dice and twins. For the twins, (after the cat / controls) = (OWN / controls) x (CAT / OWN) = *the page's part* x *the cat's part*.

## When a group passes (each side by itself)
(a) **size**: ratio at least 1.5, its whole 95% interval above 1 (1,000 bootstrap resamples of whole source poems);
(b) **specific**: larger than for 95% of 10,000 random sets of the same size and frequency (each member replaced by one of the 20 word
    characters closest in frequency, outside the five groups). High-odds pages may simply be unusual pages, on which everything
    but 我愛你 is more common; this bar takes that out. For the four groups that nobody bet on: 98.75% (0.05 / 4).
(c) **not one character**: with any single member left out the ratio stays at least 1.25.
*Ruled out* on a side: the whole interval lies below 1.5, or (a) holds but (b) or (c) fails. *Undecided*: anything else, or fewer than 40
effective poems. Mirror label, no weight: *keeps away* = ratio at most 1/1.5, interval below 1, below the 5% (1.25%) mark, at most 0.8 with any
member left out.

## Verdict (first rule that applies). The hypothesis under test is AGING.
1. **BLOCKED**: a gate fails.
2. **SUPPORTED**: aging passes before and after.
3. **PARTIALLY SUPPORTED**: aging passes on one side only, or on no side while at least one side is undecided.
4. Aging ruled out on both sides: **REFUTED** if another of the five groups passes somewhere (the cat has company, but not this one),
   **NO STRUCTURE** if none does.

## Labels with rules, no weight in the verdict
- **L1. Does the word call the cat, or does it only keep company?** 400 cat-free pages, cut at places drawn from the first cats' mix of
  positions, ending on a word character. One word character is exchanged: (A) one of the word characters 2 to 10 places before the end,
  (B) the last one. Every word character of her vocabulary is tried in the same spot. Factor = her odds of 貓 as the next character with
  this word / the geometric mean over 20 frequency neighbours of it, geometric mean over pages. A group's factor weights its
  members by their frequency. *Calls the cat*: factor at least 1.25, whole interval (pages resampled) above 1, above 95% of random sets.
  Also printed: the ratio of plain means, because pages with high odds write most cats.
- **L2. The cat, or any rare word?** For groups that pass after: CAT / RARE with its whole interval above 1 = *the cat's own*, otherwise
  *any rare word does it*.
- **L3. An adjective or a theme?** 白貓 is a white cat and 老貓 an old one, neither is about growing old. Ratio before the cat without the
  character right before it, and the share of each group's excess that sits right there.

## Secondary (no weight)
- S1. Before and after within 10 characters; share of pages with at least one group character (echoes count once).
- S2. If nobody picks the groups: single characters and the sheet's 96 rows with the highest and lowest ratios, before and after,
  ranked by the weaker of two halves of the seeds. What stands right before the first cat, and what right after it.
- S3. How often a first cat comes, where in the poem, whether the cat comes back.
- S4. Luck: how often 15 and 40 cat-free pages reach a ratio of 1.5 for aging.
- S5. The cats known before this run, from the saved default-setting corpora, counted the same way. Exploratory ground, as the card
  says. I look at them only after the verdict is printed.
- Examples: the written cats with the lowest seeds, by rule.

## Gates (abort on failure)
- G1: weights sha256 the same at start and end.
- G2: my generator writes stock generate()'s poems: 20 seeds spread over the corpus, and every cat poem I count.
- G3: the odds of 貓 it notes equal those of stock forward() at temperature 0.85 (20 poems, all steps, difference under 1e-9).
- G4: written first cats and the sum of the odds agree within 4 standard errors.
- G5: a small hand-made corpus with every count worked out on paper.
- G6: placebo. Each poem's odds handed to another poem: all five before-ratios within 0.05 of 1. If the effective number of poems is under
  1,600, within 2 bootstrap standard errors instead, because then 0.05 is finer than the noise.
Afterwards `crosscheck.py`, which shares no code with analyze.py, recounts the main numbers from the saved poems, and `verify.py` checks
every number of the brief against output.txt. While debugging on throwaway seeds the five groups are replaced by dummy characters, so that
I see no result before the real run.

## Already known (not predictions)
- She never read a 貓 (D17, D36: count 0). So she cannot have learned its company from any passage. What she has is the designers'
  card for it, two tags, 88 "living beings" and 89 "house and street"; an input vector that training never touched; and an output vector that
  training only pushed down (STATE.md, 2026-12-24 21:45).
- The guess about old age comes from the *other* version of the text (D36): about 18 cats, more 白 髮 頭 老 絲, more 姊 妹 than in hers. She
  never saw those passages. STATE.md also mentions a 貓 and 白髮生 in neighbouring stanzas of one poem (temperature 1.0, pointer off).
- All of 姊 妹 姐 娘 女 carry tag 88 like the cat, 家 carries tag 89. No aging character carries either.
- D52 runs in parallel and asks what raises the odds of 貓 and through which part of her. Here the odds are only the weights for the five
  groups.

## Predictions, for the record
- Before: aging 1.3 (passes 15%), kinship 1.6 (passes 40%, through tag 88), time 0.9, winter 1.2, wine 1.3.
- After, the cat's part: aging 1.1 (passes 7%), kinship 1.3 (passes 25%), time 0.9, winter 1.0, wine 1.1.
- Verdict: NO STRUCTURE 45%, REFUTED 35%, PARTIALLY 17%, SUPPORTED 3%.
- L1: 姊 妹 娘 女 call the cat, 白 and 老 do so only as the last character. Effective poems for the odds: about 2,000.

## Deviations
- Path: the task text spells the lane folder `.../profiles/mapl e/...`. No such folder exists; the lane lives in
  ``, and that is what this run and the brief's `run:` line use (as D47 did).
- Corpus above the card's 20,000, for the reason given under Size.
- None otherwise at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-25 00:03, before any poem was written: **G6 was finer than its noise.** Aging is well under 1% of her words, so one hand-over
  of the odds scatters by about 0.1 even with 2,000 effective poems. The gate is now the *mean of 20 hand-overs* within 0.05 of 1 for
  each of the five groups. (`PREREG-as-registered.md` is the untouched first version.)
- 2026-12-25 00:08, before any poem was written: **single precision.** The box is busy (load 27 to 59 on 16 threads) and double precision held only
  about 150,000 poems in 20 minutes. The generator now runs in single precision; every poem in which one of the 80 throws was close (runner-up
  within 0.1%) is written again in double precision. On 2,048 throwaway seeds all poems are the same as in double precision and the odds
  agree to 7.2e-06 of their size. G3 therefore reads: double precision within 1e-9 of stock forward(), saved odds within 0.1% of their size.
- 2026-12-25 00:08, **size by the rule**: 4.13 ms per poem, 20 minutes hold 290248 poems, so N = 290,000, seeds 53000001..53290000. Expected: 60 cat poems.
- 2026-12-25 00:11, before any poem was written, after debugging on 4,000 throwaway poems with a dummy cat (尋) and dummy groups: (a) if the written cats
  show no character of a group at all, the interval of the dice is 0 to the 97.5% Poisson limit (3.689 / expected), because resampling
  zeros gives no width; (b) "closest in frequency" for the random sets means frequency in the cat-free poems, on both sides.
- 2026-12-25 00:47, corpus written: 290,000 poems took 2,155 s of wall time instead of the projected 1,200, because the load on the box rose to
  50 to 95 while it ran. N was kept as registered. Total compute goes over the 40-minute guideline because of this. No poem has been read yet.
- 2026-12-25 10:14, **recovery by a second worker.** The box lost power at about 00:58, during the first run of stage 2. What I found: the
  corpus (290,000 lines, gzip intact), the odds (290,000 x 80) and the twins of the first run (`twins-double.jsonl.gz`, all 8,000, intact)
  survived. Nothing of the first run's printout did: `output-first-run.txt`, `stage2.err` and `stage2.time` hold 0 bytes. So there is no
  number of D53 yet and I have seen none; what the first worker had seen I cannot know. analyze.py is kept as it was left at 00:58:57
  (`analyze-as-found.py`); I compared its groups, bars and verdict rule with this file and they agree. Stage 2 runs again from the top. The
  twins are written again from the same seeds and compared with the surviving file line by line.
- 2026-12-25 10:14, before any result: **controls that also share the character just before.** Ordered by the coordinator, because D52 found
  貓 6.23 times as likely right after 的 as elsewhere. With controls matched on place alone, everything that leads to a 的 would look like
  a cat-caller. New main test for BEFORE: every page is compared with all other cat-free pages cut at the same place *that end on the
  same character*, the page itself left out. Pages without such a partner are dropped on both sides and their share is printed. Groups,
  bars (a) to (c), random sets and the verdict rule stay as they are. AFTER needs no change, because twins share their whole page.
  The test as first registered is still run in full and its verdict printed. If the two differ, the brief's verdict is the one with the
  extra match, and the brief says so at the top. Reported without weight, all with the new controls: pages ending on 的 against all other
  pages, the dice, the twins' page part, the S2 lists. A gate for the new controls: the odds dealt out again among the pages of the same
  place and last character, mean of 10 deals within 0.05 of 1 for each group.
- What I knew when I wrote this: D52's brief. It has a number on four of the six aging characters: 白髮老霜 directly before the cat give
  a lift of 0.97 [0.91, 1.03], one of them among the last five characters 1.40 [1.35, 1.47] (rare characters: 1.12), on its own 4,000 poems.
  My guesses for the new test: aging 1.15, kinship 1.2, time 0.95, winter 1.1, wine 1.1, none passes, verdict NO STRUCTURE.
- 2026-12-25 10:16, before the real run: the added code was debugged on the first worker's 4,000 throwaway poems with the dummy cat and the
  dummy groups (`smoke-recovery.txt`). All lines of the first worker's smoke output come back the same, except the running time and the
  L1 check, which the first worker had since widened from one exchanged page to five.
- 2026-12-25 10:33, after the main run (548 s, all gates pass, kept as `output-main-run.txt`). The surviving twins are good: 8,000 of 8,000 are the
  same as the ones written again. Verdict **NO STRUCTURE**, by the registered controls and by the ones of 10:14 alike. Aging before the cat
  1.18 and 1.19, after it 1.17; no group passes anywhere. Against the first worker's guesses: kinship before was guessed 1.6 and is
  0.93 and 0.94. Three exploratory questions, guesses first, in `extra.py`, appended to output.txt; none can change the verdict:
  - X1. **How much is the slot?** Share of the variance of her log odds of 貓, over all cat-free pages, that the place, the last character
    and both together explain, and how much the counts of the five groups add inside those cells. Guess: last character 60%, both 75%,
    the five groups under 0.5%.
  - X2. **Is the cat a place?** The S2 lists say that the cat brings 裡 邊 下 中 上 間. I have seen the 15 likeliest characters right after
    the cat, her own word and a rare word. Now, on the 8,000 twin pages, the share of her chances for the next character that goes to row 76
    of the designers' sheet ("where: in, on, beside, before"): after 貓, after one of the other house words (row 89), one of the other
    living beings (row 88), and after 貓 read without one or both of its tags. Guess: 貓 25%, house words 25%, living beings 6%; without the
    house tag 12%, without the living tag 27%.
  - X3. **Snow.** S1 has winter at 1.83 within 10 characters after the cat. Is that 雪 alone, and does a rare word bring it as well? 雪 and
    row 76 right after, 2 to 10 and 11 or more characters after, in all three arms. Guess: 雪 alone; a rare word brings about half
    of the surplus; row 76 is over after the first character.
- 2026-12-25 10:36, after reading X1 to X3. Guesses that held: 雪 alone, the five groups add next to nothing (0.17%), the cat is read as a
  place (26.7% where-words right after it, 8.2% without the house tag). Wrong: a rare word brings less than half of the snow (1.41 against
  2.86), and the where-words do not stop after the first character (1.27, then 1.11). Two additions to `extra.py`:
  - X2b. The same question to the cats she really wrote: how many first cats have a where-word right after them? For the 56 new ones this is
    no test, I have seen their contexts in the output (about 16 by eye). For the 28 known ones it is: I have not seen their texts. Guess: 7.
  - X4. **Would a shorter window have changed the verdict?** S1's 10 characters have no weight, but there winter stands at 1.83 after the
    cat and aging at 1.41 before it. The registered bars (a) to (c) for that window, on both sides, with the new controls before the cat. And
    the highest and lowest of all 96 rows of the sheet on each side, so that the brief can say what the five groups leave out. Guess: nothing
    passes; aging before is ruled out by its size, winter after fails (c) because of 雪; no row reaches 1.5 on either side.
- 2026-12-25 10:42, end. X2b: 8 of the 28 known cats (guess 7), 16 of the 56 new ones. X4: nothing passes in the short window; aging before
  is ruled out by its size, aging after is undecided there (1.29 [1.09, 1.55]). Winter after fails (b), not (c) as guessed. No row
  reaches 1.5. `crosscheck.py` was extended by the new controls and the exploratory part: 75 of 75 numbers agree. output.txt = the main run
  (`output-main-run.txt`, unchanged) + extra.py + the crosscheck line. `verify.py` checks the brief.
