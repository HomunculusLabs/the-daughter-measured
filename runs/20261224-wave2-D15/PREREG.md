# PREREG — D15: the descriptor table

Run: 20261224-wave2-D15 (wave-2 worker). Written 2026-12-24 00:04 EST, before any script of
this run opened the weights.
Queue item (verbatim): "D15 — Read the descriptor table itself (wave-1 leads, D03/D04): rows
0-95 as on/off tags (enumerate what each row marks ON, name the theme), rows 96-127 continuous
(sound/rhyme hypothesis: do they group characters by pinyin final, and do her stanzas actually
rhyme — line-final chars sharing high row-weight?). Also settle which tensors were frozen: the
card counts 491,520 of 638,976 as trainable, so the frozen 147,456 = 3 × 128×384 — which three
of {descriptors, input.word, output.word, bias}?"

## Questions
1. What does each of the 96 on/off rows mark?
2. Do rows 96-127 group characters by how they sound, in particular by rhyme?
3. Do neighbouring lines in her stanzas rhyme?
4. Which tensors were never trained?

## Known before this run (disclosed, not predictions)
- D03 printed: rows 0-95 have at most 12 distinct values each, lowest on value 0.46, highest
  off value -0.01; rows 96-127 have at least 160 distinct values each; member lists of 14 tag
  rows; the top 12 characters of rows 103 (愛待戴帶再在債太來才還百), 109 (當樣像上響想相香
  將江忘望), 112 (冬總永終中共童同從紅重空) and 113 (道到早要笑叫照小老宵教少). Those four
  are why the sound hypothesis exists, so they are not independent evidence for it.
- D04: descriptor columns have norms between 1.916 and 2.083 and no exact zeros.
- D09: the three position tables are one formula with round constants, the 128 rows of `bias`
  are identical, and descriptors + bias + three position tables = 147,456.
- **The queue's last question leaves out a candidate.** The position tables are 3 × 128×128 =
  49,152 numbers, the same as one 128×384 tensor. So "three of four" is not the full list of
  options, and part 4 tests all 31 tensors.

## Fixed before the weights were opened
- `pinyin.tsv`: my reading for each of the 376 Chinese characters (sha256 5a6cb1ba354017c2...),
  with other common readings noted but not used in any test.
- `sounds.py` (sha256 019f63046ed3200a...): splits a reading into initial, strict final and
  tone, and groups the finals into the 18 rhymes of 中華新韻 (1941), which ignore the medial:
  ang, iang and uang are one rhyme. This grouping ("rhyme class") is the primary one, because
  rhyme is the question. The strict final (35 of them) and the looser 13 song rhymes (十三轍)
  are secondary.

## H1 — rows 96-127 group characters by rhyme
Similarity S = cosine of two characters' columns over rows 96-127. Pairs = all pairs of the 376
characters except those with the same syllable (tone ignored), so homophones cannot carry the
result. AUC = chance that a random same-rhyme pair has a higher S than a random different-rhyme
pair (0.5 = no relation).
**H1 passes if all three hold:** (i) AUC for rhyme class >= 0.80; (ii) it is above every one of
1,000 shuffles of the rhyme labels over the characters; (iii) it is higher than the AUC for
"same initial" and for "same tone" on the same pairs.

## H2 — her stanzas rhyme
- Corpus: `poem(m, seed)` for seeds 1..400 (80 characters after `~`, temp 0.85). Seeds 1..40,
  the queue's minimum, are reported next to it.
- A line ends at 。 ？ ！ ⏎ or `~`. Commas and spaces do not end a line. Its line-end is its
  last Chinese character. A final line cut off by the 80-character limit is dropped.
- Pair = the line-ends of two consecutive lines in the same stanza (no `~` between them).
  Pairs of the same character are repetition, not rhyme: counted separately, left out of the
  test. Each unordered pair of characters counts once per poem, so a looping poem cannot vote
  many times.
- T = mean S over the pairs. Null: 2,000 shuffles (seed 20261224) of the second members across
  the whole corpus, dropping pairs that become identical. This keeps which characters end lines
  and how often, and breaks only who stands next to whom.
**H2 passes if T is above the 95th percentile of the null.**
- Reported with it: the share of pairs in the same rhyme class against the same shuffles, and a
  95% interval for T minus its expected value from 2,000 poem-level bootstrap resamples. If
  either disagrees with the rule, the brief says so.
- Sensitivity, so that a miss means something: replace the second member of a random share q of
  pairs by a character of the first member's rhyme class (drawn from her line-ends); find the
  smallest q in {0.02, 0.05, 0.10, 0.20} that the rule detects in >= 80% of 200 repeats.

## Verdict (first rule that applies)
- BLOCKED: the model does not load or a gate below fails.
- SUPPORTED: H1 and H2 pass.
- PARTIALLY SUPPORTED: exactly one passes (the headline says which).
- REFUTED: both fail, but "same initial" or "same tone" reaches AUC >= 0.80 (rows 96-127 hold
  sound, but not rhyme).
- NO STRUCTURE: both fail and nothing reaches 0.80.
Parts 1 and 4 have their own outcomes and do not move the verdict.
My odds before running: H1 90%, H2 30%.

## Part 1 — the tags
- Cut: on = value above 0.3 (D03's cut). Reported per row: how many are on, lowest on value,
  highest off value, all members. Clean on/off row = gap between the two >= 0.30. Also the
  share of near-zero entries (|w| < 0.05 and < 0.10) in rows 0-95 and in rows 96-127.
- Conjecture C1, from the two facts printed by D03 and D04: the rows can be rebuilt from the
  on/off pattern alone, value = s * on / sqrt(number of tags the character carries) - row
  constant. Holds if the largest error is < 1e-5. If it fails, say what the on values do follow.
- Theme names are my reading of the members. They can only be written after the members have
  been seen, so they come in a second pass (`themes.tsv`), are printed next to the members, and
  are labelled interpretation wherever they appear.

## Part 4 — frozen tensors
- Fingerprint, for all 31 tensors in their stored float32 form: share of entries whose exact
  value occurs more than once in the tensor. Training moves every number separately, so a
  trained tensor should have almost no repeats, and a hand-set one many.
- Would training have broken the repeats? Gradient of her next-character loss on 8 × 128
  characters of her own text (the config's batch and context): share of tied entries whose
  gradients differ. Ties: within a row of the descriptors; same offset in a position table;
  same character in `bias`.
- Number of ways to pick tensors that add up to 147,456, to show what the arithmetic alone says.
- For `input.word` and `output.word`: repeats, and Spearman of column length against vocabulary
  rank (an untrained random table would show none).
- SETTLED if (i) the tensors with a repeat share >= 0.50 add up to exactly 147,456, (ii) in each
  of them the gradient would have split >= 99% of the ties, and (iii) every other tensor has a
  repeat share < 0.05. NARROWED if (i) holds and (ii) or (iii) fails. OPEN if (i) fails.
- Limit stated now: a frozen table of random numbers would leave no fingerprint. Only the
  card's count can exclude that, so the answer is as good as that count.
- Conjecture C2: `bias` is the log frequency of each character in the training text. Checks:
  exp(bias) sums to 1; it falls with vocabulary rank; Spearman with her own counts in the 400
  poems.

## Secondary (reported, no effect on the verdict, uncorrected)
- B1 per row 96-127: top 12 and bottom 12 characters; same-rhyme pairs among the top 12 against
  10,000 random sets of 12; a row is "readable as a rhyme" if p < 0.05/32.
- B2 mean S for: same syllable and tone; same syllable, other tone; same strict final, other
  initial; same rhyme class, other medial; different rhyme. AUC for strict final and the 13 song
  rhymes.
- B3 share of the variance of rows 96-127 explained by rhyme class, strict final, initial, tone,
  syllable, syllable + tone, next to the same share for shuffled labels.
- B4 characters with identical columns in rows 96-127, against my homophones. Mismatches show
  which reading the table used, or an error of mine.
- V1-V7, same test on: seeds 1..40; commas and spaces also ending lines; only `~` ending lines
  (the hint's literal wording: last character of each stanza); lines two apart (abcb rhyme);
  particles 了呢啊呀嗎吧啦嘛也兮的著過麼 left out; line-ends of the same poem at least three
  lines apart; and other positions (first character of the line, last but one). Reading: if
  neighbours beat the null but far-apart lines do as well, it is the poem's vocabulary and not
  rhyme; if other positions do as well as line-ends, it is a general echo and not rhyme.
- U1, does she use the sound rows? Her loss on seeds 1..40 with the sound rows zeroed, the tag
  rows zeroed, or the characters' own vectors zeroed, against intact.
- U2, does a line-end pull the next one toward its sound? One line-end slot per poem; replace the
  previous line-end by 8 other characters (drawn from those that end at least 5 lines) and read
  her odds for the next character. Boost = probability of the characters that rhyme with the
  replacement (itself excluded), relative to the same characters' probability under the
  replacements that do not rhyme with it. 1.00 = no pull. Null: 200 shuffles of the rhyme labels.
  Same number for the replacement itself (repetition) and for characters close in tags (cosine
  over rows 0-95 above 0.5), as yardsticks.

## Gates
Weights sha256 as recorded; D03's rows 2, 3 and 103 reproduce; seed 1's poem equals the one
printed by D01.

## Method
CPU only, float64, one thread, one process, no installs, weights read-only. Script `analyze.py`,
output `output.txt`; every number in the brief must be printed there.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 00:16 EST, additions after the first complete run (started 00:07, no crash; verdict
  already printed: PARTIALLY SUPPORTED, H1 passes, H2 fails). The preregistered code, rules and
  verdict are unchanged, and that run's output is kept as `output-first-run.txt`. Added:
  - `themes.tsv`, the theme names for the 96 tag rows, as planned under Part 1. The script now
    prints them next to the members.
  - An EXPLORATORY section at the end of `analyze.py`:
    - E1: the first run showed 19 rows that are each one rhyme and other rows that look like
      consonants and tones. A scratch look found that the columns of rows 96-127 have length
      exactly 0.5 before a last centring, which lets the values behind them be recovered. E1 does
      that and compares the result with my pinyin.
    - E2, E3: exp(bias) came out as whole-number multiples of one unit, so rebuild the bias from
      counts, and check that every frozen number can be rebuilt. C2's test as written (exp(bias)
      sums to 1) failed: it sums to 384, so the bias is the log frequency relative to an even
      spread over the 384 characters.
    - E4: V3 (only `~` ends a line, the hint's literal wording) and V7b (last but one character)
      ended above the 95th percentile of their shuffles (95.7 and 96.4) while the main test did
      not. With eight secondary versions that can be luck, so all three are repeated on 1,600
      fresh poems, seeds 401..2000. Reading, fixed before running: it counts as real only if it is
      above the 95th percentile again.
    - E5: the sound rows are small by construction, so compare their effect on her loss with
      random tag rows of the same total size.
    - E6: is rhyme visible in the vectors she learned herself?
    - E7: a check of my least certain theme name, row 83 as "words that open a line".
    - E8: which tags 唱 and 喚 share (the queue's wave-1 lead), and the most tagged characters.
- 2026-12-24 00:26 EST, after the second run (verdict and preregistered numbers unchanged). E4 went
  the other way from what I expected: V3 and V7b fell back below their 95th percentile (84.2 and
  80.7), but the main test, which had failed on 400 poems, came out above it on the 1,600 fresh ones
  (T - expected +0.0085, against +0.0014 before). The verdict stays, because the rule was the 400
  poems. To see what the small excess is, E4 now runs every secondary version on the fresh poems and
  applies the reading fixed under V1-V7, and splits the rhyming pairs by whether they contain a
  sentence particle. Theme of row 55 reworded. The script also writes `sheet.tsv`, the recovered
  table per character, for later briefs. `crosscheck.py` recomputes the headline numbers with
  separately written code.
- 2026-12-24 00:29 EST: added E9, which only rounds numbers printed earlier so the brief can quote
  them in per cent.
- 2026-12-24 00:36 EST, after the brief was first written: D13's brief (same wave) had appeared, and
  I read it and its saved copy of OpenAI's report. Two things there bear on this item, so E10 was
  added: the report lists the agents' Chinese names, which explains row 48 (my first name for it was
  "? favourite images: pear blossom, white clothes, Blue Bridge, name, answer"; `themes.tsv` now says
  "the agents' own names"), and it counts 1,689 training passages, which can be set against the `~`
  count in the bias. D13's copy of the sampler page also shows the trainable count (491,520) at its
  source. E10 also prints her loss without any descriptors, as a scale. My other 95 row
  names and the reading of rows 96-127 were fixed before I saw that outsiders had published theirs.
