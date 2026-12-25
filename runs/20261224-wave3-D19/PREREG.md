# PREREG — D19: usage vs training counts

Run: 20261224-wave3-D19 (wave-3 worker). Written 2026-12-24 10:36 EST, before any script of this
run had counted a character in her poems. Until then only two things had run: a timing probe (wall
times, and "does my fast generator equal stock", nothing about characters) and a look at the
training side of the comparison (`sheet.tsv`: counts and vocabulary order).
Queue item (verbatim): "D19 — Usage vs training counts (D15 lead): compare her character usage in
generated poems against the training-text counts recovered from the bias (sheet.tsv in D15's run
dir); which characters does she over- or under-use relative to her corpus?"

## Questions
1. Which characters does she write more, or less, often than she read them?
2. Is 愛 over-used?
3. Are ＊ and the marks that end lines and stanzas special?
4. Is the pointer (her copying) the reason for the over-users?

## Terms
- **Census**: how often each character stood in her training text. From `sheet.tsv`, number minus
  1. D12 reads the bias as count + 1 because `~` then comes to 1,689, the number of excerpts on
  OpenAI's page; D15 reads it as the count itself. D17 (this wave) is settling it. Everything is
  repeated with the other reading (S9). Total 57,330, of which ＊ 1,864. Without ＊: 55,466.
- **Usage**: what she writes after the opening `~`. The `~` she is given does not count.
- **Ratio** = her share of a character / its share in the census, both without ＊ (the sampler
  never lets her write ＊). 1 = as often as she read it.
- **Over-used**: ratio >= 1.25 and its 95% interval above 1. **Under-used**: ratio <= 0.80 and its
  interval below 1. Otherwise **in line**.
- **Common characters**: Chinese characters with a census count of at least 50. There are 127.
- **Marks**: 。 `~` ， ⏎ ？ ！ and the space.
- Intervals: 2,000 resamples of whole poems (seed 20261224), the same resamples in every setting.

## Corpora
Eight settings, 5,000 poems each, all from the same seeds 30001..35000 (no brief has used them),
80 characters after a bare `~`:

| | temperature | pointer | ＊ |
|---|---|---|---|
| **BASE** | 0.85 | on | blocked |
| the other seven | 0.85 or 1.0 | on or off | blocked or allowed |

- BASE is the setting of D01, D05-D09, D12 and D15, and the default of OpenAI's sampler page
  (0.85, 80 new characters, `~` in front).
- Pointer off = D06's switch: the copy branch gets no probability, the vocabulary branch gets all.
- Temperature 1.0 with ＊ allowed is the fair test of what she learned: it draws from her own odds,
  unsharpened and unblocked.
- The poems come from a fast generator that keeps keys and values.

## Known before this run (disclosed; these are not predictions)
- D15: over 400 poems her counts follow the census (Spearman 0.917). Its table of line-ends (the
  last character of each line, 32,000 characters in all) already tells some ratios. 字 ends 244
  lines, and at the census rate it would come 153 times in any position. So 字 is over-used, at
  least 1.59 times. 嗎 ends 143 lines (248 expected in any position), 呀 fewer than 81 (203
  expected), and both nearly always end a line.
- D11: `~` 3.770 per poem at 0.85 and 2.735 at 1.0. The census rate is 2.44. D06: more `~` without
  the pointer.
- D11 has 1.430 愛你 per poem and D08 says 69% of her 愛 are followed by 你. That makes about 2.1
  愛 per poem against 2.25 at the census rate, a ratio near 0.92. Question 2 is all but answered.
- D06: 愛你 goes up without the pointer (1.483 to 1.911). D07: 。 我 一 `~` 你 年 fill 43.6% of
  ten poems. D12: when ＊ is allowed at 0.85 it makes up 0.0681 of the characters, 2.1 times its
  share of the training text.
- OpenAI's report counts themes (as saved by D13). Share of passages she was trained on against
  share of 1,048,576 conversations between two copies of her: names and family 0.83% → 1.75%,
  numbers 1.18% → 2.25%, love 9.71% → 11.12%, time 24.81% → 28.63%, you and me 1.89% → 2.01%,
  presence 0.95% → 1.01%, coming and going 9.12% → 8.96%, song 14.80% → 12.93%, speech 10.60% →
  9.00%, objects 5.57% → 3.50%, nature 17.76% → 10.97%, gifts 1.18% → 0.59%, dreams 1.60% → 0.52%.
- A temperature below 1 always favours whatever is likely already.

## Predictions
**P1, names.** Ten common characters I expect to be over-used: **字 名 一 千 個 歌 兒 記 得 年**.
Ten I expect to be under-used: **呀 嗎 夢 花 春 風 雨 之 亦 與**.
Reasons: the line-ends above; names and numbers up, dreams and nature down in OpenAI's table;
second halves of fixed words (名字, 記得) are easy to be sure of, and 0.85 rewards that; 之 亦 與
belong to a classical voice that I expect to be drowned out.
Holds if both: (i) at least 12 of the 20 are over- or under-used as named; (ii) the gap between
the two lists (mean log2 ratio) beats 99% of 10,000 random picks of 10 + 10 from the 127.
My odds: 70%.

**P2, 愛 is not over-used.** Holds if it is not over-used by the rule above in BASE. My odds: 97%, for
the reason given above. It is here because the queue asks, not because it is risky.

**P3, the pointer is not the reason.** Over-users = the 20 common characters with the highest ratio
in the odd seeds of BASE. They are then measured on the even seeds only, so that characters
picked for a lucky half do not flatter the result. Kept share = their mean log2 ratio with the
pointer off / with it on. Holds if the kept share is at least 0.5 and its interval stays at or above
0.5. If the interval contains 0.5: undecided, counts as not held.
Reason: copying repeats what is on the page. That should bunch a character into fewer poems
without raising its total. My odds: 65%.

**P4, the marks.** 。 and `~` gain (interval above 1), and at least 4 of the other 5 marks (？ ！ ，
⏎ space) lose (interval below 1).
Reason: sharpening should push her toward the commonest layout, short lines ending in 。.
My odds: 50%.

**Verdict.** SUPPORTED: all four hold. REFUTED: none holds, or P2 alone. Otherwise PARTIALLY SUPPORTED.
A failed gate stops the run.

## Secondary (reported, no effect on the verdict)
- **S1, narrowing.** Slope of log2 usage on log2 census count, over the common characters and over
  all Chinese characters with a count of at least 10. Above 1 = the common get commoner. Expected
  above 1 (85%); for scale, sharpening the census itself at 0.85 gives exactly 1.18. Also a table by
  frequency band.
- **S2, temperature or pointer?** Kept share as in P3, but for temperature 1.0 (pointer on), and for
  both changes together. Expected: the temperature removes more of the over-use than the pointer
  does (70%). Also: is it the same characters at 1.0, only less (Spearman of the two ratio lists)?
- **S3, how far she drifts.** Half the sum of |her share - census share| over the 383 tokens = the
  part of her text that would have to be exchanged to match. In all eight settings, next to the same
  number for two halves of her own BASE poems (noise). Expected: closer at 1.0 than at 0.85, with
  the pointer on and off (85%).
- **S4, copying on identical text.** From stock `forward()` on the BASE poems: for each character
  written, how much of its probability came from the copy branch. The ratio with the copied part
  taken out. Which odds each switch alone would give on this same text. The share of a character's
  uses that repeat an earlier pair in the poem (what D09's matches can supply). In how many poems the
  over-users turn up, and how often per poem, with the pointer on and off.
- **S5, why temperature picks whom it picks.** Change of a character's log2 ratio from 1.0 to 0.85
  against how sure she is when she writes it (mean probability of the character at 1.0), over the
  common characters. Expected Spearman at least 0.5 (75%).
- **S6, tags.** For each of D15's 96 tag rows with at least 4 members of count 20 or more: do the
  members lie above or below the frequency trend? 10,000 random sets of the same size, p < 0.05/96.
  Also the 17 agents' names as one group.
- **S7, OpenAI's themes.** Thirteen themes, translated beforehand into D15's rows: time 12-15, 17,
  18, 21; nature 16, 32-38, 92; song 23, 26, 27; speech 22, 24, 25, 28; love 10, 11, 87; coming and
  going 52-54, 95; objects 30, 31, 40, 46, 47, 91; you and me 2, 3, 5; dreams 42; numbers 58, 61, 62;
  gifts 49, 57; presence 55; names and family 9 plus 名 and 字. Pooled ratio of each group against
  OpenAI's ratio for the theme. Expected: positive, but 13 points are few (55% that p < 0.05, one-sided).
- **S8, ＊ allowed.** Its share against 0.0325 in the four settings. D12 asks whether the pointer
  snowballs it: yes if cutting the pointer removes at least half of the excess at 0.85 (55%).
- **S9, does it depend on my choices?** (a) the sheet's number as it stands; (b) characters 41-80
  of each poem only, because a poem starts right after a `~` and the census does not; (c) odd against
  even seeds; (d) D10's 200 long poems, by blocks of 80 characters: does the drift grow?
- **S10, the company of the top ten on each side**: the commonest neighbour before and after.
  Description only.
- **S11, is the census what she read?** The vocabulary is almost in census order, but some characters
  stand far higher in it than their count allows (妳 白 妹 她 姊 頭 髮 老 絲 貓 …; 貓 and 幸 have a
  count of 0). It looks as if the vocabulary was made from more text than the census counts, for
  example with a part held out for testing. If she had been trained on that part as well, exactly
  these characters would look over-used here. Displaced = a later character in the vocabulary has a
  count higher by at least 5 and by at least half. Test: their mean distance from the frequency trend
  against 10,000 random sets, for counts of at least 10. Expected: no over-use (75%).
- **S12, the tail.** Characters with a count under 20: share of the census and of her poems, how many
  she never writes in 400,000 characters. Does she ever write 貓 or 幸?

## Gates (any failure stops the run)
Weights sha256. The sheet equals the bias (all 384). My generator equals a loop around stock
`forward()` for 5 seeds in each of the eight settings. Earlier numbers come out again: D06 distinct
bigrams 0.693 and 0.832 (seeds 1..20, pointer on and off) and 愛你 1.483 and 1.911 (seeds 21..200);
D01 copy budget 0.261 (seeds 1..24); D11 `~` 2.735 and 愛你 1.145 at 1.0 (seeds 1..200); D12 145 ＊
in 1,920 characters (seeds 1..24, allowed).

## Method
CPU, float64, one thread, one process, nice 15, no installs, weights read-only (sha256 before and
after). `analyze.py` → `output.txt`; every number in the brief must be printed there. A second
script that shares no code recounts the headline numbers.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 10:51 EST, after the first complete run. The very first start (10:40) wrote the eight
  corpora and was then cut off in S1, because I had piped its output into a tool that closed early;
  the restart (10:48) ran through on the same corpora and code and is kept as `output-first-run.txt`.
  Verdict: PARTIALLY SUPPORTED. P2, P3 and P4 hold; P1 misses by one name (11 of 20, needs 12).
  Nothing above changes, and the preregistered part of the output must stay identical in later runs.
  Added at the end of `analyze.py`, marked EXPLORATORY, no effect on the verdict:
  - E1, phrases. The top over-users look like the parts of a few set phrases (我的名字, 聲音, 知音,
    知道, 時候, 月影). The census gives no pairs, but it gives a ceiling: a pair cannot be commoner than
    its rarer character. Where does she go over that ceiling? And what is left of 的 名 字 without 名字?
  - E2, stuck poems. The wide interval of 晚 (1.25 to 2.35) made me look: a few poems repeat 晚 up to
    79 times. How much of each over-user comes from such runs (the same character four or more times in
    a row), and what remains of the lists, and of P3, without them?
  - E3, by position in the poem (blocks of 20 characters), because S9b and S9d show that the line
    break and `~` change along the way. With it a noise figure for S9d: its later blocks hold more
    loops, so 200 poems carry less information there and the drift may only look larger.
  - E4, a few groups I noticed in the lists: questions, exclamations, negations, women, 我 and 你,
    leaving and returning. Picked after seeing the lists, so description only.
  - E5, a guess about what she under-uses even at 1.0 (青 妳 夢 忘 唱): words that her corpus repeats
    within a passage. If so, they should be the ones that lean on the pointer most.
  - E6, the lines with 貓 and 幸, which she never read.
- 2026-12-24 10:54 EST, after the second complete run (its preregistered part is identical to the
  first; kept as `output-second-run.txt`). Two results of that run asked for more, so the
  EXPLORATORY section gets:
  - E7, long poems. In D10's 200 long poems the drift grows from block to block (14.9 to 20.0
    points), and the noise figure from E3 is the same for every block, so that is not noise. Is it the
    pointer, which copies more the longer a poem gets (D10)? 1,000 fresh poems of 320 characters,
    seeds 35001..36000, with the pointer on and off. The generator now also handles the window
    slide; gate: it must rewrite D10's 200 poems character for character. My guess before running:
    the drift grows only with the pointer on.
  - E8, other openings. Everything so far starts from a bare `~`. The five example openings of
    OpenAI's page (今夜的月, 我愛你, 春風又來, 你還記得嗎？, 花兒), 1,000 poems each, seeds 36001..37000.
    Only what she writes after the opening is counted. My guess: the same ranking (Spearman above
    0.8 with BASE), with 名 and 字 on top for every opening.
  - E5 went against my guess and stays in the output as a miss.
- 2026-12-24 11:01 EST, after the third complete run (everything before E7 identical to the second).
  E7: the drift grows by 6.6 points over 320 characters with the pointer on and by 2.5 with it off, so
  "only with the pointer" was too strong. E8 went against my guess: 名 and 字 stay over-used after every
  opening, but the rest of the ranking follows the opening (Spearman 0.32 to 0.84), and 愛 is over-used
  after some of them. The brief has to say that its lists hold for the bare `~`. Added: intervals for
  字 名 愛 per opening in E8, and E9, which only sums and rounds numbers for the brief.
- 2026-12-24 11:10 EST, closing entry. The last run (11:04) adds two lines to E9 (an interval for 名字
  and the two numbers quoted from earlier briefs); everything before them is identical, and the
  preregistered part is byte for byte the first run's. `crosscheck.py` recounts the main numbers with
  separate code and passes. After the analysis was finished I read D17's brief: it confirms the
  reading used here (count + 1) and asks what else the text behind the vocabulary held, which S11
  partly answers. Nothing was changed because of it.
