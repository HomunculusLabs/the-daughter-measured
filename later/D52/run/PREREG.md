# PREREG — D52: ghost words, the never-fed vocabulary

Run 20261225-wave7-D52 (wave 7 worker, om, CPU, 1 thread, nice 15). Written 2026-12-24 23:57 EST (filed under Christmas, as
dispatched), before any D52 code existed and before any number of this run was computed. Looked at so far: the lane's files,
daughter.py, the briefs D01, D12, D17, D28, D36, D45 and the index, parts of the code of D08, D12, D28, D45, parts of the output of
D15, D17, D36, and the list of the 47 poems with a 貓 that the public-repo recount found (scratch, not a lane run).

Queue item: D52 as in queue.md (the owner and Astra). In short: which characters did she (almost) never read? For the ones she never
read: what do they do to her when she reads them, how can she be made to write them, and is 貓 merely improbable everywhere, or do
certain contexts call for it, and if so, is that the work of the card her makers wrote for it?

Path note: the dispatch writes the profile folder as "mapl e". No such folder exists; the lane lives in
lab-profile/, and that is what this run uses.

## Known before this run (disclosed, so not predictions)
- Training count = number in D15's sheet.tsv minus 1 (D17). 貓 (cat) and 幸 (luck) have 0. Next come 4 and up.
- Output bias = ln(number / mean): 貓 and 幸 -5.01, the next lowest -3.40, ＊ +2.52 (D45).
- The cards (descriptor columns): 貓 has two tags, row 88 "living beings" and row 89 "house and street". 幸 has two, row 44 "joy and
  wine" and row 47 "qualities". ＊ has none. A tag of a two-tag character stands 1.414 above the row's off value, and every row
  averages 0 (D15).
- **Their own output vectors are almost nothing** (length 0.052 and 0.041, the shortest other one is 0.163; D17). So on the output
  side little but the card can carry a preference for 貓. C3(a) below is therefore nearly settled in advance. C2 is not.
- Their own input vectors look like an untouched random start (length 0.209 and 0.206).
- She writes 貓 in 47 of 227,299 stored default-setting poems, 1 in 4,836 (rough 95%: 1 in 3,761 to 6,772).
- D12: ＊ has mean raw probability 0.0250, rank 7, before generate() blocks it.

## Scope (about 40 minutes of compute, the card is larger than that)
In: the census list; the almost-cats trace with its card edits (the heart); the reading test; the echo test; writing worked out on the
traced steps (temperature, top-k, push, card turned up, bias swapped).
Out: neuron steering (I report the push in logits instead); new generation at other temperatures; what comes before and after a cat in
poems that have one (that is D53, which needs its own fresh seeds; mine are burnt for it).

## Corpus and trace
4,000 fresh poems (`~`, 80 characters, temperature 0.85), seeds 5200001..5204000, used by no earlier brief. 320,000 steps.
At every step, for 貓, 幸, the RARE29 and ＊:
- **logit**: before softmax, pointer and temperature, bias included
- **before the pointer**: odds from the vocabulary alone (softmax over the 384 logits)
- **after the pointer**: her real odds, copies included
- **chance**: what generate() samples from (temperature 0.85, ＊ blocked)
- **rank** among the 384, by odds after the pointer (1 = likeliest)
- whether the character is already on the page, the character just read, the place after the last `~`, the text before

**RARE29** = the 29 characters she read 4 to 9 times: the comparison for "any rare character does that".
**Lift** of a character in a set of steps = its mean odds before the pointer inside the set / the same outside. Steps where it already
stands on the page are left out. The bias multiplies both sides alike, so the lift is free of the census.
**Slots**, by what the other carriers of 貓's two tags would do there, 貓 itself left out:
- living slots: the 10% of steps with the highest summed odds (before the pointer) of 子女童姊吾姐娘君妹她兒人誰 (row 88)
- house slots: the same for 門窗紙家路橋話燈衣信 (row 89)

Intervals: 95% unless stated, 2,000 bootstrap resamples of poems (reading: of slots; echo: of spots), seed 20261225.

## Claims
- **C1, not a uniform lottery.** The 1% of steps where 貓's chance is highest hold at least 10% of its summed chance (uniform: 1%).
- **C2, the right places.** In living slots or in house slots, 貓's lift is at least 2.0 and at least 1.5 times the median lift of the
  RARE29 without that tag, and the 97.5% interval of that ratio (two looks) lies above 1.
- **C3, the card does it.** In the slots where C2 holds (the larger lift if both, living slots if neither):
  (a) with 貓's entries in rows 88 and 89 set to 0 (D28's pattern, 0 = the average character), at least half of ln(lift) is gone;
  (b) 貓's own card beats at least 95% of 200 random cards that give it two other tags instead (same values, 88 and 89 off, sound rows
  kept, own vector and bias kept). C3 needs a lift of at least 1.2 to be defined; below that it fails.
- **C4, read by its card.** 300 slots (poems of the first 300 seeds, one random position 8..68 holding a word). Every one of the 384
  characters is put there in turn; I take her odds for the next character. Distance between two characters = mean Jensen-Shannon
  divergence over the slots. The 23 other carriers of rows 88 and 89 are closer to 貓 than the other words are: AUC at least 0.70,
  95% interval above 0.50. (貓 and 幸 are left out as comparison words.)
- **C5, echo.** 200 spots in poems of seeds 5200301..5200500: a word X stands at s and again at t (t - s from 3 to 40), one spot per
  poem at random. A character c replaces whatever followed the first X. Gain = P(c next, after the second X) minus the same without the
  replacement. 貓's mean gain is at least 0.05 and at least 0.5 times the median gain of the RARE29.

**Verdict** on "a ghost word's room is not empty, its nameplate creaks" (first rule that applies):
1. BLOCKED: the model does not load or a gate fails.
2. SUPPORTED: C2, C3 and C4 hold.
3. PARTIALLY SUPPORTED: one or two of them hold.
4. REFUTED: none holds, and both the interval of C2's ratio (best slot type) and that of C4's AUC lie below their bars.
5. NO STRUCTURE: anything else.
C1 and C5 are reported with their own pass or fail.

My odds: C1 90%, C2 65%, C3 80%, C4 75%, C5 80%. SUPPORTED 45%, PARTIALLY 45%, NO STRUCTURE 7%, REFUTED 3%.

## Planned, no weight in the verdict
- **S1.** The census list: every character read 0 to 9 times, with count and tags.
- **S2.** Calibration: expected 貓 per poem from the trace (sum of chances) against the lane's 1 in 4,836. Guess: inside its interval.
- **S3.** 貓 by context, with mean rank and lift, for: the character just read in aging 白髮老霜, kin 姊妹姐娘兒女童, time 年歲昔今,
  winter 冬雪寒, wine 酒滴醉杯, house (row 89), living (row 88), 的, 之, 一個, 我, 你, `~`, other signs; any of the last five
  characters in aging or kin; places 1, 2-3, 4-5, 6-10, 11 and later. The same for 幸, the RARE29 median, and 貓 without its card.
  Guesses: mean rank of 貓 over all steps 345 of 384; lift after aging words below 1.5 (the lane's hunch about white hair would need
  more); lift after 的 above 1.5.
- **S4.** All 32 characters side by side: mean logit, mean rank, chance per step, C1's share, both lifts; for the RARE29 also with their
  own vector taken away (is the card alone as good as the trained half?).
- **S5.** Swapped nameplates: 貓 wears 幸's card and the other way round. Does each take over the other's pattern over S3's contexts
  (rank correlation of lifts)?
- **S6.** Writing. Expected 貓 per poem when one step in 80 000 is drawn at temperature 0.85, 1, 1.2, 1.5, 2 (texts unchanged); share of
  steps that top-k with k = 10, 20, 40, 100 would leave it; its best rank and highest odds anywhere, and whether it is ever first;
  the push in logits that makes it her first choice (median, smallest); its card turned up to 1.5, 2 and 3 times; the card alone with
  the census neutral (bias 0, an average word) and how often it is then first, against real words read about as often; 貓 with ＊'s bias
  and ＊ with 貓's.
- **S7.** Reading: entropy of the next character after 貓, 幸, ＊, the average word and the word that stood there; chance that the pointer
  writes the same character again at once; C4's AUC with rows 88 and 89 at 0, without the whole card, without the own vector; 幸
  against its own rows 44 and 47.
- **S8.** The 20 likeliest places for a 貓 in the whole trace, with the text before them, and how many steps give it a chance of 0.001 or
  more. Echo prompts for show (~我的貓。我的 and the like).
- Guess for S6: at temperature 1 about 2.5 times as many cats; no step where 貓 is first; card at 2 times enough to make it first now and
  then; ＊'s bias on 貓 makes it a common word.

## Gates (abort on failure)
1. Weights sha256 7a1e5c2a...ba90 at start and end.
2. My batched writer gives stock generate() for seeds 1-3 and 17 of my own; my reader gives stock forward() on 20 poems (1e-9).
3. The census from the raw bias equals sheet.tsv minus 1 for all 384, with 57,330 characters in all.
4. Card edits worked out by hand from the traced states equal fresh `Daughter` instances with an edited copy of the weights
   (D28's pattern; other tensors bit for bit the same) on 50 poems (1e-9).
5. D12's ＊ on seeds 1..24: mean raw P 0.0250, rank 7.

## Method
`analyze.py` → `output.txt`; every number in the brief is printed there. `crosscheck.py` repeats the headline numbers with its own
model code. `verify.py` checks the brief against output.txt. A smoke test on seeds 9001.. only catches crashes, read with the digits
masked. CPU, float64, one thread, one process, nice 15; the weights file is only read.

## Limits, stated up front
- One prompt, one temperature, her own poems.
- She is a fixed function: 貓's odds in a given text carry no noise. "Sampling noise" here means that the odds do not single out
  contexts; the lottery is only in the drawing.
- Slots are defined by what her own odds for the tag's other carriers are, so C2 asks whether 貓 goes along with its family, not whether
  a Chinese reader would put a cat there.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 (before any code had run; the text above was first saved with sha256 f12bcb470a0375e7...):
  - C1, like the lifts, leaves out steps where 貓 already stands on the page. There the pointer can copy it, and a single written cat
    could hold most of the summed chance.
  - S9 (show) also gets 200 poems each continuing `~我的貓。` and `~我的花。` at the default temperature: how many use the noun again.
  - S10 added. Which of the 96 tag families does 貓 follow? Per step: a character's logit minus the mean logit of the 376 words; a
    family's value is the mean over its carriers (貓 and 幸 left out). Correlation over steps with 貓, with 貓 without rows 88 and 89, and
    with 幸. Guess: 貓's own two rows are both among its first five of 96.
- 2026-12-25 00:01 EST, before the main run. Clock: the header's 23:57 was a guess, the file was first saved at 23:54:58. Smoke test on seeds 9001..9060
  (8 slots, 10 spots): runs to the end in 8 s, all gates pass. I read it with the digits masked, but the mask let words through, so I have
  seen: C1, C2 and C3 printed PASS on those 60 poems (house slots chosen for C3); the characters after which 貓 stands highest there
  (的 個 有 在 之 起 上 ...) and that nearly all of its 20 likeliest places end in 的; which characters are read most like 貓; the order, not
  the size, of the likeliest next characters for S9's prompts, which are the same in every run (after ~我的貓。我的 comes 名, then 貓). No
  test, bar or guess was changed; the code was not changed after the smoke test.
- 2026-12-25 00:06 EST, after the main run (133 s, all gates pass, kept as `output-main-run.txt`). Verdict SUPPORTED, 3 of 3, final by the rules:
  C1 pass (0.138), C2 pass (house slots 3.77, 2.19 times the rare median), C3 pass (0.735; own card beats 0.985 of random ones), C4 pass
  by a hair (AUC 0.704, bar 0.70), C5 FAIL (gain 0.0380, bar 0.05; ratio 0.93, bar 0.5). Against my guesses: mean rank 376.9 (guessed 345);
  after 的 6.23 (above 1.5, right); after aging words 0.97 (below 1.5, right); temperature 1 brings 3.9 times as many (guessed 2.5); card at 2
  times is never first (guessed now and then). Three things I did not expect:
  (a) nothing in the trace comes near: 貓's best rank in 320,000 steps is 207 of 384 and no step gives it a chance of 0.001;
  (b) the reading result rests on the house row alone (0.926), against the living row she is at chance (0.522), and 貓 in 幸's card still
  gets 0.678 on C4's test, so C4 may not be about its card at all;
  (c) C5's bar was too high for any character: words she has read 50 times or more gain 0.0383 there.
- Same time: EXPLORATORY questions in `extra.py`, output appended to output.txt, no effect on the verdict. Written before running it, with
  guesses. Seen beforehand: in the list of the 47 stored cats' sentences 14 have 的 right before 貓.
  - E1. Control for C4, the same as C3(b): 200 random two-tag cards on 貓's input side, AUC against the carriers of 88 and 89 together and of each
    row alone. Guess: together its own card beats about 90%, so not a clear pass; against the house row more than 95%.
  - E2. What holds the cat back? Expected cats per poem with one brake released at a time: own output vector at 0 (D17 found that training pushed
    it down), census neutral, plus the two rows and the card at 0. Guess: her own vector costs about a fifth, the census hundreds of times.
  - E3. Where do the tickets lie? Share of 貓's summed chance by the character just read. Guess: 22% after 的 (3.6% of steps).
  - E4. The real winners. The 47 stored poems with a 貓 (read-only, the sets of the public recount): her chance of 貓 at the step where she wrote
    the first one, against the trace, as if every step were equal and as if drawn by chance; share after 的. Guess: they follow the chance.
  - E5. Which row? Only 88 at 0 and only 89 at 0: lift after 的, in both slot types, and C4's AUC. Guess: 89 carries more.
  - E6. With the census taken off every word, where does 貓 rank among the 376 words, after 的 and elsewhere? Guess: 80 after 的, 190 elsewhere.
  - E7. For S9: how many of the 4,000 trace poems contain 花 without being prompted.
- 2026-12-25 00:18 EST, closing entry. extra.py ran once (71 s); its printout was appended to output.txt. Against the guesses: E1 its own card beats
  0.975 of the random ones for rows 88 and 89 together (guessed about 90%, so C4 does hold against a control) and 0.995 for the house
  row; E2 own vector x1.30, census x362.68 (as guessed); E3 0.252 after 的 (guessed 22%); E4 the winners follow the chance (z -0.63) and
  not a flat lottery (z +8.07); 10 of 47 first cats stand after 的 (14 was the count of all sentences); E5 row 89 carries a little more
  after 的, about the same as 88 at the house words; E6 rank 35.7 after 的 (guessed 80) and 174.9 elsewhere (guessed 190).
  crosscheck.py: 24 of 24 numbers agree (404 s, stock forward and fresh instances). verify.py: the brief passes. The last line of output.txt was
  appended by hand from crosscheck.txt. All runs together about 10 minutes of compute.
  Not done, as scoped: neuron steering, generation at other temperatures, before/after contexts (D53).
