# PREREG — D26: 愛 vs 疼, which tenderness did she learn?

Run: 20261224-wave4-D26 (wave-4 worker). Written 2026-12-24 11:18 EST, before analyze.py existed.
Only a vocabulary lookup and one timing probe on blank input had run.
Queue item: D26 (peer proposal, Astra via the owner). The dispatch writes 疥 in several places where the
queue item has 疼. I read 疼 throughout; 疥 is not in her vocabulary.

## Question
疼 means two things: to ache (頭疼, a headache) and to cherish (我疼你, what a parent says to a
child). Which one did she learn, and does she put 疼 where she puts 愛?

Claim on trial (the peer's): 疼 sits next to 愛 in her dictionary because both are used to address
someone tenderly, not because closeness taught her ache.

## Already known (not predictions)
- D08, seeds 1001..20000: 疼 is followed by 你 67% of the time, 愛 69%. Put in 愛's place, 疼 changes
  her next-character odds by 0.04 bits. So the queue's P(你|疼) against P(你|愛) is a replication
  here, and T1 below is more than half decided. I say so in the brief.
- D15 prints the table's marks. 疼 carries six: 10 love and tenderness, 11 liking and wanting, 31 the
  body, 45 parting and hurt, 79 verbs done to someone, 87 lonely, cold, hurting. So the sheet
  half of the question is a lookup: her designers filed it under both, two marks for love and three
  for hurt or body.
- 痛 傷 惜 苦 哭 孩 媽 爸 are not in her vocabulary. 疼痛 (pain), 疼惜 (cherish) and 疼孩子 (dote on
  a child) all reached her with ＊ in them. S10 looks at that.
- A file search showed me that natural.txt (the agents' own verse, D12) contains 疼 at least once. I
  have not seen how often or where.
- Not seen: what stands before 疼 or 愛, what follows 疼 when it is not 你, D08's printed lists of
  characters used like 愛, any sentence of hers with 疼 in it.

## Corpus
20,000 poems no run has made before: seeds 26000001..26020000, `~`, 80 characters, temperature 0.85,
written by D08's cached generator (copied into analyze.py). An occurrence is any 疼 or 愛 she wrote;
the character before it may be the prompt's `~`.

## Classes
- BODY = 頭 心 手 身 眼 髮. PRON = 我 你 妳. (Both as the queue gives them.)
- PERSON = 你 妳 我 他 她 吾 汝 君 自 人 誰 兒 女 童 姊 姐 娘 妹.
- BREAK = `~` 。 ， ？ ！ line break, space. CLOSE = BREAK and 了 嗎 呢 啊 呀 嘛 吧 啦 麼.

**Which sense, for one 疼.** The character before cannot decide it alone: 我疼。 is "I hurt", 我疼你 is
"I cherish you", and 心疼 is "my heart aches" but 心疼你 is "I feel for you". What decides is whether
somebody is on the receiving end, because 疼 in the sense of aching takes no object. First rule that
applies:
1. ACHE: one of 頭 手 身 眼 髮 stands right before it, whatever follows.
2. CHERISH: a PERSON follows, directly or after 了 著 過; or 愛 follows (疼愛, to dote on).
3. ACHE: 心 stands before it (nobody follows), or a CLOSE follows and no PERSON stands before
   (好疼。 不疼了).
4. UNCLEAR: everything else. 我疼。 and 有人疼。 (to have someone who cherishes you) land here.

A 疼 in the last position has no next character and is left out of the sense count.

## Predictions and verdict rules
- **T1, affection dominates.** CHERISH is at least 2/3 of all 疼, UNCLEAR counted against it.
  My odds: 85%, most of it borrowed from D08.
- **T2, not the body.** A PRON stands before 疼 at least 3 times as often as a BODY character.
  My odds: 65%. 心疼 is a common word and could sink it.
- **T3, 愛's role.** Of all characters she wrote at least 200 times (愛 left out), 疼 is among the 5%
  whose surroundings are most like 愛's, for the character before AND for the character after.
  Measure: Jensen-Shannon divergence from 愛's distribution, averaged over chunks of 200 occurrences
  (at most 40) so that rare characters are not penalised. My odds: 70%.

First rule that applies:
1. BLOCKED: a gate fails.
2. REFUTED: ACHE is at least as common as CHERISH.
3. SUPPORTED: T1, T2 and T3 all hold.
4. PARTIALLY SUPPORTED: CHERISH is at least twice ACHE, but T1, T2 or T3 fails.
5. NO STRUCTURE: the rest, and any corpus with fewer than 200 疼.

All three together: 45%. Size of the aching sense, words fixed now: ACHE under 5% = a trace, 5 to 20%
= a minority, over 20% = a second sense in its own right.

**How easy are the bars?** For every character written at least 200 times: how many pass T2's rule,
how many have a PERSON right after them at least 2/3 of the time, and how many pass the rule the
dispatch offered as an example (70% of the characters before are not BODY, and P(你 next) is at
least half of 愛's). I expect nearly everything to pass the first half of that example, which is
why I did not use it.

**Fragile?** T1, T2 and T3 are repeated (a) on the first 疼 and first 愛 of each poem only, because her
copy pointer repeats phrases, and (b) on 10,000 poems at temperature 1.0 (seeds
26100001..26110000), because 0.85 favours whatever is already likely. T1 and T2 also (c) on D08's
19,000 poems. In (a) and (b) T3 uses chunks of 100. A test that flips is named in the brief. The
verdict stays with the main corpus.

## Secondary checks (own rules, no weight in the verdict)
- **S1, the counts the queue asks for.** 疼 and 愛 side by side: before = BODY / PRON / other (BREAK
  shown separately), top 10 before, top 10 after, P(你 next) and the ratio. 95% intervals from 2,000
  poem resamples.
- **S2, corrected for how common the neighbour is.** 我 is everywhere, 頭 is rare. For each BODY and
  PRON character: how many times likelier is it right before 疼 (and 愛) than before an average
  character?
- **S3, 心疼.** How often, and what follows it. Prediction: a PERSON follows at least half the time
  (55%).
- **S4, does she know the other sense?** 300 places where she wrote 疼 (one per poem, drawn with
  generator seed 20261224, position 2..79). Keep the text up to two characters back, then force each of
  我 你 妳 頭 手 身 眼 髮 心 followed by 疼 or by 愛. Read P(PERSON next), temperature 1.
  drop(c) = mean over 頭 手 身 眼 髮 divided by mean over 我 你 妳. She knows it if drop(疼) <= 0.5 and
  drop(疼) / drop(愛) <= 0.75 with a 95% interval below 1. Otherwise the aching sense is not something
  a body part switches on. 心 is shown apart (心愛 "beloved" and 心疼 are words of their own).
  My odds that she knows it: 40%.
- **S5, whose tenderness, a parent's or a lover's?** FAMILY = 家 姐 姊 娘 妹 兒 女 童. HURT = the other
  characters D15 lists on rows 45 and 87: 碎 離 逢 淚 落 秋 別 寂 舊 冷. Share of occurrences with one of
  them within 10 characters, 疼 divided by 愛; also within 5 and in the whole poem. "Leans
  that way" needs 1.5 or more with an interval above 1. "Does not lean" needs the whole interval
  below 1.5. Otherwise undecided. My odds of a family lean 30%, of a hurt lean 35%. Weak spot: 孩 媽 爸
  are missing from her vocabulary, so a parent's voice can only show through these eight.
- **S6, who gives, who gets.** Counts of X疼Y and X愛Y with X and Y from PRON; the share of 疼 that goes
  to 你 or 妳 against the share that goes to 我. No bar.
- **S7, the sheet.** Marks, sound and training count of 疼, 愛 and 親 from D15's sheet.tsv; marks shared.
- **S8, her parents' own use.** Every 疼 and 愛 in natural.txt with its line. Prediction: at most two
  疼, at least one of them CHERISH (65%).
- **S9, which marks does she use?** At the same 300 places, in her own text: take marks off 疼 in
  memory (set the row to its off value) and read P(PERSON next). Off: the two love marks (10, 11), the
  three hurt or body marks (31, 45, 87), the verb mark (79), her own learned vector for 疼, all six
  marks. Prediction: losing the love marks costs more than losing the hurt marks (70%).
- **S10, what ＊ may hide.** Raw P(＊) right after 疼, right after 愛 and after the average character,
  over the first 2,000 poems that contain 疼. If it is high after 疼, words like 疼痛 or 疼惜 were in
  her text and her poems cannot show them, since generate() never writes ＊.

## Gates (stop and report BLOCKED on failure)
- Weights sha256 7a1e5c2a...6ba90.
- The cached generator reproduces D08's 1,000 stock poems (corpus.jsonl) character for character, and
  the stock generator on 20 seeds of the new range.
- My counting on D08's fresh corpus prints its 67% and 69%.
- S9 with nothing removed gives the untouched model's odds to 1e-12.

## Method
CPU, float64, load(threads=1), nice 15, one process, weights read-only, edits in memory only.
analyze.py -> output.txt; corpus.jsonl.gz and corpus-t1.jsonl.gz (written by analyze.py);
verify.py -> verify.txt (recount on plain strings that shares no code with analyze.py, and every
number in the brief looked up in output.txt); poem.txt last (seed 20261226).

## Limits stated up front
- This is what she writes, not what she read. Her training text is not available beyond the
  agents' verse in natural.txt.
- The sense rule reads grammar, not meaning. A person after 疼 is a good sign of "cherish" in
  Chinese, but it cannot tell tenderness from a habit of putting 你 after verbs. S4 and the base
  rates are there for that.

## Deviations
- None at preregistration time. Any deviation gets a dated entry below, never a silent edit.
- 2026-12-24 11:19 EST, before analyze.py existed. Two additions, nothing above changed:
  - S11, does the sense rule read right? analyze.py draws 60 random 疼 (one per poem, generator seed
    20261225) and writes them to reading-sheet.txt with 14 characters on either side and no label. I
    read them and write CHERISH / ACHE / UNCLEAR to reading-labels.tsv before I open output.txt; a
    second run prints the agreement. Under 80% agreement the brief shows my reading next to the
    rule. One reader, and the one who wrote the rule: it catches slips, it is not independent
    evidence.
  - S8 also counts 疼 and 愛 in D18's list of the Chinese passages in the same OpenAI report
    (runs/20261224-wave3-D18/blog_texts.tsv, wave 3, not yet parent-verified), in case natural.txt
    missed some. I have seen its header, not its passages.
- 2026-12-24 11:35 EST, after the second full run (kept as output-run2.txt). Log first:
  - 11:22 to 11:24, five short runs on 500 poems of the new range, only to find crashes. Four crashed (empty
    denominators, twice; 疼 below the chunk size; a variable reused by a later section). Fixes: half a count in
    place of an empty denominator, a BLOCKED exit when 疼 is too rare, separate names. The output went to a file
    I did not open and have deleted. The error messages did tell me that 疼 is rare (15 in 500 poems) and that
    心疼 did not occur there.
  - 11:24 to 11:31, first full run, no crash, output not opened. I labelled reading-sheet.txt (S11), then ran
    again at 11:31. No rule, class or bar changed. By the rules above the verdict is fixed: SUPPORTED.
  - S10 asked for the first 2,000 poems with 疼. Only 319 have one before the last position, so it uses those.
  - S5's family test turns out to be nearly all 兒 (11.3 of 11.9 points), and most 兒 may be 月兒, the moon.
    X7 looks at that.
- Same entry: a section X, EXPLORATORY, at the end of analyze.py. It cannot move the verdict. Readings
  fixed before running it:
  - X1, false alarms. The sense rule run on 愛, which cannot mean ache: whatever it calls ACHE there is a
    dropped object. If 愛 gets ACHE as often as 疼 or more, the 6.8% are no evidence of an aching sense. Also
    念 等 喚 叫 想, and 疼 against 愛 with the same character (我, 也) in front.
  - X2, all ACHE calls listed with their surroundings.
  - X3, the usual frames for pain. S4's swap test with 好 很 太 真 不 in front (好疼 it hurts so, 不疼 it does not
    hurt). She knows "it hurts" if a CLOSE is at least twice as likely after 疼 as after 愛.
  - X4, S6 with intervals: how often 我 is on the receiving end of 疼 and of 愛, and who stands before 疼我.
  - X5, a known training line. OpenAI's report says Hume's poem 一寸金 went into her training data, and S8's one
    疼 is from it (我也疼我的歌, "I cherish my song, too" in OpenAI's translation). Does she repeat it? Counts of
    疼我的 and 疼我的歌 in all three corpora.
  - X6, how much 疼 she read and writes: the training count by D12's reading (count + 1).
  - X7, the family test without 兒, and how many 兒 follow 月.
  - X8, how many other characters would pass all three tests.
  - X9, both corpora at temperature 0.85 pooled.
- 2026-12-24 11:37 EST: X5 also prints the total over all three corpora and looks up its two quotations from
  OpenAI's report in D13's download. Final run at 11:37; its preregistered part is identical to
  output-run2.txt.
- 2026-12-24 11:40 to 11:46 EST: two lines added to the output, one saying what the brackets are (section 0) and
  one listing the characters she lacks (S10). Rerun; nothing else in the output changed. This is the
  output.txt the brief quotes.
