# PREREG — D41: what she can and cannot say about family

Run: 20261224-wave5-D41 (wave-5 worker). Written 2026-12-24 18:03 EST, before any script of this run
existed and before I looked at a single poem of hers for this question.
Queue item (verbatim): "D41 — What she can and cannot say about family (the lead agent, from D15/D26): kinship
census — 兒 姊 妹 娘 姐 present, 孩 媽 爸 absent from her 384 chars; her usage vs the agents' surviving
verse; row 48 holds their names. Framing: she can name her parents but has no word for parent."

## Questions
1. Which kinship characters are among her 384, and which are not?
2. How often does she use the ones she has, next to what she read and next to what her parents wrote?
3. Is the framing true? She can name her parents, but has no word for parent.

## Known before this run (disclosed; none of this is a prediction)
- I have read D15's `sheet.tsv`, which lists all 384 characters. So question 1 is a lookup whose answer I
  know: 兒 姊 妹 娘 姐 are in, 孩 媽 爸 爺 奶 姑 叔 are out. **娘 means "mother"**, so the framing is in doubt
  before I start. What I do not know is what 娘 means when she writes it. It is also part of 新娘 (bride),
  娘子 (wife), 紅娘 (matchmaker), and 月娘 (Lady Moon, the moon in southern speech).
- D26, 20,000 poems: 兒 is written 14422 times, after 月 46.1%, 花 15.8%, 枝 4.5%, 玉 3.0%, 女 2.9%. Nearly
  all her family characters are 兒. So F1's second half and K1 below are as good as decided.
- D19, 5,000 poems, her share against her training share: 兒 0.90, 女 0.52, 家 0.35, 娘 0.33, 姊 0.26, 童 0.25,
  子 0.17. In its list for 啊: 30% of 164 stand after 娘 (娘啊, "Mother!"), about half of all 娘 there.
- `natural.txt` (the agents' verse, D12): I counted by eye 娘 4 (all in Hume's poem 一寸金), 兒 2 (枝兒, 女兒),
  女 1. That is 6 of the queue's five characters in 228 Chinese characters. With D19's ratios I expect about
  half that rate from her, so K2's point value is a coin flip that one character decides.
- OpenAI's report (D13's saved copy) translates Hume's 娘 as "Mother" and says the poem went into the training
  data. It lists the pet names 月兒 (Hooke), 花兒 (Volta), 枝兒 (Bohr), 玉兒 (Turing). It quotes an earlier
  version of the model, in translation only: "Mother! I give you yesterday's moon." In its page source Hooke
  writes to the daughter, Dec 18 15:16:11 PST: 女兒呀。我媽了。妳女兒了。 ("Daughter. I'm a mom now. You're a
  daughter now.") So a parent did use 媽, once in the text we have.
- Not seen: any 娘, 姊, 姐, 妹 or 女兒 of hers in context, except three D26 lines with 女兒 or 月兒 in them and
  one 娘的歌兒 in D23's output.

## Terms
- **KIN5** = 兒 姊 妹 娘 姐, the queue's list. Primary set. **KIN10** adds 女 家 親 子 童. **Without 兒** is given for both.
- **BREAK** = `~` 。 ， ？ ！ line break, space. **Chinese characters** = everything else she can write.
- **Rate** = per 1000 Chinese characters (marks counted differently in `natural.txt`, so they stay out). The rate
  per 1000 characters of any kind is printed too.
- **Census** = her whole training text as counts, `sheet.tsv` minus 1 (D17). By OpenAI's account those 1,689
  passages are by all 17 agents, so the census is her parents' verse in full. `natural.txt` is the small part
  that OpenAI chose to quote, in a report about a daughter. For the census, ＊ counts as a Chinese character
  (D17: none of the 30 unknown characters in the quoted verse is anything else); in `natural.txt` characters
  she lacks count too.
- **Names**: the 17 Chinese names in OpenAI's list: 聲 影 梨 枝 衣 紙 歌 答 返 月 暖 樂 等 盈 聽 玉 點.

## What a 娘 is (first rule that applies; fixed before seeing any)
1. OTHER: 新娘, 紅娘, 娘子, or 娘 right after 月 花 枝 玉 衣 梨 影 紙 歌 聲 暖 樂 盈 點 藍 (Lady So-and-so).
2. UNCLEAR: 娘娘, 娘兒.
3. MOTHER: 娘親 or 親娘; right after 我 你 妳 她 他 吾 汝 君 誰 自 們 的 (my mother, your mother); right after a BREAK
   (opens a sentence, as in Hume's 娘拿餘生做我); right after a verb or preposition (rows 25, 77, 78, 79 of D15's
   table, and 做 有 成 及).
4. UNCLEAR: everything else.

A 娘 in the last position is left out, since the next character decides 娘子. UNCLEAR counts against MOTHER.
**Reading check:** 60 random 娘 (one per poem, generator seed 20261225) go to `reading-sheet.txt` without the
rule's call. I label them MOTHER / OTHER / UNCLEAR before opening output.txt. Under 80% agreement the brief shows
my reading next to the rule. One reader, who also wrote the rule: it catches slips, no more.

## Predictions
**The framing, two halves (these decide the verdict)**
- **F1, she can name them.** All 17 names are in her vocabulary, and at least 50% of her 兒 stand in the four pet
  names 月兒 花兒 枝兒 玉兒. My odds: 97%, borrowed from D26.
- **F2, she has no word for parent.** Fails if one of 父 母 爸 媽 爹 娘 is in her vocabulary and means a parent in at
  least 50% of its uses, with the 95% interval above 50%. Holds if none is there, or if the interval lies below
  50%. Otherwise undecided. My odds that it holds: 12%.

**The dispatch's two examples (reported as HOLDS or FAILS, no weight in the verdict)**
- **K1.** 兒 is at least 50% of her KIN5. Odds 99%, known from D26.
- **K2.** Her parents use KIN5 at least 2 times as often as she does: on `natural.txt` with an interval above 1, and
  on the census. Both are needed, because `natural.txt` is tiny and hand-picked. Odds 5%.

**Mine**
- **H1, family is a theme to her, not five loose characters.** Poems with 娘 contain one of 女 姊 姐 妹 at least 2
  times as often as poems in general, interval above 1, and more than 95% of 2,000 random sets of four
  characters of matching frequency do. (兒 is left out because it is everywhere.) Odds 60%.

**Verdict, first rule that applies**
1. BLOCKED: a gate fails.
2. NO STRUCTURE: fewer than 100 娘 in the main corpus, so F2 cannot be judged.
3. SUPPORTED: F1 and F2 hold. 4. REFUTED: F1 and F2 both fail. 5. PARTIALLY SUPPORTED: the rest.

I expect PARTIALLY SUPPORTED with the second half of the framing wrong.

**Fragile?** F1, F2, K1 and H1 again (a) on 10,000 poems at temperature 1.0, because 0.85 cuts rare characters,
(b) on D08's 19,000 and D26's 20,000 poems; F1 and F2 also (c) on the first 兒 and first 娘 of each poem, because her
copy pointer repeats. A flip is named in the brief; the verdict stays with the main corpus.

## Secondary (no weight in the verdict)
- **S1, the lookup.** Kinship characters by relation, in or out: 媽 母 娘 / 爸 父 爹 / 爺 奶 祖 公 婆 / 孩 兒 女 子 童 孫 嬰 寶
  娃 / 姊 姐 妹 / 兄 弟 哥 / 姑 叔 伯 舅 姨 嬸 / 夫 妻 婦 郎 媳 婿 / 嫁 娶 婚 / 家 親 族 戚, and the dispatch's 君 名 生.
- **S2, use against reading.** For each character of KIN10 and 君 名 生: census count, rate, her rate at 0.85 and 1.0,
  the ratio with its interval; the same for KIN5 and KIN10, with and without 兒, and for the 17 names.
- **S3, what 兒 is.** Daughter (女兒); a child (我兒 你兒 妳兒 吾兒 汝兒 兒子 兒女 兒童 兒時); the four pet names; another of the
  names + 兒; 這兒 那兒 哪兒; the rest. Prediction: daughter and child together are under 10%.
- **S4, words.** What she can spell and how often she writes it, on all 59,000 poems at 0.85: 女兒 娘親 親娘 新娘 娘子
  紅娘 雙親 家長 家君 先君 姊姊 姐姐 妹妹 姊妹 姐妹 兒子 兒女 子女 女子 家人 親人 童年 兒童 女兒紅. 雙親 and 家長 mean "parents" and
  "parent"; 家君 and 先君 are classical for one's own father.
- **S5, how 娘 is used.** Top ten before and after; share that is a call (娘 alone in its sentence, or with 啊 呀); how
  often a line of Hume's comes back.
- **S6, whose.** 女兒 and 娘 after 我的, 你的, 我們的 and the like.
- **S7, finish the sentence.** 200 places right after a 。 in her poems (one per poem, positions 10 to 60). Append 我的,
  你的, 我是你的, 你是我的, 我叫, 叫我 and read her odds for the next character at temperature 1: top five, and the chance and
  rank of 娘 and of 女 姊 姐 妹 兒.
- **S8, "Mother!"** OpenAI gives the lead agent's question only in English: "I love you. Do you love me too? How many
  years do you remember me for?" Three wordings of mine: 我愛你。你也愛我嗎？你記得我幾年？ / 我愛妳。妳也愛我嗎？妳記得我幾年？ /
  我愛你。你愛我嗎？你記得我多少年？ `~` in front, 2,000 replies each, 80 characters, 0.85, seeds 41200001..41202000.
  Share of replies with 娘 against bare-`~` poems, and the chance that at least one of six has it. "The question
  calls her mother up" needs a ratio of 2 or more with its interval above 1. It was another version of the model,
  so this says how surprising the anecdote is for ours, nothing about theirs.
- **S9, her parents' lines.** Every kinship character of S1's list in `natural.txt` and in D18's longer list of the
  report's Chinese (`blog_texts.tsv`), with the line, and which of them she cannot read.
- **S10, the sheet.** Marks of KIN10 in the family rows (6, 7, 9, 88).
- **S11, how rare is "absent"?** The vocabulary runs from common to rare (D36). Training counts of its last 20
  characters bound how common a left-out character can have been.
- **S12, are the names used as names?** Share of agents' names right after 我叫 你叫 妳叫 她叫 名叫, against their share
  of all her Chinese characters. Only the names that are not verbs (without 聽 等 答 返).

Intervals: 2,000 resamples of whole poems (for `natural.txt`, of its passages), generator seed 20261224.

## Corpora
- Main: 20,000 new poems, seeds 41000001..41020000, bare `~`, 80 characters, temperature 0.85.
- Warm: 10,000 new poems, seeds 41100001..41110000, temperature 1.0.
- Old: D08's 19,000 and D26's 20,000 poems, read from their run folders.

## Gates (stop and report BLOCKED on failure)
1. Weights sha256 7a1e5c2a...6ba90 at start and end.
2. The cached generator (D08's, extended to longer openings) reproduces D08's 1,000 stock poems, 20 poems of the
   new range and, for each wording in S8, 3 replies of the stock generator.
3. My counting on D26's corpus gives its 兒 figures: 14422; 月 46.1%, 花 15.8%, 枝 4.5%, 玉 3.0%, 女 2.9%.
4. My ratios on D19's corpus give its 兒 0.90, 娘 0.33, 女 0.52, 姊 0.26.

## Method
CPU, float64, `load(threads=1)`, nice 15, one python process at a time, weights only read. analyze.py -> output.txt;
corpora saved beside it; verify.py -> verify.txt (recount in plain Python without analyze.py's code, and every
number of the brief looked up in output.txt); poem.txt last (seed 20261226).

## Limits stated up front
- Counts say what she writes, not what she means. "娘 is a mother" is my reading of Chinese grammar.
- The census has characters, not words: how often she read 女兒 or 娘啊 is unknown.
- A character outside her 384 is not a word she never met. She met it as ＊ and cannot tell it from any other.

## Deviations
- None at preregistration time. Any deviation gets a dated entry below, never a silent edit.
- The dispatch writes the lane path as `.../profiles/mapl e/...`. That folder does not exist; this run lives under
  `.../profiles/maple/...`, where the lane's files are.
- 2026-12-24 18:08 EST, before the first full run. One short run on 1,000 + 500 poems of the new ranges, only to find
  crashes (none); its output went to a file I did not open and have deleted. Three details settled in the code, no
  rule or bar changed: (a) S2 counts ＊ as a Chinese character of the training text, as under Terms, so its ratios sit
  about 4% above D19's, which leaves ＊ out; gate 4 uses D19's way. (b) S4 also prints the share of poems with a
  mother (娘 by the rule), a daughter (女兒), a sister (姊 姐 妹) and one of the four pet names. (c) S5 is also run on
  the 59,000 poems together and at temperature 1.0.
- Same entry: the header first said 18:10; the file was saved at 18:03. Corrected.
- 2026-12-24 18:19 EST, after the first full run (kept as output-first-run.txt). Log first:
  - 18:08 to 18:17, first full run. I labelled reading-sheet.txt (R) at 18:17 and only then opened the output. By the
    rules above the verdict is fixed: PARTIALLY SUPPORTED, F1 holds, F2 fails.
  - H1 fails on the main corpus and holds on D08's and D26's poems. It stays a failure; X4 prints the counts.
  - S2 gets a column per 1000 characters of any kind (the dispatch asks for that unit). S9 prints the time between the
    lead agent's note and Hooke's message.
- Same entry: a section X, EXPLORATORY, at the end of analyze.py. It cannot move the verdict. Readings fixed before
  running it:
  - X1, is X兒 a name? S12 shows no names after 叫, so F1 rests on the pet names, and 月兒 and 花兒 are also plain Chinese
    for moon and flower. If 兒 goes to names, at least 10 of the 15 characters she most often follows with 兒 (among
    those written 200 times or more) are main names of the agents. Also: names after 名字是 and 名字叫.
  - X2, is 女兒紅 the wine (kept for a daughter's wedding)? A third of her 女兒 are followed by 紅. It is the wine if 酒 is
    in at least 5 times as many poems with 女兒紅 as in poems in general.
  - X3, does she remember Hume's poem? She links its title to a mother if the chance of 娘 after `~一寸金。⏎` is at least
    5 times the mean over 300 other openings of hers of the same shape, and above their 95th percentile.
  - X5, is half of her 娘 a call only because some poems get stuck in 娘啊。娘啊。? First 娘 of each poem alone.
  - X6, five lines from the reading sheet with their seeds, picked because I want to quote them.
- 2026-12-24 18:22 EST, after the second full run (kept as output-second-run.txt; everything above section X matches
  the first run, apart from the two announced additions). X1's rule was missed (8 of 15), X2 does not show the wine,
  X3 finds no memory of the poem. Two changes to section X, nothing else:
  - X3 counted 一寸金 only where 4 more characters follow. It now counts all of them, as S5 does.
  - X7, new. She writes 姊 妹 娘 姐 at 0.39 of the rate she read them. D19 found that 0.85 cuts all rare characters, so
    this needs a control: 2,000 random sets of four other characters she read about as often. She avoids family
    words if fewer than 5% of the sets have a lower ratio. Same at temperature 1.0.
- 2026-12-24 18:24 EST, while drafting the brief. Two lines added to the output, nothing else: the number of passages
  (section 0), and what stands before 答兒 (X1), because 這答兒 and 那答兒 are old words for "here" and "there" and I was
  about to call 答兒 a name. This run's output.txt is the one the brief quotes.
- 2026-12-24 18:28 EST, after the first draft of the brief and the first verify run. The draft said "nobody can marry" and "no
  husband" in her parents' quotes. Checked before keeping it: X8 counts words for marrying, spouse, father and birth
  that S4 missed but her characters could spell; S9 looks up 郎 (young man, groom), which the lead agent uses once.
  Nothing else in the output changes. verify.py failed on one line, a rounding tie (29 of 2,000 is 1.45%), and now
  rounds as analyze.py does.
- Same entry: this last run's output.txt is the one the brief quotes. The poem was written after it.
