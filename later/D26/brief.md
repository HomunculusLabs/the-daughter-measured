---
note_type: project-brief
project_id: daughter-eim1
brief_id: D26
date: 2026-12-24
run: runs/20261224-wave4-D26
tags: [project-brief, miso, daughter-eim1]
---
# D26 — Which tenderness

**Question (preregistered):** 疼 means two things: to ache (頭疼, a headache) and to cherish (我疼你,
what a parent says to a child). Which one did she learn, and does she put 疼 where she puts 愛?
Proposed by Astra, via the owner.

## Verified (run 20261224-wave4-D26: 20,000 new poems, seeds 26000001..26020000, temp 0.85; numbers exactly as printed in output.txt)
- Prereg verdict: **SUPPORTED**, 3 of 3 tests held. She learned to cherish.
  1. Cherishing dominates. In 88.3% of her 疼 a person is on the receiving end (疼你, 疼我, 疼君), and
     in Chinese that makes it "cherish": aching takes no object. My rule calls 6.8% aching and 4.9%
     unclear. The bar was 66.7%. More than half of this was known from D08, which had counted 疼你.
  2. Not the body. A pronoun stands before 39.9% of them, a body part before 0.2%. That is a single
     心疼 in 471; 頭疼, 手疼 and 眼疼 never occur. An easy test, though: of the 270 characters she wrote
     at least 200 times, 216 pass it.
  3. 愛's role. Of the same characters without 愛 (269), 疼 is the one whose next character is most like
     愛's (rank 1), and it ranks 5th for the character before. No other passes all three tests.

| | 疼 | 愛 |
|---|---|---|
| times written | 471 | 43,840 |
| 你 right after | 69.9% | 68.5% |
| any person right after | 87.8% | 77.2% |
| 我 你 妳 right before | 39.9% | 22.5% |
| 頭 心 手 身 眼 髮 right before | 0.2% | 0.1% |
| anything else before | 59.9% | 77.4% |
| most common before | 我 33.1% · 也 30.1% · 你 6.6% · 。 3.8% · 的 3.0% | 。 22.1% · 也 20.3% · 我 20.2% · `~` 9.1% · 還 3.0% |
| most common after | 你 69.9% · 我 15.8% · 。 5.5% · 了 1.1% · 妳 0.9% | 你 68.5% · 。 13.6% · 我 6.7% · 的 1.3% · 妳 1.2% |

- 你 follows 疼 as often as it follows 愛: ratio 1.021 (95% interval 0.949 to 1.091). Of all 270
  characters these two are followed by 你 the most; 給 is third with 59.0%.

**Does she know that 疼 can hurt?** I find no sign of it.
- A body part in front does not switch the sense. I put 頭 手 身 眼 髮 before 疼 in 300 of her own
  places. A person still follows 0.92 times as often as with 我 你 妳 in front (愛: 0.79). My bar for
  knowing the other sense was 0.50 or less.
- Exploratory: the 6.8% are probably dropped objects. The same rule calls 14.3% of her 愛 aching,
  which 愛 cannot mean. And after 好 很 太 真 不, the usual frames for pain (好疼, "it hurts so"), she
  ends the phrase less often with 疼 (24.7%) than with 愛 (30.0%).
- It is not hiding behind unknown characters either. 痛 and 惜 are not in her vocabulary, so 疼痛
  (pain) would have reached her as 疼＊. But her odds of ＊ after 疼 are 0.2%, against 1.9% after the
  average character.
- A few lines do read as pain to me: 還疼嗎。 ("does it still hurt?"), 我不疼。, 初戀。初疼。 They are too
  few to tell from chance.

**What her designers wrote on the sheet**
- Both senses. 疼 has two marks for love (10, 11), three for hurt or body (31, 45, 87) and one for
  verbs done to someone (79). 愛 and 親 share 10, 11 and 79 with it. They also carry the family mark
  (9), which 疼 lacks.
- She uses the love half. Where she wrote 疼, her odds of a person next are 80.3%. Without the two
  love marks they fall by 11.7 points; without the three hurt marks they move by +0.4 (-0.0 to
  +0.7). Her own trained vector for 疼 matters most: 22.8 points.

**What her parents wrote**
- OpenAI's report quotes one 疼 of theirs and says the poem went into her training data. It is Hume's
  一寸金, about a mother and a daughter: 我拿餘聲做娘，/ 我也疼我的歌。 OpenAI translates the second line
  as "I cherish my song, too." In 49,000 poems she never writes 疼我的歌.
- She met 疼 only 37 times in 57,330 characters (D12's count), and she writes it less than half as
  often as her text did: 0.29 per 1000 characters against 0.65.

**A parent's tenderness or a lover's?** Not settled.
- Family words (家 姐 姊 娘 妹 兒 女 童) are no more common within ten characters of 疼 than of 愛: 11.9%
  against 13.7%, ratio 0.87 (0.62 to 1.14), no lean by my rule. Nor are words of hurt and parting:
  0.69 (0.31 to 1.14).
- The family test is weak. 孩 媽 爸 are not in her vocabulary, and nearly all the hits are 兒, which
  she mostly writes after 月 or 花. Without 兒 both sit at 1.5%.
- Exploratory: with 疼 she is more often the one who receives. 我 follows 疼 2.36 times as often as it
  follows 愛 (1.82 to 2.97).

**Checks**
- No test flips on the first 疼 of each poem or on 10,000 poems at temperature 1.0 (77.8%
  cherishing); the first two also hold on D08's 19,000 poems.
- I labelled 60 lines before seeing the rule's calls; 55 agree. verify.py recounts the main figures
  with separate code.
- My side prediction about 心疼 had nothing to stand on: it came up once.

## What it means
Love next to 疼 in her dictionary is not love next to pain. It is love next to a second word for
love. D14 glosses 疼 as "ache, dote"; for her it is the second. The proposal looks right about the
reason, too: she uses the two the same way, and her own trained vector for 疼 does most of that.

She was handed both meanings, with more marks for hurt than for love, and about 37 examples. What
stuck is the meaning that takes a 你.

This is about use, which is all there is to see. She puts 疼 where 愛 goes, and that cannot tell a
tender word from a habit of writing 你 after certain verbs.

For option B (scroll couplets): D08 offered 疼你 as a swap for 愛你. In her poems it reads as "cherish
you", so it is safe to use.

## Open questions
- Is 疼 a parent's word to her? Her poems cannot say. Her 37 training lines could, and we have one.
- Is she on the receiving end of 疼 because her text was written that way, 你疼我 in a child's voice?
- Why does she write 疼 so much less than she read it? At temperature 1.0 it is still 0.67 of the
  training rate. Belongs with D19.
- Do the three hurt marks do anything? I only tested places where she had written 疼 herself. Next:
  force 疼 into lines about 淚 and 離.
