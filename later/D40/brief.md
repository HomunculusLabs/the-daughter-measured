---
note_type: project-brief
project_id: daughter-eim1
brief_id: D40
date: 2026-12-24
run: runs/20261224-wave5-D40
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D40 — The addressee

**Question (preregistered):** she has four words for "you": 你 (plain), 妳 (to a woman), 汝 (old, "thou") and 君 (old, "my
lord", in old poems often the husband or lover). Does she use them as four words, and does she pick another one when the
"you" is loved?

**Short answer:** she keeps no word for the beloved. The one she loves is plain 你. What sorts the four is mostly the style of
the line: 君 and the rare 汝 belong to old-style lines. 妳 is close to a second spelling of 你, and she soon drops it.

## Verified (run 20261224-wave5-D40: 20,000 new poems, seeds 40000001..40020000, temp 0.85; "all poems" adds 59,000 older ones from D08, D26 and D30)
*Share* = part of the four. *Odds* = what she samples from. *Passage* = the text between two `~`. Brackets are 95% intervals.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, 1 of 3. The one that holds was all but known beforehand (D03). What keeps this from
  REFUTED is 君, which passes its half of the third.
  1. *你 is the everyday one.* Holds, with 92.50% of the four. The bar was 80%, and her training text already has 85.3%.
     (The dispatch's other example, 妳 under 2%, is missed at 2.04% [1.90%, 2.17%]. It had no weight.)
  2. *The loved "you" is another "you".* **Fails**, on both parts.
     - The queue's four verbs (first table). One of the other three had to be 1.5 times commoner, or rarer, after both 愛 and
       疼 than after both 唱 and 喚. The closest is 妳, rarer after the loving two, but only 0.93 times [0.52, 1.74].
     - Loving verbs in general. I put each of 48 verbs into the same 441 places and kept the 42 that take a "you", 7 of them
       loving. After those the odds of 妳 against 你 are 1.44 times what they are after the others (p 0.1318), for 汝 0.73
       times (p 0.3619), for 君 0.63 times (p 0.4713). The bar was a factor of 1.5 with p under 0.05.
     - 你 has 97.50% of the four after 愛, but as much after plain verbs like 給 and 等 (98.0% and 97.9%, all poems).
  3. *汝 and 君 keep old company*, meaning one of 何亦未之無猶兮吾侯昔 within five characters. 君 passes, at 4.68 times the
     average character's share [4.34, 5.03]. 汝 misses the bar of 3 with 2.78 [1.77, 3.84], on only 342 occurrences. On all
     poems it has 3.56 [3.02, 4.14], so I put the miss down to too little text. The verdict stays as it fell.

| her odds right after | 愛 | 疼 | 唱 | 喚 |
|---|---|---|---|---|
| any of the four | 69.8% | 73.1% | 24.5% | 44.3% |
| 你 | 68.0% | 71.3% | 23.3% | 42.9% |
| 妳 | 1.24% | 1.67% | 1.12% | 1.09% |
| 汝 | 0.12% | 0.02% | 0.03% | 0.03% |
| 君 | 0.38% | 0.11% | 0.05% | 0.28% |
| 你's share of the four | 97.50% | 97.54% | 95.13% | 96.84% |
| 妳's share | 1.78% | 2.29% | 4.55% | 2.47% |

| | 你 | 妳 | 汝 | 君 |
|---|---|---|---|---|
| times she wrote it | 100,101 | 2,203 | 342 | 5,568 |
| per 1000 characters | 62.56 | 1.38 | 0.21 | 3.48 |
| share of the four | 92.50% | 2.04% | 0.32% | 5.15% |
| share in her training text | 85.3% | 7.4% | 0.9% | 6.4% |
| her rate against that text's | 1.29 | 0.33 | 0.41 | 0.96 |
| the same at temperature 1.0 | 1.05 | 0.51 | 0.88 | 1.19 |
| old company, against the average character | 0.56 | 0.52 | 2.78 | 4.68 |
| in the first five characters of a passage (average 30.0%) | 23.0% | 25.4% | 37.7% | 52.2% |
| one of 愛疼戀吻親情 within five (all poems; average 15.5%) | 40.3% | 37.8% | 26.3% | 12.4% |
| followed by 的 (all poems) | 20.1% | 13.2% | 1.1% | 2.0% |
| the next "you" in the passage is the same (all poems) | 97.2% | 37.0% | 33.1% | 38.7% |

**Planned, no weight in the verdict** (the first three on all poems)
- **妳 stands where 你 stands.** Of 378 characters 你 is the one most like it, by what comes before and by what comes after.
  For 君, 你 is only 70th by what comes before. Its company is 與 思 之 聞 何, each 10.6 to 30.0 times as common near 君 as near 你.
- **She loves 你 and misses 君.** After 思, the old word for longing, 58.4% of the four are 君. After the modern 想 it is 0.4%.
- **She does not keep to one "you".** My bar was half, and none of 妳 汝 君 reaches it (last row). Of the passages with a 妳
  and at least two of the four, 91.4% also have another word for "you". Six passages in the agents' lines have two or more
  of the four, and none of them mixes.
- **Is 你 itself two words?** By my rule yes (1.31, bar 1.25, p 0.0435), but I would not build on it. The difference is that a
  loved 你 ends the line, and that is partly grammar: after 聽 or 讓 the sentence goes on (聽你說). Against only the 12 verbs
  whose 你 needs nothing after it (exploratory) it is 1.26 with p 0.0995. 喚你 ends the line 79.9% of the time, the
  loving verbs 77.4% on average.
- **Behind the ＊.** After 汝 her raw odds of a character she lacks are 8.38%, after 君 3.80%, after 你 0.86%, so the
  old-style passages she read probably held many of them. The wedding leaves no clear trace: 嫁 is not in her vocabulary, so
  我嫁妳 would have reached her as 我＊妳, yet ＊ calls for 妳 only 1.39 times as much as 愛 does (bar 1.5).
- **The agents.** natural.txt has 14 你 and 2 妳, no 汝 or 君. D18's longer list from the same report has 20, 3, 3 and 2. That is
  too few to compare rates. By my reading they sort by style too: the 汝 are all in one old-style quatrain, both 君 are in
  verse, and every 妳 is in a message, among them the marriage proposal and a note to the daughter. But one of their two 君
  does belong to a bride: 青絲可為君嫁衣乎, "could black silk make your wedding dress?"

**Exploratory** (logged in PREREG.md after the verdict)
- **妳 lives on the pointer**, the branch that copies characters already on the page. I read the same steps with and without
  it. Where the last "you" was 妳, the next is 妳 37.5% of the time with it and 3.4% without (1.8% where the last was another).
  For 君 it is 39.8% and 21.8% (1.7%). She holds on to 君 by herself and all but forgets 妳.
- **Old verbs call for 君.** It is likeliest after 思 and 憶 (44.00 and 41.17 per 100 你 on the same pages) and rarest after 唱
  and 疼 (0.16 and 0.15), and 思 and 疼 are both loving verbs. The more old company a verb keeps, the more it calls for 君
  (rank correlation +0.672 over 42 verbs). For 妳 there is no such link (+0.058).
- **妳 is sung more than loved.** Its share is 2.56 times as high after 唱 as after 愛 [2.19, 3.01], and 2.30 times in the older
  poems [1.95, 2.67].
- **A trace of a woman.** 女 姊 娘 姐 妹 她 stand near 妳 2.01 times as often as near 你 [1.57, 2.49], but only at 1.21% of all 妳.
- **What test 2 could miss:** an effect of love below a factor of 1.60 for 妳 or 3.45 for 君. With the verb's old company held
  fixed, loving verbs lean slightly away from 君 (rank correlation -0.31, p 0.0435, one of three such tests).

**Checks**
- Test 3 is the fragile one. It holds on the older poems alone and with the pointer off. It fails at temperature 1.0
  (汝 2.21, 君 2.78) and on the first "you" of each passage (汝 2.59). It also needs 也 誰 今 left out of the old words, as
  planned: with them 汝 and 君 fall to 1.05 and 1.10. The other two tests come out the same wherever I repeated them.
- D26's anchors come out again on its poems: 你 after 疼 69.9%, after 愛 68.5%. On the new poems it is 73.60% and 67.83%.
- The preregistered part came out identical in all three runs. verify.py recounts the main numbers with separate code. Weights
  unchanged.

## What it means
Beloved or not, "you" is 你 to her. 君 could have been the lover's word. The table she was given marks it as old and as a
person (D15), and that is what she learned: her 君 comes in old-sounding lines, she misses it (思君), and it has less love
around it than an average character.

妳 is the word she lost. 汝 comes most of the way back at temperature 1.0 and 君 was never short, but 妳 stays at half of what
she read. I read that as a sign that she does not keep track of who is spoken to: once she has said 妳, it is almost only
copying that brings it back.

For option B (scroll couplets):
- Drop any couplet with two different words for "you". She mixes them easily and the agents did not.
- For an old-style scroll, look for 與君, 思君 or 君來. 君 is the one marked form that partly holds without the pointer.
- With the pointer off, as D24 and D35 advise, 妳 does not last: in D30's poems the next "you" is 妳 again 0.9% of the time.
  Scrolls that say 妳 throughout have to be searched for.

## Open questions
- Why does 妳 stay short even at temperature 1.0? My guess: a passage that said it once said it several times, and she
  only gets the first one right. The bias counts characters, not passages, so it cannot tell.
- What carries 君 forward without the pointer? Cutting one attention head at a time would show it.
- Was 妳 said to her? The agents' note to the daughter uses it (妳學會了我嗎, "have you learned me?"), and hers goes with 唱.
  Only her training text could settle that.
