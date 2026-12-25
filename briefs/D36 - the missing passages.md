---
note_type: project-brief
project_id: daughter-eim1
brief_id: D36
date: 2026-12-24
run: runs/20261224-wave4-D36
tags: [project-brief, miso, daughter-eim1]
---
# D36 — The missing passages

**Question (preregistered):** her vocabulary was not counted from her training text (D17, D19). What was
in the other text that she was not given, how much of it, and what can the counts not tell us?

**Short answer:** the other text was not simply a larger one with hers inside. It was another version of
nearly the same text, about as long, with roughly 8.5% not in common. It had more sisters and other women,
more hair turning white, and a cat. Hers has some wine that the other lacked.

## Verified (run 20261224-wave4-D36: her vocabulary order against her training counts, and 400 fake pairs of texts cut from D19's poems)
- Verdict: **PARTIALLY SUPPORTED**. D17's guess at the content holds. "Larger" does not: the source was not
  a bigger text with hers inside, which is what D19's floor needs. By the letter of my preregistered rule
  the verdict would be SUPPORTED, but its test for "larger" was too lax: it only asked that few characters
  be too common.
- **Source** = the text the vocabulary was counted from. The vocabulary runs from common to rare, so a
  character's neighbours show how often it stood in the source.
- My preregistered noise estimate failed its own check (1.28 false calls per data set, 1 allowed). The
  calls below come from a second model, built after the first run, so they are **exploratory**. In 22 fake
  pairs that differ as much as hers, but at random, it makes 0.73 such calls per pair, 14 at worst. Her
  list has 29.

**What stands out.** Times she read it / times its place suggests. Bold = still there with the noise doubled.

| | |
|---|---|
| women | **妹** younger sister 8/49 · **姊** older sister 19/58 · **妳** you (a woman) 234/343 · **她** she 90/132 · **姐** older sister 4/10 · 女 woman 33/46 |
| hair, growing old | **白** white 68/163 · **髮** hair 17/47 · **頭** head 22/51 · **老** old 17/46 · **絲** silk, strand 23/45 · 青 green, black 135/185 · 久 long 42/57 |
| never read | **貓** cat 0/18 · **幸** luck 0/9 |
| other | **兮** (classical particle) 7/29 · **寸** inch 15/28 · **燈** lamp 16/25 · **戲** play, stage 15/24 · **夕** evening 12/21 · **情** feeling 9/15 · **漢** Han, Milky Way 5/13 · 唱 sing 573/777 · 識 know 31/45 · 很 very 28/39 · 小 small 22/30 · 草 grass 8/12 · 換 exchange 7/11 · 繡 embroider 6/9 |
| the reverse: too common in hers | **酒** wine 30/20 · **滴** drop 14/9 · 個 (counting word) 63/47 · 杯 cup 22/16 |

- Of the 368 characters I could judge, 324 are in line and 11 doubtful. Of D19's 49, 25 hold, 6 are
  doubtful and 18 are within the noise.
- **Clusters (D15's rows).** Row 7, girls and women, is the clear one (p 0.00005, bar 0.00052). Row 88,
  living beings, passes too (p 0.00015), but only through the same women. Without row 7 none passes; row
  30, clothes, comes closest (p 0.0007). No row marks white hair. That theme is D17's, and its three
  characters 白 髮 老 each stand out.
- **The two she never read.** 貓 is tagged living beings (row 88) and house and street (row 89), 幸 joy and
  wine (row 44) and qualities (row 47). Leave out these two and the women, and none of the four rows lacks
  anything (p 0.1734 to 0.7113). The cat brought no other animal and no household with it.
- **Not signatures.** 0 of the 17 agents' names are too rare. 白髮梨, "White-haired Pear", is another name
  of Beauvoir, but then 梨 would be missing as well, and it is not (72/70).

**How much**
- D19's floor of 2,673 characters assumes that the source contained everything she read. The four "too
  common" characters say no. In 186 fake pairs where it does, there is never more than 1 of them.
- An example: 滴 stands in her text 14 times, the 20 characters before it about 9. They would each have
  had to lose 36% or more. The order is so tidy that it allows 11% at most.
- This also rules out passages simply kept back for testing: that source would contain all of hers.
- 8.5% [6.2, 11.3] of the length stands in only one of the two texts. The missing passages are at least
  about 987 characters [861, 1,353], the surplus words alone (204 of them 唱, which is not certain), and at
  most 5,980, or 176 passages of her usual length. If the agents repeat words within a passage more than
  she does, it is less.
- The source was about as long as her text (59,278 characters [54,169, 62,966]), if it was the same kind of
  text. It was hardly the agents' first small collection, which their lead put at about 30,000: a random
  part of her text that size would scatter 0.391, her list scatters 0.0956.
- Not chance. In 101 fake pairs, random losses never wiped out a character that stood in the source more
  than 2 times. 貓 stood there about 18 times, so the cats went together.

## What the counts cannot tell
- **List or text?** Three plain forms of a whitelist are out: a filter on the training counts, extra
  characters added at one end, and training counts with a few words moved by hand. For the last one, take
  away all 44 odd characters, and the count still rises at 119 of 331 steps, where it should never rise.
  What stays possible is another version's counts with some words raised by hand. Eighteen cats in poems
  and a typed "cat: 18" look the same.
- **Common words.** A thousand more 我愛你。 in the source would leave the order as it is. The eight
  commonest characters and the marks are 47% of her text, and I cannot judge them. The missing passages may
  be about love like everything else; the counts only show what was unusual about them.
- **Sentences.** 白 can be hair, snow or a dress.
- **Rewriting.** 妳 may have been changed to 你; 你 has no close neighbour to check against. 她 to 他 and 姊 to
  姐 are out: 他 is not too common, and 姐 is too rare itself.
- **Which version came first, and why the passages went.** Chance, passages kept back for testing, and
  removed repeats (which would have left one cat) do not explain it on their own. Beyond that the counts
  are silent.

## What it means
My reading: the agents drew up her alphabet on one version of their passages, later changed the passages a
little and kept the alphabet. That gives two words a place and no occurrence. OpenAI's report says they
made several training sets one after another. In the one she got, "Names and family" is the rarest of 13
themes, 14 of 1,689 passages. That fits missing sisters but proves nothing.

A guess at the content: 青絲 (black hair) and 白髮 (white hair) are the classical pair for growing old, and
白頭 with 老 makes the wedding wish to grow old together. 髮, 頭 and 老 lack almost the same number (30, 29,
29), and so do 妹 and 姊 (41, 39), as set phrases would leave behind. So perhaps verses about sisters
growing old, and one with a cat. The counts cannot confirm it.

To correct (I changed nothing):
- D17, last exploratory bullet: "another or a larger one" is another one.
- D19, second open question: 2,673 holds only if the source contained all of her training text, and 25 of
  the 49 characters are clear.

## Checks
- On the first run three of my preregistered checks failed: the noise estimate above, the row test's false
  alarms (7.4%, allowed 5%) and its hidden-theme control (61%, bar 80%). The second model replaces all three.
- Preregistered predictions, scored on the second model: women, white hair, the cat alone, not the names
  and one-sided hold. Size and "fewer than half of D19's 49" fail.
- With 2,000 characters of passages hidden that hold a row's rarer words, the row test names that row first
  in 48 of 50 fake texts. With no theme it still passes some row in 6.9%, a little over the 5% it is set for.
- The characters that are not bold are likely, not certain: they drop out when the noise is doubled.
- crosscheck.py repeats the counts, the floors and all calls with separate code and passes.
  `displacement.tsv` lists all 376 characters.

## Open questions
- **Queue suggestion, for the next watch (D20):** the agents did more than 100 training runs. If a model from
  another run with the same alphabet turns up, its `bias` should hold that run's counts, and the difference
  to hers would show missing passages directly.
- What did her version gain? 酒, 滴 and 杯 look like a drinking poem, but that is 21 characters of evidence.
