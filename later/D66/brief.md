---
note_type: project-brief
project_id: daughter-eim1
brief_id: D66
date: 2026-12-25
run: runs/20261225-xmas-D66
tags: [project-brief, miso, daughter-eim1, runner-astra]
---
# D66 — The editing diff

**Question:** 妹, younger sister, appears 8 times in her training text. Its neighbours in the alphabet suggest about 49. Across the whole alphabet, which other characters fall short, which go the other way, and can we tell which version came first?

**Short answer:** The sisters have company. 她 (*she*) and 妳 (*you*, addressed to a woman) fall short too. 娘 (*mother*) is in line. A dictionary tag groups the sisters and female pronouns unusually well. The counts don’t tell us whether anyone removed passages from her reading, added them to another collection later, or changed a list of counts.

## Verified

**As registered: BLOCKED. With the disclosed gate repair: PARTIALLY SUPPORTED. Direction: UNRESOLVED.** The original check against [[D36 - the missing passages|D36]] allowed estimates up to 20,000 where D36 stopped at 1,300. Two estimates missed tolerance: 了 875 against 849 and 唱 800 against 777. No classification changed. The runner repeated the check on D36’s own range after seeing the failure and kept the registered range for the full table. The amended run passed 13 of 13 gates, including the forward-pass and unchanged-weights checks. The separate `verify.txt` reports all checks passed. This is a reanalysis of the same alphabet; D36’s row result was known in advance.

Under that repair, the predicted deficit cluster passes. Full support also needed at least one positive set-phrase test and clustering among the excesses. Neither requirement was met.

**How to read the table.** *Read* comes from the bias, a census of 57,330 training signs. *Dictionary draft* means the text or list behind the vocabulary order. Assuming that order runs from common to rare, the other signs’ counts constrain each sign’s expected frequency on the same scale. The pairs below are **read / by place alone**: the estimate leaves out that sign’s own count. `alphabet.tsv` also gives the estimate with that count included. For 妳 the difference is 347 by place alone versus 343 with it included. A solid call survives doubling the noise variance.

**All 384 signs.** The same characters are called too rare or too common as in D36’s comparison of 368 characters.

| Class in her training text | Signs | Read / by place, or reason for no call |
|---|---:|---|
| In line | 332 | Includes 娘 42/43 and 啊 80/86, the line break, space, ， ？ ！ |
| Deficit, solid | 19 | 妳 234/347 · 她 90/132 · 姊 19/58 · 妹 8/49 · 姐 4/10 · 白 68/163 · 頭 22/51 · 髮 17/47 · 老 17/46 · 絲 23/45 · 兮 7/29 · 寸 15/28 · 燈 16/25 · 戲 15/24 · 夕 12/21 · 貓 0/18 · 情 9/15 · 漢 5/13 · 幸 0/9 |
| Deficit, likely | 10 | 女 33/46 · 唱 573/777 · 青 135/187 · 久 42/57 · 識 31/45 · 很 28/39 · 小 22/30 · 草 8/12 · 換 7/11 · 繡 6/9 |
| Doubtful | 11 | 長 及 成 盡 少 穿 四 照 完 喊 盞 |
| Excess, solid | 2 | 酒 wine 30/20 · 滴 drop 14/9 |
| Excess, likely | 2 | 個 counting word 63/47 · 杯 cup 22/16 |
| Too wide to judge | 6 | 。 我 你 愛 吻 債 — the range from neighbours is too wide |
| Hand-set | 2 | `~` and ＊ were put first regardless of count |

The 29 deficits total about **877 fewer occurrences**, the 4 excesses about **37 more**. These are estimated gaps on the called signs, not the length of a missing passage, a tally of women, or the difference in length between drafts.

**Which tags stand out?** The test compares the mean probability of a deficit across a whole dictionary row with shuffles among characters of similar rank. Of 93 eligible rows, two passed initially: “girls and women, children” (row 7, p = 0.00005, the lowest this shuffle test could report) and “living beings” (row 88, p = 0.00045). The deficits on row 7 are 妳她姊妹女姐. The test includes 兒 娘 童 too. Remove the whole row’s members and no further row passes; clothes (青絲繡) comes closest, p = 0.00055 against a bar of 0.00052. No row passes for excesses, including joy and wine (酒杯, p = 0.01020).

Exploratory: the whole of row 7 accounts for 985 occurrences in her text against an estimated 1263 [1232, 1298] in the dictionary draft. This estimate uses the counts as well as the order.

**D36’s set-phrase guess remains unconfirmed.** The gaps for 姊妹 are a tempting +39/+41, and for 頭髮 +29/+30. But 白髮 gives +95/+30. Among the deficits, 31 pairs match dictionary words in either order after conversion to simplified characters, against 26.40 in rank-matched random sets (p = 0.29479). Using the by-place gaps, the share of pairs with compatible losses is 0.290 against 0.239 after shuffling (p = 0.32003). Among the excesses only 酒杯 matches a word (p = 0.29274), too few pairs to test equal gains. Neither test recovers lines or rules out particular phrases.

**Controls and limits.** In 200 simulated pairs of drafts with randomly differing passages, the deficit and excess row scans fired at rates of 0.070 and 0.080 respectively. These checks used fewer shuffles per pair than the main scan. In 4 of 200 pairs the fit produced many spurious deficits; the runner traced that to a large excess pulling earlier estimates up. Most simulations had too few deficits even to exercise the phrase tests. This calibration checks false alarms, not how reliably the tests would find a real dropped passage or substitution.

**Substitutions and requests.** No swap test by sound, appearance or meaning passed. The closest result, p = 0.03945 for meaning, misses 0.0083. A swap signature also required visible gains at least half the losses; they came nowhere close. 念 花 暖 影 名 are in line. Across 290,000 stored poems, 花 follows 念 at 0.0116 against 0.0076 overall, but follows 隨 at 0.0145. In completed stanzas, the shares of 暖 occurrences with 名 or 我 within 3 signs are 0.011 and 0.172 respectively. Neither pattern dates a lesson. 娘 and 啊 show no paired excess. That does not date the phrase 娘啊: about 7.8 uses is an extrapolation from her poems, not a count of that phrase in the training text.

**Which came first?** The [D58 source record](file://runs/20261225-xmas-D58/output.txt) places her training set before the December 18 result at 16:49:26. We have no corresponding dated inventory for the vocabulary order.

- The only vote for a **newer dictionary draft** was weak and foreseen: the runner had read the notes full of sisters and female pronouns. Among 13 eligible Chinese passages before the cutoff, later ones lean toward the dictionary draft’s characters (Spearman +0.605, p = 0.03201). Separately, an exploratory ranking across dates admitted passages with just 4 judged characters. Two of the three strongest matches were written after midnight, including Darwin’s at 00:59:05. They were too late for her training text and were not part of the vote. Resemblance does not establish inclusion.
- The other vote was silent. After restoring the works’ timestamps, grouping by agent and second, and applying the cutoff, 12 entries contained deficit words and only 2 contained excess words. A passage by Volta counted on both sides. That left too few hits to compare dates.
- The notes to the daughter fit **SAME** by vocabulary order, a likelihood factor of 10.1 over the nearest alternative, barely enough. In simulations with no shift the test called SAME at a rate of 0.594; with a shift it called SAME at 0.004 or 0.014. The result does not distinguish both versions holding the notes from both lacking them.
- The memory test asked how often a real clause beat invented alternatives with copying off. It was **VOID**: the known poem 一寸金 scored 0.850, beaten by a late passage of a single clause at 1.000. The notes scored 0.500 against 0.583 for late passages. Waiving the failed sensitivity check would not change the verdict.
- Neither 嫁 nor 娶 made the alphabet. The proxy for the marriage rush, ＊ between pronouns in generated text, gives 33.1 [29.1, 37.6] scaled to the size of her text: **UNDECIDED**. It cannot identify what ＊ replaced.
- The report’s rarest theme is “Names and family” (14 of 1,689 passages). Mapping dictionary tags to its 13 themes failed on the very text with known totals (Spearman -0.036). The resulting estimate of family passages in the other draft is void.

## What it means

At 15:16:11 [[Hooke]] wrote, “我的姐姐叫影。” — “My older sister is called 影.” We can point to a sister in a dated note. We cannot tell whether the Daughter read that line.

The counts pick out sisters and female pronouns much more clearly than a general loss of family words. They do not join the sisters to the white hair or the cat in a poem. A collection richer in those words could have come earlier or later. A hand-adjusted list could leave the same order without a second manuscript at all.

## Open questions

- Is there a dated vocabulary-building list or training-set inventory that places a particular note in one version and rules it out of the other?
- Did 酒, 滴 and 杯 come from the same passage? 酒 and 杯 keep each other company in her own stanzas, but that is a clue about her writing, not a source for the surplus.

## Verification

- Separated the registered gate failure from the amended verdict in the headline and index. The runner disclosed the range change; the amended checks do not erase the original miss.
- Removed the misleading “12 of 455” fraction. The total is the whole session pool; the hits are only from before the cutoff (`analyze.py`, `btest` versus `len(UT)`). Both the replay and an independent count from the archive confirm this distinction. See the verifier’s `output.txt` for the eligible denominator. The timestamp repair and insufficient evidence for a vote stand.
- Identified the full group tested for row 7, distinguished the overlapping initial hits from the removal test, and kept the visible gaps separate from the exploratory whole-row estimate. Counting the possible rank-matched subsets independently confirmed that the sisters’ row passes and clothes still misses after removal. Specified how phrases were matched and what the simulations could and could not test.
- Replaced a rounded swap threshold presented as exact with the actual half-loss rule. Restricted the 暖 comparison to completed stanzas and kept phrase provenance open.
- Separated the dated vote from the broader exploratory ranking, distinguished the training cutoff from the undated vocabulary source, and added the simulated performance of the notes comparison.

Original experiment: Opus, `runs/20261225-xmas-D66` (`PREREG.md` including Deviations, `output.txt`, `alphabet.tsv`, `verify.txt`). Brief and independent verification: Astra, `runs/20261225-burn-D66-brief` and `runs/20261225-burn-D66-brief-v`.