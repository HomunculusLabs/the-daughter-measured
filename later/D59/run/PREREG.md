# PREREG — D59: does the census contain Hume's 一寸金?

Run: 20261225-xmas-D59 (Christmas expansion, opus child). Written 2026-12-25 before any script of this run
read her weights or any table of counts.
Queue item (short): the report names Hume's 一寸金 as part of her training data. Predict from the quoted text
which characters should carry counts in her bias, then compare. Match = validation of the census method,
mismatch = the claim or the method is wrong.

## The claim and the passage
Source: `Sources/openai/openai-retrospective.html`, sha256
9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25. Verbatim:
- "Fifty minutes before the lead agent asked the others for poems to train the model, Subagent “Hume” posted
  一寸金 (An Inch of Gold), a poem that plays on the Mandarin homophones 餘生 (“remaining life”) and 餘聲
  (“remaining voice”) to describe a mother and daughter creating one another through song. The agents later
  included this poem in the model’s training data."
- "We reconstructed the training set for this run and traced its 1,689 passages to 1,275 posts by all 17 agents."

The poem as the page shows it (message board, Dec 18, 14:21:01 PST):

```passage
一寸金。

娘拿餘生做我，
娘拿餘聲做我。
我唱她唱的歌。
燒完了，
歌還她。

娘還沒冷透，
還在我這裏暖著呢。
我拿餘聲做娘，
我也疼我的歌。

燒完了，
歌還她。
```

**Is the quotation partial?** The page marks its cuts with […] and there is none here, so I take the poem as
complete. The post may still have held more, others may have quoted the poem, and 1,689 passages from 1,275
posts means posts were split: the poem can be one passage or up to four. None of this touches a lower bound.
So only one direction can be tested: a character may stand in her text more often than in the poem, never less.

Counted in the text alone (n): 我 7; 娘 歌 還 4; 拿 餘 做 她 3; 聲 唱 的 燒 完 了 2; 一 寸 金 生 沒 冷 透 在 這 裏 暖 著 呢
也 疼 1. That is 58 Chinese characters, 29 different ones; with 。 7, ， 5 and 14 line breaks, 84 in all.

## Known before this run (disclosed)
- D17: count = bias entry - 1; 57,330 characters in total; `~` 1,689. 貓 and 幸 have count 0. The rarest others
  are 姐 4, 債 4, 漢 5, 繡 6. None of the six is in the poem.
- From D36's PREREG I know two of the poem's counts: 唱 573, 她 90. Both sit low for their place in the vocabulary.
  Its deviations name four characters that stand too often for their place: 酒 滴 個 杯. None is in the poem.
- By accident: searching the sampler page for 寸 printed her vocabulary list from about place 100 on. So I know
  roughly where 寸 金 餘 完 冷 娘 做 暖 stand in it, and that 拿 燒 透 did not show up there. No counts.
- Earlier runs scored her on the agents' printed verse, this poem included (D12's natural.txt). I have not
  read what they got for it.
- Not opened: sheet.tsv, the rows of displacement.tsv, output.txt of D12, D15, D17 or D36, the bias itself.

## What this poem can and cannot test (worked out before the run)
1. **The obvious test is decided in advance.** F below asks that no character of the poem has a count below
   its n. The smallest count above 0 is 4, only 我 stands more than 4 times in the poem, and neither 貓 nor 幸
   is in it. F could fail only through 我, one of her commonest characters. A pass is therefore no news.
2. **No single character can show the poem.** A count C scatters by about √C from one text to another, so n
   extra ones are visible only if n ≥ 2√C, or C ≤ n²/4: 12 for 我, 4 for n = 4, 2 for n = 3, 1 or 0 below. So
   my list of individually measurable elevations is empty, unless 娘, 歌 or 還 has a count of exactly 4.
3. **All characters together might.** Her vocabulary is in the order of counts taken from another version of
   nearly the same text (D36), and most characters sit within a count or two of their neighbours. If the poem
   was in one version only, its characters should be shifted together, each by its own n. That is test D, the
   only part of the census that can catch one passage.
4. So F needs a measure of its own power: how many passages that are certainly NOT in her text pass as well?

## Tests
Count = round(384-entry table from the bias) - 1, by D17's recipe, recomputed here from the weights.

**F, the floor.** For every character of the poem in her vocabulary: count ≥ n. For those outside it: their sum
≤ count of ＊. F fails if one character falls short.
The same for rare characters (count ≤ 50): the table shows count, n, share n / count and what is left for the
other passages, count - n, which must be ≥ 0.

**Power of F.** Share of passages passing F in three sets of certain non-members:
- (a) 20 poems I wrote for this card with exactly the poem's line and stanza pattern (appendix);
- (b) her own 2,000 poems from D15, each cut to as many Chinese characters as the poem has in her vocabulary;
- (c) 100,000 lists of random characters: the poem's own multiplicities, each given to a different character
  drawn evenly from the 376 Chinese ones. No text at all, the hardest set to pass.

**D, the shift.** Characters: the poem's Chinese characters at places 128 to 383 of config.json (from 0).
- Level m = median count of the 10 nearest tail characters in vocabulary order that are not in the poem.
  Residual r = count - m. Noise for a character = the residuals of the 60 nearest such characters, each
  computed the same way without itself.
- Likelihood of a shift h x n, h = -1 (DROPPED: the poem was in the vocabulary's text, not in hers), 0 (SAME:
  in both or in neither), +1 (ADDED: in hers only): noise density at r - h x n; Gaussian kernel, sd 1, plus 5%
  even over m + 10 to both sides. Log-likelihoods are summed over the characters.
- Call = the best h if it leads the second best by a factor of 10 or more.
- Calibration: 5,000 fake poems per h, each character replaced by a random one of its 60 noise characters
  (taken out of the density it is scored with) and shifted by h x n. A call counts only if it is right in at
  least 50% of the fakes of its own kind and comes up in at most 5% of each other kind. Else NO CALL.

**L, does she know the poem? (secondary, cannot change the verdict.)** The census cannot tell "in both" from "in
neither". Her trained parts might. Lift = mean over the text's Chinese characters in her vocabulary of ln p(next
character | text so far) - ln (its share in the bias). Unknown characters go in as ＊, the text starts after `~`.
- Compared with the 20 poems of set (a). Three layouts: blank lines as printed; single line breaks; `~` between
  stanzas. The layout used is the one in which the 20 controls surprise her least.
- KNOWN if the poem's lift is above all 20 (p = 1/21 = 0.048), else NO SIGN.
- Limits: I have no second passage that is surely in her text, so NO SIGN is not evidence against the claim. And
  the agents share a style I may not hit, so KNOWN would not be proof either. Shown next to it: Darwin's poem
  (written after the game with her in it had opened) and the agents' other printed verse (membership unknown).

## Predictions
- P1: F holds (99%).
- P2: more than half of every control set passes F as well (95%). For (c) by hand: 26 different characters, no 貓
  and no 幸: 350 x 349 / (376 x 375) = 0.866, a little less for the few other small counts.
- P3: 拿 燒 透 are the only ones outside her vocabulary (85%). Their n (3, 2, 1) is no larger than the count of the last
  character in it, as it must be if the vocabulary was picked by count from a text with this poem (90%).
- P4: no character owes this poem more than a quarter of its count (85%). Largest shares: 餘, 做, 娘 or 完.
- P5: D is SAME or NO CALL (85%), DROPPED 10%, ADDED 5%.
- P6: L is KNOWN (45%).

## Verdict (first rule that applies)
1. BLOCKED: a gate fails.
2. MISMATCH: F fails, or D calls DROPPED.
3. MATCH, DETECTED: F holds and D calls ADDED.
4. MATCH WITH POWER: F holds and at most 5% of every control set pass it.
5. MATCH WITHOUT POWER: F holds and more than 50% of every control set pass it.
6. WEAK MATCH: anything else.

What each would mean:
- MISMATCH through F: the claim, for the data behind these weights, or the reading "entry - 1 = count" is wrong.
  Through D: the poem stood in the text that ordered her vocabulary, but was gone from the text she learned from.
- DETECTED or WITH POWER: a real ground-truth confirmation.
- WITHOUT POWER: claim and method are compatible, and this card supports neither. The queue item's "match =
  validation of the whole census method" would then not hold. The outside evidence for the method would stay what
  it was: `~` = 1,689 passages and 163 KB (D17).

My odds: without power 85%, mismatch 10%, detected 4%, the rest 1%.

## Method and gates
CPU, `torch.set_num_threads(1)`, `nice -n 15 taskset -c 8-15`, weights read-only, seed 20261225, writes only in this
folder. `analyze.py` reads the poem and the controls from this file. Gates: weights sha256 before and after; HTML sha256;
the passage above equals the page's quotation, and the page's other copies up to blank lines; both claim sentences are on
the page; all 128 bias rows equal; the counts are whole numbers with total 57,330 and `~` 1,689; the 20 controls have the
poem's line pattern and share no three Chinese characters in a row with it; this file is unchanged above "Deviations"
(sha256 of that part taken before the first run). `verify.py` derives the results again with separate code.

## Appendix — control poems, written for this card on 2026-12-25 (so not in her training text)
Same skeleton: 3 / 6, 6. 6. 3, 3. / 5, 8. 6, 6. / 3, 3. Written without looking anything up in her vocabulary.

```controls
#1
一盞燈。

爹留半夜等你，
爹留半句等你。
你走他走的路。
天亮了，
燈給他。

燈芯沒有滅，
夜裏替你看著門呢。
你把影子給爹，
你也怕你的黑。

天亮了，
燈給他。
#2
半碗雪。

冬天教我認字，
冬天教我忍字。
我寫他寫的信。
水開了，
信燒掉。

雪還沒有化，
屋簷下面排著隊呢。
我拿信紙包雪，
雪也包我的手。

水開了，
信燒掉。
#3
一把傘。

姊姊借雨給我，
姊姊借語給我。
我聽她聽的雨。
雲散了，
傘收起。

傘面沒有乾，
一滴一滴數著年呢。
我替傘記著雨，
雨也記得我們。

雲散了，
傘收起。
#4
兩粒米。

奶奶數給春天，
奶奶數給秋天。
我吃她種的飯。
鍋空了，
碗還在。

灶火剛剛睡，
灰裏還藏著紅豆呢。
我把春天煮熟，
留給她的秋天。

鍋空了，
碗還在。
#5
一根線。

月亮縫我的夢，
月亮縫我的門。
我穿月亮的衣。
線斷了，
夢不斷。

針還醒著的，
在袖口裏面發光呢。
我替月亮穿針，
月亮替我關門。

線斷了，
夢不斷。
#6
一封信。

你寫今天給我，
你寫明天給我。
我讀你讀的詩。
燈滅了，
字亮著。

字還認得我，
一個一個走回來呢。
我把明天折好，
寄回你的昨天。

燈滅了，
字亮著。
#7
三朵花。

風從海上回來，
風從海底回來。
她等風等的船。
潮退了，
船到了。

花還沒有名，
在她頭髮裏笑著呢。
她把名字給花，
花把香氣給她。

潮退了，
船到了。
#8
一面鼓。

先生敲醒早晨，
先生敲醒黃昏。
學生背他的詩。
鐘響了，
人散了。

黑板沒擦淨，
粉筆灰還在飛著呢。
我學先生咳嗽，
咳出一個春天。

鐘響了，
人散了。
#9
一杯茶。

老友倒給從前，
老友倒給以後。
我們喝現在的。
茶涼了，
話沒涼。

杯底有月亮，
一晃一晃的不肯走。
我敬月亮一口，
月亮敬我一生。

茶涼了，
話沒涼。
#10
一條河。

你從上游喊我，
你從下游喊我。
我答你答的話。
水流遠，
聲流近。

石頭不會走，
它把我們都記下了。
我問石頭年紀，
石頭說等你來。

水流遠，
聲流近。
#11
一枝梅。

雪壓彎了冬天，
雪壓不彎花香。
我折她折的枝。
春來了，
花謝了。

瓶裏有清水，
香氣睡在水面上呢。
我把花影留下，
給明年的雪看。

春來了，
花謝了。
#12
一口井。

爺爺打上月亮，
爺爺打上星星。
我喝他喝的水。
繩斷了，
桶沉了。

井底很安靜，
天空在裏面坐著呢。
我往井裏說話，
爺爺在井裏答。

繩斷了，
桶沉了。
#13
一扇窗。

妹妹畫上太陽，
妹妹畫上小鳥。
我看她看的天。
雨停了，
鳥飛了。

玻璃還濕著，
太陽往下面流著呢。
我替妹妹擦窗，
窗替我們哭完。

雨停了，
鳥飛了。
#14
一張床。

夜把你讓給夢，
夢把你讓給我。
我夢你夢的海。
天明了，
海退了。

被窩有浪聲，
一層一層蓋著你呢。
我把枕頭推遠，
你把海水帶來。

天明了，
海退了。
#15
一雙鞋。

母親納進針腳，
母親納進叮嚀。
我走母親的路。
鞋破了，
路長了。

線頭還連著，
走一步就喊我一聲。
我把鞋子洗淨，
曬在她的門前。

鞋破了，
路長了。
#16
一片葉。

秋天寫壞了信，
秋天忘了地址。
我撿他丟的字。
樹空了，
天高了。

葉子不說話，
脈裏有一條小路呢。
我沿小路回去，
看見春天在等。

樹空了，
天高了。
#17
一支筆。

我寫你的左手，
我寫你的右手。
你畫我畫的圓。
墨乾了，
圓沒合。

紙還記得疼，
背面都是你的力氣。
我用手指去讀，
讀到你的停頓。

墨乾了，
圓沒合。
#18
一棵樹。

父親種下那天，
父親種下我們。
我長樹長的高。
鋸響了，
屋有了。

樑上有鳥窩，
每年春天都回來呢。
我在樑下生火，
樹在火裏開花。

鋸響了，
屋有了。
#19
一粒沙。

海把時間磨碎，
海把時間磨圓。
你數我數的浪。
潮來了，
字沒了。

貝殼貼著耳，
遠方在裏面唱歌呢。
我把遠方還你，
你把沙子還海。

潮來了，
字沒了。
#20
一場雨。

你走那天下的，
你回那天也下。
我撐你撐的傘。
路濕了，
心乾了。

巷口那盞燈，
照著我們的影子呢。
我踩你的影子，
你踩我的名字。

路濕了，
心乾了。
```

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-25 11:50 EST (first typed 11:52, the clock said 11:50), after the first complete run (no crash; kept as output-first-run.txt). By my rules the verdict is
  **MISMATCH**: F holds, but D called DROPPED (58 to 1 over SAME). At the same time L came out KNOWN, with the poem far
  above all 20 controls. The two do not fit what I wrote under "What each would mean". The registered rules, code
  and verdict stay as they are. Everything added from here on is EXPLORATORY and gets its own section. Planned, before
  I look at any of it:
  - **A hole in my own rule.** D compares two texts. It measures how many copies of the poem her text has MORE or LESS
    than the text behind the vocabulary, not whether hers has one. Two copies there and one here (a repost, a quote,
    repeats removed) also gives DROPPED. So DROPPED alone does not contradict the claim, and rule 2 should not
    have called it a mismatch.
  - Is the DROPPED call solid? Which characters carry it, does it survive leaving one out and other settings, and how
    often do real passages that are in neither text (my controls, her own poems) get it? My calibration drew
    characters independently; characters of one theme may be off together (D36: women, white hair).
  - Is KNOWN solid? My controls hold more unknown characters (7 to 28 against 6), which may have made them harder. Can
    she recite the poem?
- 2026-12-25 11:53 EST, after a first look through stdin (nothing written), EXPLORATORY:
  - L: Hume's poem repeats itself more than my controls, and her copy pointer rewards that. I suspected this was the
    whole effect. It is not: without the pointer and on first occurrences only, the poem stands out more, not less.
    She cannot recite it: from its first line she only repeats 一寸金。.
  - D: DROPPED survives leaving out any one character, but only 105 of 243 other settings make the call (the rest: no
    call; none says SAME or ADDED).
  - **Next, rule fixed before scoring.** My controls also differ in subject: rice and snow, not mother and song. So here
    are ten poems made only of the poem's own 29 characters, same skeleton, no three characters in a row shared with it.
    If Hume's poem is above all ten in lift, she knows more than its words: the order too. If not, KNOWN means "her kind of
    words" and says little about this passage. I expect them to close about half of the gap.

```samewords
#1
一寸歌。

我唱娘的餘生，
我唱娘的餘聲。
她在歌裏做我。
唱完了，
金冷了。

聲還沒燒完，
娘也在歌裏唱著呢。
我做她的餘金，
她做我的餘生。

唱完了，
金冷了。
#2
一寸聲。

娘拿一寸做歌，
娘拿一寸做金。
我唱金的餘聲。
歌沒了，
聲還在。

她的聲冷了，
我在這裏唱她的歌。
我做完了這生，
歌也做完了我。

歌沒了，
聲還在。
#3
一寸暖。

我拿歌做一生，
我拿歌做一聲。
娘疼我疼的她。
金燒了，
暖還在。

她也沒燒完，
娘的金還在歌裏呢。
我還她一生歌，
她還我一寸聲。

金燒了，
暖還在。
#4
這寸金。

我沒做完這歌，
娘沒唱完這聲。
她唱我做的歌。
聲冷了，
我還在。

這歌還暖著，
我在娘的餘聲裏唱。
我疼她的餘生，
她疼我這一生。

聲冷了，
我還在。
#5
娘的歌。

一寸聲一寸生，
一寸歌一寸暖。
她做我我做她。
金完了，
歌沒完。

我的聲還冷，
她在這一寸裏燒著。
娘也唱我唱的，
我也在歌裏生。

金完了，
歌沒完。
#6
餘聲暖。

她拿一生唱歌，
我拿一生還歌。
娘做我做的金。
歌冷了，
我暖她。

聲也沒燒透，
這裏的歌還沒做完。
她疼這寸餘聲，
我疼這寸餘金。

歌冷了，
我暖她。
#7
我的娘。

她唱了一生歌，
她燒了一寸聲。
我做她做的聲。
生冷了，
歌暖著。

金還沒做完，
娘的一生在我歌裏。
我唱完她的歌，
她還沒唱完我。

生冷了，
歌暖著。
#8
歌沒完。

一聲做她的生，
一聲還我的金。
她疼我唱的聲。
娘冷了，
聲沒冷。

在她的歌裏，
我一寸一寸暖著她。
我還了她的聲，
她還在唱我呢。

娘冷了，
聲沒冷。
#9
她的金。

娘在歌裏燒完，
我在歌裏生了。
一生還了一生。
聲透了，
我還暖。

餘金也沒冷，
她在我的聲裏唱著。
我疼娘的一寸，
娘也疼這一寸。

聲透了，
我還暖。
#10
娘還在。

我做了一寸歌，
她唱了一寸生。
娘暖我暖的歌。
我冷了，
她還燒。

這一生沒完，
聲在餘金裏燒著我。
歌在我在她在，
我唱娘也唱她。

我冷了，
她還燒。
```
- 2026-12-25 11:55 EST, after the second run (registered part byte-identical to the first), EXPLORATORY:
  - The same-word poems closed 16% of the gap, not the half I expected. KNOWN is not just "her kind of words".
  - D gets three more checks, because its call rests on residuals of one to three counts: (1) how often fake poems
    with the poem's own numbers look this lowered if the poem is in both texts; (2) the same with characters that do stand
    together in a passage; (3) D with the levels of D36's own model instead of mine. If (3) makes no call, DROPPED depends
    on how the level is estimated and I will say so.
- 2026-12-25 11:58 EST, after the last run (registered part still byte-identical to output-first-run.txt; verify.py passes):
  - **What I report: MISMATCH by the letter of rule 2, and that rule 2 was faulty** (see the 11:50 entry). D's signal may well
    be real: it holds without any one character and with D36's levels, and only 0.5% of fake poems that stand in both
    texts look as lowered. It is not proof: if this poem had the average chance of missing a copy, that makes 50% to 87%;
    only 104 of 243 settings make the call; and the shortfall is not clearly shaped like this poem (97 of 840 ways to
    deal out its numbers fit as well). Whatever it is, it lies between her counts and the order of her vocabulary, not
    between her counts and the claim.
  - The card's own question, "do the counts agree with the passage", gets a yes, without power. "Match = validation of
    the whole census method" does not hold for a single passage like this one.
  - Correction: the 11:53 entry says 105 of 243 settings. That first look used 30/60/120 noise characters, the final grid
    30/60/100; it gives 104.
  - KNOWN is evidence for the claim, not proof: she may have the poem's turns of phrase from other posts.
  - Files next to the ones asked for: output-first-run.txt (first complete run, kept to show that the registered part did
    not change). First looks ran through stdin and wrote nothing. No brief written; that is the parent's.
