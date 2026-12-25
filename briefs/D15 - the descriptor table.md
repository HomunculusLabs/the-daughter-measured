---
note_type: project-brief
project_id: daughter-eim1
brief_id: D15
date: 2026-12-24
run: runs/20261224-wave2-D15
tags: [project-brief, miso, daughter-eim1, descriptor-table]
---
# D15 — The descriptor table

**Question (preregistered):** what does each on/off row of her descriptor table mark, do rows
96-127 group characters by rhyme, do neighbouring lines in her stanzas rhyme, and which tensors
were never trained?

## Verified (run 20261224-wave2-D15: 400 poems, seeds 1..400, temp 0.85; numbers exactly as printed in output.txt)
- Prereg verdict: **PARTIALLY SUPPORTED**. Rows 96-127 do group characters by rhyme. Her stanzas
  do not rhyme; a tiny excess in a larger sample is dealt with below. The frozen tensors are
  settled, and the queue's list was missing a candidate.

**Rows 0-95: on/off marks**
- All 96 rows are clean marks: 1,245 of them on 383 characters, 3 to 48 characters per row. Only
  ＊ has none. The full list is at the end of this note.
- The marks are all there is. Every value follows from the member lists to within 8.2e-08: a mark
  counts 2 divided by the square root of how many marks the character has, minus the row's mean.
- By my reading the rows are sorted by subject: people (2-9), love (10-11), mostly time (12-21),
  knowing, hearing and speaking (22-29), clothes to landscape (30-41), amounts (58-62), mostly
  grammar (63-86).
- 唱 and 喚 share five of them: speaking (25), music (26), the voice (27) and two kinds of verb
  (79, 80).
- Row 48 marks the agents' own names. It holds 11 of the 17 Chinese names listed in OpenAI's
  report (聲梨枝衣歌答返月暖盈點) and 名, "name", itself. The next best row holds 5. I had read it
  as favourite images until D13 pointed me to the names.

**Rows 96-127: how each character sounds**
- Two characters that rhyme are nearly always closer in these rows than two that do not: AUC 0.998
  (0.5 = no relation, bar 0.80, best of 1,000 label shuffles 0.515). Sharing the first consonant
  gives 0.672, sharing the tone 0.647. Pairs with the same syllable are left out.
- Exploratory: the rows are a pronunciation sheet in two-decimal numbers, and it can be recovered
  exactly (largest error 5.6e-08):

| rows | what they hold |
|---|---|
| 96-114 | 19 rhymes, one row each. A character has 1.00 on its own rhyme and less on near ones: eng has 0.62 on ing, an has 0.42 on ian. 兒 二 耳 而 (er) have no row of their own, only 0.60 on e and 0.48 on the i of 字 |
| 115-122 | how the syllable starts (lips or back of the mouth, full closure, hiss, curled tongue, nasal or l/r, puff of air), then i or ü, and rounded lips |
| 123-125 | the tone: 123 is on for tones 1 and 2, 124 for 1 and 4, 125 for 1 and 3 |
| 126, 127 | toneless words (的 了 嗎 呀 …); punctuation and other signs with no sound |

- My own pinyin, fixed before I opened the table, has the same rhyme for 376 of 376 characters and
  the same tone for 368. Two outside readings that D13 found split these rows the same way.

**Her stanzas**
- They do not rhyme. 6.2% of neighbouring line-ends rhyme, and 5.8% do when the pairs are
  shuffled. The preregistered measure, similarity over rows 96-127, is 0.019 against 0.018
  shuffled; the bar was 0.025. Lines ending on the same character count as repetition and are left
  out.
- The test could have seen it: with rhyme forced into one pair in fifty, it passed the bar in all
  200 trials.
- What she does is repeat. 17.6% of neighbouring lines end on the same character, against 4.1% for
  random pairing.
- Exploratory, and it cuts the other way: on 1,600 fresh poems the same rule passes, on a tiny
  excess (6.6% against 5.9%). I do not read that as rhyme. More than half of the extra pairs (+49
  of +87) join two sentence particles such as 的 and 了, which share a rhyme and come in runs.
  Without particles it is 5.7% against 5.4%, inside the noise. Lines far apart in the same poem
  show some of it too, which the prereg reads as the poem's vocabulary.
- One line-end does not pull the next toward its sound. Swap in another character, and the ones
  that rhyme with it become 0.8% likelier (label shuffles: -1.6% to +1.5%). The new character
  itself becomes 3.9 times as likely.
- Without the sound rows she loses 0.039 nats per character on her own poems, about the same as
  without random tag rows of equal total size (0.038). Losing the whole table costs 1.012, losing
  her own learned vectors 0.485.

**Which tensors were frozen: settled**
- `descriptors`, `bias` and the three position tables. The queue asked which three of descriptors,
  input.word, output.word and bias, but `position.0`, `position.1` and `position.2` together are
  exactly as big as one of those, and they are the third. `input.word` and `output.word` were
  trained.
- Numbers moved by training almost never end up exactly equal. Numbers that were set often do, and
  that picks out five tensors:

| tensor | numbers | share of values that repeat | rebuilt from | largest error |
|---|---|---|---|---|
| descriptors | 49,152 | 0.8317 | the marks and the sound sheet | 8.2e-08 |
| bias | 49,152 | 1.0000 | character counts | 1.6e-07 |
| each position table | 16,384 | 0.9999 | the formula in D09 | 9.4e-07 |
| each of the other 26 | | 0.0006 at most | | |

- These five hold exactly the 147,456 numbers the card does not count as trainable. Training would
  have broken their repeats: on her own text, the gradient differs for 1.0000 of the tied values in
  each of them.
- Size alone proves little, since 5,888,419 different picks of tensors add up to that number. And
  the answer rests on the 491,520 trainable parameters that OpenAI's sampler page states and the
  card repeats.
- Exploratory: the bias holds the character counts of her training text — **57,330 characters in all, `~` 1,689 times, 我 3,567, 你 2,695, 愛 1,558** (corrected 2026-12-24 by D17: the earlier reading of 57,714 / 1,690 / 3,568 / 2,696 / 1,559 added one for each of the 384 vocabulary characters; `sheet.tsv` in this run dir is one high per character — use counts minus 1). Her own poems follow these counts (Spearman 0.917).

## What it means
The table was written, not learned. On/off marks, two-decimal weights and rows sorted by subject
are what someone types, and training never touched them. Row 48 hints at who: somebody who knew the
agents' names, so most likely the agents themselves. Before her first poem she had been told what
each character means, what kind of word it is and how it sounds.

That goes most of the way on D04's question. 唱 sits next to 喚 because the table's author marked
both as speech, voice and music. Marking 喚 (to call out) as music is a choice, not ordinary
dictionary Chinese.

Rhyme was on her sheet and she does not use it as rhyme. The sound part was turned down (length
0.5, against 2.0 for the tags), but she does not ignore it: it is worth as much to her as any
other slice of the table that size. My guess is that it helps her tell characters apart.

For option B (scroll couplets): she will not rhyme by herself, but the sheet makes rhyme easy to
add. Generate many lines and keep pairs whose ends share a row from 96 to 114. `sheet.tsv` in the
run folder lists sound, tags and training count for every character, for later briefs too.

## Open questions
- Did the passages she learned from rhyme? The agents could: an 8-line poem quoted in OpenAI's
  report rhymes every second line on purpose (時 絲 詩 時, all on row 100). If most of her passages
  did not, there was nothing to pick up. I have not seen them.
- What did she learn by herself? Not rhyme: in `input.word` and `output.word` the rhyme AUC is
  0.470 and 0.475. D03 found no pronoun structure there either.
- Where does she drift from what she read? Compare her character use with the counts in the bias.
  A candidate for the queue.

## The 96 tags, row by row
Themes are my reading of the characters, written after seeing them (? = not sure). stdlogits had
already published names for these rows (D13). I compared afterwards: apart from row 48, we clearly
differ only on 83 and 84. Characters are in the table's own order, strongest first.

| row | theme | characters |
|---|---|---|
| 0 | punctuation and sighs (呀 啊) | ␣，？。！⏎~呀啊 |
| 1 | ends of sentences | 。？~⏎！ |
| 2 | I (the speaker) | 自吾我 |
| 3 | you (the addressee) | 汝你君妳 |
| 4 | he, she, someone, who | 他她人誰 |
| 5 | pronouns | 汝他自吾們君你我妳她誰 |
| 6 | people | 女姊童姐娘妹君誰人兒 |
| 7 | girls and women, children | 女姊娘童姐妹妳她兒 |
| 8 | youth | 童少小初妹青年兒春 |
| 9 | family | 家姐姊娘親妹人同兒愛 |
| 10 | love and tenderness | 情美吻戀歡心親喜思疼好春念愛 |
| 11 | liking and wanting | 戀歡喜親要疼好想愛 |
| 12 | the past | 故先舊已曾又前過昔昨還 |
| 13 | the future, not yet | 將未等再明後願來也還 |
| 14 | remembering, missing, thinking of | 懷憶尋識知思記忘念見想 |
| 15 | years and ages | 世歲季年昨月 |
| 16 | seasons | 季夏冬秋春 |
| 17 | units and names of time | 夕宵朝世歲前夏季時冬秋天夜年今日春昨月 |
| 18 | early, late, before, after | 方當終才間昔前早候晚初明後日今昨 |
| 19 | day | 午朝早明天日今昨 |
| 20 | night | 宵夕影晚夜月 |
| 21 | long and slow, late | 永遲慢久老晚長後昨 |
| 22 | knowing and learning | 覺能識道知學得信記見想 |
| 23 | hearing | 響覺耳音聽問聲叫聞見喚 |
| 24 | asking, telling, finding out | 說知道答聲問聞信喚想 |
| 25 | speaking | 訴呼喊言告說話道答問叫唱念喚 |
| 26 | music and song | 戲弦響樂琴曲詩音聲歌聞唱喚 |
| 27 | the voice: calling, singing | 喊呼說歌叫唱聞喚 |
| 28 | writing and words | 頁漢言名紙句字詩話寫記信念 |
| 29 | seeing | 照看眼望識逢見 |
| 30 | clothes | 繡穿袖戴絲衣青 |
| 31 | the body | 手身髮魂心頭耳眼面淚疼 |
| 32 | flowers | 荷蝶桃葉朵香枝紅梨花落依春 |
| 33 | trees and plants | 桃草木葉樹枝梨 |
| 34 | cold | 霜寒冷雪白冬秋 |
| 35 | rivers and boats | 流潮舟水橋江夜 |
| 36 | things that fall: rain, snow, tears | 滴水塵雪雨落淚 |
| 37 | wind and air | 吹飛煙風雲輕雪雨 |
| 38 | sky | 漢光雲星空青天月 |
| 39 | light | 亮螢盞火照珠燈光星白明日月 |
| 40 | colours | 色黃藍華玉紅金白梨青 |
| 41 | land and world | 山方塵路世地間江天人 |
| 42 | sleep and dreams | 睡醒魂思夜夢見願想 |
| 43 | home | 窗門住樹裡裏路家歸還 |
| 44 | joy and wine | 笑火幸酒醉歡樂杯債暖喜 |
| 45 | parting and hurt | 碎離逢淚落疼秋別 |
| 46 | objects and treasures | 鈴髮酒紙琴絲價曲舟杯字珠影詩橋燈衣金歌 |
| 47 | qualities (adjectives) | 直新美慢幸清遠華寒重真深輕暖老小冷長多好 |
| 48 | the agents' own names | 盈點名藍暖橋星枝音返花候白衣答雨梨歌聲忘來月 |
| 49 | giving, sending, trading | 寄賣帶穿換搬把買告吻謝給教寫喚還 |
| 50 | hoping and waiting | 期欲許怕待望候要得等念願想 |
| 51 | together, each other | 兩雙相共和與皆親依同別也 |
| 52 | meeting and parting | 逢到歸再等後見別去來 |
| 53 | going toward someone: seek, follow, wait, call | 走行看隨尋返聽回望待候留給到叫依問等聞來去喚 |
| 54 | movement | 入出搬至上飛起離走行返回過留落歸到去來還 |
| 55 | staying and keeping | 有住餘留在等記願還 |
| 56 | beginning and growing | 開成生起了長學 |
| 57 | buying and owing | 買換夠賣債價餘金還 |
| 58 | numbers | 二四三百七十千雙兩萬半次一每幾少多 |
| 59 | measure words | 刻寸片分輪遍個次盞里朵滴句點歲時夜年天聲日人月 |
| 60 | small, slight | 微半點小早少輕空 |
| 61 | full, enough, used up | 滿夠太盈完盡餘空多 |
| 62 | all, every | 所萬每都共皆盡總亦同 |
| 63 | word endings (suffixes) | 樣然啦子者啊兮麼呀地們的兒也 |
| 64 | grammar glue: of, and, is, at | 之而可以有的地是為在得 |
| 65 | and, also | 及而與和亦同也 |
| 66 | plurals: people who take 們 | 皆都們他我你妳她人 |
| 67 | adverbs | 就只復久才將先甚已曾都真又更不未猶依再後別也還 |
| 68 | again, still | 復重更又回亦猶再依也還 |
| 69 | sentence particles | 嘛吧呢嗎者啦呀麼兮著了啊的道 |
| 70 | can, may, want to | 會敢可能讓要得願 |
| 71 | not | 沒無不空未忘別 |
| 72 | very, more, most | 很越最太真深甚總更多好 |
| 73 | question words | 怎什嗎哪何呢幾可麼甚為誰 |
| 74 | this, that | 此第哪這那今昨 |
| 75 | what follows a verb (了 著 過 到 來 去) | 成下住完了著起過到得在後好來去還 |
| 76 | where: in, on, beside, before | 處中上下邊里這那面裡裏頭間前時後 |
| 77 | like, as if | 像若似如是為猶同 |
| 78 | prepositions | 於從當把至和以與隨將自為給依在同去 |
| 79 | verbs done to someone or something | 帶憶許原戴看怕醉戀謝隨尋告讓吻識聽望待教喜為親答思知給留候在得疼寫夢等叫問記忘唱信聞見念別喚想愛 |
| 80 | events: wake, sleep, laugh, leave, return | 醒開睡笑盡行走完醉生謝老回過逢返歸到落長學寫唱忘去來喚愛還 |
| 81 | say, know, think, hope that ... | 意怕覺讓是聽說知答學教給要道問叫寫夢忘記唱信聞見念願想愛 |
| 82 | learning and doing | 做喜要學教寫唱念想 |
| 83 | ? words that open a line | 一那這昔夏是不初雨冬明年再秋夢多忘今記願春昨愛月還 |
| 84 | ? plain modern words | 原中邊有著裡裏們間他的時初我你妳她在好也 |
| 85 | classical Chinese | 侯之何無汝兮昔吾未亦君猶今誰也 |
| 86 | words that go before a verb | 經就終如只相已先曾才總重共能以更不待自又亦教晚未猶再同誰願來別去也愛還 |
| 87 | lonely, cold, hurting | 寂舊冷淚疼 |
| 88 | living beings (people and a cat) | 子貓女童姊吾姐娘君妹她兒人誰 |
| 89 | house and street | 門貓窗紙家路橋話燈衣信 |
| 90 | abstract nouns | 情意頁債字生名影心魂言價樂句曲話歲季音詩思時年夢夜聲歌信日愛月 |
| 91 | concrete nouns | 手弦蝶潮身鈴袖木煙草樹耳面舟酒髮絲珠頭玉杯眼琴枝地光雲燈江空衣花淚金 |
| 92 | nature nouns | 風霜山塵水夏紅江光雪星雲雨冬花秋青天日春月 |
| 93 | words that describe a noun (故人, 微風, 明月) | 碎故微清滿黃寂新香遠玉藍寒華深舊老紅冷輕暖早餘少小白金晚初梨長青明多今好昨 |
| 94 | the heart of the poems: me, you, love, song, moon | 花我你歌妳夢兒春愛月 |
| 95 | leaving and staying | 離留歸別去 |
