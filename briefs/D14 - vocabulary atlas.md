---
note_type: project-brief
project_id: daughter-eim1
brief_id: D14
date: 2026-12-24
run: runs/20261224-wave2-D14
tags: [project-brief, miso, daughter-eim1, vocabulary-atlas]
---
# D14 — Her dictionary (vocabulary atlas)

**Question (preregistered):** who are the six nearest neighbours of each of her characters in the
input dictionary, and which of those relations are her own (still there in the per-character
vectors alone) rather than given (carried by the fixed descriptor table)?

All 382 characters are listed at the end, under [The atlas](#the-atlas).

## Verified (run 20261224-wave2-D14: 382 characters, six neighbours each, 2292 relations)
Her vector for a character is a sum: a vector of its own plus a projection of the character's
fixed descriptor. A relation counts as *given* when the descriptor part supplies at least half of
the cosine and the pair does not survive in the own vectors. Surviving there means being among the
closest 1% of all pairs in that space (own cosine 0.279 and up).

- Prereg verdict: **SUPPORTED**. Mostly given: 94.3% of the relations (bar 80%). But not only: 109
  relations survive in her own vectors, against 41.0 on average when those vectors are shuffled
  among characters of similar frequency (95th percentile 55). Both also hold with survival judged by
  rank, with centred vectors and with plain shuffles.
- The first half was safer than I had realised. Her own vectors are half as long as the descriptor
  part (median 0.36 against 0.70), and random vectors of that length would leave 99.8% given (a
  baseline I added afterwards).
- Without her own vectors 4.45 of 6 neighbours stay. Without the descriptor part 0.35 stay (chance
  0.09).
- Own relations above threshold: 57 of 382 characters have a notable neighbour (cosine 0.48 and up,
  the wave-1 cut) that survives in own. Within the own vectors, 15 characters have a partner at 0.48
  or closer; random directions give none.
- Between given neighbours her own vectors lean slightly apart: mean own cosine -0.0328, shuffles
  -0.0021 to +0.0102.
- Evening 1's clusters are all given. One link of 26 survives in own, 愛-疼. Two heads, 忘 and 淚,
  have no notable neighbour at all.

| evening-1 cluster | kind | from the descriptors | notable links | survive in own |
|---|---|---|---|---|
| 愛 → 疼 思 夢 念 情 | given | 63% | 2 of 5 | 1 of 5 (疼) |
| 唱 → 喚 叫 喊 呼 | given | 80% | 4 of 4 | 0 of 4 |
| 妳 → 你 | given | 79% | 1 of 1 | 0 of 1 |
| 姊 → 姐 妹 娘 | given | 95% | 3 of 3 | 0 of 3 |
| 霜 → 雪 冬 | given | 89% | 2 of 2 | 0 of 2 |
| 忘 → 憶 記 | given | 78% | 0 of 2 | 0 of 2 |
| 債 → 價 買 笑 醉 換 | given | 87% | 2 of 5 | 0 of 5 |
| 淚 → 手 髮 眼 心 | given | 81% | 0 of 4 | 0 of 4 |

- Clusters (a character plus the neighbours that list it back): 46 with at least 4 members, holding
  292 of 382 characters. All 46 are given. C1 to C20 are the first 20 found. O1 to O6 come from her
  own vectors alone, and none of their pairs is close in the descriptor part. "Own pairs" counts the
  pairs inside a cluster that survive in own. Names are mine.

| | members | name | kind | mean cosine | from the descriptors | own pairs |
|---|---|---|---|---|---|---|
| C1 | 嘛吧呢嗎啊啦呀 | sentence endings | given | 0.70 | 76% | 5 of 21 |
| C2 | 四二七百十千三 | numbers | given | 0.72 | 92% | 1 of 21 |
| C3 | 妹娘姐姊童兒女 | sisters, girls, children | given | 0.62 | 95% | 0 of 21 |
| C4 | 輪寸分片刻遍個 | measure words | given | 0.64 | 96% | 1 of 21 |
| C5 | 很最越太更甚好 | very, most, more | given | 0.56 | 76% | 2 of 21 |
| C6 | 又曾先復已猶重 | again, already, still | given | 0.56 | 96% | 0 of 21 |
| C7 | 她他妳你我誰人 | people | given | 0.50 | 84% | 0 of 21 |
| C8 | 遲永久慢晚後長 | late, slow, long | given | 0.51 | 79% | 1 of 21 |
| C9 | 中邊裡裏時里處 | inside, beside, where | given | 0.53 | 92% | 1 of 21 |
| C10 | 換買賣帶寄穿搬 | trading, sending, carrying | given | 0.54 | 96% | 1 of 21 |
| C11 | 叫問喚唱聞給聽 | calling and hearing | given | 0.48 | 86% | 2 of 21 |
| C12 | 桃葉荷枝梨草蝶 | garden | given | 0.49 | 86% | 0 of 21 |
| C13 | 像似若是為如在 | like, as if, is | given | 0.48 | 85% | 0 of 21 |
| C14 | 清新輕遠寒冷小 | clear, light, cold, small | given | 0.50 | 96% | 0 of 21 |
| C15 | 音聲樂響曲歌詩 | sound and song | given | 0.49 | 86% | 0 of 21 |
| C16 | 手耳眼身髮頭魂 | body, and soul | given | 0.49 | 92% | 0 of 21 |
| C17 | 哪第那此怎什這 | this, that, which, how | given | 0.50 | 74% | 4 of 21 |
| C18 | 憶思尋知懷識記 | remembering, knowing | given | 0.45 | 87% | 1 of 21 |
| C19 | 黃華金藍玉紅色 | colors | given | 0.51 | 85% | 0 of 21 |
| C20 | 話言頁句字信紙 | words on paper | given | 0.52 | 89% | 0 of 21 |
| O1 | 著做訴待給愛 | before 你 (you) | own | 0.27 | 24% | 14 of 15 |
| O2 | 寸黃行成如 | no thread found | own | 0.08 | - | 5 of 10 |
| O3 | 當童他少 | before 年 (year) | own | 0.26 | 23% | 5 of 6 |
| O4 | 離疼喚 | before 你 (you) | own | 0.38 | 26% | 3 of 3 |
| O5 | 相麼所 | no thread found | own | 0.10 | -7% | 2 of 3 |
| O6 | 開老穿 | before 了 (done) | own | 0.25 | 31% | 2 of 3 |

(No share for O2: its mean cosine is too close to zero. A negative share means the descriptors
alone would keep the group apart.)

The other 26, all given: 許怕望待期欲等 (hoping, waiting, fearing) · 夏冬秋春季宵日 (seasons) · 敢會可能要得願 (can, dare, want) · 昨今昔舊明前朝 (then and now) · 從於以當自把將 (from, at, with) · 路窗門家山江樹 (house and landscape) · 火燈笑酒螢亮幸 (lights, wine, laughter) · 走行回返到開來 (coming and going) · 完過老逢盡夠下 (ending, passing) · 無沒侯何之汝吾 (old grammar words) · ！？。⏎，␣ (punctuation) · 總只經都就所 (only, all, always) · 雪雨塵霜水風 (weather) · 星光月青盈雲 (night sky) · 戀歡疼喜美親 (affection) · 橋衣貓舟流潮 (odds and ends) · 喊呼說訴做 (shouting, telling) · 和與同及而 (and, with) · 然樣兮子地 (word endings) · 飛吹入煙出 (blowing, in and out) · 情心名影愛 (heart and name) · 謝吻醉寫忘 (thank, kiss, forget) · 不未才相 (not, not yet) · 了著成起 (done, -ing) · 方間早終 (points in time) · 離落留碎 (leaving, falling).

- No notable neighbour, 32 of 382: 還 花 在 忘 有 候 初 天 點 夜 落 願 留 朵 盡 離 世 親 別 意 原 貓 滿 依 淚 至 漢 碎 地 把 住 逢.
- No hubs either. The most listed character, 四, is in 14 lists, where 6 is the average.

**Added after the first run** (post hoc; rules logged in PREREG.md before the numbers; the verdict
uses none of it)
- Her own vectors re-sort the table's look-alikes. Of the 2292 nearest pairs in the descriptor part,
  they pull 51 close together and push 118 far apart; shuffles give 23.4 and 23.2. Counted once per
  pair that is 29 and 69.
- Which way a pair goes tracks the next character. I put every character at the end of 24 openings
  from her poems and read off which one she thinks most likely to follow, its favourite. Pairs pulled
  together share a favourite in 69% of cases (20 of 29), pairs pushed apart in 32% (22 of 69), the
  rest in 45%. With random own vectors the three come out alike (64%, 65%, 69%).
- 愛 is the clearest example, picked after seeing the pairs. These are its six nearest in the
  descriptor part, sorted by what her own vectors do to them. The last two columns are the
  probability that 你 comes next (average over all characters: 0.04).

| | own cosine with 愛 | rank in 愛's list | 你 next, descriptor part alone | 你 next, full vector |
|---|---|---|---|---|
| 愛 love | - | - | 0.31 | 0.48 |
| 疼 ache, dote | +0.38 | 1 | 0.22 | 0.47 |
| 思 long for | +0.20 | 2 | 0.15 | 0.17 |
| 夢 dream | -0.14 | 3 | 0.19 | 0.11 |
| 戀 be in love | -0.30 | 8 | 0.27 | 0.08 |
| 意 meaning | -0.31 | 17 | 0.12 | 0.04 |
| 親 dear, kin | -0.47 | 32 | 0.13 | 0.02 |

- The closest pairs in her own vectors rarely show in the atlas (5 of 41), but 26 of the 41 share a
  favourite, against 30% of all pairs: 怎-什 (麼), 聽-看 (見), 回-原 (來), 當-童 (年), 開-老 (了).
  That is not special to her own vectors: the 41 closest descriptor pairs also score 26 of 41.
- By my rule a shared next character explains 3 of 6 own clusters: O3, O4 and O6. O1 just misses.
  Without the own vectors 你 falls from 0.337 to 0.177 there, and the rule wanted half.
- I guessed that the own vectors *hold* these habits. Mostly they do not. Give a character a donor's
  own vector and the donor's favourite goes from probability 0.036 to 0.069. Give it the donor's
  descriptor part instead and it goes to 0.138.
- The given part really is the table. Her learned projection keeps 4.74 of its six nearest
  neighbours, and random projections keep 4.76 to 4.85. Rows 96-127, D03's sound lead, supply 1% of
  the descriptor closeness, so these lists are not about rhyme.

## What it means
The dictionary is the table read back. It sorts characters by what they are: numbers, seasons, body
parts, words for calling. All of evening 1's clusters come from there. A neighbour list from
`m.embed` is evidence about whoever made the table, and only rarely about what she learned from the
poems.

What she added is a correction for use. In the descriptor part 愛 sits with dear, dream, in love and
ache, and on that alone she would lean toward 你 after every one of them. Her own vectors keep 愛你 and
疼你 and mostly cancel 親你 and 戀你; after 親 she expects 愛 itself (0.25), as in 親愛, "dear". So 疼
climbs from rank 10 in the raw table and rank 4 in the descriptor part to closest, and 親 drops from
first to rank 32. Evening 1's "love sits next to ache" is partly hers after all, though the likely
reason is usage: both are followed by 你.

For later briefs: a plain entry below is the table. A bold one may be hers, but shuffles alone would
make about 41 of the 109, so check its own cosine in atlas.tsv before building on it.

## Open questions
- The next-character habits are her own predictions, and those use the same vectors. Random own
  vectors do not reproduce the pattern, but counting next characters in text she did not write would
  be the clean test.
- Does the output dictionary correct the table in the same way? Its neighbour lists are in lists.tsv,
  not analysed.
- For D08: her own vectors pull 疼 and 思 toward 愛 and push 戀, 意 and 親 away. Does what she writes
  near 愛 split the same way?
- 寸黃行成如 and 相麼所 hang together in her own vectors, and I cannot say why.
- Which tags hold each cluster is printed under S5 in output.txt, with row numbers. D15 is reading
  those rows.

## The atlas
A row is a character with my gloss, then its six nearest neighbours in the full embedding, nearest
first, with cosines. Notable ones are on the left, ordinary ones on the right (the cut is on unrounded
values, so a few .48s are on the right).

- plain: given
- **bold**: also close in her own vectors (shared)
- **bold°**: close there, and the descriptors supply less than half (own)
- ?: the descriptors supply less than half, and it is not close in own either (unclear)

⏎ is the line break, ␣ the space; `~` and ＊ are left out. Order is her vocabulary's, roughly most
common first. In the run dir, atlas.tsv has every cosine and split, and lists.tsv the six nearest in
each space.

| character | notable (.48 and up) | ordinary |
|---|---|---|
| 。 full stop | **？.91** ！.89 ⏎.74 ，.72 ␣.59 | 最.25 |
| 我 I | 她.64 他.61 你.60 妳.57 | 吾.47 們.45 |
| 你 you | 妳.83 她.65 我.60 們.60 他.58 汝.54 |  |
| 愛 love | **疼.64** 思.48 | 夢.42 **待.40** 念.40 情.40 |
| ⏎ line break | **␣.79** ！.78 。.74 ，.73 ？.71 | 照.28? |
| 來 come | **去.58** 返.50 | 走.47 到.45 **開.38** 過.34 |
| ， comma | ␣.76 ⏎.73 。.72 ？.71 ！.70 | 呀.29 |
| 的 's, of | 者.64 兮.62 啦.59 | 啊.48 呀.47 麼.46 |
| 也 also | 亦.62 猶.59 復.55 又.53 再.52 **都.50°** |  |
| 年 year | 歲.51 季.50 | 句.41 前.34 日.33 月.33 |
| 一 one | 四.68 二.66 七.66 兩.64 百.59 雙.55 |  |
| 了 done (le) | 吧.63 嘛.59 著.58 呢.54 成.53 起.48 |  |
| 唱 sing | 喚.64 叫.60 喊.58 做.56 學.55 呼.54 |  |
| 月 moon | 星.52 | 夏.44 光.42 夕.41 宵.38 雨.38 |
| 還 still |  | 猶.45 再.45 住.44 也.43 曾.43 又.39 |
| ␣ space | **⏎.79** ，.76 ！.67 ？.60 。.59 | 最.27? |
| ？ question mark | **。.91** **！.90** ⏎.71 ，.71 ␣.60 | 最.27? |
| 花 flower |  | 蝶.41 朵.37 雪.37 月.35 枝.35 紅.34 |
| 兒 child | 妹.66 姊.65 姐.62 娘.57 子.54 | 童.47 |
| 聽 listen | **看.68** 叫.56 覺.53 聞.52 | 望.46 問.46 |
| 是 is | 像.62 似.56 為.54 若.50 | 有.44 之.40 |
| 夢 dream | 魂.54 | 歌.42 愛.42 情.36 心.33 意.33 |
| 嗎 yes/no? | 呢.84 **嘛.80** 麼.64 吧.63 啊.56 啦.51 |  |
| 得 get | 可.49 | 敢.42 許.36 望.35 能.33 會.32 |
| 在 at |  | 為.47 有.39 與.37 像.37 至.35 戴.34 |
| 知 know | 憶.61 識.56 | 信.46 答.43 問.41 懷.41 |
| 妳 you (f.) | 你.83 她.73 我.57 他.55 汝.51 | 們.45 |
| 春 spring | **秋.67** 夏.56 冬.56 | 荷.42 季.37 花.30 |
| 聲 sound | 音.68 **雨.53** | 響.42 生.42 詩.40 歌.40 |
| 呀 ya! | **啊.86** 啦.76 兮.68 嘛.67 者.66 吧.65 |  |
| 如 like | 似.61 若.56 像.54 | 猶.44 同.43 以.36 |
| 不 not | 未.60 才.54 就.51 只.49 沒.49 | **相.46°** |
| 時 time | 中.54 里.50 邊.48 | 裡.38 分.38 歲.37 |
| 歌 song | 曲.56 音.56 詩.55 琴.50 | 樂.48 價.45 |
| 見 see | 覺.55 識.53 | 喚.46 逢.44 叫.43 響.42 |
| 歲 years old | 季.56 年.51 日.49 句.48 | 輪.37 時.37 |
| 記 remember | **識.59** 覺.51 | 憶.46 忘.41 知.40 寫.38 |
| 忘 forget |  | 憶.46 記.41 **賣.41°** 謝.40 寫.37 見.37 |
| 有 have |  | 是.44 為.41 在.39 而.36 之.35 的.34 |
| 問 ask | 叫.65 聞.58 喚.54 訴.53 說.53 答.50 |  |
| 誰 who | 她.52 他.51 | 人.44 吾.43 君.43 女.38 |
| 名 name | 頁.63 句.53 言.50 | 字.46 情.45 話.41 |
| 說 say | 喊.63 呼.60 道.58 問.53 | 唱.47 答.45 |
| 裏 inside | 裡.88 中.65 邊.58 里.49 門.49 | 上.43 |
| 字 written word | 頁.66 詩.57 句.56 紙.56 言.56 話.54 |  |
| 生 life, birth | 開.49 | 聲.42 成.37 情.36 星.34 名.32 |
| 君 you, my lord | 汝.63 吾.53 你.48 | 誰.43 子.42 妳.40 |
| 明 bright | 今.62 昨.53 當.52 昔.50 | 早.44 初.39 |
| 今 now | 昨.68 明.62 昔.57 早.54 此.49 | 當.48 |
| 青 green | 星.52 藍.49 | **妹.46** 華.43 紅.43 盈.43? |
| 又 again | 曾.70 先.68 復.66 已.65 猶.64 重.60 |  |
| 給 give | **教.67** **叫.58** 讓.55 吻.51 **喚.48** | 帶.47 |
| 日 day, sun | 朝.55 歲.49 | 夜.47 夏.46 昨.41 天.40 |
| 候 wait, season |  | 望.48 隨.47 許.40 待.38 聞.38 返.36 |
| 白 white | 藍.58 黃.49 華.48 | 寒.47 紅.46 冷.46 |
| 人 person | 她.50 | 他.47 誰.44 世.44? 姐.43 娘.40 |
| 都 all | 就.62 總.58 皆.57 只.52 **也.50°** 復.50 |  |
| 風 wind | 雨.49 雪.49 吹.49 雲.48 | 霜.46 山.44 |
| 千 thousand | **百.83** 十.74 二.72 四.71 三.71 萬.70 |  |
| 去 go | **來.58** | 到.43 走.41 至.39 **當.38°** 晚.35? |
| 早 early | 今.54 方.51 | 晚.47 當.44 明.44 昔.43 |
| 初 at first |  | 今.45 少.44 昔.44 早.42 明.39 昨.36 |
| 相 each other | 共.57 雙.50 兩.50 | **不.46°** 皆.45 重.43 |
| 想 think, miss | 念.60 要.59 | 許.45 待.40 願.39 期.39 |
| 昨 yesterday | 今.68 昔.55 **舊.55°** 明.53 前.50 | 朝.46 |
| 麼 wh- ending | 呢.69 嗎.64 嘛.62 啦.62 啊.61 者.59 |  |
| 天 sky, day |  | 朝.47 世.47 山.47 塵.40 日.40 遍.37 |
| 她 she | 他.79 妳.73 你.65 我.64 誰.52 人.50 |  |
| 道 way, say | 說.58 | 答.43 吧.40 嘛.40 訴.40 問.39 |
| 衣 clothes | 袖.57 橋.55 絲.54 枝.52 紙.52 燈.52 |  |
| 輕 light, soft | 清.63 新.57 | 冷.48 小.44 吹.38 微.37 |
| 開 open | 成.50 走.49 學.49 生.49 | 到.47 行.39 |
| 晚 evening, late | **遲.61** 終.48 | 早.47 後.47 久.46 永.45 |
| 這 this | 那.78 第.59 哪.53 此.50 | **怎.40°** 處.40 |
| 要 want | 想.59 做.51 敢.49 | 會.48 願.47 教.45 |
| 那 that | 這.78 哪.61 第.56 此.51 | **怎.46°** 每.44? |
| 心 heart | 情.68 魂.62 | 身.47 手.46 髮.45 淚.41 |
| 多 many | 太.50 深.48 | 很.46 **好.45°** 百.44 清.42 |
| 好 good | 美.54 很.53 | **多.45°** 深.43 太.42 越.41 |
| 等 wait | 待.52 許.49 | 望.40 留.37 尋.36 候.35 |
| 影 shadow | 價.54 曲.50 | 字.46 燈.46 歌.43 情.40 |
| 何 what (old) | **幾.55** 可.53 什.50 | 怎.47 無.47 之.46 |
| 過 pass | 到.60 完.59 | 落.47 起.47 **下.46°** 歸.40 |
| 歸 return | **回.60°** | 睡.48 醒.45 過.40 行.38 出.38 |
| 呢 and…? | 嘛.84 嗎.84 **吧.75** 麼.69 **啊.64** 啦.62 |  |
| 音 tone | 聲.68 樂.60 響.59 曲.56 歌.56 詩.54 |  |
| 答 answer | 問.50 | 說.45 知.43 道.43 聞.41 聲.38 |
| 會 will, can | 敢.81 能.58 可.55 | 要.48 讓.39 願.37 |
| ！ exclamation | **？.90** 。.89 ⏎.78 ，.70 ␣.67 | 最.25 |
| 每 every | 萬.62 **第.51°** **十.51** 千.50 所.50 二.50 |  |
| 點 dot, a bit |  | 聲.39 月.33 小.32 微.32 返.31 半.30 |
| 回 go back | **歸.60°** 走.52 | 行.48 出.46 再.34 **原.32°** |
| 們 plural | 你.60 樣.52 | 然.46 妳.45 他.45 我.45 |
| 夜 night |  | 日.47 宵.46 夕.46 水.38 流.38 舟.37 |
| 上 up | 下.56 里.49 | 邊.47 裡.45 裏.43 處.42 |
| 亦 also (old) | 猶.67 也.62 重.56 復.56 再.51 又.50 |  |
| 枝 branch | 桃.62 草.58 葉.57 衣.52 木.51 梨.49 |  |
| 到 arrive | 過.60 走.51 | 開.47 來.45 完.44 落.43 |
| 雨 rain | 雪.58 **聲.53** 風.49 | 音.43 塵.41 星.40 |
| 真 true | 甚.54 | 直.47 很.46 好.41 越.40 更.39 |
| 可 may | 敢.66 會.55 何.53 得.49 | **所.40°** 之.39 |
| 落 fall |  | 過.47 荷.47 離.46 到.43 行.41 逢.37 |
| 長 long | 老.52 | 遲.48 慢.47 永.46 久.40 清.38 |
| 啊 ah | **呀.86** 啦.84 嘛.74 **吧.73** 兮.67 者.65 |  |
| 再 once more | 重.59 復.58 又.56 未.54 也.52 已.51 |  |
| 喚 call | 唱.64 叫.63 聞.60 **訴.55** 問.54 喊.52 |  |
| 就 then | 只.73 曾.63 都.62 又.58 總.58 先.55 |  |
| 盈 brimming | 星.49 | 青.43? 姊.40? 名.38 夠.35 衣.33 |
| 著 -ing | 了.58 | 住.43 吧.42 嘛.41 的.36 下.35 |
| 願 wish |  | 要.47 敢.40 想.39 期.38 終.38 欲.37 |
| 玉 jade | 金.59 黃.57 藍.54 色.49 紅.48 | 華.47 |
| 未 not yet | 不.60 再.54 沒.49 才.49 已.48 | 曾.46 |
| 暖 warm | 寒.55 遠.54 幸.50 新.49 | 藍.43 冷.42 |
| 之 of (old) | 而.49 | 侯.48 **以.47** 何.46 無.45 是.40 |
| 冬 winter | 夏.74 秋.64 春.56 霜.51 | 季.41 日.38 |
| 梨 pear | 桃.60 荷.58 藍.53 枝.49 華.49 | 紅.46 |
| 為 for | 似.58 像.54 是.54 | 在.47 隨.45 給.44 |
| 沒 not have | 無.52 未.49 不.49 | 別.32 所.32? 空.29 |
| 起 rise | 成.50 了.48 | 過.47 出.44 到.40 住.34 |
| 與 with (old) | 和.79 同.64 於.53 | 及.45 **將.41** 從.39 |
| 樣 manner | 然.73 子.54 們.52 | 啦.48 兮.46 地.42 |
| 樂 joy, music | 音.60 詩.55 曲.54 | 歌.48 弦.46 戲.45 |
| 前 before | 昨.50 | 昔.48 間.47 今.47 先.42 後.41 |
| 中 middle | **邊.78** 裡.69 裏.65 時.54 里.53 處.50 |  |
| 聞 hear, smell | 喚.60 叫.59 問.58 聽.52 | 響.47 唱.44 |
| 姊 elder sister | 姐.85 妹.78 娘.72 兒.65 童.56 女.48 |  |
| 間 between | 方.53 邊.52 | 前.47 中.47 面.37 山.33 |
| 久 long time | 永.72 遲.69 後.57 慢.56 | 晚.46 老.43 |
| 遠 far | 寒.64 清.62 新.58 暖.54 深.53 | 華.45 |
| 已 already | 先.77 曾.73 又.65 只.59 才.58 就.52 |  |
| 秋 autumn | **春.67** 冬.64 夏.57 | 霜.42 昨.37 宵.31 |
| 曾 once, ever | 已.73 先.73 又.70 就.63 只.59 更.57 |  |
| 葉 leaf | 桃.74 枝.57 草.51 荷.49 | 蝶.47 木.44 |
| 頭 head | 面.68 手.57 處.51 | 眼.45 耳.45 身.41 |
| 同 same | 與.64 和.57 共.56 | 如.43 皆.41 **此.38°** |
| 幾 how many | 二.63 四.63 七.56 **何.55** 十.55 百.54 |  |
| 妹 younger sister | 娘.79 姐.79 姊.78 童.75 兒.66 女.57 |  |
| 吧 let's | 嘛.89 **呢.75** **啊.73** 啦.71 呀.65 了.63 |  |
| 十 ten | 二.76 千.74 四.71 七.69 百.69 三.67 |  |
| 個 counter | 片.66 輪.63 刻.63 分.56 遍.55 寸.54 |  |
| 此 this (old) | 第.73 哪.60 那.51 這.50 今.49 | 昨.39 |
| 髮 hair | 手.60 身.57 耳.56 珠.51 眼.51 琴.48 |  |
| 買 buy | 賣.83 換.75 帶.55 夠.51 寄.49 債.48 |  |
| 像 resemble | 似.78 若.74 是.62 為.54 如.54 | 在.37 |
| 喜 glad | 歡.75 戀.53 | 幸.40 火.39 思.38 醉.37 |
| 老 old (age) | 慢.63 長.52 **完.51** | 遲.47 碎.45 永.43 |
| 女 woman | 姐.66 妹.57 娘.52 童.51 姊.48 | 貓.48 |
| 識 recognize | **記.59** 憶.57 知.56 見.53 尋.50 | 看.43 |
| 故 old, so | 舊.68 | 昔.40 少.38 **二.35°** 微.35 無.35? |
| 絲 silk | 袖.59 衣.54 繡.49 | 琴.47 髮.44 草.44 |
| 及 and, reach | 而.58 | 和.48 與.45 同.36 亦.31 在.22? |
| 水 water | 塵.62 江.60 雪.49 | 山.44 雲.42 雨.40 |
| 裡 inside | 裏.88 中.69 邊.62 里.49 | 門.47 上.45 |
| 雪 snow | 雨.58 塵.56 霜.51 水.49 風.49 | 滴.40 |
| 光 light | 星.60 珠.50 雲.49 燈.48 | 山.42 月.42 |
| 娘 mother, girl | 妹.79 姐.79 姊.72 兒.57 童.56 女.52 |  |
| 思 long for | 憶.63 愛.48 | 魂.46 **念.45** 吻.44 情.42 |
| 寫 write | 寄.55 教.53 唱.50 | 謝.48 帶.46 學.45 |
| 更 more | 很.61 太.59 越.57 曾.57 最.54 又.51 |  |
| 留 stay, keep |  | 尋.42 離.41 待.41 走.37 等.37 叫.32 |
| 下 down | 上.56 里.53 | 處.48 **過.46°** 邊.46 完.44 |
| 家 home | 門.62 窗.58 路.53 | 裏.37 衣.36 燈.35 |
| 很 very | 最.82 越.81 **太.78** 更.61 甚.59 好.53 |  |
| 以 by, with | 從.59 於.51 | **之.47** 至.44 為.43 如.36 |
| 歡 joyful | 喜.75 戀.57 | 疼.40 親.39 幸.38 美.36 |
| 疼 ache, dote | **愛.64** 戀.55 吻.50 | **喚.44°** 歡.40 **尋.39°** |
| 只 only | 就.73 總.62 已.59 曾.59 才.58 先.57 |  |
| 後 after | 久.57 遲.51 | 晚.47 永.43 前.41 中.40 |
| 紅 red | 藍.58 黃.56 華.50 金.49 玉.48 | 梨.46 |
| 流 flow | 潮.57 | 舟.46 江.44 橋.43 水.39 夜.38 |
| 看 look | **聽.68** 望.68 照.59 隨.54 尋.50 | 待.47 |
| 新 new | 清.72 遠.58 輕.57 寒.55 暖.49 | 華.46 |
| 朵 blossom count |  | 片.46 個.46 刻.46 荷.45 **香.44** 分.42 |
| 似 as if | 像.78 若.77 如.61 為.58 是.56 | 同.36 |
| 念 miss, recite | 想.60 待.52 尋.48 | 憶.46 **思.45** 許.43 |
| 成 become | 了.53 起.50 開.50 | 生.37 長.33 著.32 |
| 兩 two | 雙.86 一.64 三.58 四.57 百.57 二.56 |  |
| 手 hand | 耳.63 眼.62 身.60 髮.60 頭.57 魂.49 |  |
| 盡 to the end |  | 完.47 逢.39 夠.37 醒.31 盈.31 落.28? |
| 萬 ten thousand | 千.70 **四.69** **百.67** 二.65 每.62 三.61 |  |
| 無 without | 沒.52 侯.51 | 何.47 之.45 汝.40 吾.39 |
| 若 if | 似.77 像.74 如.56 是.50 | 為.43 猶.41 |
| 少 few | 小.58 百.56 四.52 半.52 幾.48 千.48 |  |
| 猶 still (old) | 亦.67 又.64 復.63 也.59 曾.53 重.51 |  |
| 小 small | 少.58 清.52 | 新.46 微.45 輕.44 華.43 |
| 而 and yet | 及.58 之.49 | 和.42 亦.40 為.39 與.37 |
| 吹 blow | 飛.71 煙.55 風.49 | 輕.38 雲.34 雪.31 |
| 離 part, leave |  | 落.46 留.41 出.39 **疼.38°** 入.38 碎.38 |
| 兮 oh (old) | 啦.72 者.69 呀.68 啊.67 的.62 然.56 |  |
| 望 gaze, hope | 看.68 待.59 怕.59 許.58 隨.52 尋.50 |  |
| 世 world, life |  | 天.47 人.44? 季.40 朝.40 方.38 夕.36 |
| 雲 cloud | 光.49 風.48 | 水.42 煙.42 塵.40 星.40 |
| 寸 inch | **輪.78** 分.66 刻.61 盞.59 片.56 個.54 |  |
| 汝 you (old) | 君.63 你.54 吾.52 妳.51 | 侯.42 無.40 |
| 啦 la! | 啊.84 者.78 呀.76 嘛.72 兮.72 吧.71 |  |
| 句 line, sentence | 頁.71 言.62 字.56 話.55 名.53 歲.48 |  |
| 親 dear, kin |  | 戀.43 歡.39 喜.34 皆.30? 疼.29 美.27 |
| 走 walk | 行.58 回.52 返.52 到.51 開.49 | 來.47 |
| 能 can | 會.58 敢.49 | 經.42 曾.38 可.38 才.37 |
| 尋 seek | 憶.62 待.57 隨.51 望.50 戴.50 識.50 |  |
| 身 body | 手.60 眼.59 髮.57 耳.54 | 心.47 魂.44 |
| 空 empty | 微.52 | **耳.41°** 雲.36 半.31 輕.30 盈.29 |
| 最 most | 很.82 越.82 太.66 甚.54 更.54 | 總.44 |
| 吾 I (old) | 君.53 汝.52 | 我.47 自.45 誰.43 無.39 |
| 星 star | 光.60 螢.54 月.52 青.52 盈.49 | 雲.40 |
| 第 -th | 此.73 哪.63 這.59 那.56 **每.51°** | 十.27 |
| 從 from | 於.71 以.59 當.55 自.48 | 把.48 將.45 |
| 叫 call, shout | 問.65 喚.63 唱.60 聞.59 **給.58** 聽.56 |  |
| 燈 lamp | 珠.68 杯.57 火.53 紙.52 衣.52 酒.49 |  |
| 總 always | 只.62 經.59 都.58 就.58 所.52 | 更.46 |
| 處 place | 邊.56 里.51 頭.51 中.50 面.49 | 下.48 |
| 別 part; don't |  | 相.40 未.40 再.35 才.34 已.34 不.34 |
| 隨 follow | 看.54 望.52 尋.51 待.48 | 候.47 為.45 |
| 耳 ear | 手.63 髮.56 身.54 眼.51 | 頭.45 **空.41°** |
| 戲 play | 弦.63 響.49 | 琴.46 樂.45 曲.43 歌.43 |
| 金 gold | 黃.60 玉.59 珠.53 藍.52 紅.49 | 白.44 |
| 哪 which | 第.63 那.61 此.60 怎.58 什.55 這.53 |  |
| 百 hundred | **千.83** 四.74 七.72 二.72 十.69 **萬.67** |  |
| 三 three | 七.72 二.71 千.71 四.70 十.67 百.64 |  |
| 餘 left over | 夠.53 | 滿.37 有.32 **雙.30°** 故.30 盈.29 |
| 亮 shining | 螢.60 盞.59 火.50 | 光.41 照.38 白.34 |
| 戀 be in love | 歡.57 疼.55 喜.53 | 美.44 親.43 思.39 |
| 當 when | 從.55 明.52 | 今.48 於.45 方.44 早.44 |
| 深 deep | 遠.53 清.50 多.48 | 新.46 好.43 很.42 |
| 信 letter, trust | 話.51 頁.49 | 知.46 言.42 問.40 名.38 |
| 霜 frost | 雪.51 冬.51 | 山.47 風.46 秋.42 冷.41 |
| 學 learn | 唱.55 開.49 | 做.47 覺.46 寫.45 教.40 |
| 美 beautiful | 好.54 | 戀.44 直.40 清.39 深.37 新.36 |
| 意 meaning |  | 季.37 價.36 情.34 夢.33 歲.33 名.33 |
| 穿 wear | **寄.58** 換.53 帶.52 賣.51 | 袖.43 買.41 |
| 遲 late | 永.78 久.69 慢.67 **晚.61** 後.51 | 長.48 |
| 待 await, treat | 望.59 尋.57 許.55 念.52 等.52 怕.51 |  |
| 讓 let | **教.65** 給.55 怕.54 唱.49 叫.48 | 望.44 |
| 螢 firefly | 亮.60 星.54 火.52 | 燈.41 盞.40 光.40 |
| 夕 dusk | 宵.74 | 夜.46 夏.45 月.41 世.36 朝.33 |
| 舟 boat | 潮.64 | 流.46 橋.44 珠.41 江.41 絲.37 |
| 自 self | 從.48 | 吾.45 我.40 於.36 **皆.35** 終.34 |
| 里 mile | 下.53 中.53 邊.52 處.51 遍.51 時.50 |  |
| 朝 morning | 日.55 午.53 | 天.47 昨.46 宵.45 今.44 |
| 酒 wine | 杯.62 笑.54 火.52 燈.49 | 幸.47 琴.43 |
| 冷 cold | 寒.67 清.54 | 輕.48 白.46 新.45 暖.42 |
| 山 mountain | 塵.59 江.58 | 霜.47 天.47 路.46 風.44 |
| 所 that which | 總.52 每.50 | 共.47 皆.45 都.44 萬.44 |
| 共 together | 皆.61 相.57 同.56 | 所.47 亦.43 總.43 |
| 二 two | 四.82 十.76 千.72 百.72 七.72 三.71 |  |
| 醉 drunk | 笑.72 杯.50 謝.48 | 火.46 債.43 幸.42 |
| 次 times, next | **三.51** 七.48 **分.48** | 遍.47 刻.45 四.43 |
| 飛 fly | 吹.71 | 入.46 煙.46 出.46 風.42 至.37 |
| 原 original |  | **帶.36** 邊.32 **回.32°** 謝.31 **歸.31°** 搬.29? |
| 做 do | 教.57 唱.56 要.51 | 學.47 喊.44 寫.40 |
| 然 thus | 樣.73 兮.56 者.55 啦.53 子.48 | 地.48 |
| 太 too | **很.78** 越.67 最.66 更.59 多.50 | 甚.48 |
| 邊 side | **中.78** 裡.62 裏.58 處.56 間.52 里.52 |  |
| 微 faint | 半.54 空.52 | 小.45 輕.37 清.37 早.36 |
| 於 at (old) | 從.71 與.53 和.52 將.52 以.51 | 當.45 |
| 返 turn back | 走.52 來.50 | 行.44 衣.43? **藍.41** 醒.41 |
| 貓 cat |  | 女.48 橋.45 姐.45 紙.44 娘.39 妹.39 |
| 清 clear | 新.72 輕.63 遠.62 寒.55 冷.54 小.52 |  |
| 怎 how | **什.90** 甚.69 哪.58 幾.51 | 何.47 **那.46°** |
| 越 exceed | 最.82 很.81 太.67 甚.60 更.57 | 總.43 |
| 色 color | 黃.53 玉.49 | 藍.43 紅.40 金.40 華.36 |
| 四 four | 二.82 七.80 百.74 十.71 千.71 三.70 |  |
| 滿 full |  | 寒.38 夠.38 餘.37 暖.35 遠.34 新.33 |
| 照 shine on | 看.59 望.48 | 逢.40 亮.38 珠.34 盞.33 |
| 謝 thank, wither | 帶.59 寄.52 吻.49 醉.48 | 寫.48 忘.40 |
| 片 slice | 遍.78 輪.67 刻.67 個.66 盞.62 分.61 |  |
| 完 finish | 過.59 **老.51** | 逢.47 盡.47 夠.46 下.44 |
| 寒 cold | 冷.67 遠.64 暖.55 清.55 新.55 華.48 |  |
| 憶 recall | 思.63 尋.62 知.61 懷.58 識.57 | 記.46 |
| 賣 sell | 買.83 換.75 寄.55 帶.55 穿.51 | 寫.45 |
| 甚 very, what | 什.70 怎.69 越.60 很.59 最.54 真.54 |  |
| 出 out | 入.64 | 至.48 搬.47 回.46 飛.46 起.44 |
| 許 promise, allow | 怕.67 望.58 待.55 期.55 欲.54 等.49 |  |
| 夏 summer | 冬.74 秋.57 春.56 季.52 | 宵.47 日.46 |
| 入 enter | 出.64 | 飛.46 至.43 搬.38 離.38 上.36 |
| 欲 desire | 期.78 許.54 | 怕.41 願.37 要.36 想.34 |
| 塵 dust | 水.62 山.59 雪.56 | 滴.45 雨.41 天.40 |
| 杯 cup | 酒.62 燈.57 珠.55 醉.50 火.49 | 鈴.47 |
| 者 one who | 啦.78 兮.69 呀.66 啊.65 的.64 吧.61 |  |
| 曲 tune | 詩.61 歌.56 琴.56 音.56 價.54 樂.54 |  |
| 子 child | 兒.54 樣.54 然.48 | 君.42 姐.41 們.37 |
| 依 lean on |  | 復.41 將.38 隨.36? 於.36 與.36 已.35 |
| 笑 laugh | 醉.72 酒.54 火.53 | 債.47 杯.46 幸.46 |
| 情 feeling | 心.68 | 名.45 魂.42 思.42 影.40 愛.40 |
| 詩 poem | 曲.61 字.57 樂.55 歌.55 音.54 琴.52 |  |
| 荷 lotus | 桃.72 香.58 梨.58 蝶.56 葉.49 | 落.47 |
| 弦 string | 琴.66 戲.63 曲.52 | 詩.47 樂.46 歌.43 |
| 桃 peach | 葉.74 荷.72 枝.62 梨.60 草.50 | 蝶.41 |
| 才 only then | 已.58 只.58 終.57 就.54 不.54 先.52 |  |
| 經 pass through | 總.59 只.55 曾.55 就.52 | 才.42 能.42 |
| 將 about to | 於.52 | 從.45 和.41 **與.41** 當.40 依.38 |
| 舊 old, worn | 故.68 **昨.55°** 寂.50 | 昔.41 少.37 華.34 |
| 香 fragrant | 荷.58 | 蝶.47 紅.45 梨.45 黃.44 **朵.44** |
| 侯 marquis | 無.51 | 之.48 猶.43 何.43 汝.42 昔.39 |
| 教 teach | **給.67** **讓.65** 做.57 寫.53 唱.52 叫.51 |  |
| 七 seven | 四.80 百.72 三.72 二.72 千.70 十.69 |  |
| 淚 tears |  | 手.47 髮.45 眼.43 心.41 頭.38 身.37 |
| 戴 put on | 帶.51 尋.50 | 待.42 讓.39 穿.39 憶.37 |
| 響 ring out | 音.59 覺.49 戲.49 | 聞.47 唱.46 喚.46 |
| 宵 night | 夕.74 | 夏.47 夜.46 朝.45 月.38 冬.36 |
| 言 speech | 頁.70 話.70 句.62 字.56 詩.51 名.50 |  |
| 窗 window | 路.74 門.73 家.58 | 橋.37 樹.36 袖.35? |
| 頁 page | 句.71 言.70 話.66 字.66 名.63 詩.49 |  |
| 蝶 butterfly | 荷.56 | 葉.47 香.47 枝.45 桃.41 花.41 |
| 華 splendor | 黃.61 藍.58 紅.50 梨.49 白.48 寒.48 |  |
| 至 until |  | 出.48 於.45 以.44 從.44 入.43 當.41 |
| 漢 Han |  | 言.43 頁.39 寫.37 念.32 字.32 句.30 |
| 潮 tide | 舟.64 流.57 江.50 | 橋.42 水.38 草.34 |
| 寂 silent, lonely | 舊.50 | 冷.41 微.36 香.35 故.33 長.33 |
| 永 forever | 遲.78 久.72 慢.65 | 長.46 晚.45 老.43 |
| 藍 blue | 黃.59 紅.58 華.58 白.58 玉.54 梨.53 |  |
| 寄 send | 帶.64 **穿.58** 賣.55 吻.55 換.55 寫.55 |  |
| 鈴 bell | 琴.57 曲.50 | 杯.47 髮.43 燈.43 珠.42 |
| 夠 enough | 餘.53 買.51 | 換.47 太.47 完.46 賣.44 |
| 期 date, hope | 欲.78 許.55 | 怕.45 想.39 願.38 要.35 |
| 醒 wake | 睡.79 | 歸.45 完.44 行.42 返.41 老.37 |
| 珠 pearl | 燈.68 杯.55 金.53 髮.51 光.50 琴.49 |  |
| 樹 tree | 木.62 草.57 | 枝.47 路.39 身.39 玉.37 |
| 什 what | **怎.90** 甚.70 哪.55 何.50 幾.49 | 那.39? |
| 童 child | 妹.75 娘.56 姊.56 姐.55 女.51 | 兒.47 |
| 告 tell | 帶.62 吻.53 寄.51 | 教.46 訴.44 喚.43 |
| 價 price | 曲.54 影.54 字.53 債.49 | 歌.45 珠.45 |
| 路 road | 窗.74 門.65 家.53 | 山.46 江.42 樹.39 |
| 煙 smoke | 吹.55 草.49 | 飛.46 雲.42 木.40 風.38 |
| 草 grass | 木.76 枝.58 樹.57 葉.51 桃.50 煙.49 |  |
| 他 he | 她.79 我.61 你.58 妳.55 誰.51 | 人.47 |
| 直 straight | 重.48 | 真.47 幸.46 清.42 美.40 **都.38°** |
| 碎 broken |  | 老.45 逢.40 離.38 清.36 深.35 新.35 |
| 慢 slow | 遲.67 永.65 老.63 久.56 | 長.47 晚.39 |
| 方 square, side | 間.53 早.51 終.51 | 當.44 昔.44 晚.44 |
| 睡 sleep | 醒.79 | 歸.48 完.42 醉.36 謝.35 返.34 |
| 重 heavy, again | 又.60 再.59 亦.56 曾.52 猶.51 直.48 |  |
| 嘛 you see | 吧.89 呢.84 **嗎.80** 啊.74 啦.72 呀.67 |  |
| 換 exchange | 買.75 賣.75 帶.56 寄.55 穿.53 搬.50 |  |
| 訴 confide | 喊.63 呼.57 **喚.55** 問.53 叫.52 | 告.44 |
| 地 ground |  | 然.48 樣.42 者.37 們.35 兮.35 子.34 |
| 復 again (old) | 又.66 猶.63 再.58 亦.56 也.55 已.50 |  |
| 怕 fear | 許.67 望.59 讓.54 待.51 | 期.45 念.42 |
| 行 go, walk | 走.58 | 回.48 返.44 醒.42 落.41 出.39 |
| 分 divide | 輪.77 遍.67 寸.66 刻.65 片.61 個.56 |  |
| 帶 bring | 寄.64 吻.62 告.62 謝.59 換.56 買.55 |  |
| 和 and | 與.79 同.57 於.52 | 及.48 而.42 將.41 |
| 懷 bosom | 憶.58 | 思.41 識.41 知.41 尋.39 忘.34 |
| 刻 moment, carve | 片.67 輪.67 遍.65 分.65 個.63 寸.61 |  |
| 黃 yellow | 華.61 金.60 藍.59 玉.57 紅.56 色.53 |  |
| 喊 shout | 呼.81 說.63 訴.63 唱.58 喚.52 | 做.44 |
| 姐 elder sister | 姊.85 妹.79 娘.79 女.66 兒.62 童.55 |  |
| 皆 all (old) | 共.61 都.57 | 相.45 所.45 同.41 總.39 |
| 木 wood | 草.76 樹.62 枝.51 | 葉.44 玉.41 桃.40 |
| 橋 bridge | 紙.57 衣.55 | 貓.45 舟.44 流.43 潮.42 |
| 搬 move house | 換.50 | 寄.48 出.47 帶.44 賣.42 上.40 |
| 盞 lamp count | 片.62 亮.59 寸.59 輪.58 遍.58 刻.56 |  |
| 門 door | 窗.73 路.65 家.62 裏.49 | 裡.47 樹.36 |
| 把 hold |  | 從.48 於.44 當.41 寄.41 給.39 換.39 |
| 住 live, stop |  | 還.44 著.43 完.41 過.38 起.34 **賣.34** |
| 袖 sleeve | 繡.60 絲.59 衣.57 | 琴.47 **紙.47°** 穿.43 |
| 火 fire | 燈.53 笑.53 酒.52 螢.52 亮.50 幸.49 |  |
| 面 face | 頭.68 眼.54 邊.51 處.49 | 手.43 中.43 |
| 終 end | 才.57 方.51 晚.48 | 今.47 經.40 **總.38** |
| 魂 soul | 心.62 夢.54 手.49 | 思.46 身.44 情.42 |
| 昔 long ago | 今.57 昨.55 明.50 | 前.48 方.44 初.44 |
| 繡 embroider | 袖.60 絲.49 | 穿.36 戴.34 青.32 蝶.31? |
| 江 river | 水.60 山.58 潮.50 | 流.44 路.42 舟.41 |
| 輪 wheel | **寸.78** 分.77 片.67 刻.67 遍.64 個.63 |  |
| 遍 all over | 片.78 分.67 刻.65 輪.64 盞.58 個.55 |  |
| 逢 meet |  | 完.47 見.44 碎.40 照.40 到.39 盡.39 |
| 半 half | 百.58 四.58 七.57 微.54 少.52 三.51 |  |
| 覺 feel, wake | 見.55 聽.53 記.51 響.49 | 叫.47 學.46 |
| 雙 pair | 兩.86 七.55 四.55 一.55 二.54 三.52 |  |
| 呼 call out | 喊.81 說.60 訴.57 唱.54 | 喚.41 叫.38 |
| 滴 drip | 分.55 遍.52 片.48 | 輪.46 塵.45 寸.43 |
| 話 words | 言.70 頁.66 句.55 字.54 信.51 紙.50 |  |
| 敢 dare | 會.81 可.66 能.49 要.49 | 得.42 願.40 |
| 眼 eye | 手.62 身.59 面.54 耳.51 髮.51 | 頭.45 |
| 幸 luck | 暖.50 火.49 | 酒.47 直.46 笑.46 醉.42 |
| 季 season | 歲.56 夏.52 年.50 | 冬.41 世.40 春.37 |
| 先 first | 已.77 曾.73 又.68 只.57 就.55 才.52 |  |
| 午 noon | 朝.53 | 早.36 今.36 昨.31 此.31? 明.31 |
| 琴 zither | 弦.66 鈴.57 曲.56 詩.52 衣.52 歌.50 |  |
| 紙 paper | 橋.57 字.56 衣.52 燈.52 話.50 詩.49 |  |
| 吻 kiss | 帶.62 寄.55 告.53 給.51 疼.50 謝.49 |  |
| 債 debt | 價.49 買.48 | 笑.47 樂.44 醉.43 換.43 |
