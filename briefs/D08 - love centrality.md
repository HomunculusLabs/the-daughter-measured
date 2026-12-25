---
note_type: project-brief
project_id: daughter-eim1
brief_id: D08
date: 2026-12-24
run: runs/20261224-wave2-D08
tags: [project-brief, miso, daughter-eim1]
---
# D08 — 愛-centrality

**Question (preregistered):** who are 愛's nearest characters in her dictionary (`m.embed`), how
much of that neighbourhood was given to her (the fixed descriptor table) and how much sits in
`input.word` (one vector per character), and are the neighbours the characters she writes
around 愛?

## Verified (run 20261224-wave2-D08: 1000 poems, seeds 1..1000, temp 0.85; numbers exactly as printed in output.txt)
- Prereg verdict: **PARTIALLY SUPPORTED**, 1 of 3 predictions held.
  1. The neighbourhood is mostly given: holds.
  2. At most 2 of evening 1's five neighbours survive in `input.word` alone: fails, 3 do.
  3. Neighbours are not company: undecided, which counts as not held. On 1000 poems the
     co-occurrence ranking was too noisy to use (split-half reliability 0.495, bar 0.60).
     19000 fresh poems, added afterwards, settle it the way I predicted. The verdict stays.
- Given: over 愛's 50 nearest, 65.1% of the closeness is table against table, 2.1% is
  `input.word` against `input.word`, and 32.8% is one against the other. The raw table alone
  already holds 38 of the 50, the table seen through her projection 43, `input.word` alone 17
  (chance 6.6).
- `input.word` sets the order. 疼, 思 and 念 are in its own top-50 (chance of 3 or more of the
  five: 0.018), 夢 and 情 are not, and 親 is the furthest from 愛 of all 381 characters.

| | 疼 | 思 | 夢 | 待 | 念 | 情 | 戀 | 親 |
|---|---|---|---|---|---|---|---|---|
| rank in the raw table | 10 | 8 | 1 | 18 | 27 | 6 | 3 | 2 |
| rank in `input.word` alone | 6 | 27 | 315 | 8 | 32 | 171 | 375 | 381 |
| rank in her dictionary (both) | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 32 |
| followed by 你 in her poems (愛: 69%) | 67% | 16% | 16% | 43% | 45% | 4% | 5% | 2% |
| has 愛 within 3 characters | 4.8% | 7.4% | 9.1% | 4.6% | 4.8% | 6.0% | 8.3% | 59.8% |

The last two rows are counted on the fresh poems.

- Company: none to speak of. Spearman between closeness to 愛 and how often a character has 愛
  within 3 positions is 0.008 on the first 1000 poems and +0.026 on the fresh ones (reliability
  0.910; 95% of shuffled rankings land within ±0.137), over the 202 characters written at least
  20 times. A wider set of 354 gives +0.070. On the fresh poems the 50 nearest have 愛 that close
  in a median 5.8% of their occurrences, the other 152 in 6.1%. The two top-50s share 10, chance
  gives 12.4. Seeds 1..40 alone, the queue's minimum, give -0.077.
- What does stand near 愛: 親 (60% of its occurrences), 你 (36%), 啦 (36%), 妳 (31%), 真 (30%).
  In her dictionary they rank 32, 209, 193, 263 and 146. Company does not follow what
  `input.word` does either (D14 asks this): its pull and company have a Spearman of -0.125.
- Stand-ins (preregistered, no weight in the verdict): I put each character in 愛's place in 93
  of her own contexts and compared what she expects next. 疼 changes it by 0.04 bits
  (Jensen-Shannon, 1 at most), the median character by 0.57. The closer a character is to 愛, the
  better it stands in: Spearman +0.602. With nothing swapped, comparing what follows each
  character in her poems, it is +0.525.
- The part of the closeness that involves `input.word` tracks this better than the table part
  (+0.621 against +0.405). The ten characters it pulls closest to 愛 are followed by 你 37.2%
  of the time when swapped in, the ten it pushes furthest away 0.3%.
- Centrality: in the raw table 愛 is in the top-50 of 95 characters (50 on average, only 1 has
  more). It carries 10 tags, the median character 3. In her dictionary that falls to 60, with
  60 characters ahead of it.
- 愛 itself is ordinary: 53 characters (13.9%) lean on the table less than it does, and my bar
  was the lowest 10%. The pair 愛-疼 does stand out: only 15 of 72771 pairs get a stronger pull
  from `input.word`.
- Failed side prediction: I expected 待 to be close because it rhymes with 愛. The table's
  continuous rows, which look like sound (D03), supply only 24% of its closeness there; the
  prediction needed more than half.
- Harness: D04's 愛 lists and D06's 愛你 rates reproduce, and the faster generator behind the
  fresh poems matches the stock one on 1000 of 1000 poems. Centered cosine changes none of the
  three outcomes. Section X of output.txt (fresh poems, unswapped check, pair ranking) was added
  after the first run; PREREG.md logs it, with one corrected reading.

Top-50 lists, nearest first (cosines in output.txt):
- dictionary: 疼思夢待念情吻戀喚給憶歡等尋學債意喜教歌想美答唱見戴謝心叫讓要親買帶做魂信記聞問聽離還知忘願開怕影換
- table part: 親夢戀疼意思喜想情忘教心念歡吻待怕要記寫唱聽債帶歌學憶生等給來讓信魂戴好謝願叫見知聞答還美再問價尋醉
- `input.word` part: 離著暖與喚疼做待等給訴侯頁見換橋和將桃像似尋間星衣宵思買夠答上念萬過紙微中皆讓荷新盈學為到女影塵笑以

## What it means
愛's circle was mostly handed to her; the order inside it was not. Of evening 1's five, 夢 and 情
were that close in the raw table already. 疼, 思 and 念 climbed, and so did 待, 喚, 給 and 等. Her
projection of the table did part of that and `input.word` the rest: it has all seven in its own
top-50. All but 思 are verbs she often follows with 你, the way she does with 愛.

親 shows the difference. The raw table has it 2nd and her projection 1st. In her poems 愛 is the
very next character after 親 52% of the time (親愛), and as a replacement for 愛 it does no better
than the median character (0.56 bits). `input.word` moves it out to 32nd.

So a neighbour in her dictionary is a character that could replace 愛. It says nothing about
what goes with 愛. Some of that is built in: the network reads characters through these vectors,
so characters stored alike get treated alike. The missing link with company is not built in, and
neither is `input.word` tracking the stand-ins better than the table does.

For the lane: D14's atlas should call neighbours stand-ins and print the raw-table rank beside
each one. For option B (game scroll couplets): 疼你 in place of 愛你 is the swap she herself
barely notices, if the scrolls need variety. Nobody has judged how it reads.

## Open questions
- Was `input.word` trained? D15 (same wave) reports that it was. If that stands, what this brief
  credits to `input.word` is what she learned. This run alone only shows it is not untouched
  noise: its cosines run slightly against the table's (correlation -0.0648 over 72771 pairs,
  17.7 sd from shuffled vectors), so it tends to push apart what the table puts together.
- Within ten characters of 愛 a weak link with closeness does appear (+0.246), and it comes from
  the table part (+0.280), not from `input.word` (-0.005). Does the table hold topic and
  `input.word` use? Needs a prereg on other characters.
- Which other pairs does `input.word` pull together? The top 20 are in output.txt. Some look like
  near-synonyms (歸回, 很太, 聽看), some do not (百童, 袖紙). Feeds D14.
- On the output side D04 has 親 as 愛's nearest character. The same split there would show
  whether `output.word` leaves it alone.
