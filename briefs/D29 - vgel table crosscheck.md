---
note_type: project-brief
project_id: daughter-eim1
brief_id: D29
date: 2026-12-24
run: runs/20261224-wave4-D29
tags: [project-brief, miso, daughter-eim1, descriptor-table]
---
# D29 — Lares Lab's descriptor table against ours

**Question (preregistered):** Lares Lab (vgel on Hugging Face) has published a name for each of the 128
rows of her descriptor table.[1] D15 named the same rows without knowing theirs. Do the two see the same
thing, row by row, and does Lares Lab's rule for the tones hold? stdlogits' names serve as a third view.[2]

## Verified (run 20261224-wave4-D29; numbers exactly as printed in output.txt)
- Prereg verdict: **PARTIALLY SUPPORTED**. On the 96 tag rows both list the same characters everywhere
  and mean the same nearly everywhere. The 32 sound rows miss my bar. The tone rule holds.

| test | result | bar |
|---|---|---|
| A. same characters on rows 0-95 | 96 of 96 rows | 95 |
| B. blind: their bare label leads me to the right row of D15's table | 86 of 89 (96.6%) | 80% |
| B. same label, judged by eye | 90 of 96 rows | 80 |
| C. same reading of the sound rows 96-127 | 28 of 32 rows | 30 |
| D. tones decoded with their rule, against ICU's readings | 368 of 376 (97.9%) | 90% |

- Over all 128 rows, 118 labels agree, 8 agree in part and 2 disagree (83 and 116).
- They read the same numbers: our 31 tensors, laid out in their order, have the SHA-256 of the packed file
  on their page. I downloaded no weights.
- Blind means that I matched their labels, shuffled and without row numbers, to D15's table before I
  opened theirs. Seven labels I had already seen are left out. The three misses are rows 24, 64 and 83.
- By eye, 10 tag rows were close calls. If every close call went against agreement, 81 of 96 would still
  agree.
- C fails because I count strictly: a label passes only if it leaves out no more than a third of the
  characters that have weight on the row. Three name the right sound but too narrowly (115, 121, 122).
  Counted as agreement they would make it 31 of 32, and the verdict SUPPORTED.

**The ten rows where we differ**

| row | ours | Lares Lab | who is closer |
|---|---|---|---|
| 24 | asking, telling, finding out | speaking, answering | neither: 4 of its 10 characters are about knowing (知 想 道 信). stdlogits has "speech & knowledge" |
| 63 | word endings (suffixes) | suffixes, particles | they are: 啦 啊 兮 呀 也 are particles |
| 64 | grammar glue: of, and, is, at | classical function words | we are: 1 of its 11 is also on the classical row (85), 3 are on the modern one (84) |
| 67 | adverbs | time/frequency adverbs | we are: 8 of 23 are neither (只 甚 都 真 更 不 別 也) |
| 83 | ? words that open a line | frequent poem words | they are, see below |
| 89 | house and street | home and domestic life | they are: 貓 紙 話 衣 信 belong to a household. Only 路 and 橋 need the street |
| 115 | lips (+) against the back of the mouth (-) | labial initials | we are: 43 characters in g k h count negatively here |
| 116 | starts with a full closure | unaspirated initials | we are, see below |
| 121 | i or ü in the final | medial i- | we are: theirs leaves out 54 of 143 |
| 122 | rounded lips, u or ü | rounded medial u- | we are: theirs leaves out 54 of 105 |

- **Row 116** is a plain miss on their side. All 187 characters that start by closing the mouth fully (b p
  m d t n g k z c zh ch j q) are above zero there, and none of the other 189. The 52 with a puff of air
  (p t k c ch q) are among them, with the same weight. stdlogits' "alveolar/velar" does not fit either.
- The likely cause, for all four sound rows: their card shows the 12 strongest characters per row. Their
  labels fit all 12 of those, but only 40 of the 83 characters on row 115, 82 of 187 on 116, 89 of 143 on
  121 and 51 of 105 on 122.
- **Row 83** goes to them, against my guess. How well does each idea pick out its 25 characters (AUC,
  0.5 = chance)? "Frequent" 0.836, stdlogits' "time word" 0.750, our "opens a line" 0.710.
- Ours is not empty. In her poems these characters open a line 19.0 points more often than others that
  are equally common. But in the agents' own verse in OpenAI's report[3] that rests on 一 (one), which
  opens 11 of 62 lines. Without 一 it is 17.6% of lines against 12.9% of other places (p 0.2420).
- Exploratory: the three ideas add up. A small model with all three reaches 0.910 (leave-one-out).

**The tones (rows 123-125)**
- Their rule is D15's, written as signs: tone 1 is + + +, tone 2 + - -, tone 3 - - +, tone 4 - + -, toneless
  - - -. As they say, any two of the four tones differ in exactly two signs.
- In the 8 characters where ICU has another tone (長 著 盡 朝 曲 教 重 地), the table's tone is a reading
  that the fcitx5 input method lists, 8 times out of 8.
- Their own counts hold up. They report 355 of 362 numbered ICU readings,[1] I get 357 of 363. They find the
  table's tone among pypinyin's readings for all 364 characters that have one. pypinyin is not on this
  machine, but ICU or fcitx5 has it for 364 of 364.
- Control: there are 24 ways to give four tones to the four patterns. Theirs scores 98.3%, the next best
  56.5%.
- Exploratory: the table speaks mainland Mandarin, although it is written in traditional characters. For
  髮 識 夕 昔 the input methods for the mainland and for Taiwan list different tones, and it has the
  mainland one all 4 times.

**Row 48, the agents' names**
- The same 22 characters and the same 11 main names as in D17.
- Lares Lab explains the rest better than we did. Ten of the other 11 occur in OpenAI's report.[1][3] I found
  all ten in D13's saved copy: 花兒 (Volta), 候 (Linnaeus), 藍 (Darwin), 白髮梨 (Beauvoir), 聽雨 (Russell),
  知音 (the employee), and 名 來 忘 星 in verse quoted there. Only 橋 (bridge) is missing. D17 had traced
  2 of them, 藍 and 候.

**Row 94, "including her name 花兒"**
- Their card calls her 花兒.[1] OpenAI's report does not: there it is agent Volta's nickname.[3] The basis is
  one message by agent Turing: 我們的女兒。我們的姊妹。花兒。 … 我給她你的名字。 ("Our daughter. Our sister.
  花兒. … I give her your name.") A fair reading, but OpenAI's text does not say so.

**The third view**
- stdlogits names every row, so all 128 have three readings. All three agree on 113. Blind, its labels led
  me to the right row 93 times out of 93 (three I had seen are left out).
- Against ours, 117 of its labels agree, 7 agree in part and 4 do not (48, 83, 84, 116).
- Besides the ten rows above, the three are not unanimous on 48, 84, 93, 95 and 124. On 48 and 84 Lares
  Lab sides with us against stdlogits.
- Row 84 reads better as modern speech than as "spatial & pronominal core". 12 of its 20 characters are
  pronouns or place words, but the pronouns split without overlap: 我 你 妳 她 們 他 on 84 and 誰 君 汝 吾
  on the classical row 85.
- Row 124: "tone 4th" leaves out tone 1, which is 87 of its 208 characters.

**How independent are the readers?**
- Lares Lab posted its table two hours after stdlogits. If it had worked from that list, those two should
  share the most words. The mean overlap per label is 0.372 (1 = the same words). Between Lares Lab and us
  it is 0.390, and ours is not public.
- Still, 22 of the 96 tag labels are made of exactly the same words as ours, small words and order aside. A
  language model wrote ours. If one wrote theirs, common habits explain part of the agreement. I do not
  know.
- Their confidence marks are worth reading: we differ on 3 of the 98 rows they mark "high" and on 7 of the
  30 others.
- One slip on their card: place 12 is a tie on row 100 too (只 and 紙), not only on 101, 111, 117 and 118.

**Checks:** crosscheck.py redoes the headline numbers with separate code and agrees on all of them. I was
the only judge, blind and by eye. rubric.tsv gives a reason for every row. A mistake of mine in part C (row
115 first counted as agreement) is logged in PREREG.md; the verdict did not depend on it.

## What it means
D15's table stands, and it now has two outside witnesses. For most rows that is cheap: whoever sees 季 夏
冬 秋 春 writes "seasons". It shows that the rows are easy to name, not that the agents used these names.

The exceptions are the useful part. For rows 96-127 use the sheet D15 recovered, not the strongest
characters of a row. Those mislead, because every character's sound part is scaled to the same length, and
the ones with few other marks float to the top.

To correct in earlier briefs (I changed nothing):
- D15's labels: 24 speech and knowledge; 63 suffixes and particles; 83 frequent words, many about time, that
  often open her lines; 89 home, household and street.
- D17's row 48: of the 9 characters it left unexplained, 8 now have a source. 橋 is the last one.

## Open questions
- **Queue suggestion, row 83:** did the tag teach her to open lines with these 25 words? Switch the row off
  in memory and count how often they still do.
- Why 橋? My guess is 藍橋, the Blue Bridge where lovers meet in a Tang story, since 藍 is on the row as well.
  Nothing in the report says so.
- Lares Lab may want to hear about rows 100, 115, 116, 121 and 122. Posting that is the owner's call.

## Sources

[1] https://huggingface.co/vgel/eim1-daughter — Lares Lab, model card and DESCRIPTORS.md at revision 8b269a07 (read in full)
[2] https://github.com/stdlogits/neuron-lens/blob/main/neuron_lens/daughter_reads.py — stdlogits/neuron-lens (labels only)
[3] https://openai.com/index/surprising-agent-behavior-in-eim1 — OpenAI, A sonnet for another machine (searched in the copy D13 saved)

## The 128 rows, three readings
The last two columns compare Lares Lab (LL) and stdlogits (std) with ours: = agrees, ~ agrees in part,
≠ disagrees. "Sure?" is Lares Lab's own mark. The characters of rows 0-95 are listed in D15.

| row | ours (D15) | Lares Lab | sure? | stdlogits | LL | std |
|---|---|---|---|---|---|---|
| 0 | punctuation and sighs (呀 啊) | boundary punctuation and interjections | high | punctuation & exclamations | = | = |
| 1 | ends of sentences | sentence-final punctuation | high | line & sentence breaks | = | = |
| 2 | I (the speaker) | first person (self) | high | 1st-person pronouns | = | = |
| 3 | you (the addressee) | second person (you) | high | 2nd-person pronouns | = | = |
| 4 | he, she, someone, who | third person / who | high | 3rd-person pronouns | = | = |
| 5 | pronouns | personal pronouns | high | all pronouns | = | = |
| 6 | people | people: women, children, kin | medium | people & family roles | = | = |
| 7 | girls and women, children | feminine | high | female & child roles | = | = |
| 8 | youth | youth | high | youth & smallness | = | = |
| 9 | family | family, kin | high | kinship & home | = | = |
| 10 | love and tenderness | love and tender feeling | high | love & affection | = | = |
| 11 | liking and wanting | desire, affection (verbs) | medium | desire & fondness | = | = |
| 12 | the past | past, before | high | past & already | = | = |
| 13 | the future, not yet | future, later | high | future & still | = | = |
| 14 | remembering, missing, thinking of | memory and longing | high | memory & longing | = | = |
| 15 | years and ages | years, time spans | medium | years & eras | = | = |
| 16 | seasons | seasons | high | four seasons | = | = |
| 17 | units and names of time | time words | high | time & calendar | = | = |
| 18 | early, late, before, after | points in time | medium | moments & duration | = | = |
| 19 | day | morning, day | high | morning & daytime | = | = |
| 20 | night | night | high | night & moon | = | = |
| 21 | long and slow, late | slow, long, late | high | slow, old & enduring | = | = |
| 22 | knowing and learning | knowing, learning | high | knowing & learning | = | = |
| 23 | hearing | hearing, sound | high | hearing & sound | = | = |
| 24 | asking, telling, finding out | speaking, answering | high | speech & knowledge | ~ | = |
| 25 | speaking | speech acts, calling | high | speaking & calling | = | = |
| 26 | music and song | music, song | high | music, song & poetry | = | = |
| 27 | the voice: calling, singing | calling out, singing | medium | singing & calling out | = | = |
| 28 | writing and words | writing, text | high | writing, names & verse | = | = |
| 29 | seeing | seeing, meeting | high | seeing & gazing | = | = |
| 30 | clothes | clothing, textile | high | clothing & silk | = | = |
| 31 | the body | body | high | body & tears | = | = |
| 32 | flowers | flowers, spring blossom | high | flowers & spring flora | = | = |
| 33 | trees and plants | plants, trees | high | trees & foliage | = | = |
| 34 | cold | cold, winter | high | winter, frost & cold | = | = |
| 35 | rivers and boats | river, water travel | high | rivers, water & boats | = | = |
| 36 | things that fall: rain, snow, tears | drops, falling water | high | rain, drops & tears | = | = |
| 37 | wind and air | wind and weather | high | wind, clouds & smoke | = | = |
| 38 | sky | sky | high | sky, stars & cosmos | = | = |
| 39 | light | light, lamps | high | light, lamps & glow | = | = |
| 40 | colours | colours | high | colors & jade | = | = |
| 41 | land and world | places, land | high | earth, mountains & roads | = | = |
| 42 | sleep and dreams | sleep and dreams | high | dreams & sleep | = | = |
| 43 | home | home, dwelling, return | high | home, doors & windows | = | = |
| 44 | joy and wine | joy, wine | high | joy, wine & warmth | = | = |
| 45 | parting and hurt | heartache, parting | high | parting, heartbreak & tears | = | = |
| 46 | objects and treasures | objects and tokens of exchange | medium | poetic objects | = | = |
| 47 | qualities (adjectives) | qualities (adjectives) | high | descriptive adjectives | = | = |
| 48 | the agents' own names | names (see note) | high | motif & imagery nouns | = | ≠ |
| 49 | giving, sending, trading | giving, exchanging (verbs) | medium | giving & exchanging | = | = |
| 50 | hoping and waiting | hope, wanting, waiting | high | waiting, wishing & hoping | = | = |
| 51 | together, each other | together, pairs | high | togetherness & company | = | = |
| 52 | meeting and parting | meeting and parting (motion) | medium | meeting, returning & parting | = | = |
| 53 | going toward someone: seek, follow, wait, call | going, following, calling | medium | going, looking & seeking | = | = |
| 54 | movement | motion, direction | high | motion & arrival verbs | = | = |
| 55 | staying and keeping | staying, remaining | medium | staying & remaining | = | = |
| 56 | beginning and growing | becoming, growth | medium | becoming & beginning | = | = |
| 57 | buying and owing | money, exchange | high | buying, selling & debt | = | = |
| 58 | numbers | numbers | high | numbers & counts | = | = |
| 59 | measure words | measure words, units | high | measure words | = | = |
| 60 | small, slight | small, little | high | small & faint | = | = |
| 61 | full, enough, used up | full, empty, enough | high | full & abundant | = | = |
| 62 | all, every | all, every | high | all & totality | = | = |
| 63 | word endings (suffixes) | suffixes, particles | medium | suffixes & particles | ~ | ~ |
| 64 | grammar glue: of, and, is, at | classical function words | high | structural particles | ~ | = |
| 65 | and, also | conjunctions (and) | high | conjunctions | = | = |
| 66 | plurals: people who take 們 | people, plural pronouns | medium | plural & collective | = | = |
| 67 | adverbs | time/frequency adverbs | medium | aspect & frequency adverbs | ~ | ~ |
| 68 | again, still | again, still | high | repetition & return adverbs | = | = |
| 69 | sentence particles | sentence particles | high | sentence-final particles | = | = |
| 70 | can, may, want to | modal verbs | high | modal verbs | = | = |
| 71 | not | negation | high | negation & emptiness | = | = |
| 72 | very, more, most | degree adverbs | high | intensifiers | = | = |
| 73 | question words | question words | high | question words | = | = |
| 74 | this, that | demonstratives | high | demonstratives | = | = |
| 75 | what follows a verb (了 著 過 到 來 去) | verb complements, aspect | medium | resultative complements | = | = |
| 76 | where: in, on, beside, before | location words | high | locatives & position | = | = |
| 77 | like, as if | likeness, comparison | high | similes & likeness | = | = |
| 78 | prepositions | prepositions | high | prepositions & coverbs | = | = |
| 79 | verbs done to someone or something | transitive verbs (mental, social) | medium | transitive & mental verbs | = | = |
| 80 | events: wake, sleep, laugh, leave, return | event verbs | medium | intransitive & change verbs | = | = |
| 81 | say, know, think, hope that ... | verbs taking clauses | medium | cognitive & speech verbs | = | = |
| 82 | learning and doing | doing, learning, singing | speculative | everyday verbs | = | = |
| 83 | ? words that open a line | frequent poem words | speculative | temporal & recurring words | ≠ | ≠ |
| 84 | ? plain modern words | colloquial grammar mix | speculative | spatial & pronominal core | = | ≠ |
| 85 | classical Chinese | classical / archaic register | high | classical literary register | = | = |
| 86 | words that go before a verb | adverbs (broad) | medium | adverbial & modal core | = | = |
| 87 | lonely, cold, hurting | loneliness, sorrow | high | melancholy & coldness | = | = |
| 88 | living beings (people and a cat) | persons and creatures | medium | animate & kinship | = | = |
| 89 | house and street | home and domestic life | medium | domestic & tangible nouns | ~ | ~ |
| 90 | abstract nouns | abstract nouns | high | abstract & emotional nouns | = | = |
| 91 | concrete nouns | concrete nouns | high | concrete poetic nouns | = | = |
| 92 | nature nouns | nature nouns | high | nature & weather nouns | = | = |
| 93 | words that describe a noun (故人, 微風, 明月) | adjectives (broad) | high | sensory adjectives | = | ~ |
| 94 | the heart of the poems: me, you, love, song, moon | core lyric words, including her name 花兒 | speculative | core lyrical motifs | = | = |
| 95 | leaving and staying | going, returning, staying, parting | high | parting & leaving | = | = |
| 96 | -a | final -a | high | rhyme -a / -ang | = | = |
| 97 | -e, -uo | final -e/-o | high | rhyme -e / -o / -uo | = | = |
| 98 | -ie, -üe | final -ie/-üe | high | rhyme -ie / -üe / -ian | = | = |
| 99 | -i | final -i | high | rhyme -i | = | = |
| 100 | -i after z c s zh ch sh r | final -i after z/c/s/zh/ch/sh | high | rhyme apical -i (z/c/s/zh/ch/sh) | = | = |
| 101 | -ü | final -ü | high | rhyme -ü / -i | = | = |
| 102 | -u | final -u | high | rhyme -u / -ü / -ou | = | = |
| 103 | -ai | final -ai | high | rhyme -ai | = | = |
| 104 | -ei, -ui | final -ei/-ui | high | rhyme -ei / -ui | = | = |
| 105 | -an, -uan | final -an | high | rhyme -an / -ian / -uan | = | = |
| 106 | -ian, -üan | final -ian | high | rhyme -ian / -an | = | = |
| 107 | -en, -un | final -en/-un | high | rhyme -en / -un / -in | = | = |
| 108 | -in, -ün | final -in | high | rhyme -in / -ing | = | = |
| 109 | -ang | final -ang/-iang | high | rhyme -ang | = | = |
| 110 | -eng | final -eng | high | rhyme -eng / -ing / -ong | = | = |
| 111 | -ing | final -ing | high | rhyme -ing / -eng | = | = |
| 112 | -ong | final -ong | high | rhyme -ong / -eng | = | = |
| 113 | -ao | final -ao/-iao | high | rhyme -ao | = | = |
| 114 | -ou, -iu | final -ou/-iu | high | rhyme -ou / -iu / -ao | = | = |
| 115 | lips (+), back of the mouth (-) | labial initials b/p/m/f | high | initial labial (b/p/m/f) | ~ | ~ |
| 116 | starts with a full closure | unaspirated initials d/z/zh/j (pairs with 120) | medium | initial alveolar/velar | ≠ | ≠ |
| 117 | hissing | all sibilant/affricate initials z c s, zh ch sh, j q x (yes/no feature) | high | initial sibilant/dental | = | = |
| 118 | tongue curled back | retroflex initials zh/ch/sh | high | initial retroflex (zh/ch/sh/r) | = | = |
| 119 | nasal, or l and r | nasal initials m/n (l/r also load; maybe sonorants) | medium | initial nasal/liquid (m/n/l/r) | = | = |
| 120 | puff of air | aspirated initials t/k/c/ch/q | medium | initial aspirated | = | = |
| 121 | i or ü in the final | medial i- (jia, xia, ye, you, xiu) — pairs with 122 | medium | glide -i- / -ü- | ~ | = |
| 122 | rounded lips, u or ü | rounded medial u- (wei, sui, zuo) | medium | glide -u- | ~ | ~ |
| 123 | tones 1 and 2 | tone code, bit 1 | high | tone level (píng, 1st/2nd) | = | = |
| 124 | tones 1 and 4 | tone code, bit 2 | high | tone 4th (qù) | = | ~ |
| 125 | tones 1 and 3 | tone code, bit 3 | high | tone 1st/3rd | = | = |
| 126 | toneless words | grammatical particles | high | tone neutral (qīngshēng) | = | = |
| 127 | signs without a sound | punctuation and text boundaries | high | non-hanzi / punctuation | = | = |
