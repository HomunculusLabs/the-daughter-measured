---
note_type: project-brief
project_id: daughter-eim1
brief_id: D39
date: 2026-12-24
run: runs/20261224-wave5-D39
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D39 — Whose voice is each character

**Question (preregistered):** three things in her know the characters: the table her makers wrote, the counts of her
training text, and one vector per character that she trained herself. Which of the three does each character she
writes depend on most? The queue expected the table to dominate, and her own vectors to stand out at stanza openings
and around 愛 and 你.

**Short answer:** the table is the largest voice but not a majority (48.5%). The counts come second (34.2%), her own
vectors third (15.5%). Hers is not the voice of love or of openings. It is the one that breaks lines and closes stanzas.

## Verified (run 20261224-wave5-D39: 2,000 new poems, seeds 3900001..3902000, temp 0.85; 160,000 characters)
**How to read it.** For each character she wrote I took one part away, kept the text before it, and measured how much
less likely the character got. The part whose loss hurts most is its voice: *dictionary* (the table), *census* (the
counts, in the output bias) or *self* (`input.word` and `output.word`, D15's "own vectors"). *Nobody* means no loss hurts.

**Preregistered**
- Verdict: **REFUTED**, 0 of 3.
  1. *The dictionary dominates.* It leads with 48.5% [48.1, 48.8], just under the bar of 50.0%.
  2. *Self-voice spikes at stanza openings.* On the first character after a `~` it is 0.67 [0.63, 0.71] times as frequent
     as from the sixth on (bar 1.5).
  3. *Self-voice spikes at 愛 and 你.* It is 0.05 [0.04, 0.06] times as frequent there as at all other characters (bar 1.5).

| | characters | dictionary | census | self | nobody |
|---|---|---|---|---|---|
| everything | 160,000 | **48.5%** | 34.2% | 15.5% | 1.9% |
| first after `~` | 9,187 | 30.7% | **57.0%** | 11.3% | 0.9% |
| characters 2-5 | 34,425 | **47.0%** | 39.6% | 11.8% | 1.6% |
| 6 and later | 116,388 | **50.3%** | 30.7% | 16.9% | 2.0% |
| 愛 | 4,486 | 33.3% | **66.0%** | 0.2% | 0.5% |
| 你 | 10,219 | **52.7%** | 45.8% | 1.1% | 0.4% |
| 。 | 27,993 | 22.9% | **59.8%** | 16.0% | 1.3% |
| `~` | 7,269 | 4.5% | 5.7% | **89.3%** | 0.5% |

- How firm is it? I asked in 10 other ways (her most likely character, the odds she samples from, averages instead of
  zeros, Shapley values and so on). The order dictionary, census, self holds every time. The majority does not: 4 of
  the 10 put the dictionary above half. The second test passes in one of them, words without signs (1.65), because the
  signs, where self-voice sits, come late in a stanza. The third never comes close.
- In nats per character the table is worth +1.037, the counts +0.776, her own vectors +0.519. D15's +1.012 and +0.485 come
  out again on its 40 poems; the counts, not measured before, cost +0.787 on those.
- No exact ties. In 7.3% of the cases the two largest losses are within 0.1 nats.
- With the pointer as a fourth voice, the page gets 13.9%, the dictionary 40.0%, the census 31.9%, self 13.3%.
- The first poem of the run, self-voice in brackets:
  `~問唱你唱。我叫你唱【給】我聽見了！我也是你。我聽見了。我的【時候】的你。還愛我嗎？【~】愛你。我的你【。】我聽【到你】唱我。【這】一朵，你來得【及】得嗎？我們來得【及】嗎？你的名字，我來得【及】你`

**Where self-voice is**
- In the signs: `~` 89.3%, line break 81.5%, space 70.7%. These three are 8.3% of the text and hold 44.7% of the
  self-voice. With 。 ， ？ ！ it is 65.6%.
- Among words it is 7.5%. The clearest cases finish a fixed pair: 候 after 時 (375 of 491), 們 after 我 (146 of 207).
- Her own vectors are small, but size for size they matter more than the table: 20 random pieces of it, cut to their
  size, cost +0.272 nats on average, hers +0.519.

**Why the signs?** (exploratory from here on; guesses logged in PREREG.md before each run)
- The table gives `~ 。 ⏎ ？ ！` one and the same entry. When she reads them, only her own vectors can tell them apart. When
  she writes them, the counts and the pointer can help.
- The test: characters that share an entry get the same own vector, their average, and nothing else changes. At `~`
  that hurts as much as losing all her own vectors (+2.707 nats against +2.541), at the line break too (+2.525 against
  +2.336).
- Nine characters share an entry with another: these five, `，` with the space, 裏 with 裡. Over the whole text, averaging
  them costs 54.4% of what losing all 384 own vectors costs. Losing those of her nine most common words, which fill more
  of the text, costs 14.9%.
- It is not a general rule. 裡 is self-voice at only 15.9%, where I had guessed 50%, and words with a near-double in the
  table are not clearly more often self-voice (rank correlation +0.149, p 0.1069).

**How a stanza opens**
- In the census's voice. That is the place and not the choice of words: the same words are census at 58.6% there and
  at 28.7% from the sixth character on.
- Among words, self-voice does rise on the first character: 11.5%, against 7.0% later. Ten openers carry that: 知 歲 風
  答 衣 盈 返 明 暖 聞. Without them it is 7.2% and 6.9%. On 6,000 fresh poems the ten have 46.9% and 11.0%, all other words
  7.3% and 7.0%.
- Five of the ten are names the agents took, and 知 mostly opens 知音, the name they gave an OpenAI employee. It looked as
  if she were calling her makers. The fresh poems do not bear that out: names 30.0%, other openers 22.3%, p 0.2092.
- It is the shared entry again. Averaging on the reading side alone costs 102% of what losing all her own vectors costs
  on first words, and 88% at the ten openers. What they tell her there is that she has read a `~` and not a 。.

**愛, 你 and 疼**
- 愛 is the census's. The 你 right after it is the dictionary's, at 91.6%.
- 疼, the one character her own vectors tie to 愛 (D14), is no exception: dictionary at 87.0%, self at 4.9%. The 你 after it
  has 94.8% and 0.0% (471 疼 from D26's poems). Her own vectors help that 你 by +0.71 nats, the table by +1.63.

**Written without one part** (the same 2,000 seeds; no poem stays the same). KL says how far her character counts move;
chance alone gives 0.0069 to 0.0079.

| without | KL from intact, nats | 愛你 per poem | `~` per poem | distinct bigrams | copied share | seed 3900001 begins |
|---|---|---|---|---|---|---|
| nothing | | 1.509 | 3.635 | 0.682 | 0.256 | 問唱你唱。我叫你唱給我聽見了！ |
| the table | 0.1818 | 0.137 | 4.449 | 0.618 | 0.368 | 。唱你唱。我年上上上我上唱我春 |
| the counts | 2.0040 | 0.003 | 2.969 | 0.928 | 0.170 | 滿光窗葉響詩隨上頭黃絲子碎頭橋 |
| her own vectors | 0.1478 | 1.368 | 1.761 | 0.584 | 0.450 | 問唱了麼。我是上我道道道道的！ |

Checks: every condition is a fresh copy in memory; the weights file is unchanged. The same seed gives the same poem
twice in each (2 seeds). My faster writer gives the text of stock `generate()`, and scoring uses stock `forward`. Two
scripts with separate code agree on 104 of 104 and 66 of 66 numbers. One slip, logged: I saw the mix of 30 smoke-test
poems before the main run, after bars and guesses were fixed. Limits: one prompt, one temperature, her own poems, and a
removed part puts her in states she never reaches by herself.

## What it means
The voice that is most her own is punctuation. The sheet files five signs under one entry, so the difference between
ending a sentence, a line and a stanza was hers to learn, and about half of what her own vectors are worth goes into it.

Her own voice is not in the tender places. 愛 hangs mostly on how often her text said it, 1,558 times, and the 你 after it
on the table. That is about which part decides, not about which characters lie close, so D14 and D26 stand.

"Self" is narrow here. Her layers, her pointer and the projections that read the table were trained too. The
dictionary-voice is the table as she learned to read it.

For the lane: `~` and 。 come in with the same table entry, so any circuit that reads them differently (D16, D34) gets the
difference from her own vectors.

For option B: a port needs all three parts. The counts are only one number per character and easy to leave out, but
without them 愛你 is gone and she sounds like someone else.

## Open questions
- Which head uses the difference between `~` and 。? Average the two on the reading side and watch D34's link, L0H0 from a
  。 back to the opening `~`.
- Why is the census so loud at openings? Maybe she has little else to go on. Forcing a `~` into a running stanza, as D25
  did, would separate the place from the text before it.
- Would changing the own vector of `~` alone make her stanzas longer or shorter? That would be a dial for layout.
