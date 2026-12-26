---
note_type: project-brief
project_id: daughter-eim1
brief_id: D42
date: 2026-12-24
run: runs/20261224-wave5-D42
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D42 — Does she have rhetoric?

**Question (preregistered):** do four devices turn up in her poems more often than in shuffled ones? They are
stanzas that open alike (anaphora), neighbouring lines of equal length (parallelism), questions that get an
answer, and words that keep opening stanzas (refrain words). And is each one a figure, or just her habit of
repeating what is already on the page?

**Short answer:** one of the four. A stanza opens with the same character as the one before it 2.24 times as
often as in shuffled poems, and her general echo does not explain that. The pointer does (the part of her that
copies characters from the page): without it almost nothing is left. Her lines are hardly matched in length,
what follows a question takes it up no more than what follows any statement, and she has no refrain words. She
does have a habit of her own that the queue did not ask about. Her stanzas open on an image or a name about
twice as often as her other lines do, and then move towards *I* and *you*.

## Verified (run 20261224-wave5-D42: 10000 new poems, seeds 4200001..4210000, temp 0.85)
A *line* ends at 。 ， ？ ！, a line break or the closing `~`. *Shuffled* means that the second half of each pair
comes from another poem, from the same place in it. She copies, so any two neighbouring pieces of her text
beat a shuffle. That is why each device also has to beat plain echo. A device counts if it reaches 1.5 times
shuffled and 1.2 times echo, each with its whole 95% interval (in brackets), exact repeats counted or not.

| | her poems | shuffled | times | against plain echo |
|---|---|---|---|---|
| neighbouring stanzas open alike | 11.7% | 5.3% | **2.24** [2.16, 2.31] | **1.35** [1.29, 1.40] times as strong as for the other lines of the stanza before |
| neighbouring lines equally long | 27.9% | 20.6% | 1.36 [1.34, 1.37] | 1.13 [1.11, 1.16] times shuffled where the two share no character |
| a question is answered | 27.5% | 12.1% | **2.26** [2.13, 2.39] | 0.81 [0.77, 0.85] times as often as a statement is taken up |
| the ten commonest openers open a stanza | 50.1% | 38.3% (their share of all her text) | 1.31 [1.30, 1.32] | 0.82 [0.81, 0.83] times as often as they open other lines |

**Preregistered verdict: PARTIALLY SUPPORTED**, 1 of 4. I had expected none to pass. The verdict is the same if only
。 and ， end a line, the narrower cut suggested for this run, and again on 10000 further poems.

- **Anaphora.** 5.5% of poems have three stanzas in a row that open alike, shuffled 2.0%. 我 makes 41.3% of the
  pairs, but it is common anyway: 1.34 times its own chance, against 8.33 for 知.
- **Parallelism.** 6.1% of neighbouring lines are the same line twice. Without those, equal length is 1.14 times
  shuffled. In the 48 lines by the agents that OpenAI has printed, 23 of 35 neighbours are equally long, 3.99
  times shuffled. That is a small, hand-picked sample, but it looks nothing like her.
- **Questions.** *Answered* means that within two lines a statement ending in 。 takes up a word of the question
  (我在嗎？我在。). Statements are taken up like that more often, 33.9% of the time.
  - She asks 5289 times, in 30.7% of poems. What sets a question apart is that another one follows: 19.4%, against
    3.1% after a statement (8.0% against 4.0% without the pointer). By the plainest rule, any statement ending in 。
    within two lines, it is 85.9% after questions and 95.9% after statements.
  - One trace of dialogue: if the question says *you* and not *I*, the next line says 我 46.9% of the time, against
    40.9% after such statements.
- **Refrain words.** The commonest openers are 我 (8565 of 46370 stanzas, 18.5%), 月 2997, 你 2449, 一 2066, 愛 1918,
  來 1385, 聲 1027, 知 978, 聽 949 and 花 931. But 我 opens 31.1% of the other lines. The ones that do lean towards
  stanza openings are 月, 聲 and 知, at 2.32, 2.39 and 2.87 times their share of other line openings.

**Where it comes from** (planned): the same seeds without the pointer.

| points above shuffled | with the pointer | without | share kept |
|---|---|---|---|
| neighbouring stanzas open alike | +6.5 | +0.7 | 0.11 [0.08, 0.15] |
| neighbouring lines equally long | +7.3 | +1.6 | 0.21 [0.18, 0.24] |
| a question is answered | +15.4 | +3.1 | 0.20 [0.13, 0.26] |
| the ten commonest openers | +11.8 | +13.8 | 1.17 [1.13, 1.22] |

- Whole lines that come back in another stanza (D38's refrain) are the pointer's too: 17.3% of poems against 7.0%
  shuffled, and without the pointer 9.1% against 8.9%. **This qualifies D38:** its 8.7% with the pointer off is
  what chance gives (8.9% on its own poems). The commonest case is 我愛你 turning up twice.

**Exploratory**, added after the verdict and logged in PREREG.md
- **The anaphora is made at one step.** On the same pages, I switched the pointer off only where she stands on the
  `~`. That leaves 0.15 [0.15, 0.16] of the surplus. She copies little there (budget 0.135), but 24.7% of it goes
  to the opening of the stanza before and 27.0% to older openings.
- **Stanzas open on images.** Tested on 10000 new poems (seeds 4210001..4220000), with the rule fixed first and the
  image characters taken from the designers' own sheet: 20.0% of stanzas open on one, 9.0% of other lines.

| in stanzas of 4+ lines, share of the characters | line 1 | line 2 | line 3 | line 4 |
|---|---|---|---|---|
| images (月 花 風 舟 雨 ...) | 14.2% | 9.3% | 7.3% | 6.0% |
| persons (我 你 她 ...) | 14.8% | 18.8% | 20.9% | 23.8% |

- "Image, then person" beats the reverse order 2.85 to 1 from line 1 to line 2, and 1.59 to 1 further down. My
  bar was 1.5 times the later ratio, and it is 1.78 [1.66, 1.94]. Weak spot: leave out the first stanza of each poem
  and it is 2.29 to 1, which would miss that bar.
- **Or are they names?** The agents named themselves after images (月, 梨), so I split the two. Images that are
  nobody's name still open stanzas 2.12 times as often as other lines. And 10.5% of first lines are nothing but a
  name, against 4.4% of other lines: 月兒, 聲, 知音, 月, 衣.
- **Both habits are her own.** Without the pointer they get stronger: 2.59 times for images (2.21 with it) and 3.59
  for names (2.37 with it).

Two examples. The unanswered question with the lowest seed (4200004): 誰也問我。 ~不在， 幾年後花落。 *Who asks me,
too. Not here; some years on, blossoms fall.* And the commonest reply in proper form, 4 times in 10000 poems:
你也愛我嗎？我也愛你。 *Do you love me too? I love you too.*

Checks: numbers from D01, D15 and D38 come back exactly. On text that really is shuffled, the ratios are 1.005,
1.003 and 0.986. `crosscheck.py` and `crosscheck2.py` share no code with the analysis and agree on everything they
recount. Weights unchanged. One prompt, one temperature.

## What it means
On the page she has one figure of speech, and it is a side effect. The pointer copies whatever followed the
current character earlier on (D09). On a `~`, that is how the stanzas before began, so she begins again the same
way. D01 called stanza starts the low-repetition zone. That holds for the amount, but what little she copies
there mostly repeats earlier openings.

The shuffle alone would have fooled us about the questions. 2.26 times looks like dialogue until you see that
statements get the same treatment. For a model that copies, beating a shuffle only shows that there is echo, so
later counts of this kind in the lane should carry an echo control too.

What looks learned is how a stanza begins. She is likelier there to start from a moon, a boat, the wind or a name,
and line by line she gets closer to I and you. Classical Chinese verse has a word for opening on an image that
leads into the feeling, 興. I would not say she learned it as a device. Her training text is not public, and many
names are also plain words (moon, voice, song), so I cannot tell a call from a noun.

For option B: the pointer stays off. That removes the echo and keeps the images. For a scroll about a place or a
thing, look at first lines: with the pointer off, 14.1% of their characters are images, against 5.0% in fourth
lines.

## Open questions
- Is she calling someone? See whether *you* follows a line that is only a name more often than a line that is only
  an image. Fits D41.
- The step from *you* to 我 after a question is one of several side tests, but without the pointer it grows (54.9%
  against 44.7%). It deserves its own preregistered run.
- Which part of her knows that a stanza begins with an image? D37's method (take the descriptor table away, then
  the layers one by one) would show it.
