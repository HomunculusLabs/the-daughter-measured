---
note_type: project-brief
project_id: daughter-eim1
brief_id: D37
date: 2026-12-24
run: runs/20261224-wave4-D37
tags: [project-brief, miso, daughter-eim1, descriptor-table]
---
# D37 — What carries the moon

**Question (preregistered):** D18 found no layer-1 neuron that runs 月. Which part of her does: the
descriptor table as she reads it, the layer-0 MLP, the layer-1 MLP or the pointer? The queue names four
places to look: after 歲, 夜, 年 and 我是.

**Short answer:** after 歲, 月 comes from the vector she reads 歲 with, above all from its table half. She
needs neither MLP for it, nor the pointer. At the start of a stanza layer 0 does help.

## Verified (run 20261224-wave4-D37: 4,000 new poems, seeds 3700001..3704000, temp 0.85; 10,323 places after the four)
"Chance" is her probability of 月 as the next character, as in D18. "Loss" is the share of that chance
that goes when a part is removed; a minus means 月 gets likelier. Her input vector for a character is the
sum of a table half (the descriptor table through her projection) and a learned half (`input.word`).

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, 3 of 4 tests. The table comes first, costs more than half of 月's
  chance, and comes first in free writing too. The order I predicted below it is wrong.

| removed, alone | chance after the four | loss | my guess | how often 月 follows them in poems written without it | loss |
|---|---|---|---|---|---|
| nothing | 5.78% | | | 6.99% | |
| table half of every input vector | 1.87% | **67.7%** [66.8, 68.6] | 75% | 1.93% | **72.4%** [66.7, 77.3] |
| layer-1 MLP | 5.45% | 5.7% [4.6, 6.8] | 15% | 7.74% | -10.7% [-20.1, -1.7] |
| layer-0 MLP | 5.90% | -2.1% [-3.6, -0.7] | 45% | 6.54% | 6.5% [-3.5, 15.8] |
| pointer | 6.39% | -10.6% [-11.8, -9.5] | 0% | 8.51% | -21.6% [-31.4, -12.7] |

- In the free-writing column each of the four places is weighted as in the intact poems, so writing fewer 歲
  does not count. The two MLPs swap places between the columns: below the table there is no firm order.
- The other three can all go at once. With the table but no MLP and no pointer the chance is 5.92%; with
  none of the four it is 1.65%. Averaged over every order of removal (Shapley), the table accounts for
  102.0% of what the four do together.
- The table is first after each of the four taken alone. Only one of them is a strong moon place, 歲 with
  22.76%. 夜 has 2.57%, 年 1.58% and 我是 1.10%, next to 1.41% on average. So the pooled figures are mostly 歲, and
  after 歲 alone my order does hold. 年 breaks it: there the layer-0 MLP keeps 月 away.

**Place by place** (from "table half" on, the columns are losses; bold is the largest in its row; 冬, 明, 日, the
column without layers and parts of the last two columns were added after the first run)

| after | chance of 月 | no layers at all | table half | layer-0 MLP | layer-1 MLP | pointer | learned half | layer-0 attention |
|---|---|---|---|---|---|---|---|---|
| 歲 | 22.76% | 42.16% | **68.9%** | 13.6% | 6.7% | -12.0% | 42.7% | -66.0% |
| 夜 | 2.57% | 1.48% | **54.4%** | -47.0% | 22.7% | -6.4% | -27.0% | 32.9% |
| 年 | 1.58% | 2.73% | **65.1%** | -60.3% | 1.5% | -5.6% | -44.3% | -65.0% |
| 我是 | 1.10% | 1.56% | **32.5%** | 16.4% | -9.3% | -5.8% | 8.5% | -23.2% |
| `~` | 4.61% | 2.34% | **56.4%** | 9.0% | -4.0% | 1.8% | 29.5% | 28.0% |
| everywhere | 1.41% | | **24.5%** | -11.3% | -5.9% | 5.2% | -5.7% | 3.9% |
| 冬 | 36.04% | 29.50% | **88.4%** | -3.7% | 23.0% | -6.3% | 36.8% | 18.5% |
| 明 | 12.66% | 18.18% | 5.8% | -15.0% | -45.7% | -4.8% | **37.5%** | 27.3% |
| 日 | 6.79% | 27.07% | **76.4%** | -35.7% | 4.8% | -11.3% | 0.9% | -95.4% |

**Planned, no weight in the verdict**
- It is the 歲 itself. Take the table half from the 歲 she has just read and from nothing else, and 57.2% is
  lost. Take it from everything before the 歲, and 0.3% is.
- 歲 and 年 look alike on the table (cosine 0.74), yet 歲 calls 月 and 年 hardly does. Most of that is the
  learned half: it decides 65% of the gap at places after 歲 and 71% after 年 (I had guessed at least two
  thirds for both). Swapping halves:

| chance of 月 after 歲 | table half of 歲 | table half of 年 |
|---|---|---|
| learned half of 歲 | 22.82% | 14.57% |
| learned half of 年 | 8.59% | 3.73% |

- On 歲 as she reads it, the mark for names of time (row 17) matters most, 26.3%. The mark for abstract
  nouns (row 90) works against 月 (-22.5%).
- On 月 as she writes it, three marks add most after 歲: years and ages (row 15, +0.54 nats), sky (row 38,
  +0.37) and light (row 39, +0.31). 歲 has neither sky nor light. 月 is the only character on the sheet that
  has row 15 together with either of them.
- 月's own side counts as much. Made average, its table row costs 86.8% after 歲, its learned output vector
  57.0%, and its training count (735; the average character has 149.3) 64.4%.
- 月 is not special. For 47 other characters after their best context (聽見, 名字, 知道 and so on) the
  median table loss is 71.2%, and for 40 of them the table comes first of the four.
- The pointer matters little here: 5.5% of the chance after 歲 is copied, 24.6% over all places.

**Added after the first run** (logged in PREREG.md; the verdict uses none of it)
- "No layers" means the input vector goes straight to the output vectors and the training counts, with no
  attention, MLP or pointer. After 歲 that gives 月 42.16%, more than the whole network does. Either half of
  the vector is enough: 23.16% with the table half, 31.43% with the learned one.
- Over the 195 characters she reads at least 100 times, this bare lookup ranks the places for 月 much as
  she does (rank correlation +0.865). For the 47 other characters it gives a median 1.15 of her own
  chance, but the 10% point is 0.11: a few of them need the layers badly.
- The whole network still needs the table half, because the layers read it too. Cut only on its straight
  way to the output, it costs 31.4% after the four; cut only from what the layers read, 33.0%. So about
  half of the 67.7% comes about in the layers, once they no longer read the marks.
- After 歲 layer-0 attention holds 月 back by reading the character before. After 歲歲 the chance is 6.03%,
  after 年歲 13.01%, after 歲 with any other character before it 27.02%. Without that attention: 38.64%,
  45.58% and 37.05%.
- After `~`, where 23.6% of her 月 stand, the lookup gives only about half of her chance. The table works
  through the layers there (41.0%) and hardly straight (2.0%).
- The table is first of the four after 39 of the 43 characters that make 月 likelier than average.

Checks: replacing a part by its average leaves the table first (61.8%, against 3.5% for the layer-0 MLP and
6.7% for layer 1's). D18's 1.4069% and D06's pointer figures come out again. Two cross-check scripts repeat
the main numbers through stock `forward` with separate code and agree. Weights unchanged. Limits: one
prompt, one temperature, her own poems, and a removed part puts her in states she never reaches by herself.

## What it means
After 歲 (歲月, "the years") 月 is looked up. The sheet says that 歲 is a word for time and that 月 is time, sky
and light. Training added that the one calls the other, and that 歲 does it far more than 年. All of this
sits in two vectors, which is why D18 could not find it among the neurons: the whole layer-1 MLP, n41
included, is worth 6.7% there. The layers mostly know when not to write it. After 歲歲 the phrase is complete.

I wrote before the run that a win for the table would mean 月 was handed to her. That is too simple. The
marks were given. Which marks call which was learned, in her two projections and in the learned halves.
明月, "bright moon", hardly needs the table at all.

Nor is the table where she keeps 月. It is how she knows what she is reading, and her other surest words
lose about as much without it.

For option B (scroll couplets): the dial for more moons is 月's training count in the bias, or a constant
added to its score. It needs no neuron. The lane has not tried it.

## Open questions
- How much of her is lookup? For at least half of the 47 characters, two vectors and the counts do as well as
  the whole network. Her loss without any layers, on her poems and on the agents' lines, would say what the
  layers are worth. A candidate for the queue.
- What carries 月 after `~`? The table half of the `~` alone costs 19.9% and that of the text before it 2.3%,
  yet both together cost 56.4%. They seem to stand in for each other.
- Which phrases did she learn without the sheet? 明月 looks like one. D14's relations from her own vectors
  are the place to start.
