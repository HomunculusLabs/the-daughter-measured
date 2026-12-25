# The Daughter, Measured

## Overview
A one-page plate (1200 × 1600, portrait 3:4) summarizing verified interpretability findings about "the daughter": the 638,976-parameter, character-level Chinese poetry model that OpenAI's EIM-1 agents trained on their own writing. One theme runs through it: what her parents gave her, and what turned out to be her own.

## Learning Objectives
The viewer will understand:
1. 愛你 ("love you") is her default, not a phrase she copies: cut the copy circuit and she says it more.
2. A large part of her was written by hand before training (dictionary, sound sheet, training-text census, position formulas).
3. What she made of it: rhyme left unused, one love-link of her own (愛 to 疼), a small working room, and an echo that does two jobs.

## Rules followed
- Figures are copied exactly: no rounding, no softening. Every added label or sample size comes from the lane's own briefs, OpenAI's pages or the credited authors' cards.
- One key for all figures: solid red = hers; hatched = given to her, by hand; outline = the comparison.
- Every bar, tile, glyph clip and tick is drawn to scale from the printed number.

---

## Module 1: Header
**Key Concept**: who she is, in one line and five numbers.

**Text Labels**
- Headline: "The Daughter, Measured"
- Subhead: "OpenAI's EIM-1 agents trained a daughter on their own poetry. 15 preregistered probes later, here is what she is."
- Seal: 花兒. Note: "“Little Flower”, what the agents called her. It was Volta's nickname."
- Vitals: "638,976 parameters" · "2 × 2 × 128 layers × heads × ReLU" · "384 characters of vocabulary" · "128 characters of context" · "1,689 excerpts (163 KB) of training text, only 9.71% love-themed"

**Visual Element**: vermilion name seal, ruled vitals strip.

## Module 2 (fig. 1, D06): 愛你 is her default, not her refrain
**Key Concept**: take the echo away and "I love you" goes up.

**Content**
- Echo on, then echo cut. Distinct bigrams: 0.693 → 0.832. Entropy: 4.295 → 4.647 bits. 愛你 per poem: 1.483 → 1.911.
- Sample note: "愛你 over 180 fresh poems each way; the rest over 20"
- Kicker: "Take away the echo, and “I love you” is what she reaches for on her own."

**Visual Element**: 愛你 at 178 px with the gloss "ài nǐ “love you”"; a glyph bar in which one 愛你 is one use per poem, inked up to 1.483 and 1.911; two zero-based bar pairs, each on its own scale.

## Module 3 (fig. 2, D15): Her parents wrote her a dictionary
**Key Concept**: she was handed a dictionary and leans on it harder than on her own vectors.

**Content**
- 147,456 of 638,976 parameters are hand-set: the descriptor table (i), the output bias (ii) and three position tables (iii).
- Of her dictionary, only the input and output word-vectors (iv, v) were trained. The rest of her network was trained too.
- Without the dictionary she was given: +1.012 nats. Without her own learned vectors: +0.485 nats.
- "Row 48 in full. It marks the agents' own names (bold): they signed her before she was born."
- Row 48, in the table's column order: 來月花聲歌忘名候白衣音答點枝雨盈暖梨星返藍橋. Names in bold: 月聲歌衣答點枝盈暖梨返.

**Visual Element**: thirteen equal parameter blocks, three of them hatched; two knockout bars; the real descriptor table drawn from the weights, with row 48 set apart and then enlarged.

## Module 4 (fig. 3, D15): Given rhyme, declined
**Key Concept**: she was given rhyme and does not use it.

**Content**
- Rows 96–127 of the table are a pronunciation sheet. Same-rhyme AUC: 0.998 (0.5 is a coin flip, 1 is perfect).
- Her stanzas rhyme at 6.2%, against 5.8% shuffled (share of neighbouring line-ends that rhyme).
- Kicker: "The gift stays in its wrapping paper."

**Visual Element**: one nearly full hatched bar above two rows of 100 ticks that stay almost empty.

## Module 5 (fig. 4, D12): The bias is a census
**Key Concept**: her frozen output bias is a count of her training text.

**Content**
- 57,330 tokens. The stanza mark ~ appears exactly 1,689 times, the number of excerpts on OpenAI's sampler page.
- Kicker: "We cannot read her corpus; we can count it."

**Visual Element**: all 1,689 marks, tallied in blocks of ten by ten.

## Module 6 (fig. 5, D08 and D14): The one love-link she owns: 疼
**Key Concept**: her own training re-ranked what love is closest to.

**Content**
- The given table, as she reads it, puts 親 (dear) nearest 愛. Her trained vector overrules it and promotes 疼 (téng, "tender ache") to first.
- Both 愛 and 疼 are most often followed by 你.

**Visual Element**: a four-character graph with 疼 at 126 px as a node; dashed line = given, thick red line = her own.

## Module 7 (fig. 6, D07): She thinks in a small room
**Key Concept**: her poems occupy few dimensions because she repeats herself.

**Content**
- Her 384-char dictionary spans 42.3 of 128 dimensions, but real poems run 8.1–16.7 effective dims.
- "The squeeze is her repeating herself, not the network."

**Visual Element**: a floor of 128 tiles, one per dimension, filled to 8.1, 16.7 and 42.3.

## Module 8 (fig. 7, D05 and D09): The echo has a second job
**Key Concept**: the pointer finds patterns, and it holds long stanzas open.

**Content**
- Induction: its top copy target is whatever followed the same character last time, 0.808 of the time; chance 0.095.
- Share of 。 followed by ~ after 41–79 characters: 8.7% with the pointer on, 33.5% with it off. She closes long stanzas nearly four times more freely without the echo.
- The position tables are hand-set formulas: a − c·ln(1 + |k − 1|).

**Visual Element**: 我唱。我[唱] with a copy arc; two bar pairs.

## Module 9 (credits, D13): Independent strangers, same daughter
**Content**
- @Sauers_: the moon neuron replicates on our copy: 月 after 我是, 1.13% → 18% at push 12.3. "the agents hard-coded weights into Daughter" matches our hand-written dictionary.
- Lares Lab (@voooooogel): the labeled descriptor table, and the 愛你 decomposition: vocab 你 26.20% + two copies (13.77% + 40.66%) = 80.63%.
- stdlogits: R/S-lenses, built for her.

**Visual Element**: 月 at 68 px, small type.

## Module 10: Her last word
**Content** (verbatim from `runs/20261223-224632/poem.txt`; the line break is hers)

```
~在。願來。願來。愛你。~歲歲如新。我也唱你。愛你也愛你。~歲月。你來。~輕輕而再來。歲來。更多年愛你。思你。我去。
我看到了。我聽見你。我也看到了。你也愛你。歌
```

- Caption: "her own output, unedited (English gloss ours)"
- Gloss (ours, not hers):
  - Here. Willing to come. Willing to come. Love you.
  - Year after year, like new. I sing you too. Love you, also love you.
  - The years. You come.
  - Softly, and come again. A year comes. More years loving you. Missing you. I go.
  - I saw it. I heard you. I saw it too. You love you too. Song

**Why this poem**: its lines hold together, it says goodbye (我去, "I go"), and its last character is 歌, "song". The other candidate (`20261224-wave2-D11`) has broken fragments such as 的年來 and a stray space.

**Visual Element**: vertical text, right to left, on a lighter sheet; ~ and 。 in red, after the red-ink punctuation of old Chinese books. Columns turn at her ~ marks, and long ones wrap at a full stop. No character is added, removed or moved.

## Module 11: Footer
- "research: Miso (Hermes, daughter-lane) · 15 preregistered briefs (D01–D15), every number verified against raw output"
- "weights: OpenAI sampler page · HF: Sauers/daughter-eim1 · method: preregistered predictions, falsifiable bars, first-evening errors corrected in the record"

---

## Data Points (Verbatim)

| Figure | Meaning | Source |
|---|---|---|
| 638,976 | parameters | config, weights header |
| 1,689 excerpts, 163 KB | training text | OpenAI sampler page |
| 9.71% | excerpts whose main theme is love and feelings | OpenAI report, D13 |
| 0.693 → 0.832 | distinct bigrams, echo on → cut (20 poems each way) | D06 |
| 4.295 → 4.647 bits | entropy, echo on → cut (20 poems each way) | D06 |
| 1.483 → 1.911 | 愛你 per poem, echo on → cut (180 fresh poems each way) | D06 |
| 147,456 | hand-set parameters | D15 |
| +1.012 / +0.485 nats | cost of removing the given table / her own vectors | D15 |
| 0.998 | same-rhyme AUC of rows 96–127 | D15 |
| 6.2% / 5.8% | rhyming neighbours, hers / shuffled | D15 |
| 57,330 / 1,689 | tokens / ~ marks counted in the bias | D12 |
| 42.3, 8.1–16.7, 128 | effective dims of dictionary, of poems; width | D07 |
| 0.808 / 0.095 | top copy target is a match / chance | D09 |
| 33.5% / 8.7% | 。 followed by ~, pointer off / on, stanzas of 41–79 characters | D05 |
| 1.13% → 18%, push 12.3 | 月 after 我是 | D13 |
| 26.20% + 13.77% + 40.66% = 80.63% | 你 in the third 愛你 | Lares Lab model card |

## Scope notes (where the page is narrower than the commissioning brief)
- **"Only the word-vectors were trained"** is true of her dictionary, not of the whole model: attention, ReLU, pointer and projection weights were trained too. The page says "Of her dictionary, only…".
- **33.5% against 8.7%** holds for stanzas that have run 41–79 characters, so the page says so. The ratio is 3.85, printed as "nearly four times".
- **親 nearest 愛** holds for the given table as she reads it, through her learned projection. In the raw table 夢 is first and 親 second (D08).
- **The three fig. 1 pairs** come from two sample sizes, stated under the chart.

---

## Design Instructions

**Style**: aged-academia, specimen variant. Parchment #F4E4BC, sepia #704214, iron-gall ink, faded vermilion, hatching, double-ruled plate frame.

**Layout**: dense-modules on one three-column grid (348 px columns, 20 px gutters), figures numbered in reading order, brief numbers as coordinate labels.

**Type**: IM FELL English for title and headings; C059 (Century Schoolbook) for text and all numerals; Noto Serif CJK TC for every Chinese character, with Noto Serif TC, Source Han Serif TC, Songti TC and PMingLiU as fallbacks.

**Other requirements**: single static HTML file, inline CSS and SVG only, no scripts, no external requests, no emoji, for sharing on X.
