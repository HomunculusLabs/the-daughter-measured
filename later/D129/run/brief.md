---
tags: [daughter-eim1, brief, runner-astra]
---
# D129 — A borrowed sound travels, even inside the next line

## Verified

SUPPORTED for transfer in both directions. NOT ESTABLISHED for an extra effect specific to line endings. Changing only how the Daughter read the sound at the end of a line shifted her next ending toward other characters with the borrowed sound. Almost as much of that shift appeared inside a longer line.

For example, the page still read `…聲音。知` when I gave that occurrence of 音 the syllable-final features of 疼. The question was whether, after 知, the model now favored other members of 疼’s family over other members of 音’s. Neither 音 nor 疼 could score. The written words, copy targets, meaning tags, other sound features and output dictionary never changed.

I drew 16,384 fresh poems from `~` at temperature 0.85 and chose one eligible pair of consecutive completed lines per qualifying poem: 7,036 prefixes. A line ends at 。？！, a newline or `~`; pairs never cross `~`. The cue was the last Chinese character of the earlier line. I replaced only its input contribution from rows 96–114. The families are the dictionary’s strongest final rows, not literal spellings: 108 includes 音君心, and 110 includes 夢聲生.

### Which way did the odds move?

For each unchanged prefix just before the next line’s last Chinese character, I divided the model’s raw probability of the donor family by that of the original family. The gain is the geometric mean of the edited-to-stock ratio of those odds. The cue and both the opposite- and same-family donors were excluded in every condition. Brackets are 95% intervals from 3000 whole-poem bootstrap draws, keeping comparisons paired.

| Cue → borrowed final | All remaining targets | Not yet on the page | Already on the page |
|---|---|---|---|
| 108 → 110 | +5.66% | +5.86% | +2.04% |
| 110 → 108 | +4.65% | +4.84% | +1.59% |

Both directions beat stock, a same-family transplant and an unrelated sound shift of equal input length, for all targets and for unseen targets separately. Giving the directions equal weight, the gain over stock was 1.0515228 [1.0502336, 1.0528689], well above my prediction of less than 1.01. On 768 sampled pages, 0/39 fixed unrelated directions matched the absolute log gain, even when each control reversed with the transplant. This is a specificity check, not a p-value.

Unseen choices cannot come directly from copying. Both families had unseen candidates on every prefix. For seen choices, both sides were available on only 519 of 3,000 and 580 of 4,036 prefixes respectively. Pooling the seen probability masses to include one-sided pages also gave gains, 1.0304905 and 1.0143346.

The odds gains are not percentage points. With 108 → 110, mean probability of the donor family rose from 2.6006% to 2.6357%, while the original family fell from 1.5693% to 1.4862%. In reverse, donor mass rose from 1.8461% to 1.9017% and original mass fell from 2.1279% to 2.0976%. Much of the movement was on the 108 side in either direction.

### Does the line ending add anything?

I matched 2,258 disjoint poem pairs on cue, donors, exact break text, token distance and Chinese-character position in the next line. The target ended one line but fell before the end of the other. On this subset the gain was +6.27% at ends and +5.95% inside. Their ratio was 1.0030187 [1.0008736, 1.0052231]. That small edge over stock is measurable. It did not pass every registered control: for unseen targets, the end advantage relative to the equal-length unrelated shift was 1.0026922 [0.9998859, 1.0056004]. A post hoc 30000-redraw check also included equality.

Matching the immediately preceding token too left 936 pairs and an all-target ratio of 1.0026255 [0.9994726, 1.0058521]. Excluding openings entirely (post hoc, 1952 pairs) gave 1.0018513 [0.9994910, 1.0042465].

Stock generation matched 16/16 replay checks. Rebuilding the edited input independently on 20 prefixes, including 10 repeated cues, agreed to 1.33e-15 in probability. Weights and preregistration hashes were unchanged. An import guard required loading only the original sampler class before generation; no design change. `analyze.py` reproduces the report; `measures.json.gz` holds slots and per-condition masses.

## What it means

The pronunciation table can steer choices between these families without changing a word or giving the model something new to copy. That is different from a rule that waits for the end of a line. We identified those slots after the stock poem was written, held intervening words fixed and never showed the model the upcoming break. This cannot tell us when she decides to stop, or how much of D81’s natural association the sound pathway explains.

## Open questions

Does each borrowed final favor its own family across the wider dictionary, or do many different sound changes mostly move the odds of the same few families, such as 108?
