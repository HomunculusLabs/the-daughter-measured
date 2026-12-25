---
note_type: project-brief
project_id: daughter-eim1
brief_id: D02
date: 2026-12-24
run: runs/20261224-wave1-D02
tags: [project-brief, miso, daughter-eim1]
---
# D02 — Neuron census

**Question (preregistered):** of her 256 ReLU neurons, how many are single-character detectors
(on for one character, essentially off for every other), and what do the rest do? Prediction:
detectors are rare (≤ 10%), and layer 0 has more of them than layer 1.

## Verified (run 20261224-wave1-D02: 24 poems, seeds 1..24, temp 0.85, 1920 positions; same rules re-run on 240 fresh poems, seeds 101..340)

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, on both corpora. "Rare" holds: detectors 0/256 (0.0%). "More
  in layer 0" fails, because neither layer has any.
- The rule: a neuron fires when it passes 0.10 of its own maximum. A detector needs ≥ 0.90 of
  its firings on one character, and has to catch ≥ 0.90 of that character's occurrences. The
  census on the 24 poems:

| | silent | detector | context-dependent | multi-char | broad |
|---|---|---|---|---|---|
| layer 0 | 0 | 0 | 14 | 1 | 113 |
| layer 1 | 0 | 0 | 48 | 6 | 74 |

- Context-dependent: activation varies more within one character than between characters.
  Multi-char and broad neurons do follow the current character; multi-char ones need at most 10
  characters to cover 0.90 of their firings, broad ones need more. "Broad" is my addition; fold it
  into multi-char and that class is 194. A bookkeeping class for characters too rare to judge
  stayed empty. On the fresh poems 235/256 (91.8%) keep their class.
- Evening 1's five (L0 n126, n95, n70, n85, L1 n64): 0 of 5 pass, on either corpus. L0 n126 fires on
  every 見 (recall 1.00), but 見 is 6% of its firings, behind 你 18% and 我 15%. L0 n95 fires on
  every 還, but 。 makes up 68% of its firings.
- Evening 1's test, applied to every neuron: the three strongest positions share one character for
  27.3% of her neurons, and for 29.2% of random directions (random weights, same inputs).
- The median neuron is on at all at 15.6% of positions in layer 0 and 15.2% in layer 1. Random
  directions: 50.2% and 50.0%.
- Strongest non-detectors, layer 0, with their share of firings: n121 (。 63%), n8 (。 78%), n70
  (`~` 26%, 一 12%), n30 (。 76%, `~` 14%), n117 (年 13%, 了 12%, 歲 9%, 字 9%).
- Strongest non-detectors, layer 1: n43 (context-dependent; 。 30%, `~` 13%), n58 (我 33%, `~` 24%),
  n100 (。 72%, `~` 8%), n48 (context-dependent; 。 44%, 了 7%), n104 (我 45%, 你 14%).
- No neuron follows the character she is about to write better than the one she just read:
  0/128 in each layer.
- The top ten per layer, the threshold sweep and the write shares are in output.txt; all 256
  neurons are in census.tsv.

**Added after seeing the zero** (logged under Deviations in PREREG.md; the verdict uses none of it)
- The rule is not what killed them. Let each neuron pick its own best threshold and 8/256 (3.1%)
  isolate one character on the 24 poems, n126→見 among them. On the fresh poems 3/256 (1.2%) do:
  L0 n8 and n30 for 。, L0 n122 for the line break. The queue's wording read literally (catches
  one character, fires on at most 5% of everything else) gives 11/256 (4.3%) and 7/256 (2.7%). The
  classifier names 7 of 7 synthetic neurons correctly, detectors included.
- n126 is still one of her pickiest neurons. On the fresh poems its mean activation on 見 is 1.67x
  its next-best character's, a bigger lead than 95% of her neurons have; the median lead is 1.14x.
- In fairness to evening 1: it looked at the 12 strongest neurons on one poem, and there hers do
  better, 9 of 12 against an average 5.7 of 12 for random sets. The poem flattered her, though.
  Over the 24 poems she averages 5.2 of 12, random sets 3.9 of 12.
- The small-set neurons are the punctuation ones. Five are multi-char on both corpora: L0 n30, L1
  n29, L1 n47, L1 n58, L1 n100. For four of them 。 is the largest share; n58 goes for 我 and `~`.
  Random directions made as quiet as hers almost never look like that: 0.2% in layer 1, hers 4.7%.
- Layer 1 is more context-dependent, 48/128 (37.5%) against 14/128 (10.9%), but much of that comes
  with being quiet: the same quiet random directions score 26.5% and 6.6%.
- Knowing the previous character as well lifts the variance explained on held-out poems from 0.63
  to 0.75 in layer 0 and from 0.50 to 0.64 in layer 1. On pairs already seen in fitting it reaches
  0.90 and 0.76. (The preregistered in-sample version says 0.94 and 0.83.)
- The MLP has no bias term to hold a neuron down. Instead 128/128 neurons in each layer point away
  from the average input. Subtract that average and the median on-rate goes from 15.6% to 44.5% in
  layer 0 and from 15.2% to 47.4% in layer 1.
- Could she have had detectors? I fitted one no-bias direction per common character on the 240
  poems and applied the same rule to the 24. In layer 1, 50/55 characters pass; in layer 0, 5/55.

## What it means
No neuron in her means 見. Some have a favourite character, and n126 leans toward 見 harder than
most of her neurons lean toward anything, but it answers to many others too. The closest thing to a
dedicated neuron is for punctuation, not for a word. The evening-1 line "MLP neurons are
single-character detectors" should be retired: the test behind it passes random directions about as
often as it passes her neurons.

What training did build is quiet. Every neuron learned to point away from the average input, and
that keeps the typical one off at most positions.

My own argument for "rare" was half wrong. I expected neurons without a bias to be bad at isolating
a character. In layer 0 they are. In layer 1 a fitted direction manages it for nearly every common
character, so she had the room and left it unused. My guess, untested: the embedding already says
which character it is, so no neuron has to.

Caveats: one prompt, one temperature, her own poems only. The cut-offs are mine, which is why the
looser readings sit next to them. A neuron saving itself for a character that never came up would be
misread as broad. The prereg guess was 10 detectors (3.9%), so this is emptier than I expected.

## Open questions
- L1 n87 looks like a stanza opener: mean activation 0.38 right after `~`, 0.09 overall. D01 found
  the copy budget collapsing at that same spot. Does silencing n87 change it? A neuron-level follow-up to D06.
- Broad in what they read may be narrow in what they write. L1 n43, the strongest neuron in layer 1,
  pushes toward 嗎 嘛 吧. A census by output would settle it.
- Why are characters so much easier to pick out in layer 1 than in layer 0? Layer 0's broad neurons
  may be doing the separating together, or the attention in between may be.
- What else does layer 1 listen to? Knowing the previous character still leaves it at 0.64.
