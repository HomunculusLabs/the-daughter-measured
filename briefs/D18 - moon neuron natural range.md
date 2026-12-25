---
note_type: project-brief
project_id: daughter-eim1
brief_id: D18
date: 2026-12-24
run: runs/20261224-wave3-D18
tags: [project-brief, miso, daughter-eim1]
---
# D18 — The moon neuron at natural strengths

**Question (preregistered):** at the strengths L1 n125 really reaches in poems, does it move 月, and is
it what she uses to hold 月 back? And where does "+0.70 vs +0.17 nats" come from, and how much of it
holds on our copy?

## Verified (run 20261224-wave3-D18: 1,000 poems, seeds 180001..181000, the lane's usual settings; D02's 240 poems as a second set)

**Preregistered**
- Verdict: **SUPPORTED**. All three predictions held.
- **In use, n125 barely touches 月.** Silence it and her average chance of 月 goes from 1.4069% to
  1.4086%. That is +0.12% of its value [+0.11%, +0.13%]; the bar was 5%. Of 80,000 positions, 1
  moves by a percentage point or more.
- **After 我是 it is off.** Its value at the end of `~我是` is 0.0000. The poems contain 我是 67 times,
  and n125 is on at 3 of them.
- **It is not her brake on 月.** With each of the 128 layer-1 neurons silenced in turn, n125 has rank 39
  of 128, on both sets of poems. The strongest brakes are n43 (+2.30%), n87 (+1.95%) and n7 (+1.43%).
- **The nats claim points the right way.** On the agents' Chinese quoted in OpenAI's report, losing the
  descriptor table costs more than losing her learned vectors: +0.91 against +0.41 nats per
  character, a difference of +0.497 [+0.346, +0.626].

**What she does, and what the chart does**

| n125, at every position | 月 after `~我是` | average chance of 月 on her poems | share of 月 in poems written that way |
|---|---|---|---|
| untouched | 1.13% | 1.41% | 1.47% |
| silenced | 1.13% | 1.41% | 1.47% |
| held at 0.53, its 99% point | 0.94% | 1.26% | not run |
| held at 0.80, its largest natural value | 0.86% | 1.19% | 1.05% |
| pushed down by 0.80 | 1.49% | 1.68% | 2.25% |
| pushed down by 12.3 (D13) | 18.0% | 8.5% | 12.96% |

- She has it on at 11.8% of positions. Its value is 0 at the median, 0.0424 at the 90% point, 0.5349 at
  the 99% point and 0.7965 at most (0.7835 in D02's poems).
- It is a ReLU and never goes below 0, so in real use it leans against 月. The chart needs it far
  below 0. The size is out of reach too: the most that any input could give it is 3.34.
- It does have some grip: held at 0.80 all the time, it would cut 月 from 1.47% to 1.05% of what she
  writes. But she rarely has it on where 月 is likely. It is on at 1.6% of the positions where 月 has a
  chance of 5% or more, and at 12.4% elsewhere.
- Silencing it leaves 899 of the 1,000 poems the same, character for character.

**What it does instead**
- It comes on most often after 也 and hardest after 了. It leans toward 太 好 沒 像 很 這 是 不, most of
  which can follow 也 ("also").
- It leans away from 夕 日 宵 候 朝 月 兒 天, mostly sky and times of day. 月 is the most common of those
  in her training text (1.28%).
- The name does fit its direction. Where n125 is strongest (1% of positions), silencing it raises 月 by
  15.7%, more than any other character with a chance of at least 0.1% there. That is from 0.11% to
  0.13%.
- Without it her loss on her own poems rises by 0.00007 nats per character, rank 73 of 128.

**Added after the first run** (logged in PREREG.md; the verdict uses none of it)
- **n41 has the better claim to the name.** It moves 月 more than any other layer-1 neuron, and toward
  it. Silenced, her average chance of 月 changes by -3.52% of its value, by -3.11% on D02's poems and by
  -3.30% on 1,000 fresh ones. Pushed up by 12.3 it brings 月 to 20.1% after `~我是`. D13 only pushed
  neurons down, so it could not see this one.
- n41 is more about time than about the moon. It is strongest right after 年 and 歲, and it helps along
  歲月, "the years". In D15's saved poems she follows 歲 with 月 28.0% of the time.
- Even n41 is no switch. Silencing it moves the share of 月 she writes by -0.02 points [-0.07, +0.03].
- Is 月 special? Pushed by 12.3, 89 of 128 neurons bring some character to 18% or more after `~我是`, but
  nearly always 你, 我 or 。, which she was likely to write anyway. Only 6 do it for a character outside
  her top five. n125 and n41 are two of the 6, both with 月.

**+0.70 against +0.17 nats**
- **OpenAI does not make this claim**, though this run's instructions assumed they did. I fetched their
  report today: "nats", "NLL", "ablat", "descriptor" and "embedding" do not occur in its text.[1] The
  line comes from a screenshot Sauers posted, a "preliminary report from Neon": "Ablating this ontology hurts blog NLL
  4.2× more (+0.70 vs +0.17 nats) than ablating learned token embeddings!"[2] It names no text and no
  method.
- I read "blog" as the agents' Chinese on OpenAI's page: 28 passages, 682 characters I can score. 14 of
  them sit behind toggles and tooltips. Nats lost per character when a part is zeroed on her input
  and output side:

| text | without the table | without her learned vectors | ratio |
|---|---|---|---|
| all 28 passages | +0.91 | +0.41 | 2.2 |
| the poems | +1.06 | +0.57 | 1.9 |
| the messages | +0.71 | +0.20 | 3.5 |
| her own 1,000 poems | +1.03 | +0.52 | 2.0 |

- **Holds:** the direction, on the input side alone (+0.79 against +0.28), on the output side alone
  (+0.44 against +0.14) and on both.
- **Not confirmed:** the numbers (not part of the verdict). The messages come close, so they are
  plausible, but the ratio depends on the text. On single passages it runs from 1.0 to 8.8, and on one
  poem she does slightly better without her learned vectors (-0.08).
- I tried 1,944 combinations of text, side and method. They give 1,593 different pairs of numbers, and
  2 of those match the claim. That proves nothing: made-up numbers nearby are matched as closely in
  49% of draws.
- I had guessed an uneven comparison: zeroing `descriptors` hits her input and output at once, zeroing
  `input.word` only the input. That guess failed. It gives 3.3 on the blog's passages. On her own 40
  poems it does give 4.2, but from +1.01 and +0.24.

Checks: D13's sweep, D02's figures for n125 and D15's 1.012 and 0.485 all come out again. `crosscheck.py`
and `crosscheck_n41.py` repeat the main numbers through stock `forward` with separate code and agree.
Limits: one prompt, one temperature, mostly her own poems, and layer 1 only. A layer-0 neuron could
still matter for 月.

## What it means
The effect on the chart is real, but she never does it herself. It takes forcing n125 to a value no text
can give it, in a place where she keeps it off. That tells us which way the neuron points and little
about what she uses it for. In her poems it looks like a small helper for what comes after 也 and 了,
with 月 at the far end.

I found no moon switch in that layer at all. n41, the strongest candidate, is worth a few percent of 月's
chance, and she writes 月 about as often without it.

For the lane:
- Next to any steering chart, note how far the neuron goes by itself.
- Credit +0.70 and +0.17 to the screenshot, never to OpenAI. The version we can stand behind is our own:
  the table is worth about twice her learned vectors, more on some texts.

## Open questions
- Which text and which method gave +0.70 and +0.17? Sauers posted the screenshot, so asking
  is the quickest way to find out.
- Does the table carry over better to text she never saw? On the 7 passages the agents wrote on
  December 19, after their game with her in it had started, the table is worth +0.62 and the learned
  vectors +0.04. That is only 113 characters, so a hint at best. Old poems that fit her vocabulary
  would be a fair test.
- If no layer-1 neuron runs 月, what does? Layer 0, the table and the copy part are untested.
- n41 deserves a line in D21's census of what neurons write.

## Sources

[1] https://openai.com/index/surprising-agent-behavior-in-eim1 — OpenAI, A sonnet for another machine (fetched once by this run, 2026-12-24 15:31:51 UTC; text and page source searched, images not read)
[2] https://x.com/Sauers_/status/2135960016121115129 — Sauers on X, screenshot of a 'preliminary report from Neon' (not fetched again: D13's saved image, read by eye)
