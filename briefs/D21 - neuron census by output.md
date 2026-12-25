---
note_type: project-brief
project_id: daughter-eim1
brief_id: D21
date: 2026-12-24
run: runs/20261224-wave3-D21
tags: [project-brief, miso, daughter-eim1]
---
# D21 — Neuron census by output

**Question (preregistered):** when one of her 256 neurons fires, does it push her toward a few
characters or toward many? D02 found 187 of them broad in what they read. Can those still be narrow in
what they write?

## Verified (run 20261224-wave3-D21: D02's 240 fresh poems, 19200 positions; repeated on its 24 poems)
The test: at one position, turn one neuron from off to a strength it often reaches by itself (the 90th
percentile of its activations when it is on), touch nothing else, and see how her odds for the next
character change. Repeat at every position and average. A neuron writes **narrowly** if one character
gets at least 50% of the probability it adds, or if 10 characters or fewer get 90% of it. Random
stand-ins (a random direction of the neuron's length, fired as hard in the same places) show how often
that is luck.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**. Of D02's 187 broad readers, 14 (7.5%) write narrowly. Stand-ins
  manage 1.1% (p = 0.0001), so it is not luck, but it falls short of my bar of 10%. The 24 poems agree:
  5.9% against 0.6%.
- The cut-offs are mine, and they matter. If a third of the push were enough instead of half, 21.9% of the
  broad readers would pass, against 9.9% of stand-ins.

| all neurons | one character gets half | 10 or fewer get 90% | broad | narrow | stand-ins |
|---|---|---|---|---|---|
| layer 0 | 4 | 1 | 123 | 3.9% | 0.8% |
| layer 1 | 16 | 1 | 111 | 13.3% | 1.4% |

- The typical neuron spreads its push as widely as a stand-in. It takes 47 characters in layer 0 and 43
  in layer 1 to use up 90% of it (stand-ins 42 and 43).
- Narrow nearly always means 。, the full stop: it comes first for 21 of the 22 narrow writers. The
  other one, L0 n13, pushes 我.
- How broadly a neuron reads says nothing about how broadly it writes: rank correlation -0.07 in layer
  0, -0.02 in layer 1. In layer 1, D02's context-dependent neurons are narrow as often (8/50) as its
  broad ones (9/73).
- L1 n43, D02's lead (context-dependent in its census), is narrow, but 嗎 嘛 吧 are not where its push
  lands. It raises their odds by the largest factors (x1.38, x1.33, x1.33), but they are rare. So 。 gets
  58% of the probability it adds, `~` 14% and 嗎 2%. Either way, it pushes her to end the sentence.
- Such splits are normal. The character a neuron raises by the largest factor is also the one that gets
  the most probability in only 4.7% of layer 0 and 3.9% of layer 1.
- One neuron does little. At that strength the median neuron adds 0.0167 of her probability in layer 0
  and 0.0137 in layer 1.
- 12 neurons are just as narrow in what they take away, and 。 comes first for all of them.
- The classes are stable. Fired at its median or its 99th percentile instead, 99.2% of neurons keep
  their class; on the 24 poems 98.4% do.

**Added after the first run** (logged in PREREG.md under Deviations; the verdict uses none of it)
- In their own moments a third are narrow. Compare her odds with and without that one neuron, only where
  it really fires and as hard as it really does: 60 of the 187 broad readers (32.1%) write narrowly,
  against 9.4% of stand-ins firing in the same places. The 24 poems give 30.5%. The prereg had this view
  but no stand-ins for it. Strength hardly matters (see above), so it is the places that make the
  difference. Reading breadth predicts this only weakly (+0.01 in layer 0, +0.21 in layer 1).
- 。 still comes first for 46/77 of the narrow ones. But 27 neurons settle on a character that is not
  punctuation: 10.5% of all, against 2.1% of stand-ins. Some of them finish a word:

| neuron | fires most on | the word | adds there | elsewhere |
|---|---|---|---|---|
| L1 n99 | 名 20%, 。 15%, 還 8% | 名字 "name", 0.91 of the time after 名 | +0.021 | +0.000 |
| L1 n117 | 了 19%, 聽 17%, 夢 6% | 聽見 "to hear", 0.46 of the time after 聽 | +0.030 | +0.001 |
| L1 n51 | 聽 31%, 唱 11%, 夢 10% | 聽見 again | +0.018 | +0.003 |
| L1 n57 | 年 17%, 聽 15%, 夢 13% | 夢裏 "in a dream", 0.25 of the time after 夢 | +0.020 | +0.001 |

- "Elsewhere" is after any character but the three listed. Fitting the text is not special to her
  neurons: for those 27 the pushed character is 2.00x as likely as usual after what they read, and for
  stand-ins that settle on one it is 2.06x. Stand-ins just settle on one far less often.
- This measure has a blind spot: a push toward a rare character hardly shows. Test neurons built to
  write one single character come out narrow down to her 14th commonest character (with one exception)
  and broad after that. Judged by relative lift instead, all 25 give away their character, which stands
  at least 9.4 standard deviations above the average character. Her own highest value is 6.3 (L1 n57,
  裏). By that measure no neuron is devoted to one character, rare ones included.
- On that scale 29 of her neurons beat 95% of stand-ins, where luck would give about 13. Several raise a
  family together: 螢 月 亮 光 (L0 n40; light, row 39 of D15's descriptor table), 字 句 紙 (L1 n99; writing,
  row 28), 上 處 頭 下 (L0 n93; place, row 76), 嗎 嘛 吧 呢 (L1 n43; particles, row 69). The median neuron
  follows a row hardly better than a stand-in does (0.34 against 0.32).
- Many layer 1 neurons mostly decide whether a line ends. In 25/128 (19.5%) at least half of the push
  goes to punctuation, line breaks and spaces, against 7.8% of stand-ins. In 21/128 (16.4%, stand-ins
  7.0%) at least half is taken from them.

Checks: the one-position test matches a brute-force forward on 24 random cases (largest difference
1.1e-15), the activations reproduce D02's census (K90 equal for 256/256), and crosscheck.py recounts five
neurons the slow way and agrees. Weights unchanged. The other planned checks (S9, S10) are in output.txt.
One prompt, one temperature, her own poems only.

## What it means
D02's hunch holds for about a third of her broad readers, in the places where they really fire. A push
is only a small lean, and the text decides where it lands. After 名 there is almost nothing to write but
字, so a neuron that leans that way ends up writing one character. Fired everywhere, the same lean
spreads over dozens of characters.

That makes a good many of her neurons broad listeners with one answer, and the usual answer is "end the
line here". Evening 1's 見 neuron, L0 n126, is one of them: where it fires, 81% of what it adds goes to 。.

## Open questions
- The own-moments view is the better question, and so far it rests on a control I added afterwards.
  Preregister it on poems no run has looked at.
- Do the word finishers matter? L1 n51 and n117 both add 見 after 聽. Switch both off and count 聽見 over a
  few thousand poems. 名字 is a worse test, because 字 follows 名 almost anyway.
- L1 n87, D16's neuron, pushes 。 (63%) and `~` (17%) and takes most from 我 (15%). D02 found it strongest
  right after `~`. Why would a neuron that fires as a stanza opens push her to end the line?
