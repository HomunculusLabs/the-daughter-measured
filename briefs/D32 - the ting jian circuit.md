---
note_type: project-brief
project_id: daughter-eim1
brief_id: D32
date: 2026-12-24
run: runs/20261224-wave4-D32
tags: [project-brief, miso, daughter-eim1]
---
# D32 — The 聽見 circuit

**Question (preregistered):** after 聽 ("listen") two neurons in her last layer, n51 and n117, lean toward
見, which makes 聽見 ("hear"). D21 found them. Does she write 聽見 less often without them, and do the two
effects simply add up?

## Verified (run 20261224-wave4-D32: 16000 poems per condition, seeds 32000001..32016000, temp 0.85, the same seeds in every condition)

Share of 聽見: the part of her 聽 that is followed by 見. A silenced neuron writes nothing for the whole poem.
Brackets are 95% intervals. "(added)" marks work done after the first run: it is logged in PREREG.md, and the
verdict uses none of it.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, 2 of 3 predictions held. The drop is there, and it is larger than
  predicted. The control pair failed its bar.

| silenced | share of 聽見 | drop | predicted |
|---|---|---|---|
| nothing | 0.4075 | | |
| n51 | 0.3785 | +0.0291 [+0.0247, +0.0335] | 0.018 |
| n117 | 0.3677 | +0.0398 [+0.0345, +0.0454] | 0.030 |
| both | 0.3410 | +0.0665 [+0.0602, +0.0731] | 0.048 |
| control: n106, n81 | 0.4333 | -0.0258 [-0.0315, -0.0200] | within 0.0222 either way |

- **Each alone, and both: held.**
- **Control: failed.** A fixed rule had picked two neurons that are also strong right after 聽 and that D21
  had not flagged. Without them she writes 聽見 more often. n106 turns out to lean against 聽見 harder than any
  other of her 256 neurons.
- The drop is still the pair's own; that half of the control test held. I took random pushes of the same size
  out of her state at the same moments, and 0 of 1000 cost 見 as much as the pair does. My control was an
  unlucky draw (added): of the 2775 pairs of unflagged neurons only 2.3% lean against 聽見 as hard, and none
  comes near the pair on the other side.
- **Additive**, neither redundant nor synergistic. Together they cost what the two cost alone, give or take:
  the excess is -3.5% of the sum [-10.6, +4.6], and +0.5% on identical text. Neither covers for the other,
  and neither needs the other. That was to be expected. Both sit in the last layer, where neither can hear
  the other.

**Why more than predicted**
- At the step itself D21 was right. On identical text the pair takes 0.04911 off her odds of 見, 0.01849 for
  n51 and 0.03035 for n117.
- The rest is an echo. She repeats her own phrases: if one 聽 got its 見, the next one gets it 0.762 of the
  time, otherwise 0.205. A 聽見 she does not write is missing later too.
- Split that way (added), the first 聽 of a poem loses 0.0654, all of it at the step itself. Later ones lose
  0.0681, of which 0.0324 at the step and 0.0357 through the changed page.

**Was 1600 poems per condition enough?**
- Yes, because the conditions share their seeds. In all 10 blocks of 1600 the drop shows for n51, for n117 and
  for both. Without the pair 78.2% of the poems come out identical, so most of the noise cancels.
- With different seeds in every condition, the predicted drop would have shown up only 0.42 of the time.
- D21's starting value of 0.46 came from 240 poems. It is 0.4075 here and 0.4082 in D26's 20000 poems.

**Is it a 聽見 circuit?** Not really.
- They are 見 neurons. After all other characters 見 loses about as much of its value (-11.5%) as after 聽
  (-12.3%). 聽 is just where 74.6% of her 見 are. 夢見 ("see in a dream") is hit harder: she writes it 135
  times instead of 211 (added).
- They are not the strongest. With each of her 256 neurons silenced alone, L1 n64 comes first (+0.0523), then
  L0 n25 (+0.0445), n117 (+0.0311) and n51 (+0.0192).
- On 4800 fresh seeds (added), n64 alone costs as much as the pair: 0.0808 [0.0677, 0.0940] against 0.0755
  [0.0602, 0.0905]. All three cost 0.1537, again the plain sum (excess -1.6% [-10.3, +9.2]), and 聽見 keeps
  63.1% of its share.
- Her neurons pull two ways after 聽 (added): 聽見, or 聽你 and 聽我 ("listen to you", "to me"). n64 multiplies
  her odds of 見 by 1.19, of 你 by 0.78 and of 我 by 0.74. n106 does the reverse, with 0.94, 1.12 and 1.13.
- Much of the habit needs no neuron at all (added). Silence all 256 and her odds of 見 after 聽 are still
  0.2250, against 0.4076 with everything in place. It starts in 聽 itself: with the heads and the pointer gone
  too, 聽's own vector gives 見 0.6005 of the odds, the average character's vector 0.0028. (Her last step
  rescales whatever is left, so this shows where the vector points, not how much it weighs.) That is mostly
  learned: the trained part alone gives 0.6952, the part from the descriptor table 0.2051.

**Smaller checks**
- What 見 loses goes to 你 19%, 。 15%, 到 10%, 得 9%, 過 8%.
- 94.7% of the effect runs through her vocabulary scores, hardly any through the copy pointer.
- Without n117 alone, 聽得見 ("can hear") rises by 26.4%. Without both it does not (+0.9%) (added).
- Little else moves without the pair: 聽 +1.6%, `~` -0.0%, distinct bigrams +0.1%.

Checks: the writer matches stock generate() on 40 seeds in all five versions, and the reader matches stock
forward() (largest difference 2.6e-15). D21's 0.46, 0.018 and 0.030 come back on its own poems. crosscheck.py
recounts the main numbers with separate code and agrees. Weights unchanged. The random pushes, the ranking
and the work on 聽's vector rest on 400 of the poems, the look at other characters on the first 2000. One
prompt, one temperature, her own poems only.

## What it means
D21 measured these neurons at single steps, and the effect does reach whole poems. The single neurons silenced
in D16 and D18 had left no clear mark on her poems. The cheap measurement on identical text predicts the
effect well. Free writing makes it 1.35 times as large, because she echoes herself.

"Circuit" is too big a word, though. n51 and n117 do not work together. They are two votes for 見 among
several, and n64's vote counts for as much as both. More than half of 聽見 would be there without any neuron:
聽's own vector already points to 見, and the neurons adjust that.

For the lane:
- Give every condition the same seeds.
- Use many random pushes as the control. One pair of real neurons can be an unlucky draw.
- The pair is no switch for option B. Even without all three neurons, 0.2625 of her 聽 still get their 見.

## Open questions
- Is there a real two-step circuit one layer down? L0 n25 comes before n64, n117 and n51, so they could be passing
  on what it says. Test: silence n25 while holding the other three at their normal values.
- What decides between 聽見 and 聽你 at a given 聽? Not this pair. n51 and n117 are on at 99.3% and 99.8% of them, and
  only a little stronger where 見 follows (0.426 against 0.401, and 0.768 against 0.686).
