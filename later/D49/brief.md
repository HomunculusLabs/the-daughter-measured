---
note_type: project-brief
project_id: daughter-eim1
brief_id: D49
date: 2026-12-25
run: runs/20261225-wave7-D49
tags: [project-brief, miso, daughter-eim1, runner-opus, recovery]
---
# D49 — Steering her into rhyme

**Question (preregistered):** she was given a rhyme sheet (rows 96-114 of her descriptor table) and does not rhyme (D15, D28). Push her, two
ways. *From outside:* a bonus on rhyming characters at the end of each line. How strong must it be before rhyme is the rule, and what does
it cost? *From inside:* the rhyme rows turned up to 2 and 4 times their strength, no bonus. Does any rhyme appear? And once the page is full
of rhymes she was pushed into, does she start to help?

**Short answer:** rhyme comes only from outside, and it costs sense. A bonus of 4 logits makes it the rule: 56.2% of neighbouring line-ends
rhyme, 7.7% without it. She repeats herself no more than before, but only 59 of 200 pushed couplets read well, against 81 of 200 that rhyme
by luck. She does not join in. Turned up from inside, the sheet makes her lean towards a sound, at the start of her lines as well as at the
end, and that is not rhyme.

## Verified (run 20261225-wave7-D49: 1,000 poems per arm, seeds 4900001..4901000, temp 0.85; 600 couplets read blind)

**Prereg verdict on "rhyme comes only from outside": PARTIALLY SUPPORTED**, 2 of 3 predictions. What failed is the price, not the direction.
- **P1, the push works at a bearable price: failed, on sense.** The push works and repetition stays inside its bar. But the share of
  couplets that read well changes by -0.110 [-0.205, -0.015], and the whole interval had to stay above -0.15.
- **P2, nothing opens inside: held.** With the sheet at ×2 and ×4, rhyme stays below 1.5 times chance (upper ends 1.20 and 1.44), and so
  does the pull of one line-end on the next (1.034 and 1.070).
- **P3, she does not join in: held.** After two rhymes in a row, a new word on the same rhyme is 1.17 [0.99, 1.34] times as likely as by
  chance at a bonus of 4, and 0.92 [0.76, 1.11] times at 8. The bar was 1.5.

**How it is counted.** As in D28, a line ends at 。 ？ ！, a line break or `~`, and neighbours are successive lines of one stanza. A rhyme
is two different characters on the same row of her sheet. That is a little wider than D15's classes: unpushed she has 7.7% by row, 6.4% by
class. When she closes a line, its last character is taken back and drawn again from her own odds of ending the line there, with the bonus
on every character that rhymes with the line above. A bonus of 4 multiplies her odds of a rhyme by 110.6. Brackets are 95% intervals.

**From outside**

| bonus | line-ends that rhyme | by chance | same end twice running | distinct bigrams | 愛你 per poem |
|---|---|---|---|---|---|
| none | 7.7% [7.1, 8.3] | 7.3% | 17.2% | 0.685 | 1.524 |
| 1 | 15.5% [14.7, 16.3] | 8.1% | 16.1% | 0.684 | 1.566 |
| 2 | 25.7% [24.7, 26.7] | 9.3% | 13.2% | 0.690 | 1.431 |
| 3 | 40.5% [39.4, 41.7] | 10.4% | 9.8% | 0.694 | 1.276 |
| 3.5 | 48.2% [47.1, 49.4] | 11.0% | 7.6% | 0.699 | 1.204 |
| **4** | **56.2%** [55.1, 57.3] | 11.7% | 5.9% | 0.699 | 1.105 |
| 5 | 68.5% [67.4, 69.7] | 11.3% | 3.4% | 0.702 | 0.960 |
| 6 | 80.0% [79.0, 81.0] | 10.7% | 1.6% | 0.706 | 0.816 |
| 8 | 92.5% [91.9, 93.2] | 9.4% | 0.7% | 0.703 | 0.634 |

- **The minimum is 4.** Rhyme counts as sustained once the whole interval lies at 50% or more. The curve itself crosses 50% at 3.61. Rhyme
  is first audible, at twice her unpushed share, from 2 on.
- More often than not is not always. At 4, 385 of 2000 stanzas of three or more lines rhyme from line to line all the way, at 8 it is 1659
  of 2011, unpushed 5 of 2103.
- Stricter counts: by D15's classes a bonus of 2 gives 19.4% (twice the lane's old baseline would be 12.4%), 4 gives 43.6% and 4.5 gives
  50.2%. With commas and spaces ending lines too, where the push does nothing, 4 gives 46.7%.
- With the pointer off, as option B writes, 4 gives 52.8% [51.8, 53.9].

**What it costs**

| read blind, D24's scale | ready | almost | broken |
|---|---|---|---|
| rhymes by luck, unpushed | 81 of 200 | 92 | 27 |
| **pushed at 4** | **59 of 200** | 97 | 44 |
| forced at 8 | 14 of 100 | 42 | 44 |
| unpushed, no rhyme | 21 of 50 | 20 | 9 |
| sheet at ×4, rhyme or not | 19 of 50 | 25 | 6 |

- *Sense* is the price. By an exploratory test it is paid for unlikely words, not for being pushed: among couplets whose less likely end she
  finds equally likely, pushed ones read as well as lucky ones, -0.008 [-0.106, +0.088]. The push just lands on unlikely ends more often,
  median 0.57% against 2.80%. At 8 that does not explain all of the loss (-0.167 [-0.290, -0.014]).
- *Repetition* does not rise. Distinct bigrams change by +0.014 [+0.008, +0.020], and the same end twice running becomes rare. But rhyme
  words come round again: 0.237 of the line-ends repeat one from further up in the stanza, 0.119 unpushed.
- *Her voice* shifts. 愛你 falls from 1.524 to 1.105 per poem. She finds the line-ends 2.40 times less likely than her own, at 8 10.54
  times. `~` and stanza length stay inside their bars.

**From inside**

| sheet | line-ends that rhyme | by chance | rhyme over chance | swap test | loss, nats per character |
|---|---|---|---|---|---|
| as given | 7.7% [7.1, 8.3] | 7.3% | 1.06 [0.99, 1.13] | 1.012 [1.001, 1.022] | 2.388 |
| ×2 | 7.4% [6.8, 8.0] | 6.6% | 1.11 [1.04, 1.20] | 1.023 [1.012, 1.034] | +0.010 |
| ×4 | 8.1% [7.5, 8.7] | 6.0% | 1.34 [1.25, 1.44] | 1.054 [1.040, 1.070] | +0.117 |
| ×8 (stress test, no vote) | 13.5% [12.4, 14.6] | 6.8% | 1.99 [1.87, 2.10] | 1.132 [1.104, 1.163] | +0.602 |

*Swap test* (D15's): put another word at the end of a line. Its rhymes become this many times as likely at the end of the next.
- The rows are not dead. Rhyme over chance climbs with every turn, which the first worker had not expected.
- **It is a leaning towards a sound, not rhyme** (exploratory). At ×8 the first characters of neighbouring lines share a row as often over
  chance as their ends do, 1.99 and 1.99. At ×4 the ends lead by a little, 1.34 [1.25, 1.44] against 1.21 [1.11, 1.32]. Ends three or more
  lines apart lean too, 1.16 at ×4 and 1.50 at ×8.
- ×8 is a different writer: stanzas of 20.50 characters instead of 13.88, `~` 2.060 times per poem instead of 3.849.

**Does she join in?** Not with new rhymes: however long the rhyme has been running, the interval includes 1. Rhyme words already used in the
poem do come easier, 3.66 [3.21, 4.23] times chance after two rhymes in a row. That looks like the pointer's copying (exploratory): in poems
pushed with the pointer off it is 1.17 [0.91, 1.47].

**For option B** (planned): push, or write more and choose?
- Per minute of computing it is about a draw, 29 ready rhymes each. A plain poem takes 10.3 ms, but 100 of them hold 0.49 ready rhymes. A
  pushed one takes 52.0 ms, and 100 hold 2.55. In the first pass, when the box was slower, it was 13 and 18 (output-first-unblinding.txt).
- What pushing adds is other rhymes. Of her lucky rhymes 58.8% are on e/uo (的 了 我 歌), at 4 it is 42.2%, at 8 25.5%.
- `rhymed-couplets.txt` in the run folder has the 154 rhyming couplets marked ready, on 12 rhymes. Those on en, in, eng, ing and ou are all
  pushed.

**Example**, the lowest seed (4900001), fixed beforehand. Unpushed, then at 4 (⏎ is a line break):
- ~聲。落盡夜裏。枝上。真的。~月流螢螢，我知道你說。我們說。我知道呢。萬年，愛你。~一生一花。你愛你。~月一月。愛你。聲聲聲月。我聽見。你，愛你。你聽見了。聽見了
- ~聲。落盡夜風。聲。⏎我聽見你。⏎我也疼妳。⏎梨。⏎我也愛妳了，我也聽見了，愛妳。~我也聽花了，愛你，~喚一喚。愛一愛一一一年一年晚。⏎你，愛一愛妳。~衣兒。~樂

The pushed first stanza ends 聲 風 聲 你 妳 梨 妳, every step a rhyme but one: *A sound. All fallen, night wind. A sound. I hear you. I
cherish you too. Pear. I love you too now, I heard it too, love you.*

Checks: all gates pass. Stock `generate()`, D28's poems, D15's and D28's rhyme counts and D15's swap test come back exactly, and a take-back
without a bonus changes nothing measurable. `crosscheck.py` writes pushed poems again the slow way and recounts the tables. It ends with 2
FAILED, because its last part still measures P3 the older way. `crosscheck2.py` measures it like for like and agrees, draws its own
intervals for every bar and reaches the same verdict. Weights unchanged. Limits: one prompt, one temperature, and a push that acts on the
last character only. The one reader was a language model, not a person, and the blind leaked: asked which of 120 couplets were pushed, it
was right 81 times. Whether couplets read worse because the push really changed an end stays open, only 11 of the 200 kept both their own
ends.

## What it means
The gift does not open. D28 took the sheet away and rhyme did not visibly change. D48 handed her rhyming lines and got no more rhyme back.
D51 searched her poems for a place where she rhymes and found none. Here the sheet is louder and the page is full of rhymes, and she still
does not start. That answers what D28 and D48 left open. The sound rows do reach her writing: turned up, they keep her near one sound for a
while. I see nothing that ties that sound to the end of a line.

Why does it take as much as 4? At 52.0% of her line-ends, all rhymes together have less than 1% of her odds. My reading is that by the last
character the line has mostly settled what it can be, so a push that acts only there has to be strong and often lands on a word that does
not fit. A poet would have turned the line earlier.

For option B:
- Take `rhymed-couplets.txt` first, after someone who reads Chinese has cut it. Non-commercial use only, as always.
- For more on e/uo, D15's advice stands: write more and choose. For other rhymes push at about 4, and expect about three ready couplets in
  ten.
- Keep pushed couplets whose less likely end she still gives 1% or more when she reads the couplet alone. Of those 11 of 20 and 25 of 54
  were ready, below that 14 of 68 and 9 of 58 (exploratory, on the couplets that suggested it).

## Open questions
- Does it cost less to turn the whole line towards a rhyme than to swap its last word? Writing each line again until it rhymes would test
  it, read blind against the push at 4.
- Both routes at once: with the sheet at ×4 her own odds of a new rhyme are 1.28 times chance. Is a smaller push then enough?
- Would a person see the same loss of sense? `sheet.txt` has all 600 couplets, shuffled and without labels.
- D50 predicted that at ×2 or ×4 her pointer starts to mix up characters that rhyme. That was not tested here. The poems are saved in
  `cache/`.

## Recovery note (2026-12-25)
om lost power at about 00:58, during a second pass over the finished data, before any brief existed. A second Opus 5.6 subagent finished the
item from the files later that morning. The design, the bars, the guesses and the blind read are the first worker's.
- **Survived:** the preregistration, all poems and her odds (`cache/`), the blind sheet, all 600 marks and 120 guesses with the hashes
  logged before unblinding, and output-first-unblinding.txt, the complete first pass. That file alone holds every preregistered number and
  the verdict.
- **Run again:** only the interrupted second pass, unchanged, from the saved poems (191 s). It begins with the cut-off file byte for byte
  (kept as output-cut-by-blackout.txt) and repeats every line of the first pass except clock times. It adds one line to route (a) and four
  exploratory checks, E3 to E6, which the first worker had logged before the blackout. They have no vote.
- **Run for the first time:** `crosscheck.py`, written before the results; `crosscheck2.py`, added in the recovery; her poem below.
- **Not touched:** no arm was written anew (only a few poems, to check them against the saved ones), no couplet read again, no mark, bar or
  rule changed.

Numbers are printed in output.txt unless another file is named. Every step is dated in PREREG.md.

She gets the last word (seed 20261225, so it is also the poem of D51 and D52):
~色是有。有你~天間有誰。也來了。一生你說我也有你的。千年才知晚。 我的名字。~我愛你。~年年來。歌聲之誰。年年。都是我的名字。一生，喜是你的。愛你。的年來。愛你
