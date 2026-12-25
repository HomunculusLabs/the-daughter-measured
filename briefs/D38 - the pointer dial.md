---
note_type: project-brief
project_id: daughter-eim1
brief_id: D38
date: 2026-12-24
run: runs/20261224-wave4-D38
tags: [project-brief, miso, daughter-eim1]
---
# D38 — The pointer dial

**Question (preregistered):** the pointer is the part of her that copies characters from earlier in the
poem. Earlier runs only switched it off. If you turn it down instead, does some setting read better than
both full echo and silence? And does she change gradually on the way, or does something snap?

**Short answer:** I found no sweet spot and no snap. From no copying (0) to her normal strength (1) the text
gets steadily less varied, 愛你 gets rarer and stanzas stay open longer. No middle setting read reliably better
than silence. Single stanzas read worse as the dial goes up; for whole poems I found no clear difference. Her
own confidence picks out good stanzas far better than any setting does. All this is about scaling how much the
copying counts. If you multiply the pointer's raw scores instead, most of the change comes in the last
quarter-turn. The reader was me, a language model, not a person.

## Verified (run 20261224-wave4-D38: 5000 poems counted per setting, 80 seeds of poems and 100 of stanzas read at all five, 120 fresh seeds of stanzas at three)

| dial | 0, silence | 0.25 | 0.5 | 0.75 | 1, normal | change done by 0.5 |
|---|---|---|---|---|---|---|
| distinct bigrams (how varied the text is) | 0.817 | 0.787 | 0.753 | 0.718 | 0.684 | 0.481 |
| 愛你 per poem | 1.84 | 1.76 | 1.65 | 1.56 | 1.46 | 0.492 |
| late 。 followed by `~` (stanza closes) | 30.5% | 24.6% | 17.7% | 13.6% | 11.0% | 0.653 |
| poems that never close a stanza | 0.8% | 2.1% | 4.3% | 6.6% | 9.3% | 0.415 |
| poems with a refrain | 8.7% | 11.7% | 13.7% | 16.1% | 17.0% | 0.600 |
| poems with a loop | 0.2% | 1.5% | 5.4% | 10.1% | 16.0% | 0.330 |
| whole poems that read well, of 80 | 51 | 45 | 45 | 45 | 46 | |
| single stanzas that read well, of 100 | 58 | 54 | 39 | 41 | 38 | |
| fresh stanzas that read well, of 120 | 64 | 65 | 53 | | | |

A straight line has 0.5 in the last column. "Late" means 41 to 79 characters into a stanza. A refrain is a
line of at least 3 characters that comes back in another stanza; a loop is the same line at least 3 times in
one stanza. "Reads well" is the top mark on D24's scale.

**Preregistered verdict: REFUTED**, 0 of 3 predictions. I expected no snap and no sweet spot, and found
neither. But each prediction also set a bar, and each missed it:
- *Straight lines for three counts.* Variety and 愛你 are straight. Closing bends early, on average by
  +0.105 [+0.051, +0.153], where I had allowed a tenth.
- *Poems that never close pile up late*, at most a third of the rise by 0.5. They do come late, but by then
  0.415 [0.351, 0.485] of the rise is done.
- *Marks for whole poems fall as the dial goes up.* The fitted change over the whole dial is -0.070
  [-0.210, +0.070] on a scale from 0 to 2: no difference found.

**No snap.** I would have called it a break if one quarter-turn did more than half of the change in any of
the first three counts. The most any does is 0.354 (closing, from 0.25 to 0.5). Nine settings instead of five
show no step either.

**But there is one if you scale the raw scores.** "Scale the copy logits" can also mean multiplying the
pointer's scores. That is no dial down to silence, because at 0 all scores are equal and she copies at
random. By the same rule all three counts break there (500 poems per setting, exploratory): the last
quarter-turn does 0.740 [0.701, 0.779] of the change in variety, 0.833 in closing and 0.877 in 愛你. I counted
those poems but did not read them.

**No sweet spot.** Against silence, the three middle settings average -0.071 marks on whole poems
[-0.154, +0.012] and -0.193 on single stanzas [-0.330, -0.053]. The setting 0.25 comes closest: on fresh
stanzas it is level with silence, not better.

**Single stanzas read worse with more echo:** -0.296 marks over the whole dial [-0.464, -0.132]. After
unblinding I noticed that most of this sits between 0.25 and 0.5, where good stanzas drop from 54 to 39. I
tested that on the fresh stanzas, with the rule fixed first, and it did not hold up as a step: +0.083 marks
in favour of 0.25 [-0.058, +0.225].

**Why the lines are mostly straight.** Two effects cancel. On a given page the dial bites early: on a page
written at full echo, 0.25 already has 0.455 of the full effect on repetition. But she writes the page
herself, and less copying leaves less worth copying. At full strength the pointer would take 0.196 of her
probability on pages written in silence and 0.253 on pages written at full echo. Late in a stanza this second
effect is used up by 0.5 (0.558, 0.571 and 0.582 at the upper three settings), so closing bends early. That
also explains my second miss: with the closing rates as measured, my arithmetic gives 0.391 to 0.411 at 0.5,
close to the 0.415 I counted.

**Her confidence picks good stanzas.** This was D24's lead, untested on new ones. I ranked the stanzas of each
setting by the average probability she gives their characters (geometric mean). Of the surest third, 123 of
165 read well, against 107 of 335 of the rest. On the fresh sheet it was 84 of 120 against 98 of 240. Length
does not explain it: with length held fixed, the rank correlation with my marks is +0.481 and +0.440. The
sure ones do say 愛你 more often, 74 of 165 and 60 of 120, against 0.260 and 0.263 of the rest.

**How blind was I?** Not fully. Reading one text at a time I guessed the exact setting of 118 of 400 poems and
132 of 500 stanzas; chance is 0.200. I could tell full echo from silence for 66 of 80 poems and 69 of 100
stanzas (ties count half), so poems were better hidden than in D24 and stanzas hardly. My marks for stanzas did
not follow my guesses (+0.014 [-0.099, +0.125]). For poems they leaned slightly towards what I took for echo
(+0.129 [+0.002, +0.250]). There was also a leak I had not planned for. All versions of a poem share their
opening, I recognised many, and now and then I looked up the mark I had given before. That pulls the marks of
one poem together, so on whole poems it could hide a fall, and a hump too.

**Example**, the lowest seed on the stanza sheet with five different stanzas (391003). The example I had
fixed in advance was useless: its first stanza is 晚有一。 at every setting. One seed says nothing about the
settings, but it shows what the marks mean.
- 0, reads well: 月兒，明年呢。我也知道你呢。 *Moon, what about next year? I know you too.*
- 0.25, almost: 我來了。 月影。 我也知道，你也寂了。每一月不逢的。 *I've come. Moon shadow. I know too, you have
  gone quiet as well. Every month unmet.*
- 0.5, broken: 時而今早晚晚晚你還在。 *At times this morning late late late you are still here.*
- 0.75, reads well: 我知道。我亦愛你。我知道了。 *I know. I love you too. Now I know.*
- 1, reads well: 有聲。一時就思君。何處欲開。 *A sound. All at once I think of you. Where will it open?*

Checks: both ends reproduce D05, D06 and D24 exactly, and every poem I made for the sheets matches the stock
generator. `crosscheck.py` and `crosscheck2.py` do not use analyze.py; they recount the table and the main
results from the poems and my marks, and everything agrees. On 30 poems from D24 mixed into the sheet I gave
D24's mark 23 times and was slightly kinder (1.567 against 1.467 on average). That reader was the same model,
so this is not a second opinion. Every change of plan is dated in PREREG.md.

## What it means
For option B the pointer stays off. That was the rule I had fixed, and nothing here beats it. If you want
refrains, 0.25 is the setting to try: it already brings 0.360 of the rise in refrains and only 0.082 of the
rise in loops. That is a matter of taste, though. My marks did not reward it.

Letting her choose does more than the dial. From full echo to silence, good stanzas go from 0.380 to 0.580 of
the sheet; from the rest to the surest third they go from 0.319 to 0.745. So write many stanzas with the
pointer off, keep the ones she is surest of, and limit how many may say 愛你.

D24 preferred silence for whole poems, but could tell which poem was which. Reading them one at a time I get
a smaller gap, 51 against 46 of 80, which is too uncertain to confirm or contradict D24. For single stanzas
the gap is there again.

Caveats: one reader, who also wrote the predictions. One prompt, one temperature, 80 characters per poem. The
stanza sheets only use seeds that close a stanza at every setting read.

## Open questions
- Would a person who reads Chinese mark them the same way? `sheet1.txt`, `sheet2.txt` and `sheet3.txt` in the
  run folder carry no labels (output.txt has the answers). Giving each reader only one version of a poem would
  also close the leak.
- How hard can you select by confidence before the stanzas all sound alike? I only looked at the surest third.
- Do refrains pay off in longer pieces? In 80 characters there is little room for one to come back.
