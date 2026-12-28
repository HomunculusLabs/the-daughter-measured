---
tags: [daughter-eim1, brief, runner-astra]
brief_id: D121
run: 20261227-burn-D121
---
# D121 — Leaving 愛你。 open does make her say it again

## Verified

Yes, a little. When the Daughter writes 愛你。 (“love you.”), she can start a new stanza with `~` or keep going. Making the break less likely, without changing what she picks instead, produced **3.01 extra 愛你 per 100 such first endings** over the next 32 draws. That feedback is real, but explains **15.83%** of the effect of changing the text she later reads, below the registered 25% bar. A majority originating before the first 愛你 remains unresolved. **3/4 predictions supported.**

### The same poem up to the period

Of 4096 unmodified poems from the D53 stock archive, 2435 contained `愛你。`. I took the first such period in each. In 253 cases the poem had already said 愛你 without that period. I resampled the next character with the attention head L1H0 intact or silenced at that period alone. From then on the model read the new text normally, with no silenced state left in its memory. Both paths had exactly 32 new draws, including that first choice; I counted pairs wholly inside them.

| Next draw at that period | Chance of `~` | Further 愛你, mean | Chance of any further 愛你 |
|---|---:|---:|---:|
| Intact | 56.43% | 0.8734 | 53.42% |
| Change only the chance of `~` | 45.12% | 0.9036 | 54.70% |
| Silence the head for the whole draw | 45.12% | 0.8990 | 54.46% |

The middle row uses the head-off break probability but, if there is no break, exactly the intact distribution over all other characters. Its increase was **+0.0301 [+0.0240, +0.0362]** pairs per site; **+0.0224** was already present within 8 draws. Changing the other choices too offset part of it (-0.0046), giving **+0.0255 [+0.0192, +0.0318]** overall. Matching the nonbreak choices to the silenced model instead still gave +0.0278 for the break change.

Actually requiring a nonbreak every time instead of requiring `~` gave 1.0204 versus 0.7643 further pairs. That is a larger intervention than silencing the head. I sampled both alternatives on each page and weighted them by that page's probabilities, not by the average drop. I also separated the shared and differing parts of the nonbreak distributions, with 2 repetitions and matched randomness for the continuations. Direct paired sampling without that weighting gave a noisier total, 0.035934 [0.019338, 0.052530].

Every site had a different stock poem as a control, with another `。` at exactly the same position and distance from the last `~`. There, silencing **raised** the break probability from 21.06% to 21.74%. Changing only that probability gave -0.0012 [-0.0031, +0.0006] pairs, versus +0.0049 for the whole draw. The clocks match, not the words: this does not isolate the meaning of 愛你.

### How much of the whole-poem increase?

A separate 4096 matched seeds started from `~`, with 80 draws at temperature 0.85 and copying enabled. Each switch followed the poem's own text. Here a silenced step also left its normal downstream consequences in the copy mechanism. The break column counts actual breaks over all qualifying periods with a draw left.

| When L1H0 was silent | 愛你 per poem | Poems with 愛你 | Break after 愛你。 |
|---|---:|---:|---:|
| Never | 1.4468 | 67.38% | 53.81% |
| Only at 愛你。 | 1.4775 | 67.38% | 43.37% |
| At every other step | 1.6160 | 69.58% | 53.29% |
| Always | 1.6501 | 69.58% | 41.88% |

Of the observed +0.2034 pairs per poem, +0.1814 were repeats beyond the first. For the mechanism test I used **expected** counts, as in D74. At every possible start I scored the chance of 愛 times the chance of 你 after appending a hypothetical 愛. I changed the text being scored, the model choosing 愛 and the model completing 你 in every order and averaged their contributions. This reproduced D74's original page term of 0.14806 on its archived pages. On the fresh sample, the expected increase was +0.1832: **+0.1392 [+0.0995, +0.1788] from different prefixes** (the page term), 0.019936 from choosing 愛 and 0.024136 from completing 你.

I then held that scoring rule fixed and changed how the pages were written. I averaged the effect of silencing at 愛你。 with the other steps intact and with them silenced. Within those sites I switched the break probability separately from the other choices and the state saved for future copying, averaging both orders.

- All effects at 愛你。 together: +0.0267, or 19.17% [11.87, 26.47] of the page term. All other steps: +0.1125.
- **The break decision alone:** +0.0220 [+0.0156, +0.0285], or **15.83% [9.83, 21.82]** of the page term. Its difference from a quarter of that term was -0.0128 [-0.0238, -0.0017]. The below-quarter result is for this decision, not everything the head does at the period.

### When did the relevant change start?

In 3141/3481 matched intact versus fully silenced pairs with 愛你 on either page, the texts first differed **before** the earlier phrase even began. That tells us when the draws diverged under the shared random stream, not which changes caused the extra phrases.

So I also silenced the head only until the first 愛你 was complete, or only from that point forward. The decision writing the first 你 belongs to the earlier part. Averaging both switch orders assigned **37.94% [21.82, 54.06]** of the page term to earlier interventions and **62.06% [45.94, 78.18]** to later ones. The earlier estimate minus half the page term was -0.0168 [-0.0361, +0.0025]. Neither side has an established majority.

Post hoc, the later steps *other than* 愛你。 matter too. Adding just those cuts to the period-only policy raised the page score by +0.0520; adding them to the early-only policy raised it by +0.0674. These are different backgrounds, not effects to add.

Intervals are paired 98.75% normal intervals across poems, keeping continuations together; shares use the delta method. The four registered decisions use differences, not ratio intervals. Other comparisons are descriptive. The cached writer matched full-prefix checks, forced 愛 matched natural reads, the D74 decomposition reproduced 6/6, and the weight and preregistration hashes stayed unchanged. `output.txt` contains the measurements; `NOTES.md` maps the replay and the extra contrasts.

## What it means

Silencing the head only at `愛你。` nearly reproduces the fall in stanza breaks there, but leaves most of the rise in 愛你 missing. Conversely, silencing it everywhere **except** those periods produces most of the extra pairs while the break rate there stays near stock. An early change can matter later, and plenty of later decisions are not stanza endings. The first difference between poems, the intervention that mattered and the place where the next pair appeared are different things.

## Open questions

Does a break suppress a quick return simply by using a draw and changing the next opener, or does `~` still suppress 愛你 if the next words and the number of opportunities are held equal? The fixed window here includes the break itself. It measures the consequence of that choice, not which of those routes carried it.
