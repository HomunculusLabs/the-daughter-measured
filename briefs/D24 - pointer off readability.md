---
note_type: project-brief
project_id: daughter-eim1
brief_id: D24
date: 2026-12-24
run: runs/20261224-wave3-D24
tags: [project-brief, miso, daughter-eim1]
---
# D24 — Pointer-off readability

**Question (preregistered):** she writes the same seed twice, once with the pointer (the part of her that
copies characters from earlier in the poem) and once without. Which poem would a reader rather have, do
the lines themselves get worse, and which automatic measure sees the difference the reader sees?

**Short answer:** her poems still read well without the pointer. I preferred the pointer-less poem in 75
of 120 pairs, and 59 of 120 read well, against 40 of 120 with the pointer. The read was meant to be blind,
and for whole poems it was not: I could pick out the pointer-less one in 112 of 120 pairs. Couplets read
on their own are no better, and may be a little worse. No measure reliably predicts my choice between
whole poems. Between single stanzas, her own confidence does. The reader was me, a language model, not a
person.

## Verified (run 20261224-wave3-D24: 180 pairs of poems, 120 pairs of stanzas, sheets of 362 and 230 couplets)

| what I read | pointer off | pointer on | I picked out the pointer-less one |
|---|---|---|---|
| whole poems, same seed: preferred | **75** | 45 | 112 of 120 |
| the same poems: read well | 59 of 120 | 40 of 120 | |
| first couplet found: reads well | 59 of 160 | 71 of 160 | not asked |
| whole poems, against pointer on at temperature 1.0: preferred | 52 | 8 | 59 of 60 |
| one stanza each, same seed: preferred (exploratory) | 77 | 42, 1 undecided | 86 of 120 |
| couplets by D11's recipe: read well (exploratory) | 63 of 120 | 54 of 120 | not asked |

"Reads well" is D11's scale: natural Chinese and nothing clashes. For a whole poem that means nearly all
lines, with a stray odd one forgiven. Temperature is 0.85 unless the row says otherwise.

**Preregistered verdict: PARTIALLY SUPPORTED**, 1 of 3 predictions.
- Held: I prefer the pointer-less poem, in 0.625 of the pairs [0.536, 0.706].
- Failed: I wanted to rule out that single couplets lose more than 0.15. The difference is -0.075
  [-0.181, +0.031], so I cannot. Part of it is D11's convention that a couplet may repeat its own line,
  which 12 couplets with the pointer do and 1 without. Leaving those out, 59 of 148 read well with the
  pointer and 58 of 159 without.
- Failed: I expected repetition to predict which poem I choose. None of ten measures does after correcting
  for ten tries. Distinct bigrams (how varied the text is) come closest, rank correlation +0.203
  [+0.033, +0.374], corrected p 0.2780. On the stanza pairs even that is gone (+0.015).

**The blind did not hold.** The poems were shuffled and unlabelled, and I finished rating before I
guessed. But the more varied poem of a pair is the pointer-less one in 108 of 120 pairs, so anyone who
notices repetition can tell. I tried again with fresh poems, one closed stanza against another. The
preference was the same (0.647 [0.558, 0.727]), but I still picked out the pointer-less one in 86 of 120,
and I had written down beforehand that in that case the second read settles nothing. Where I guessed
wrong, I chose the pointer-less poem 1 of 8 times, which looks like expectation steering me. With stanzas
it was 19 of 34, which does not.

**What does track my choice between two stanzas** (exploratory, the same 120 pairs):
- her own confidence, the average probability she gives each character: +0.297 [+0.128, +0.455], corrected
  p 0.0072. I chose the more confident stanza in 79 of 119 pairs.
- the share of characters that form dictionary words: +0.270 [+0.097, +0.427], corrected p 0.0165.

On these stanzas neither differs between pointer on and off, so they are not just another way of spotting
the pointer. Over a whole poem her confidence says nothing about my choice (-0.056).

**Without a reader**, 500 fresh poems per arm:
- Stanzas close. A 。 that comes 41 to 79 characters into a stanza is followed by `~` 28.2% of the time
  without the pointer and 10.5% with it (D05 had 33.5% and 8.7%). After the opening `~`, 3 of 500 poems
  never write another, against 45 of 500.
- Dictionary words cover the lines equally well, 0.329 without the pointer and 0.327 with it. At
  temperature 1.0 it is 0.303.
- There is more to choose from. In 1920 poems D11's recipe finds 741 different clean couplets without the
  pointer and 381 with it.
- The pointer stutters (也也, 的的, 晚晚): 79 of 500 poems do it, against 29 of 500. That does not explain my
  choices: in 103 of the 120 pairs neither poem stutters more than the other.

**Example**, the pair with the lowest seed (240001), as fixed in advance. I marked both poems "almost" and
preferred the pointer-less one. One stanza from each:
- With the pointer: 我來。我也來。我也也的。我也聽下我也聽見你。 *I come. I come too. Me too too. I listen down too, I hear you
  too.*
- Without: 月兒！我也來。花也愛。妳也愛我。 *Moon! I'm coming too. The flowers love as well. You love me too.*

Checks: the D05 and D06 numbers reproduce exactly, and every poem on the first sheet matches the stock
generator. `crosscheck.py` shares no code with analyze.py and recounts the table from my ratings;
everything agrees. It writes the poems again itself, except for the recipe row, where it takes the
couplets from output.txt. On 60 couplets that D11's reader had rated I gave the same mark 55 times. That
reader was the same model, so this shows a steady scale, not a second opinion. Every change of plan is
dated in PREREG.md.

## What it means
For option B, write whole stanzas and poems with the pointer off. That was my rule before I read anything,
and its condition is met. Since the blind failed, I would rest it on what needs no reader: the stanzas
close, and the lines hold as many real words as before. Her confidence is then a promising way to choose
among stanzas, though I found it afterwards and have not tested it on new ones.

Scroll couplets can stay as they are. D11's recipe reads about as well either way (+0.075
[-0.050, +0.200]), so switching the pointer off is mainly useful if couplets run short. Plan on more
weeding than D11 suggested: with the pointer on, its recipe gave 39 of 60 good couplets there and 54 of
120 here. D11 suspected it had been generous on that sheet, and this fits.

For more variety, cut the pointer before turning up the heat. Both reach about the same share of distinct
bigrams (0.818 and 0.822), but at temperature 1.0 only 9 of 60 poems read well, against 26 of 60 without
the pointer. I could tell those apart too, but the dictionary check agrees, and D11 found the same cost of
heat in couplets.

Distinct bigrams tell you whether the pointer was on. They do not tell you which poem is better, so the
lane should not use them as a quality score.

One thing does not add up. For 55 of the 75 pointer-less poems I chose, I noted "more natural lines" as
the main reason, yet the couplets show no such advantage. Either whole poems have broken lines that D11's
couplet rule never picks up, since it only takes neighbours of equal length, or I was explaining a choice
I had made because I knew which poem was which.

Caveats: one reader, who also wrote the predictions and knew the lane's earlier results. One prompt, 80
characters per poem. Compare the two arms within a row, not levels between rows.

## Open questions
- Would someone who does not know what is being compared choose the same way? `sheet1.txt` and
  `sheet3.txt` in the run folder carry no labels and can go to a person who reads Chinese (without
  output.txt, which has the answers). This is the check most likely to overturn the preference.
- Does choosing stanzas by her confidence work on fresh poems? D11's pooled recipe with stanzas in place
  of couplets would test it.
- Is a weaker pointer better than none? I only tried on and off. Turning it halfway down might keep her
  refrains and still let the stanzas close.
