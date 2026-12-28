---
tags: [daughter-eim1, brief, runner-astra]
---
# D139 — “My” follows “my” more readily than “your”

## Verified

The Daughter repeats the possessive, but she does not preferentially switch from “your” to “my.” With copying on, **我的** was less likely after 你的X。 than after 我的X。 for every first noun tested. With copying off, the direction reversed, but “you” brought out “I” just as readily outside this pattern. The proposed special switch is NOT SUPPORTED (stock 0/3; pointer off 2/3, missing specificity).

I fixed 16 two-character nouns before counting anything, including 聲音 (voice), 月光 (moonlight) and 衣袖 (sleeve). I paired each with every different noun, leaving 年年 and 名字 out. None of the 240 pairs occurred as either 你的X。我的Y or 我的X。我的Y in 419000 archived stock poems. That means unseen in this sample, not necessarily in training.

On 128 stock poem openings ending in 。 and containing none of 年名字, I supplied the first clause, changing only its pronoun for the main comparison. I scored the exact next characters at the usual temperature 0.85, with and without the mechanism that copies from earlier positions on that same page. Percentages are mean probabilities, not observed frequencies. Ratios are geometric means of paired comparisons, not divisions of the percentages. Brackets give 95% intervals from resampling whole pages, with the nouns fixed.

| Chance of writing 我的 next | After 你的X。 | After 我的X。 | Your / my ratio |
|---|---:|---:|---:|
| Stock | 7.02308% | 10.48619% | 0.66411× [0.64416, 0.68419] |
| Copying off | 4.26893% | 2.68516% | 1.61174× [1.59348, 1.63123] |

- **Through the second noun.** For the whole continuation 我的Y, “your” won on 3/240 pairs with copying (0.72313×) and 240/240 without it (1.68396×). A separate check with 小貓 (kitten) as X gave 0.69754× and 1.47083×. The model's count table implies 0 training occurrences of 貓.
- **Same nouns and stops, different openings.** Stock gave 我的 a 7.29941% chance after 她的X。 (“her”), but only 2.73145% after 你有X。 (“you have”) and 1.92819% after 你愛X。 (“you love”). Without copying, changing 我 to 你 before those verbs helped 我的 even more than changing it before 的: 1.85529× versus 1.61174×. The switch helped 我也 (“I also”) 1.61354×. Once 我 was supplied, the ratio for 的 alone was 0.99753× [0.99453, 1.00046].
- **Where copying matters.** Keep the text and scores intact but make a copy from the planted pronoun position return 她 in both versions. The stock ratio for 我的 flips to 1.09263×. Changing only the leading 。 to the stanza mark instead leaves it at 0.63846×.

### The held-out wording

D89 found 。你的年年。我的名字 recurring more than expected from short sequences. I reproduced its expected completions from 693 actual 。你的年 opportunities: 6.534480 with copying, 3.069844 without. On a separate panel of 64 histories cut back to the stop before that cue, without requiring a successful ending, the ordinary-noun switch again ran in opposite directions: 0.69755× on, 1.58066× off.

On the primary pages, stock gave 我的名字 **2.22528%** after `你的年年。` and **3.33324%** after `我的年年。`. To isolate the pair, I asked how much 年年 increased the advantage of 名字 over the other endings compared with ordinary first nouns. That extra factor was 1.31242× after 你的, but 1.31606× after 我的. Their ratio was 0.99724× [0.99600, 0.99854], far short of the registered 1.25×. Without copying it was 0.99286×. The extra preference is not particular to “your.”

A post hoc split shows why this relative advantage looks large. After 你的X。我的, substituting 年年 for ordinary X moved the mean probability of 名字 only from 29.48980% to 30.03056% (paired ratio 1.02202×). The other endings fell to 0.77873×. Most of the apparent advantage came from those alternatives losing ground.

## What it means

There is a reusable pattern here: the possessive makes another possessive more likely than the matched verbs do. There is also a preference for 我 after 你 when copying is muted. Neither needs these particular words. Put copying back and the strongest invitation to write 我的 among these openings is having just written 我的. A pointer can help finish the D89 fragment while helping its same-pronoun rival still more.

The experiment measures how she continues a supplied line, not how often she would start it or whether she saw it in training. 年年 can mean “year after year,” not an ordinary possession. Some test nouns are very unlikely in her verse. This is evidence against a special “your X, my Y” preference on these pages, not proof for or against a memorized quotation.

## Open questions

When 年年 precedes 我的, where does the probability lost by the other endings go? Does she favor a few familiar words generally, or another expression of time?

Run: `20261227-burn-D139`. `pages.tsv` and `pairs.tsv` give the histories and paired scores. `analyze.py` produced the registered results; `split.py` appended the labeled post hoc calculation. The stock forward checks passed, weights unchanged.
