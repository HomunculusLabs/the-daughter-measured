---
tags: [daughter-eim1, brief, runner-astra]
---
# D98 — The question word and the question mark travel separately

## Verified

**PARTIALLY SUPPORTED, 1/4.** Another question follows more often than after a matched statement, even after excluding exact repeats. Changing just 。 to ？ mostly changes the next line’s punctuation. Keeping or dropping 嗎 makes a much larger difference to its final word.

**What followed in her own poems.** I used the D53 stock archive: 290000 poems, bare `~`, 80 draws at temperature 0.85. A question here means a complete line whose last word character is 嗎, 呢 or 誰, whatever its punctuation. That is final 誰, not the initial 誰 of D42. Lines end at 。 ， ？ ！, a newline or `~`; skip spaces and empty spans, allow the next line across `~`. Statements exclude ？ and 嗎呢誰何怎麼哪. These labels describe form, not intent.

Of 132707 questions, 124120 had another complete line and 123744 (99.697% of those) had matches. I weighted 2162124 statements to the same mix of length and distinct-content bins, 你/妳 and 我 presence, stanza opening, poem third, earlier ？ and boundary class (。？！ together). Each cell needed at least 10 controls. Intervals are pointwise 95%, clustered by poem here and paired by poem below.

| Final word | Actually closed by ？ | Next line a different question | Matched statements | Most common raw next line |
|---|---:|---:|---:|---|
| 嗎 | 73.583% | 16.351% | 3.486% | 愛你。 (3220) |
| 呢 | 27.878% | 10.477% | 3.223% | 愛你。 (466) |
| 誰 | 27.777% | 8.204% | 2.555% | 愛你。 (322) |

- **A passed.** Another question followed 18.191% vs 3.373%. Requiring different words: 14.972% vs 3.373%, or 4.438×, comfortably above twice the matched rate. Even matching just the exact stem before 嗎？ against that stem before 。 in other contexts: 17.062% vs 3.424%. Different can mean only a small edit: 我愛你嗎？我也愛你嗎？ (first such 嗎 example, seed 53000015).
- A reply proxy went the other way. A non-identical statement closed by 。 that reused a content character (excluding particles and pronouns) followed 15.349% vs 18.865%. Even excluding sources without content to reuse: 16.201% vs 19.912%.
- **B failed.** The D42 handoff hint replicates but is not specific. After 你/妳 without 我, the next line contains 我 at 48.923% vs 42.748%, +6.175 percentage points. With none of those pronouns the gain is +8.035 points. Difference: -1.860 [-2.698, -1.023]. For the addressed group, a period statement with both 我 and shared content was slightly less likely, 7.795% vs 8.303%.

**Change only the mark.** I sampled 4096 distinct poems at their first 你/妳-without-我 question directly closed by ？. Each prefix kept its words and received ？ or 。 with the same random draws for 16 more characters. An incomplete next line counts as a miss; completion was 99.829% vs 99.854%.

| Next line | After ？ | After 。 | Difference in points |
|---|---:|---:|---:|
| Ends in 嗎/呢/誰 | 15.649% | 14.502% | +1.147 [+0.515, +1.780] |
| Closed by ？ | 18.042% | 6.641% | +11.401 [+10.360, +12.443] |
| Contains 我 | 52.197% | 50.000% | +2.197 [+1.484, +2.910] |
| Reply proxy | 14.648% | 15.332% | -0.684 [-1.249, -0.118] |

**C failed.** The positive change in lexical questions falls short of the 3-point bar. Using ！ instead of ？ gives a similar lexical rate (15.869%) but only 6.250% close with ？. Reverse check: putting ？ on 2048 statements lifts lexical questions by +0.781 points but question marks by +8.350. With the pointer disabled throughout continuation on the original question prefixes, the lifts are +0.952 and +1.367 respectively.

The strongest word contrast comes from the 3853 嗎 cases. With ？ fixed, keeping rather than removing 嗎 takes next-line lexical questions from 5.866% to 15.910%, +10.044 points [+8.999, +11.089]. With 。 fixed it adds +9.421 points. Deletion changes length and sometimes grammar; this is not a pure intervention on meaning.

**Which components notice?** The descriptor difference between ？ and 。 is exactly 0.0. Swapping their trained input representations removes 99.78% of the immediate distinction; changing only the character returned when copying that slot moves the distribution by just 0.00013 total variation (TV) at that step.

- **D failed.** Mean next-token TV was 0.06188 [0.06110, 0.06266], clearing 0.05. I swapped each component’s output between the clean runs in both directions, recomputed downstream, and ranked the mean TV moved from its own starting distribution. The last feed-forward block M1 moved 0.02758, ahead of pointer scores at 0.02611 (pointer minus M1: -0.00147 [-0.00228, -0.00067]). The pointer did more to bring the two outputs *closer*: 24.83% attenuation vs 7.40% for M1. Movement is not explanation; these effects overlap.
- Among heads, L0H1 showed the largest movement (0.02162) and was the only head moving more for ？ vs 。 than ！ vs 。 (0.00426 for that control). But its swap slightly widened the clean gap, attenuation -3.03%. Not a dedicated question detector. The ！ control moves the whole distribution more (TV 0.13943).
- Force the same newline after either mark and TV drops to 0.01835. Swapping head outputs jointly at both positions removes 99.02% of that remaining gap. L0H0 and L1H0 individually remove 43.04% and 32.00%. The sign has a small effect past the break, carried mainly by attention.

**Exploratory: what gets copied later?** The immediate copy-label effect is tiny, but that changes by the end of the next line. I let the network read ？ while making the pointer return 。 whenever it copied that particular slot, or vice versa, throughout the continuation. Reading ？ but returning 。 gave 6.641% next lines closed by ？; reading 。 but returning ？ gave 17.236%. Averaging the contrasts in both orders, the copy label accounts for +10.999 points [+10.083, +11.914] of the +11.401. Changing what she read at fixed copy label accounts for +0.403 [-0.068, +0.873]. For the much smaller lexical effect, the roles reverse: +0.134 points from the copy label and +1.013 from reading the sign.

Under these paired draws, 338 of the 467 net extra question marks came after exactly the same generated text up to the boundary. Lowest seed with that flip (53000075): after 你還記得嗎？ she wrote 我還在嗎？; after 你還記得嗎。 she wrote 我還在嗎。 This count depends on coupling the random draws; the intervention above does not require selecting identical text.

Checks: stock generation replayed 10 of 10 archive seeds. The cached reader matched stock to a maximum probability error of 1.2212453270876722e-15. A separate parser and stock full-page replay passed (crosscheck.txt). Original weights unchanged. Run `analyze.py` with the campaign dpy wrapper; `natural.py` and `circuit.py` are local dependencies. Run `extra.py` after it to append the exploratory analysis (EXPLORATORY.md). No deviations to the registered tests.

## What it means

The model often follows a question with a variation on a question. The extra 我 is not good evidence for a change of speaker. Nor does a shared word certify a meaningful reply. In these continuations, a question particle and a question mark offer separable cues: the particle strongly affects which ending comes next, while the mark strongly affects how the next line is punctuated.

## Open questions

Does 嗎 work because the pointer can copy that particle, or because its presence changes which words the model expects? Does the pattern survive a length-preserving substitution with a non-question particle? The causal sample is mostly 嗎 and addressed to 你/妳; it is not a balanced comparison of all endings.
