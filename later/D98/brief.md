---
tags: [daughter-eim1, brief, runner-astra]
---
# D98 — The question word and the question mark travel separately

## Verified

**PARTIALLY SUPPORTED, 1/4.** A question-shaped line often leads to another, even when the words have to differ. On fixed addressed question prefixes, changing 。 to ？ raised the rate of another ？ by +11.401 percentage points, but the rate of another 嗎/呢/誰 ending by only +1.147 points. That compares rates, not how often paired lines changed only in punctuation. Keeping rather than deleting 嗎 had a much larger effect on the 嗎/呢/誰 rate.

**What followed in her own poems.** The D53 stock archive holds 290000 poems from a bare `~`, 80 draws at temperature 0.85. A question here is a complete line whose last non-space word character is 嗎, 呢 or 誰, whatever its punctuation. This uses final 誰 rather than D42’s initial 誰. Lines end at 。 ， ？ ！, a newline or `~`; strip spaces, skip empty spans and allow the next line across `~`. Statements exclude a closing ？ and any 嗎呢誰何怎麼哪. These labels describe form, not intent.

Of 132707 questions, 124120 had another complete line and 123744 (99.697% of those) had matches. The comparison weights 2162124 statements to the questions’ mix of length and distinct-content bins, 你/妳 and 我 presence, stanza opening, poem third, earlier ？ and boundary class (。？！ together). Each retained cell needed at least 10 statements. Intervals are pointwise 95%, clustered by poem here and paired by poem below.

| Final character | Actually closed by ？ | Next line a different question | After matched statements | Most common raw next line |
|---|---:|---:|---:|---|
| 嗎 | 73.583% | 16.351% | 3.486% | 愛你。 (3220) |
| 呢 | 27.878% | 10.477% | 3.223% | 愛你。 (466) |
| 誰 | 27.777% | 8.204% | 2.555% | 愛你。 (322) |

- **A passed.** Another question followed 18.191% vs 3.373%. Counting an identical word string as a miss, not dropping it from the denominator: 14.972% vs 3.373%, or 4.438×. The different-question rate minus twice the control rate was +8.225 points [+7.969, +8.482]. Restricting to the same stem before 嗎？ and before 。 and matching just on that stem: 17.062% vs 3.424%. Different can mean a small edit: 我愛你嗎？我也愛你嗎？ (first such 嗎 example, seed 53000015).
- The reply proxy went the other way. A non-identical statement closed by 。 that reused a content character followed 15.349% vs 18.865%. Content excludes the registered set 嗎呢吧啊呀啦嘛麼誰的了也我吾你妳汝君她他們. Even excluding sources without content to reuse: 16.201% vs 19.912%.
- **B failed.** D42’s handoff hint recurs, but is not specific to addressed lines. After 你/妳 without 我, the next line contains 我 at 48.923% vs 42.748%, a gain of +6.175 points [+5.543, +6.806]. That clears the 3-point bar, but with none of those pronouns the gain is +8.035. Addressed minus neither: -1.860 [-2.698, -1.023]. After addressed questions, a reply-proxy line also containing 我 was slightly less likely than after matched statements, 7.795% vs 8.303%.

**Change only the mark.** The intervention used 4096 distinct poems at their first 你/妳-without-我 question directly closed by ？. Each prefix kept its words and received ？ or 。 with the same random draws for 16 more characters. Score the first complete nonempty line. An incomplete continuation counts as a miss; completion was 99.829% vs 99.854%.

| Next line | After ？ | After 。 | Difference in points |
|---|---:|---:|---:|
| Ends in 嗎/呢/誰 | 15.649% | 14.502% | +1.147 [+0.515, +1.780] |
| Closed by ？ | 18.042% | 6.641% | +11.401 [+10.360, +12.443] |
| Contains 我 | 52.197% | 50.000% | +2.197 [+1.484, +2.910] |
| Reply proxy | 14.648% | 15.332% | -0.684 [-1.249, -0.118] |

**C failed.** The positive change in lexical questions falls short of the 3-point bar, even at the upper interval limit. Using ！ instead of ？ gives a similar lexical rate (15.869%) but only 6.250% close with ？. Reverse check: putting ？ on 2048 addressed statements instead of 。 lifts lexical questions by +0.781 points but question marks by +8.350. With the pointer disabled throughout continuation on the original question prefixes, the lifts are +0.952 and +1.367 respectively.

On the 3853 嗎 cases, with ？ fixed, keeping rather than removing 嗎 takes next-line lexical questions from 5.866% to 15.910%, +10.044 points [+8.999, +11.089]. With 。 fixed it adds +9.421 points. Deletion changes length and sometimes grammar; this is not a pure intervention on meaning.

**Which components notice?** The descriptor difference between ？ and 。 is exactly 0.0. The patches below replace a component’s output in one run with its counterpart from the other, recompute downstream, then repeat in the opposite direction. Movement is mean total variation (TV) from each run’s own starting distribution; attenuation measures how much closer the patched distribution comes to the untouched donor, relative to the clean gap. The effects overlap.

- Swapping the trained input representation closes 99.78% of the immediate gap to the donor. Changing only the character returned when copying that slot moves the distribution by just 0.00013 TV at that step.
- **D failed.** Mean next-token TV was 0.06188 [0.06110, 0.06266], clearing 0.05. But the last feed-forward block M1 moved 0.02758, ahead of pointer scores at 0.02611 (pointer minus M1: -0.00147 [-0.00228, -0.00067]). The pointer did more to bring the outputs closer: 24.83% attenuation vs 7.40% for M1. The registered test ranked movement, not attenuation.
- Among heads, L0H1 showed the largest movement (0.02162) and was the only head moving more for ？ vs 。 than for ！ vs 。 (0.00426 for that control). But its swap slightly widened the gap to the donor, attenuation -3.03%. This comparison does not identify a dedicated question detector. The ！ control moves the whole distribution more (TV 0.13943).
- Force the same newline after either mark and TV drops to 0.01835. Swapping head outputs jointly at both positions removes 99.02% of that remaining gap. L0H0 and L1H0 individually remove 43.04% and 32.00%. The small effect past the break travels mainly through attention.

**Exploratory: what gets copied later?** The immediate copy-label effect is tiny, but that changes by the end of the next line. The network read ？ while the pointer returned 。 whenever it copied that particular slot, or vice versa, throughout the continuation. Reading ？ but returning 。 gave 6.641% next lines closed by ？; reading 。 but returning ？ gave 17.236%. Averaging the contrasts in both orders, the copy label accounts for +10.999 points [+10.083, +11.914] of the +11.401. Changing what she read at fixed copy label accounts for +0.403 [-0.068, +0.873]. For the much smaller lexical effect, the estimates reverse order: +0.134 points from the copy label and +1.013 from reading the sign.

Under these paired draws, 338 of the 467 net extra question marks came after exactly the same generated text up to the boundary. Lowest seed with that flip (53000075): after 你還記得嗎？ she wrote 我還在嗎？; after 你還記得嗎。 she wrote 我還在嗎。 This count depends on coupling the draws; the crossed intervention does not require selecting identical text.

Checks: stock generation replayed 10 of 10 archive seeds. The original cached reader matched stock to a maximum probability error of 1.2212453270876722e-15. A separate parser and stock full-page replay passed (`crosscheck.txt`). Original weights unchanged. The original D98 run contains `analyze.py`, `natural.py`, `circuit.py`, and the post hoc `extra.py` and `EXPLORATORY.md`. No change to the registered tests.

## What it means

The model often follows a question with a variation on a question. The extra 我 is not good evidence for a change of speaker. Nor does a shared word certify a meaningful reply. The mark and the particle affect different rates most strongly: ？ encourages another ？, largely through copying its slot in the exploratory test. Keeping 嗎 instead of deleting it makes another question-word ending more likely. Neither cue fixes the wording of a reply.

## Open questions

Does 嗎 work because the pointer can copy that particle, or because its presence changes which words the model expects? Does the pattern survive a length-preserving substitution with a non-question particle? The causal sample is mostly 嗎 and addressed to 你/妳; it is not a balanced comparison of all endings.

## Verification

- **Narrowed the lead to changes in rates.** The original “mostly changes the next line’s punctuation” can be read as describing typical paired edits. In a verifier-only, post hoc count, among 4087 pairs with both lines complete, 754 differed in the space-stripped words and 630 in the closing symbol. Of 1104 that differed in either, only 350 differed just in the closing symbol. These counts depend on the shared draws. They do not contradict the large *net* shift in ？ or the narrower count of extra question marks above. Source: `20261225-burn-D98-v/output.txt`, scope check.
- **Clarified the estimands.** Identical repeats are misses for A, not exclusions. The lexical outcome is membership in 嗎/呢/誰 at the end of the line, not the identity of an entire word. Specified the reply stop list, the addressed reverse-control population and the distinct requirements of B.
- **Qualified the mechanism.** Attenuation compares the patched arm to an unpatched donor, not two simultaneously swapped arms. A head’s movement and negative attenuation do not by themselves rule in or rule out a dedicated detector.
- **No numerical or test verdict change.** Independent reconstruction from the D53 archive and weights reproduced the matching, clustered intervals, all stored continuations, bidirectional patches and exploratory copy-label split. Only A passed. Original analysis and verifier receipts are kept separately.
