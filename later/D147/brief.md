---
tags: [daughter-eim1, brief, runner-astra]
---
# D147 — After 一次, a full stop or a year?

## Verified

SUPPORTED, 3/3. After 一次 (“once”), the model’s first choice is a full stop. Give 貓 (“cat”) the dictionary card for 次 and put it in the same place: now the first choice is 年 (“year”). Add 次’s own learned input vector, leaving 貓’s vector in place, and the full stop comes back. This worked well beyond 一次, even with copying turned off.

That opening is a fixed probe: after `~一次`, 。 leads at 30.92%; after `~一貓` with the transplanted card, 年 leads at 35.06%; with the addition, 。 leads at 35.60%. These are sampler probabilities, not examples selected from poems.

### Where the model actually wrote 次

I generated 11264 fresh stock poems from `~`, 80 draws each at temperature 0.85. I reserved 1024 for calibration and matched probes. The other 10240 gave 243 first uses of 次 with no prior 貓 and a following character. On each unchanged lead-in I substituted 貓, first untouched, then with all 128 descriptors of 次 on both input and output. 貓 kept its identity, count and own output vector. Only the reading side changed in the final addition.

- Placement replicated D97: the card improved 貓’s relative fit to those slots by +4.21968 nats [+3.88695,+4.52720], after correcting for its overall probability on eligible reserve pages. The mean log probability of the actual next character went the other way: -1.20897 nats [-1.40114,-1.00534].
- Adding the learned vector gained +1.68283 nats [+1.49296,+1.86364] over the card, leaving +0.47386 over untouched 貓 and -0.01842 relative to real 次. Muting the copy pointer gave +1.67499 [+1.46171,+1.87205] over the card. These are the same pages and followers written with copying on, not a new pointer-off sample. Intervals are paired 95% bootstrap intervals by poem, holding calibration fixed.
- Distribution error tells the same story. I compared all next-character probabilities with real 次, excluding both 次 and 貓 and renormalizing so neither self-copy nor the edited output score can decide the result. Lower KL in nats is better.

| Copy pointer | Untouched 貓 | Card | Card plus vector | Card error removed |
|---|---:|---:|---:|---:|
| On | 0.42061 | 1.72074 | 0.02330 | 98.65% |
| Off | 0.49496 | 1.87238 | 0.03065 | 98.36% |

With copying on, the conditional chance of 年 was 1.99% after real 次, 46.85% with the card and 3.56% after addition. For 。 it was 47.64%, 9.06% and 49.81%. The observed followers included 107 full stops and only 7 年.

### Broader than 一次, but sensitive to the lead-in

一 preceded 142 of the 243 uses. Even in the other 101, the card hurt the score on actual followers (-0.81730 nats) and the addition gained +1.42876 over the card.

On 256 separate reserve pages ending naturally in 一, I kept 一 or changed just that character. The card’s extra KL over untouched 貓 was +1.54424 after 一 versus +0.80075 averaging 兩 and 三 on the same pages. The paired difference was +0.74349 [+0.70058,+0.78657]. Even on 943 random eligible prefixes the penalty was +0.35998 [+0.29458,+0.42565]. Both penalty and rescue passed the broad-effect rule with and without copying. Not universal: after forced 的 the card helped instead (extra KL -0.30504, copying on).

### Why the direction matters

On those same 一 pages, card KL for 次 was 1.85193 versus 0.27228 averaged over 片, 句, 遍 and 個, other measure words. With copying off: 2.08044 versus 0.28330. On actual first-次 pages, adding 次 beat rescaling the whole input, 4/4 other measure vectors scaled to its length and 39/39 random rotations on both KL and observed log score, in both modes. The rotations matched both the size of the change and the resulting input length. They did help on average (+0.61566 nats over the card, copying on), just less than 次.

Replacing 貓’s own vector outright would make the input identical to 次 by construction. That was a check, not the test. D97’s 次 reading and follower scores replayed at printed precision; 6/6 fresh seeds matched stock generation. Direct in-memory forwards agreed with the batched reader. Weight and registration hashes held. No deviations. Per-page scores: `slots.tsv`.

## What it means

次 alone carries both the quantity tag (row 58) and the counter tag (row 59). The card can suggest that a count is still waiting for a unit. Switching off just the input quantity tag reduced the chance of a row-59 follower from 59.04% to 14.47% and KL to 0.80731. Switching off the counter tag instead left KL at 1.71968. The learned vector does more than simply erase the quantity tag.

Exploratory checks: grouping the next choice as 。, 年 or everything else retained 60.08% of card KL. Even when both were excluded, KL fell from 1.33115 to 0.02440 with the addition. Of 210 observed followers hurt by the card, the addition helped 200 and returned 164 to at least untouched 貓’s probability. Near-complete recovery on average is not a fix for every line. This measures immediate predictions on the model’s own text, not training examples or grammatical understanding.

## Open questions

Does the vector always push away from 年, or can the preceding character change its job? In an exploratory split, the part perpendicular to the quantity-tag edit alone cut KL to 0.10601, versus 1.34450 for the parallel part alone. Which layer turns that other direction into a preference for stopping?
