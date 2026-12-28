---
tags: [daughter-eim1, brief, runner-astra]
---
# D150 — “That day” moves the ending more than “which day”

## Verified

Keeping the subject fixed, changing 今天 (“today”) to 哪天 (“which day”) nudges the Daughter toward 呢 relative to 嗎. But changing it to 那天 (“that day”) nudges her further. **A shift specific to the question word did not replicate.** Changing “you” to “he/she” also moves the odds toward 呢, most clearly in short questions about plans.

For example, after 你今天回家 (“you’re going home today”), she favors 嗎 over 呢. After 你哪天回家 she still favors 嗎, but by less. After 你那天回家 the gap is smaller still. The log odds of 呢 versus 嗎 are -0.2156, -0.1383 and -0.1269. Change just the subject in the original to 他 and the preference flips: 他今天回家 gives +0.3732.

This matters because an earlier test changed the subject itself to 誰 (“who”). I reproduced that shift (+0.2654 nats against the pronoun average) and the larger one that needed no question word at all (+0.4161 for third versus second person). Those D99 predicates are not in this test.

### The crossed test

I scored the next character only, before punctuation, on 912 prefixes. For every predicate I crossed 你/妳 and 他/她 with the same time substitutions. The short frame asks about a plan; the others use 是…的 to ask when a known event happened. The nearby-date controls are 明天, 昨天 and 去年 respectively; the other control is 那天 or 那年. All substitutions change a single character. The initial set had 9 predicates; the held-out set had 10 with different opening characters.

Mean changes in log odds, in nats. “Which” and the controls replace 今, always within the same pronoun. Control columns average over pronouns. Person is third minus second at the indicated cue. Interaction is the person effect at 哪 minus that at 今. Positive means a shift toward 呢.

| Frame and set | Which, you | Which, he/she | Nearby | That | Person, 今 | Person, 哪 | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plan, initial | +0.1086 | +0.0860 | -0.0055 | +0.1369 | +0.3083 | +0.2856 | -0.0226 |
| Plan, held out | +0.0773 | +0.0630 | -0.0022 | +0.1257 | +0.2471 | +0.2328 | -0.0143 |
| Known day, initial | +0.0951 | +0.0745 | +0.0454 | +0.1770 | +0.1088 | +0.0882 | -0.0206 |
| Known day, held out | +0.1096 | +0.0934 | +0.0321 | +0.1728 | +0.0963 | +0.0801 | -0.0162 |
| Known year, initial | +0.0858 | +0.0763 | -0.0012 | +0.1725 | +0.1111 | +0.1016 | -0.0096 |
| Known year, held out | +0.0931 | +0.0856 | -0.0051 | +0.1614 | +0.0986 | +0.0911 | -0.0075 |

- **Which: NOT REPLICATED, 0/3 frames.** The shift was positive in 224/228 comparisons (+0.0873 overall), including 120/120 held out. But it exceeded both control magnitudes in only 8/228. 那 averaged +0.1575 and met the raw size and consistency rule for both persons in 6/6 panels; 哪 and the nearby control each did so in 0/6. The preferred ending switched from 嗎 to 呢 in just 3/228, none held out (0/120).
- **Person: FRAME-LIMITED, 1/3.** With 今 the person contrast passed in 6/6 panels. With 哪 it passed only in the plan frame, in both sets. The other contrasts stayed positive but missed the median floor. The interaction was consistently negative in the panel means but small (-0.0150 overall); none cleared the registered interaction bar.

A panel required at least 75% positive predicate blocks, median at least 0.10 nats and a one-sided whole-block sign-flip fraction at most 0.025. Specificity also required a positive mean and majority after subtracting the larger absolute control shift within each pronoun, then averaging within person. Both persons had to pass, and both sets had to agree. For interaction the test allowed either direction, two-sided at 0.05. These are demanding checks on chosen wordings, not independent draws from Mandarin.

### Checks and limits

Before scoring, an independent Mandarin input-method model (LibIME) compared intended questions against word-order corruptions. It retained 19 of 28 predicates, but also accepted 8/8 noun controls. It checks local fluency, **not** whether a whole question makes sense. Published usage supports the frames; the contextual readings in readings.md are mine, not independent human ratings. After that warning, still before Daughter scoring, I added a dictionary check without changing the selection. On the 10 exact verb-tag matches, 哪 still trailed 那 (+0.0874 vs +0.1451); so too on all 28 candidates (+0.0911 vs +0.1621).

Neither particle appears in the prompts. Removing copy mass left the log ratio unchanged to numerical precision (largest discrepancy, rounded: 1.776e-15); keeping only the last three characters erased all contrasts. Stock single-prefix and batch scores agreed within tolerance. Weights unchanged. PREREG.md, SUPPLEMENT.md and POSTHOC.md distinguish the test, lexical check and extra counts; scores.tsv gives each prefix and both probabilities.

## What it means

“More 呢 relative to 嗎” does not mean “less 嗎.” **Post hoc**, replacing 今 with 哪 raised the probability of *both* endings in 228/228 comparisons. Mean P(嗎) rose from 1.57308% to 2.10124%. 那 beat 哪 on the ratio in 220/228. The model responds to the earlier word even with the subject fixed, but the response does not single out asking “which?”

The person change works differently. In short plans, switching away from “you” lowered P(嗎) in 33/38 matched pronoun pairs with 今天 and 32/38 with 哪天 (post hoc). This is sensitivity to pronouns, not proof the model represents a listener. The longer frames also change the construction and final character, not just distance.

## Open questions

Does 哪 make the model expect a question mark without a particle, or just any line ending? And why does 那 win the comparison with 哪 even when the rest of the question is identical?
