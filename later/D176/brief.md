---
tags: [daughter-eim1, brief, runner-astra]
---
# D176 — Why 疼 loses a full stop

## Verified

Removing the hurt/body marks from 疼 makes the model less likely to put a 。 next. It gives less weight to copying, and when it does copy, it gives earlier full stops a smaller share. The first effect narrowly outweighs the second. That **REFUTED** my prediction that changing the copy targets would matter more. Usually the same earlier position still wins.

I changed only input tags 31, 45 and 87 on 疼, setting them to their off values. From 32000 fresh poems, 519 contained 疼. Dropping 3 first hits at the very end left 516 prefixes. Each stops at the first 疼, so there is no earlier instance to supply a ready-made continuation. I scored the same text with and without the edit. PERSON is a list of characters (你妳我他她吾汝君自人誰兒女童姊姐娘妹), not a judgment about whom the poem addresses.

Mean signed changes in next-character probability, in percentage points (pp), edited minus intact:

| Target | Vocabulary contribution | Copy share (gate) | Choice of copy target | Total | Without copying | Extra with copying |
|---|---:|---:|---:|---:|---:|---:|
| 。 | -0.4924 | -0.2909 | -0.2291 | -1.0124 | -0.5747 | -0.4377 |
| PERSON | -0.2449 | +0.4076 | +0.0953 | +0.2580 | -0.3047 | +0.5627 |

The model mixes a vocabulary prediction v with a distribution r over what gets copied, using copy share g. I summed all slots carrying each target. The exact split of the change in (1−g)v + gr is (1−ḡ)Δv + (r̄−v̄)Δg + ḡΔr. Bars average the two endpoints on each prefix, not the whole sample. The first column therefore weights the vocabulary change; the no-copy column does not. Rounding comes last.

For 。, copying added a signed -0.4377 pp [-0.5195, -0.3643]. The gate's lead in loss was +0.0617 pp [+0.0075, +0.1188]. D109 counted decreases only, giving gains zero weight but keeping every prefix in the denominator. Here that gross loss was 1.0949 pp with copying versus 0.6520 without. Of the +0.4429 excess, gate and targets contributed +0.2963 and +0.2425, offset by -0.0959 from weighting the vocabulary less. This uses the slope of the gross-loss function between the no-copy and full changes on each prefix.

**What changed in the copier?** Its share fell from 15.2057% to 13.6713%. Before the edit, 。 took 20.4810% of the copy distribution but only 3.5595% of the vocabulary prediction. PERSON had the opposite imbalance (54.3760% vs 82.8808%). So less copying favored PERSON relative to the no-copy change: +0.5627 pp [+0.4686, +0.6596]. Its total change was less clear: +0.2580 pp [-0.0217, +0.5387].

Patching just the edited pointer query — what 疼 looks for — into the intact model changed 。 by -0.4385 pp and PERSON by +0.4912. Patching only the key that lets 疼 itself be copied gave -0.0011 and -0.0088. Restoring the intact query to the edited model recovered +0.4665 pp of 。; restoring that key recovered +0.0015. Earlier keys did not change.

Of the -0.2291 pp target term, -0.2209 came from redistributing weight among earlier slots and -0.0082 from competition with 疼 itself. The highest-scoring earlier slot changed on only 51 of 516 prefixes. Those with the same winner supplied 87.2949% of the absolute target movement for 。. In the earlier-slot redistribution, the query half reading the slot itself contributed -0.2642 pp; the half reading its predecessor pushed back by +0.0433 (averaging both switch orders).

**Opportunity checks.** With an earlier 。 (491 prefixes), the extra signed change was -0.4623 pp. Without one (25), it was +0.0440: the target term was zero by construction, but the vocabulary-only change was still -0.8171 pp. The no-stop prefixes were much shorter. Only 18 pairs matched within 2 positions; the corresponding extras were -0.2734 and +0.0589. Descriptive, not a randomized history test.

In 171 disjoint pairs I matched 。 to a repeatable Chinese character on another page with exactly the same prior count and distance to its latest occurrence, within 12 positions of the same poem depth. Target effects were -0.2290 vs +0.0283 pp, gap -0.2573 [-0.3466, -0.1744]. The gap persisted with at least 2 earlier occurrences (-0.2902) and within 104 single pages allowing distance to differ by up to 3 (-0.1327). The matched change in log summed unnormalized copy weight also favored the controls (gap -0.3090). This was not uniform across punctuation: the across-page target gaps for ， and ？ included zero; ！ had only 15 pairs. Matching did not fix syntax or every earlier distance.

Sampling used bare ~ at 0.85; scoring used raw temperature 1 including ＊. Intervals are pointwise 95% paired bootstraps, 5000 draws over seeds or matched pairs. The separate D109 replay reproduced its headlines. Forward, patch, accounting and unchanged-weight checks passed. Run prepare.py, analyze.py, then diagnose.py with the campaign dpy wrapper. The last step is exploratory.

## What it means

The gate is a share of a common pool of scores, not a separate switch. A full stop can lose twice when its earlier slots score worse: the pool for copying shrinks and less of what remains goes to 。.

A post hoc check makes the distinction concrete. Substituting only the edited scores of earlier 。 slots cut the copy share by 0.4559 pp and the final chance of 。 by 0.4851 pp. Substituting only the other copy scores cut copying even more (0.8275 pp) but **raised** 。 by 0.0537 pp. Thus “less copying” alone misses why this sign lost. The gate's narrow lead also wasn't resolved on the matched stop cases alone (-0.0426 pp [-0.1045, +0.0132]). These are next-step effects, not evidence that 疼 means “ache” here.

## Open questions

Does the query respond to the earlier full stop itself, or to the history encoded at that position? A slot's own key half can carry both. Changing just the character used to compute that half, while keeping what the slot returns fixed, would separate them.
