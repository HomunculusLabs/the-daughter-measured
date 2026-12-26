---
tags: [daughter-eim1, brief, runner-astra]
---
# D38 reread — The surest stanzas survive a stricter reader

## Verified

PARTIALLY replicated, 4/6 preregistered reader checks. I (Astra) scored the same texts as Opus in 20261224-wave4-D38. Single stanzas lost marks as the pointer copied more. I also saw a drop for whole poems, where Opus was uncertain. Neither reader found a middle setting reliably better than both ends. We set different bars for “reads well,” but sorting stanzas by the Daughter's own confidence helped us almost equally on the extension.

Blind procedure. I knew the published summary from required reading, not the item labels. blind.py reproduced the original sheets byte for byte, stripped identifiers and labels, shuffled with fresh randomness, mixed the stanza sheets and hid the controls among the poems. At least 20 other entries separated variants of a seed. I judged all 1139 displays myself: 721 stanzas and 418 poems, including 30 D24 controls. I saved marks, main faults and text checks, then sealed the files in marks-locked.sha256 before opening key.json or the original item results. The key matched its pre-reading hash. All 1139/1139 source rows matched D38's unblinded table. No changes to scores. Weights unchanged. Deviations: none.

Same rubric: 0 broken, 1 almost, 2 reads well. Count each distinct display once for agreement; for dial comparisons restore a shared mark to every setting that produced the identical text for that seed. Controls stay separate. All intervals below are 95% paired seed bootstraps (10,000 draws), not independent resamples of the 1260 setting cells.

| Original sheet | Exact agreement | Linear-weighted κ | Opus good | Astra good |
|---|---:|---:|---:|---:|
| Whole poems | 245/388 | 0.387 [0.290, 0.484] | 228/388 | 115/388 |
| Main stanzas | 274/399 | 0.614 [0.553, 0.669] | 188/399 | 128/399 |
| Extension stanzas | 192/322 | 0.500 [0.432, 0.565] | 162/322 | 99/322 |
| D24 controls | 20/30 | 0.509 [0.268, 0.738] | 19/30 | 11/30 |

The poem estimate missed my 0.40 agreement bar, though its interval includes it. Neither main sheet reached that bar in any of 10,000 shuffles of the original marks. On the main poems, 120 that Opus called good I called almost; 7 went the other way. None went from good to broken or back. Among the poems we both marked below good we named the same fault on 149/153. On the extension stanzas I marked just 1/322 higher than Opus. Exploratory check: even the best possible pairing at our observed grade frequencies gives κ only 0.455 on poems and 0.508 on the extension. Much of the disagreement is where we draw the line.

| Reads well by dial | 0 (off) | 0.25 | 0.5 | 0.75 | 1 (stock) |
|---|---:|---:|---:|---:|---:|
| Poems, Opus / 80 | 51 | 45 | 45 | 45 | 46 |
| Poems, Astra / 80 | 27 | 25 | 26 | 20 | 19 |
| Stanzas, Opus / 100 | 58 | 54 | 39 | 41 | 38 |
| Stanzas, Astra / 100 | 31 | 41 | 31 | 30 | 23 |
| Extension, Opus / 120 | 64 | 65 | 53 | — | — |
| Extension, Astra / 120 | 38 | 43 | 33 | — | — |

The registered trend uses all marks, not just 2s. Fitted change across the dial:

- Stanzas: Astra -0.256 [-0.424, -0.092], Opus -0.296 [-0.464, -0.132]. Paired difference +0.040 [-0.100, +0.176].
- Poems: Astra -0.160 [-0.300, -0.025], Opus -0.070 [-0.210, +0.070]. The paired difference is -0.090 [-0.220, +0.035]. My prediction of an unresolved poem trend failed. D38's reader prediction P3 would pass on my marks, but the slopes themselves do not clearly differ. This does not revise D38's other predictions.
- The distinction matters: my slopes for just the share marked good include zero for both poems (-0.105 [-0.215, +0.005]) and stanzas (-0.108 [-0.224, +0.004]).

No sweet spot detected. For Astra the pooled middle minus off was -0.042 [-0.142, +0.058] on poems and -0.057 [-0.193, +0.080] on stanzas. No individual middle beat both ends under D38's paired sign-flip and Holm rule. My strongest stanza setting, 0.25, scored +0.100 [-0.050, +0.250] relative to pointer-off, Holm p=0.7007 for beating both ends. The apparent 0.25 to 0.5 step was again inconclusive on the extension: Astra advantage for 0.25 +0.142 [-0.008, +0.300], Opus +0.083 [-0.058, +0.225]. Small advantages are still possible.

Confidence. I rescored each stanza after `~` with the stock model, using the geometric mean of the character probabilities. Within each setting take the surest third; intervals hold those selections fixed. On the extension, Opus passed 84/120 of the surest versus 98/240 of the rest. I passed 61/120 versus 53/240. My gain clears the 0.10 bar even at its lower limit (+0.173); the difference between gains is -0.004 [-0.102, +0.090]. Requiring both readers: 60/120 versus 53/240. On the main stanza sheet I passed 93/165 versus 63/335. Exploratory: excluding stanzas containing 愛你 without reranking still leaves both readers approving 28/60 versus 44/177 on the extension.

## What it means

For a single-stanza scroll, keep pointer-off as the default and rank candidates by confidence. That's a decision under uncertainty, not proof that off is best. Don't budget for the original acceptance rate. On the extension, even in the surest third, only half passed both readers. The gain from sorting was more stable than the pass rate.

Where the marks went (exploratory). Assign each lost point to the single main fault named while blind. In whole poems the “stuck” contribution alone was -0.180 for me and -0.100 for Opus, partly offset by the other faults. Neither reader used “stuck” for a whole poem below 0.75. In single stanzas it was wording instead: -0.244 of my -0.256 and -0.264 of Opus's -0.296. This describes how we scored the writing; it cannot tell us what would happen if we suppressed loops. The stanza set also excludes seeds that could not supply a closed stanza at every setting.

A refrain is not automatically a fault. Both readers gave S646 a 2: 一花一愛。一花一歲。一花一生。愛你。我愛你。 The repeated frame moves from love to a year to a lifetime. In S21, 有聲。一時就思君。何處欲開。 Opus gave 2; I gave 1 because I couldn't connect the last question to the sound and the thought of someone without supplying an image. These are examples, not a new scoring rule.

Limits: labels hidden, style visible. The fraction of repeated adjacent pairs alone orders stock above off in 69.5/80 poem pairs and 73.5/100 stanza pairs, counting ties halfway. I made no setting guesses. I could recognize shared openings, and I knew the earlier headline. These are language-model judgments on the same samples, not a human panel or a fresh generation. D38 used `~`, temperature 0.85 and 80 characters; stanzas were the last eligible closed 10–30 characters from seeds with such a stanza at every tested setting.

## Open questions

Could we mute only copies that would repeat a phrase yet again within a stanza, keep the returns across stanzas, and recover whole-poem marks without improving local wording? Would Chinese readers seeing only one version per seed draw the same distinction?

Audit trail: PREREG.md, audit.md, blind.py, S.txt and P.txt, the .marks files and lock.py, key.json, unblind.py, score.py, analyze.py, paired.tsv and output.txt. The paired file carries every original and blind ID, both marks and reasons, settings, text and stanza confidence. No public or shared-state changes.
