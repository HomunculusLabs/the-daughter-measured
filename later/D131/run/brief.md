---
tags: [daughter-eim1, brief, runner-astra]
---
# D131 — The other person, even in different words

## Verified

**Person transfer SUPPORTED, directly and across 也 (“also”).** Compare 吾愛… (“I love…”) with 汝愛… (“you love…”). Now ask about 你 versus 我. Neither answer repeats either subject. The model leans more toward 你 relative to 我 when the subject is 吾. It also works the other way around, from modern subjects to classical answers. Avoiding the exact written character cannot explain that.

I tested 我 and 吾 as “I”, and 你, 妳, 汝 and 君 as “you”. On each history I changed just the subject, then measured the change in next-character log odds of “you” versus “I”, first-person subject minus second-person subject. A positive change favors switching person. The main comparison gives equal weight to modern subjects (我 versus 你 or 妳) with classical answers (汝 or 君 versus 吾), and the reverse. The main scores are in nats before copying or temperature.

“Native” means the model wrote the frame: I took the first eligible subject and cue per poem with room for a reply, then sampled 160 histories per target cue and gap from 290000 stock poems. Only the original subject was observed; its alternatives are interventions. “Planted” means I appended every frame to the same 256 unrelated stock prefixes. I averaged 愛 (love), 疼 (cherish) and 給 (give) equally. Brackets are 95% intervals from 2000 paired poem resamples, not uncertainty about other words or models.

| Frame | Held out: change the subject | Held out: change only L0H0’s message | Allow repeats: change the subject |
|---|---:|---:|---:|
| Native, direct | +2.86786 [+2.84934, +2.88503] | +2.39492 [+2.37696, +2.41166] | +3.04157 |
| Native, across 也 | +2.16396 [+2.13385, +2.19306] | +1.67658 [+1.65125, +1.70186] | +2.43001 |
| Planted, direct | +2.59367 [+2.55695, +2.62986] | +2.10715 [+2.07071, +2.14387] | +2.83317 |
| Planted, across 也 | +1.60028 [+1.54339, +1.65843] | +1.20218 [+1.15435, +1.25078] | +1.84381 |

The direct native shifts were +2.84959 at 愛, +2.87548 at 疼 and +2.87851 at 給. All 24 nonrepeating subject/answer contrasts, including mixed-register pairs outside the main eight, had positive target means in every panel, both for the whole switch and the message alone. On 64 extra prefixes containing none of the six pronouns, the whole shift was +2.72881 directly and +1.72818 across 也.

### What the head passes along

L0H0 is the first attention head in the first layer. I changed only the value it takes from the subject at the final cue. The text, attention weights, keys, other first-layer head and all earlier states, including 也, stayed fixed. I recomputed downstream processing at the cue and averaged the change on both subject backgrounds. Keeping only the actual native background and comparing within its register gave +2.67660 directly and +1.87570 across 也.

I then exchanged parts of the value's input in every order, renormalizing only there and averaging each part's incremental effect. This splits the message column above, not the entire subject effect.

| Frame | Person tags, rows 2 and 3 | Learned word vector | Sound | Other tags |
|---|---:|---:|---:|---:|
| Native, direct | +1.76656 | +0.46703 | +0.15841 | +0.00293 |
| Native, across 也 | +1.17688 | +0.36969 | +0.11373 | +0.01629 |
| Planted, direct | +1.53257 | +0.42870 | +0.13279 | +0.01308 |
| Planted, across 也 | +0.81769 | +0.28532 | +0.08203 | +0.01713 |

The supplied person tags carried a majority on average in each panel. On direct native frames, exchanging just those tags gave +1.77086; holding their normalization gain fixed gave +1.82137. The average hides a split: for modern subjects the learned vector helped (+1.23986), slightly more than the tags (+1.15362). For classical subjects it opposed transfer (-0.30580) while the tags supplied +2.37949.

### What would exact avoidance look like?

The last column of the first table scores the subject spellings themselves as possible answers. Its larger shift could reflect other differences between words. So I also held person and register fixed and asked if switching between two spellings favored the one not just seen. Half the resulting log-odds change estimates a per-repeat cost if that cost is constant. Positive means avoidance; negative means reuse. For the head's value alone on direct native frames, 你/妳 favored reuse, -0.29355 [-0.29534, -0.29171], while 汝/君 favored avoidance, +0.10900 [+0.10644, +0.11162]. Planted: -0.28289 and +0.10250. Across 也 both pairs in both panels fell below the registered 0.1 cost bar, including their upper bounds. No uniform repeat penalty. There is no same-register pair of first-person forms to test separately.

### Controls and checks

- On 48 frames per cue, the real target mean beat 39/39 absolute nonpronoun comparisons in each panel, whether replacing subjects, answers, both, or just the values on the same attention links. For that last comparison, native direct was +2.41128 versus a largest control magnitude of 1.00237. Panels matched register and approximated frequency; no nonpronoun in the pool was as frequent as 我 or 你. Overlapping panels are benchmarks, not independent trials.
- The control cues 月, 來 and 唱 also carried the signal. On identical planted histories their average was +1.82915 directly and +0.80579 across 也, smaller than the targets. This is not confined to verbs that take a person as object.
- Post hoc: rare original subjects were scarce in the random native samples. A separate spelling-stratified check on unused native poems gave the predicted sign on 615/615 actual recipients for both a full value exchange and a person-tag-only exchange. Mostly 愛; just 7 cases of 汝 across 也. Not a representative rate.
- D83’s 631-history 我/你 checks reproduced the gap in probability of 你 at 0.680251 after 愛 and 0.473549 after 也愛. Stock vocabulary probabilities matched after subtracting copies (max error 3.664e-15); a literal edge edit matched the optimized reader (2.665e-15). The first anchor attempt stopped on a mask shape error before scoring; correction logged in PREREG.md. Weights and locked protocol hashes unchanged. See output.txt, frames.tsv, cells.tsv, benchmarks.tsv and the separate SUPPLEMENT.md / native.tsv.

## What it means

The head carries a preference for the other person across spellings, not evidence that the model understands who loves whom. I predicted weaker transfer to classical answers and got the opposite. In direct native frames the log-odds shift was +3.22714 toward classical answers versus +2.50858 toward modern ones. Yet the average combined probability of the tested pair was only 0.00203 for classical answers versus 0.46842 for modern ones. A strong preference between two unlikely words need not put either on the page.

## Open questions

Can copying hide the person switch? On planted frames across 也, allowing copying left the held-out shift positive (+1.54846), but reversed the average when the answers were the subject spellings themselves (+1.84381 without copies, -0.41759 with them). Is the reversal mostly the copy slot at the subject itself, or earlier uses of the same words?
