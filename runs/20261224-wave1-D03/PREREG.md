# PREREG — D03: pronoun geometry

Run: 20261224-wave1-D03 (wave-1 worker). Written 2026-12-23 ~23:15 EST, before any script
of this run opened the weights.
Queue item: D03 — "PCA (or SVD) of the 妳 你 她 我 他 汝 吾 們 embeddings; is there a
speaker-vs-addressee axis? Evening-1 anchor: 妳↔你 cosine 0.83."

## Question
Do the pronoun rows of `m.embed` contain a speaker-vs-addressee axis: a direction that has
the speaker words (我, 吾) at one end and the addressee words (你, 妳, 汝) at the other?

## Known before this run (disclosed)
- Evening 1: 妳↔你 0.83; 我's neighbours 她 0.64 / 他 0.61 / 你 0.60.
- Vocabulary ranks, read from config.json only (no weights opened): 我 3, 你 4, 妳 28,
  君 48, 她 69, 們 94, 汝 195, 吾 205, 他 327. The list looks frequency-ordered, so rank is
  used as the frequency proxy; S6 checks that against her own writing.

## Definitions
- E = m.embed, raw rows, float64. CORE8 = 妳 你 她 我 他 汝 吾 們. 君 is a ninth,
  supplementary row: projected into the 8-point PCA, never used to fit it.
- SPEAKER = {我, 吾}; ADDRESSEE = {你, 妳, 汝}; THIRD = {她, 他}; 們 = plural marker.
- MODERN = {我, 你, 妳}; ARCHAIC = {吾, 汝}.
- Margin on a PC = gap between the nearest speaker and the nearest addressee score, divided
  by the range of all 8 scores on that PC; 0 if the two groups overlap. Sign-free.
- NEUTRAL = vocabulary minus the 9 pronouns and minus ~ ＊ 。 ， ？ ！ newline and space.
- POOL (rank-matched to 吾/汝) = NEUTRAL characters with vocabulary rank 135..265, minus the
  24 particles below.
- Particles, rank-balanced lists picked from config.json only:
  classical 何亦未之與此若猶而兮於者; modern 那呢啊就沒吧個很啦哪怎嘛.

## Prediction under test (the queue's hypothesis, made numeric)
A speaker-vs-addressee axis exists, meaning BOTH:
- **T1, leading axis.** In the centered SVD of the 8 rows, PC1 separates SPEAKER from
  ADDRESSEE with margin >= 0.10 AND margin above the 95th percentile of the stand-in null.
  Stand-in null: 10,000 draws (seed 20261224); every pronoun is replaced by a random NEUTRAL
  character within +-20 vocabulary ranks, no repeats, same role labels, same SVD.
  Why the null: with 2 vs 3 labels, 2 of the 10 possible orderings separate by luck, so a
  bare "PC1 separates them" is worth very little.
- **T2, the axis transfers.** cos(我 - mean(你,妳), 吾 - 汝) is above the 95th percentile of
  cos(我 - mean(你,妳), x - y) over all ordered pairs x != y from POOL.
  Why: an axis is a shared direction, so the modern pair must predict the archaic pair.

Competitor, used only to tell REFUTED from NO STRUCTURE:
- **T3, register (archaic vs modern).** Both of: (a) of the ten ways to cut {我,吾,你,妳,汝}
  into 2|3, the cut {吾,汝}|{我,你,妳} has the largest between-group share of variance; and
  (b) the mean projection of 吾 and 汝 on the particle axis (mean of classical minus mean of
  modern particles; no pronouns in it) is above the 95th percentile of the same mean over
  all unordered pairs from POOL.

## Verdict rules
- SUPPORTED: T1 and T2 pass.
- PARTIALLY SUPPORTED: exactly one of T1, T2 passes (the headline must say which half failed).
- REFUTED: T1 and T2 fail, T3 passes (the pronouns are organised, but not by role).
- NO STRUCTURE: T1, T2 and T3 all fail.
- BLOCKED: a sanity gate fails.
Worker's guess, on record and separate from the hypothesis under test: REFUTED. In love
poetry 我 and 你 swap places all the time, so I expect register to beat role.

## Method
CPU only, float64, 4 threads, one process, weights read-only. One script, `analyze.py`.
Sanity gates (abort on failure): weights sha256 equals the recorded one; the four evening-1
cosines reproduce to 2 decimals; torch SVD and the batched routine used for the null give
the same observed scores.

Secondary, descriptive, no effect on the verdict, p-values uncorrected:
- S1 full 9x9 cosine table, against the cosine of arbitrary NEUTRAL pairs; nearest neighbours.
- S2 variance shares and coordinates on all 7 PCs; margin per PC for speaker|addressee,
  third|rest, archaic|modern; best margin over 7 PCs against the same maximum in the null.
- S3 the ten 2|3 cuts ranked. "Own side" count: how many of the 5 have a higher mean cosine
  to their own role than to the other role; same count for register.
- S4 position of 她 他 們 君 on the role axis (addressee centroid = 0, speaker centroid = 1),
  against the mean and sd of NEUTRAL characters on the same scale.
- S5 們: mean cosine to the other seven. Guess: lowest of the eight.
- S6 frequency: Spearman of vocabulary rank against character counts in 40 of her poems
  (seeds 0..39, temp 0.85, 80 chars); correlation of PC scores with log rank.
- S7 robustness: T1-T3 again on unit-length rows; the learned `input.word` part alone; the
  descriptor part alone; `m.unembed`; and raw rows with a common-minus-rare direction removed
  (mean of NEUTRAL ranks 2..129 minus mean of NEUTRAL ranks 256..383).
- S8 gender side-check: cos(妳 - 你, 她 - 他) against cos(妳 - 你, x - y), x and y NEUTRAL
  within +-20 ranks of 她 and 他.
- 君: cosines, role-axis position, and particle-axis percentile among NEUTRAL characters
  within +-60 ranks (same percentile for every pronoun).

Limit stated up front: only 5 pronouns carry a role label. A failed T2 rules out a strong
shared axis, not a faint one.

## Deviations
- None at preregistration time.
- 2026-12-23 23:20, addition after the results were seen: the first run finished clean and
  the verdict was fixed by the rules above (PARTIALLY SUPPORTED: T1 fails, T2 passes). S7
  showed the axis in the descriptor part (cos 0.804) and not in the learned `input.word` part
  (cos -0.040), which raises a question the prereg did not cover: was the axis given to her or
  learned? Added an EXPLORATORY section at the end of `analyze.py`:
  X1 T1-T3 on the raw `descriptors` matrix, before her learned projection;
  X2 the transfer test with 君 in place of 汝, and with 你 and 妳 taken singly;
  X3 for every version of the vectors, which PC holds role and which holds register;
  X4 the gender side-check split by part.
  No preregistered computation was changed and nothing in X touches the verdict. The first
  run's output is kept as `output-prereg-run.txt`; the re-run's preregistered part must match
  it line for line except the runtime line.
- 2026-12-23 23:25, second addition: X1/X3 say the per-character vectors (`input.word`) carry
  none of the pronoun structure. That only means "she did not learn it" if those vectors were
  trained at all; the tensor shapes and the card's trainable count (491,520 of 638,976) do not
  settle it. Added X5 (exploratory): is `input.word` distinguishable from untrained noise?
  Two standard checks: singular values against the edge for an iid matrix of the same size
  and spread, and Spearman of row length against vocabulary rank. Plus the row lengths of both parts, for scale.
- 2026-12-23 23:35, third addition: a scratch look at the raw `descriptors` table, to see what
  separates the pronouns in it, showed that rows 0-95 are on/off tags with readable
  membership. Added X6 (exploratory) so the receipt is in `output.txt`: distinct values per
  row, every tag that any of the nine pronouns carries with its full member list, the tag set
  of each pronoun, and a few of the continuous rows 96-127 as a lead for a later question.
- Clock correction: the times written in this file were estimates and ran ahead. By the shell
  clock on 2026-12-23: prereg written 23:10, first run finished 23:12, additions at about
  23:14 (X1-X4), 23:17 (X5) and 23:19 (X6).
