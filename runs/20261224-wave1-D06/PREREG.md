# PREREG — D06: attention and copy ablations

Run 20261224-wave1-D06 (foreground wave 1, CPU). Written 2026-12-23 23:12 EST, before
any analysis code was written or run.
Queue item (verbatim): "D06 — Ablations: zero L1H0, then the pointer, one at a time; measure
repetition rate + per-char entropy over 20 poems each vs baseline. Restores-by-restart
between ablations."

## Question
When she writes freely, what do attention head L1H0 and the pointer (copy branch) each
contribute to how much she repeats herself and how sure she is of the next character?

## One ambiguity, resolved before running
The queue item and the condition names say L1H0 (`layers.1.heads.0`, counting from zero). One
method hint says "head 1 of layer 1", which read from zero is `layers.1.heads.1`. The
preregistered ablation is `layers.1.heads.0`. `layers.1.heads.1` is run too, as a control with
no weight in the verdict, so the other reading is covered.

## Conditions
| condition | intervention |
|---|---|
| baseline | none |
| -L1H0 | `layers.1.heads.0` writes nothing into the residual stream (its output is zeroed) |
| -pointer | pointer scores set to -inf before the final softmax, so the vocabulary branch is renormalised to 1 |
| -L1H1 (control) | `layers.1.heads.1` writes nothing |

The brief offers a second way to kill the pointer (skip the `copied` add). The sampler
renormalises, so on paper the two are the same distribution; this is checked numerically.

## Metrics
Per poem = prompt `~` + 80 written characters (81 characters, 80 bigrams). Seeds are matched
across conditions.
- **distinct**: distinct bigrams / 80. Repetition rate = 1 - distinct. Computed per poem because
  the pooled version (evening 1's 34%) falls as more text is pooled.
- **stanzas**: `~` she writes herself (prompt excluded, as in D01).
- **愛你**: occurrences of 愛你.
- **entropy**: Shannon entropy in bits of the model's own next-character distribution
  (`exp(forward)`, temperature 1, all 384 characters), averaged over the 80 generation steps.
  "Top-1 entropy" in the brief is ambiguous, so mean top-1 probability is printed as well.

## Predictions (direction of ablated minus baseline)
| metric | -L1H0 | -pointer |
|---|---|---|
| distinct (PRIMARY) | up, 60% sure | up, 85% sure |
| entropy (PRIMARY) | up, 75% sure | up, 65% sure |
| stanzas | down, 55% sure | up, 55% sure |
| 愛你 | down, 55% sure | down, 65% sure |

Reasoning. Pointer: its only job is to re-emit characters already on the page, so without it
she should repeat less, lose some 愛你 refrains, close run-on stanzas sooner and sit in fewer
confident loops. The entropy sign is less certain because the pointer also adds mass outside the
vocabulary branch's favourites. L1H0: losing a mid-range head should blur her phrase rhythm, so
the next character gets less predictable and everything formulaic gets slightly rarer.

## Verdict rules
Each cell uses the paired per-seed differences (n=20) and a two-sided 95% t interval:
- confirmed: the interval excludes 0 and the sign is the predicted one
- contradicted: the interval excludes 0 and the sign is the opposite
- inconclusive: the interval includes 0

Let c = confirmed and x = contradicted among the 4 PRIMARY cells (the two metrics the queue item
names, under the two ablations it names):
- SUPPORTED: c = 4
- NO STRUCTURE: c = 0 and x = 0
- REFUTED: x >= 1 and x >= c
- PARTIALLY SUPPORTED: everything else

The other 4 cells are reported with the same labels but do not move the verdict.

## Method
1. **Fidelity gate.** `analyze.py` re-implements `_scores()` and `forward()` from scratch with the
   two switches. With both switches off its log-probs must match stock `m.forward` with max abs
   diff < 1e-6 on one fixed input (evening 1's 21-character line), and on one 128-character
   input. Abort otherwise.
2. **Switch checks, using stock `forward` only.** -L1H0 must match a fresh Daughter built on a
   COPY of the weights with that head's output matrix zeroed. -pointer must match stock
   probabilities with the copy part subtracted and renormalised. Abort above 1e-6. Both switches
   must also change the output (guard against a dead switch).
3. **Restore by restart.** Every condition loads a fresh instance from disk; its `forward` is
   replaced on that instance only and stock `generate()` does the sampling. After each condition
   all 31 tensors are compared with a fresh load. Baseline texts must equal `common.poem()` for
   all 20 seeds. Abort otherwise.
4. **Primary corpus.** Seeds 1..20, prompt `~`, 80 characters, temperature 0.85, per condition.
5. **Statistics.** Paired t interval as above, plus a two-sided sign-flip permutation p (100,000
   flips) as a check that does not assume normality, because the counts are skewed.

## Secondary analyses (no weight in the verdict)
- **Replication.** Same metrics on 180 fresh seeds (21..200) per condition. 20 poems is thin for
  counts near 1.6 per poem, so this shows whether an inconclusive cell is a real null or just
  underpowered, and whether a confirmed cell holds up on new data.
- **Same-text entropy.** Free-running entropy mixes the direct effect of an ablation with the fact
  that the ablated model is reading different text. So every condition is also run over the
  baseline's 20 poems, giving entropy on identical contexts, KL(baseline || ablated) per character
  and top-1 agreement.
- **Head to head.** -pointer minus -L1H0 on each metric. Expectation: the pointer matters more for
  repetition.
- **Premise check on L1H0.** The handed-down figure "peaks 3-5 tokens back, 29.1% of mass at
  offsets 3-5" comes from `runs/talk_to_daughter.py`. As I read that script, it averages the
  weight per single offset, not the bucket's total, and with a 21-character line and queries
  t >= 20 it uses a single query position. Reproduce it, then measure total mass by offset, and
  mass on delimiters (`~` 。 ， ？ ！ space newline), over the baseline's 20 poems.
- **Anchors.** Reproduce D01's mean copy budget 0.261 (seeds 1..24) and evening 1's voice
  statistics (seeds 0..39 pooled), to show the harness matches earlier runs.

## Known limits, stated up front
- Zero-ablation removes a head's average contribution along with its information, so it can
  overstate how much the information matters.
- 4 primary cells at 95% each: chance alone can hand over a false "confirmed". The fresh-seed
  replication is the safeguard.

## Deviations
- None at preregistration time. Any deviation gets a dated entry here, never a silent edit.
- 2026-12-23 23:13 EST, before the first run of `analyze.py`: torch runs on 1 thread instead of the
  lane's cap of 4. Under the current load (average about 40 on 16 cores) a timing probe gave 17.1 s
  per poem at 4 threads and 0.25 s at 1 thread, with identical text. Four threads would have
  broken the 40-minute budget and loaded a shared box for nothing. Method unchanged.
- 2026-12-23 23:18 EST, after the first complete run (166 s, verdict PARTIALLY SUPPORTED): added
  three blocks at the end of `analyze.py`, labelled exploratory in the output, and re-ran the whole
  script. They cover (1) the intact model at higher temperatures, to see whether -pointer repeats
  less only because it is more random; (2) where the extra 愛你 comes from, since that prediction
  failed on the fresh seeds, plus the same-text entropy change on the 180 fresh poems; (3) L1H0's
  offsets split by whether she just wrote 。, since the premise check failed. No preregistered
  section or verdict rule was changed.
- 2026-12-23 23:26 EST: added print lines only (repetition rate as defined under Metrics, and intervals for the
  愛 / 你 probabilities in the exploratory block) and re-ran. Earlier output lines are unchanged.
