# PREREG — D44: Who reads the signs?

Run `20261224-neon1-D44` (daughter-lane worker, CPU, 1 thread, `nice -n 15`). Written 2026-12-24 before any D44 analysis code existed and before any D44 model output was computed. Context read before writing: `daughter.py`, `tools/common.py`, `config.json`, weights sha256 (`7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`), and briefs D01, D06, D16, D34, D39 (plus D39 `PREREG.md` for lane conventions).

## Question
D39 showed that the Daughter's own trained character vectors (`input.word`, `output.word`) are only 15.5% of her keystrokes overall, yet dominate the punctuation signs (`~` 89.3% self-voice, line break `\n` 81.5%) because the fixed descriptor table assigns `~`, `。`, `\n`, `？`, and `！` one and the same shared entry — telling these signs apart is the one job only her own vectors can do. D34 (building on D16) showed that a single layer-0 link (`L0H0`, attending from `。` back to the opening `~`) acts as a brake against closing a young stanza.

**Which attention head(s) actually USE the sign distinction (`~` vs `。` vs `\n`)?** Specifically:
1. On generated poems and matched contrast prompts, how do each of the four attention heads (`L0H0`, `L0H1`, `L1H0`, `L1H1`) — plus the pointer as a companion diagnostic — differ in (a) attention mass by target-character type and (b) query vectors (`q`) between `~`-preceded, `。`-preceded, and `\n`-preceded positions?
2. Under single-head knockdown (zeroing one head's output at a time), which head's removal shifts `P(~ | after 。)`, `P(\n | after 。)`, and `P(。 | where ~ might have gone)` — blurring the signs together?
3. Reconciling with D34: is `L0H0` the sole/dominant sign-reader, or is sign reading distributed across multiple heads (and/or the residual stream)?

## Known before this run (disclosed, not predictions)
- `daughter.py` `_scores`: `q, k = x @ W_q^T, x @ W_k^T` (128-dim each); the first half of key `k[:, j, :64]` comes from position `j - 1` (zero-padded at `j = 0`), and the second half `k[:, j, 64:]` comes from position `j`.
- D39: `~`, `。`, `\n`, `？`, `！` share one identical row in `descriptors`; `~` is 89.3% self-voice, `\n` 81.5%, `。` 16.0% (59.8% census). Averaging shared signs on the reading side accounts for 102% of own-vector hurt on first words after `~`.
- D16 & D34: `L0H0` attends strongly from `。` back to an opening `~` (71.2% when `。` precedes `~`, 1–5 chars into a stanza), and cutting that single link raises `P(~ | after 。)` in young stanzas from 17.8% to 33.5% (pointer off) / 21.7% to 38.6% (free writing). Cutting the same link in any other head removes ≤5% of that gap. However, the `愛你。` closing push is shared across three heads (`L0H0` 0.38, `L1H0` 0.36, `L1H1` 0.24), and on the `~` step itself `L1H0` and `L1H1` both move the copy budget in opposite directions (D16).
- D06: zeroing `L1H0` barely changed `~` per poem (+0.050 over 180 poems); right after `。`, `L1H0` shifts attention further back (32.5% at 3–5 back vs 16.7% elsewhere).

## Terms and Position Definitions
In an autoregressive step predicting `c_{t+1}` from prefix `c_0..c_t`, the immediately preceding character is `ids[t]`. Because "query position whose previous character is `~` vs `。` vs `\n`" can be read either as the step right after reading the sign (`ids[t] = sign`, predicting the next token, where both L0 and L1 queries directly see the sign) or one step later (`ids[t-1] = sign`, standing on the first character after the sign, where L0 `q` depends only on `ids[t]` while L0 `k` and L1 `q` see `ids[t-1]`), we explicitly define and measure BOTH:
- **Sign-step (`ids[t] ∈ {~, 。, \n}`)** — **primary** for query/attention comparisons and post-`。` emission metrics (matches D34's query position at `。` and D39's "just read `~` vs `。`").
- **Post-sign step (`ids[t-1] ∈ {~, 。, \n}`)** — **planned companion** analysis, reported in full alongside sign-step so both interpretations are covered.

Target-character types for attention mass `a[t, j]`:
- `~` (stanza marker, id 0)
- `。` (period, id 2)
- `\n` (line break, id 6)
- `？！` (other shared-descriptor stops: `？` id 18, `！` id 90)
- `，␣` (comma id 8, space id 17 — the other shared-descriptor pair)
- `word` (all other tokens)
To avoid the trivial self-attention confound (`j == t` automatically matching `ids[t]`), all attention mass tables report **strictly-earlier (`j < t`)** mass by target type AND **self-attention (`j == t`)** separately (as well as total `j <= t`).

## Corpus and Fixed Contrast Prompts
1. **Generated corpus:** 200 poems generated with stock `Daughter` (`prompt="~"`, `n=80`, `temperature=0.85`, seeds `1..200`, length 81 chars each, 16,000 predicted steps). Confidence intervals: 95% percentile bootstrap over 2,000 resamples of the 200 poems (seed `20261224`).
2. **Fixed Contrast Family A (query-side sign contrast, 24 prefixes × 3 signs = 72 prompts):**
   All prefixes contain earlier `~`, `\n`, `。`, and words, and every character is verified in `vocab` (0 unknown tokens).
   - **A1 (12 word-ending prefixes + `X`, `X ∈ {"~", "。", "\n"}`):**
     1. `~今夜月明\n花落了。我愛你`
     2. `~春風吹過\n雨聲輕。聽見了`
     3. `~梨花白雪\n夢中人。問君歸`
     4. `~秋葉微冷\n燈影深。你的名`
     5. `~明月照窗\n舊歌聲。我唱你`
     6. `~山色清寒\n水長流。不相忘`
     7. `~昨夜星光\n雲滿天。等待你`
     8. `~知音何處\n琴弦響。又逢君`
     9. `~紅袖清香\n酒微醉。笑看花`
     10. `~青枝白雪\n寒霜落。念故人`
     11. `~江上小舟\n煙雨微。思念你`
     12. `~長夜未醒\n螢火亮。喚你的`
   - **A2 (12 period-ending prefixes + `X`, `X ∈ {"~", "。", "\n"}`):** each of the 12 A1 prefixes followed by `"。"` before `X`.
   Queries and attention maps are read at the final position `t = len(prefix)` (`ids[t] = X`).
3. **Fixed Contrast Family B (post-sign contrast, 12 prefixes × 3 signs = 36 prompts):**
   Each of the 12 A2 prefixes + `X ∈ {"~", "。", "\n"}` + a fixed word `Y` (`我`, `你`, `月`, `花`, `春`, `風`, `今`, `明`, `知`, `夜`, `夢`, `愛` for templates 1..12 respectively). Queries and attention maps are read at the final position `t` (`ids[t] = Y`, `ids[t-1] = X`).
4. **Fixed Contrast Family C (key-side / D34 earlier-sign contrast, 12 templates × 3 signs = 36 prompts):**
   Each template is `head + X + span + "。"` (`X ∈ {"~", "。", "\n"}`), with the 12 `(head, span)` pairs:
   1. (`~今夜月明\n花落了。`, `我愛你`)
   2. (`~春風吹過\n雨聲輕。`, `聽見了`)
   3. (`~梨花白雪\n夢中人。`, `問君歸`)
   4. (`~秋葉微冷\n燈影深。`, `你的名`)
   5. (`~明月照窗\n舊歌聲。`, `我唱你`)
   6. (`~山色清寒\n水長流。`, `不相忘`)
   7. (`~昨夜星光\n雲滿天。`, `等待你`)
   8. (`~知音何處\n琴弦響。`, `又逢君`)
   9. (`~紅袖清香\n酒微醉。`, `笑看花`)
   10. (`~青枝白雪\n寒霜落。`, `念故人`)
   11. (`~江上小舟\n煙雨微。`, `思念你`)
   12. (`~長夜未醒\n螢火亮。`, `喚你的`)
   Read at the final `。` (`t = len - 1`), measuring attention onto `j_X` and `j_X + 1` (the two positions carrying `X` in `k`'s second and shifted-first halves) and `P(~ | final 。)`.

## Predictions and Preregistered Tests
The central hypothesis under test is the **L0H0 single sign-reader hypothesis** (suggested by D34's `L0H0` link): that `L0H0` uniquely dominates both reading the `~` vs `。` vs `\n` distinction and keeping the signs separated at output.

All five primary tests evaluate the four attention heads `{L0H0, L0H1, L1H0, L1H1}`:

- **T1 (Matched-prefix query-side attention redirection, Family A):**
  For each head `h`, define `S_attn_A(h)` as the mean over all 24 Family A prefixes of the L1 shift in strictly-earlier (`j < t`) attention mass on the three sign targets between `P + "。"` and `P + "~"`:
  `S_attn_A(h) = mean_P [ |m(~|。) - m(~|~)| + |m(。|。) - m(。|~)| + |m(\n|。) - m(\n|~)| ]`.
  **Passes if:** `L0H0` is the largest of the 4 heads, `S_attn_A(L0H0) >= 0.08` (8.0 pp), and `S_attn_A(L0H0) / second_largest >= 1.5`.
  *Prior guess:* `L0H0` leads on key-side attention (Family C), but on query-side redirection (Family A) `L1H0` or `L0H1` may compete; ~45% chance T1 passes.

- **T2 (Matched-prefix query-vector separation, Family A):**
  For each head `h`, define normalized query shift `r_q(h) = mean_P(||q_h(P+~) - q_h(P+。)||_2) / rms_corpus(||q_h||_2)`, where `rms_corpus` is the RMS L2 norm of `q_h` across all positions of the 200 generated poems.
  **Passes if:** `L0H0` is the largest of the 4 heads, `r_q(L0H0) >= 0.30`, and `r_q(L0H0) / second_largest >= 1.2`.
  *Prior guess:* ~40% chance T2 passes (multiple heads likely have large `~` vs `。` query shifts).

- **T3 (Single-head knockdown dominance on `P(~ | after 。)`, 200 poems forced reading):**
  Zero each head's contribution (`a @ V @ O = 0`) one at a time on the 200 stock poems. Measure `ΔP(~ | after 。) = mean_{ids[t]=。}[P_kd(next=~) - P_stock(next=~)]` in percentage points (`pp`).
  **Passes if:** **exactly one** head has `|ΔP(~ | after 。)| > 3.0 pp` (with 95% poem-bootstrap CI excluding 0), and that head is `L0H0`.
  *Prior guess:* ~50% chance T3 passes (zeroing `L0H0` removes both its young-stanza brake and part of its closing push; `L1H0`/`L1H1` may also exceed 3 pp).

- **T4 (Output sign blurring at `~` sites, 200 poems forced reading):**
  At actual `~` emission sites (`ids[t+1] == "~"`, where `~` was emitted; secondary report also covers all high-`P(~)` candidate sites `P_stock(~) >= 0.15`), measure `ΔP(。 | ~ sites) = mean[P_kd(next=。) - P_stock(next=。)]` in `pp`.
  **Passes if:** knocking down `L0H0` gives `ΔP(。 | ~ sites) >= +1.0 pp` (with 95% CI > 0) and is the largest positive shift among the 4 heads.
  *Prior guess:* ~30% chance T4 passes (direct residual + `output.word` + `bias` may largely prevent `。。` even without a single head).

- **T5 (Line-break separation after `。`, 200 poems forced reading):**
  At all `。` positions (`ids[t] == "。"`), measure `ΔP(\n | after 。) = mean[P_kd(next=\n) - P_stock(next=\n)]` in `pp`.
  **Passes if:** **exactly one** head has `|ΔP(\n | after 。)| > 1.5 pp` (with 95% CI excluding 0), and that head is `L0H0`.
  *Prior guess:* ~25% chance T5 passes (`\n` may be owned by a different head or distributed).

## Explicit Verdict Rules (first rule that applies)
- **BLOCKED:** weights fail sha256 check or any faithfulness/equivalence gate fails.
- **SUPPORTED:** all 5 tests (T1–T5) pass (`L0H0` uniquely dominates sign reading and sign separation).
- **PARTIALLY SUPPORTED:** 1 to 4 of T1–T5 pass.
- **NO STRUCTURE:** 0 of T1–T5 pass AND no head reaches minimal structure on any metric (`max_h S_attn_A < 0.04`, `max_h r_q < 0.15`, `max_h |ΔP(~ | after 。)| < 1.0 pp`, `max_h |ΔP(。 | ~ sites)| < 0.5 pp`, `max_h |ΔP(\n | after 。)| < 0.5 pp`).
- **REFUTED:** 0 of T1–T5 pass otherwise (clear structure exists, but is distributed across heads or led by head(s) other than `L0H0`).

Prior odds: PARTIALLY SUPPORTED ~55%, REFUTED ~35%, SUPPORTED ~8%, NO STRUCTURE ~2%.

## Planned Analyses (reported in full; do not alter verdict rules)
- **P1. Full 200-poem instrumented read (sign-step `ids[t]` AND post-sign `ids[t-1]`):** per-head attention mass by target type (`~`, `。`, `\n`, `？！`, `，␣`, `word`) split into strictly-earlier (`j < t`) and self (`j == t`), for `~`, `。`, `\n`, and baseline `word` queries; plus pointer (`cache["copy"]`) in the same format.
- **P2. Query-vector geometry onto the model's own directions:** for each head (plus pointer), on both 200 poems and Family A (A1 and A2 separately) and Family B:
  - `||Δq(~ - 。)||_2`, `||Δq(~ - \n)||_2`, `||Δq(。 - \n)||_2`, normalized by `rms_corpus(||q||)`.
  - Split energy fraction in prev-key half `[:64]` vs curr-key half `[64:]`.
  - Exact attention logit shifts `Δq · k_target / sqrt(128)` (in nats) onto mean observed keys of `~`, `。`, `\n`, `？！`, `，␣`, `word`, and cosine similarity with `k_mean(~) - k_mean(。)`.
  - Fraction of `||Δq||^2` captured by top-1, top-5, top-10 left singular vectors of `W_k` (key subspace alignment) and by the direct input-embedding projection `(u_~ - u_。) @ W_q^T` (isolating residual vs L0-added `Δq` in Layer 1).
  - Top-5 most positively and negatively shifted vocabulary characters (curr-half and prev-half key dot products with `Δq / sqrt(128)`).
- **P3. Full knockdown battery (forced reading on 200 poems):**
  - All 4 single-head zeroings (`-L0H0`, `-L0H1`, `-L1H0`, `-L1H1`), plus all-4-heads zeroed (`-ALL4`) and pointer-muted (`-PTR`) for calibration.
  - Metrics: `ΔP(~ | after 。)` (overall + young stanzas 1–5 chars vs old stanzas 6+ chars), `ΔP(\n | after 。)`, `ΔP(\n | after word)`, `ΔP(。 | actual ~ sites)`, `ΔP(。 | high-P(~)>=0.15 sites)`, plus the full 3×3 sign confusion table `P(emit c' | actual char c)` for `c, c' ∈ {~, 。, \n}`, and mean `ΔlogP` at each sign type.
  - **Mean-ablation control:** replace each head's output with its corpus mean vector instead of zero, to separate input-dependent routing from constant bias.
- **P4. Reading-side sign-blinding & JSD blurring (Families A, B, C):**
  - On Families A, B, C, compute `JSD(P(·|X=~), P(·|X=。))` (and `~` vs `\n`, `。` vs `\n`) in nats under stock and each knockdown (`-L0H0`, `-L0H1`, `-L1H0`, `-L1H1`, `-ALL4`, `-PTR`).
  - On Family C (D34 reconciliation), compute key-side attention mass on `j_X` and `j_X + 1` for each head across `X ∈ {~, 。, \n}`, and measure how much each single-head knockdown collapses the D34 closing gap `P(~ | X=。) - P(~ | X=~)` (and `P(~ | X=\n) - P(~ | X=~)`).
  - **Input-side sign-averaging attribution (D39 open question):** average `input.word` across `{~, 。, \n}` (and across `{~, 。}` alone) globally and measure each head's relative output change `rms(||Δout_h||) / rms(||out_h||)` and attention TV shift; also apply sign-averaged `h_0` selectively to `L0H0` alone vs `L0H1` alone.
- **P5. Free-writing knockdown (200 poems, seeds 1..200, temp 0.85):**
  Generate 200 poems under stock and each of `-L0H0`, `-L0H1`, `-L1H0`, `-L1H1`: report `~`, `。`, `\n` per poem, `P(~ | after 。)`, `P(\n | after 。)`, `P(。 | after 。)` (double periods), distinct bigrams, median closed stanza length, and seed-1 poem samples.

## Gates (abort on failure)
1. Weights `model.safetensors` sha256 `7a1e5c2a...ba90` and `config.json` sha256 `36905e2a...0092` unchanged at start and end.
2. `W["descriptors"]` columns for `~`, `。`, `\n`, `？`, `！` are identical (`max abs diff == 0.0`).
3. Faithfulness: reimplemented `forward_custom` (no ablation) matches stock `m.forward` on 3 fixed inputs (`"~今夜的月"`, `"~我愛你。~我愛你。"`, and seed-1 81-char poem) with `max abs log-prob diff < 1e-6`.
4. Knockdown equivalence: for all 4 heads, `forward_custom(..., zero_head=h)` matches a fresh stock `Daughter` with `W[h + ".o"] = 0` on the 3 fixed inputs (`max abs diff < 1e-12`).
5. Batched generation matches stock `common.poem(m, seed)` verbatim on seeds `1..10`, and single-pass scoring over full 81-char poem matches step-by-step `m.forward` on seeds `1..3` (`max abs diff < 1e-9`).
6. Zero unknown tokens (`id == 1`) in all Family A, B, C contrast prompts.
7. Continuity anchor: D01 copy budget on seeds `1..24` reproduces `0.261` (within 0.001).

## Method
Single script `runs/20261224-neon1-D44/analyze.py`, run under `nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python` with `torch.set_num_threads(1)`, stdout tee'd to `runs/20261224-neon1-D44/output.txt`. Followed by independent `crosscheck.py` verifying headline numbers via weight-zeroed stock `Daughter`. Only PyTorch + safetensors + stdlib (no numpy, no sklearn, no installs). Every number cited in the brief must appear verbatim in `output.txt`. Ritual poem (seed `20261226`) generated last to `runs/20261224-neon1-D44/poem.txt`.

## Deviations
- None at preregistration time. Any later deviations, bugs, or exploratory follow-ups will be logged here with timestamps.
- 2026-12-24 20:28 EST, after main run (`analyze.py`, 154.1 s, all 7 gates passed, zero deviations from preregistered protocol). Verdict: **PARTIALLY SUPPORTED** (2 of 5 tests passed: T3 and T5 pass; T1, T2, T4 fail).
- 2026-12-24 20:30 EST, independent crosscheck (`crosscheck.py`, 29 s, appended to `output.txt`): uses only stock `Daughter.forward` (with `cache`) and fresh weight-zeroed stock `Daughter` copies, no shared code with `analyze.py`; 40/40 checks passed, plus 5/5 exact matches against pure stock `m.generate` on seeds 1, 42, 100, 150, 200.
