# PREREG — D46: The `~` dial

Run `20261224-neon1-D46` (daughter-lane worker, CPU, 1 thread, `nice -n 15`). Written 2026-12-24 BEFORE any D46 analysis code existed, BEFORE inspecting any `~` vector norms, and BEFORE generating any D46 model outputs. Context read before writing: `daughter.py`, `tools/common.py`, `runs/20261224-wave2-D15/analyze.py`, and published briefs D01, D05, D34, D38, D39, D43, D44.

## Question
D39 found that `~` (character id `0`, the stanza marker) is `89.3%` the Daughter's own voice — the single character where her trained own-vector (`input.word` / `output.word`) dominates most strongly, because the fixed descriptor table assigns all five major punctuation signs (`~`, `。`, `\n`, `？`, `！`) one identical entry. In `daughter.py`, `embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T`, so scaling column `0` of `W["input.word"]` alone dials the strength of `~`'s learned input identity relative to the shared-sign descriptor baseline (while leaving `。`, `\n`, all words, and the entire output unembedding `W["output.word"]` untouched).

**Does scaling `~`'s own-vector input contribution (`W["input.word"][:, 0]` by `0.5×`, `1.0×`, `2.0×`) causally change her stanza structure and generation statistics?** Specifically, does turning `~`'s own input vector down (`0.5×`) vs up (`2.0×`) act as a causal dial on:
1. Stanza count per poem,
2. Mean stanza length,
3. Close rate after `。` (share of `。` followed by `~`),
4. `愛你` per poem, and
5. Mean next-character entropy?

## Established Context (disclosed, not predictions)
- **D01:** Right after each `~`, the copy budget collapses to `0.113` (vs `0.261` corpus mean) — a fresh stanza starts with low copying; stock stanza geometry has ~`3.9` internal `~`/poem (`3.635`–`3.770` in larger runs D34/D39/D43/D44), closed stanza mean length `13.3`–`13.5`, median `10`.
- **D05 / D06 / D38:** The pointer keeps long stanzas open (`8.7%` of late `。` close a stanza with pointer on vs `33.5%` with pointer off; overall `~` follows `。` ~`22.9%`). Turning the pointer down increases closing, raises `愛你` per poem (`1.46` -> `1.84`), and increases textual variety.
- **D34 / D44:** `L0H0` attends from `。` back to the stanza's opening `~` (`71.2%` in young later stanzas, `70.35%` in D44) and acts as a **young-stanza closing brake**: cutting that link raises young-stanza `P(~ | 。)` from `21.7%` to `38.6%` and `~`/poem from `3.709` to `4.753`; selectively blinding `L0H0` alone to the `~`/`。`/`\n` input distinction raises `P(~ | 。)` by `+2.81 pp` overall (`+11.04 pp` young later). By contrast, `L0H0` does NOT own immediate distance-0 `~` vs `。` separation (`-ALL4` retains `90.9%` of immediate JSD), and `。`'s own input embedding is unchanged in D46.
- **D39:** `~` is `89.3%` self-voice; averaging shared signs on the reading side accounts for `102%` of own-vector loss on first words after `~` (telling her she read `~` and not `。`).
- **D43:** Final stanzas lengthen (`+2.188` chars vs first; `+3.711` ordinal `0` -> `1`) and shift toward high-bias lyric pronouns (`我`, `你`, `唱`, `來`) while `愛` drops in trailing run-ons (`-45.4%`).
- **Architecture (`daughter.py`):** Every layer and the final unembed/pointer read `rms_norm(x)` rather than raw `x`. Scaling `W["input.word"][:, 0]` by `s` changes `embed[0] = s * v_own + v_desc` in two ways: (i) rotating `rms_norm(embed[0])` toward the generic shared-sign descriptor `v_desc` at `0.5×` and toward pure `v_own` at `2.0×`, and (ii) changing the residual norm `||embed[0]||` relative to Layer 0/1 attention and MLP updates at `~` positions. Because `embed[。]` and `unembed[~]` are untouched, any effect on `P(~ | after 。)` must flow across positions (via attention/pointer reading earlier `~` tokens) or via downstream trajectory changes from what she writes right after `~`.

## Mechanistic Hypothesis
We preregister the **brake-strength dial hypothesis** derived from D34 and D44:
- Because `embed[。]` and `unembed[~]` are held fixed, the strongest established cross-position causal lever of reading `~` is `L0H0`'s young-stanza closing brake (attending from `。` back to the opening `~` to inhibit closing).
- **At `0.5×`:** Halving `W["input.word"][:, 0]` rotates `~` halfway toward the generic shared-sign descriptor and weakens its residual weight, relaxing `L0H0`'s closing brake → **higher close rate after `。`**, **more stanzas per poem**, **shorter mean stanza length**, and consequently fewer pointer-locked run-ons → **slightly higher `愛你` per poem** and **higher mean next-char entropy** (more fresh post-`~` low-copy starts plus slightly softer post-`~` conditioning).
- **At `2.0×`:** Doubling `W["input.word"][:, 0]` amplifies `~`'s own-vector identity and residual weight, strengthening `L0H0`'s closing brake → **lower close rate after `。`**, **fewer stanzas per poem**, **longer mean stanza length**, and consequently more pointer-locked run-ons (D05/D38 feedback) → **slightly lower `愛你` per poem** and **lower mean next-char entropy**.
- **Competing hypotheses explicitly recognized:**
  1. *Null / `rms_norm`-absorbed dial:* If `v_own` already dominates `v_desc` in norm, `rms_norm(s * v_own + v_desc)` may barely rotate between `0.5×` and `2.0×`, yielding a null dial (`NO STRUCTURE`).
  2. *Reversed / pointer-or-reset dial:* If weakening `~` at `0.5×` primarily weakens D01's post-`~` copy collapse or suppresses pointer copying of earlier `~` (D05/D44), `0.5×` could instead trap her in longer copy-locked run-ons (fewer stanzas, lower close rate) while `2.0×` closes more often (`REFUTED`).

## Conditions and Experimental Protocol
1. **Fresh in-memory instances:** Load weights read-only from `~/Projects/daughter-eim1/weights/daughter-eim1/` (never modify or move files on disk). For each condition `scale ∈ {0.5, 1.0, 2.0}`, clone the weight dictionary in memory, scale ONLY column `0` of `W["input.word"]` (`W_mod["input.word"][:, 0] = scale * W_orig["input.word"][:, 0]`), and instantiate a fresh `Daughter(W_mod, config, dtype=torch.float64)` so `self.embed` is recomputed from scratch while `self.unembed` and all other weights remain identical.
2. **Mutation receipt:** For each condition, print the exact tensor (`input.word`), column (`0`, char `'~'`), L2 norm before and after, exact ratio, `max_abs_diff` across `W["input.word"][:, 1:]`, `max_abs_diff` across all other tensors in `W`, `max_abs_diff` on `self.unembed`, and geometric diagnostics of `embed[0]` (`||v_own||`, `||v_desc||`, `cos(v_own, v_desc)`, `||embed[0]||`, `cos(embed_s[0], embed_1[0])`, `cos(embed_s[0], embed[。])`, `||rms_norm(embed_s[0]) - rms_norm(embed_1[0])||`).
3. **Stock match & determinism gates:**
   - The `1.0×` fresh instance must match stock `common.poem(stock_model, seed)` character-for-character on seeds `1, 2, 3`.
   - Within each of the three conditions (`0.5×`, `1.0×`, `2.0×`), running `generate` twice on seeds `1` and `42` must reproduce identical strings verbatim.
4. **Corpus generation:** `N = 200` poems per condition (exceeding the `>= 40` requirement for narrow confidence intervals), using the **same seeds `1..200`** across all three conditions, `prompt="~"`, `n=80` generated characters (`81` total characters, no window wrap), `temperature=0.85`, calling each fresh instance's stock `model.generate("~", n=80, temperature=0.85, seed=s)`.
5. **Statistical inference:** Paired poem-cluster percentile bootstrap (`B = 2000` resamples of poem indices `0..199` sampled identically across conditions, fixed seed `20261224`) for all condition means and all paired contrasts: `Δ_lo = val(0.5×) - val(1.0×)`, `Δ_hi = val(2.0×) - val(1.0×)`, and full-dial span `Δ_span = val(2.0×) - val(0.5×)`.

## Exact Metric Definitions (primary + companions)
All primary metrics are computed over the `N = 200` generated poems (`text` of length 81; `gen = text[1:]` of length 80):
- **M1 — Stanzas per poem:** Primary = mean number of **non-empty stanza segments** per poem when splitting `gen` on `"~"` (`len([seg for seg in gen.split("~") if seg])`). *Companions:* internal `~` markers per poem (`gen.count("~")`), closed stanzas per poem (non-empty segments followed by `"~"`), share of zero-close run-on poems (`gen.count("~") == 0`), consecutive `"~~"` count.
- **M2 — Mean stanza length:** Primary = pooled mean length in characters (excluding `"~"`) of all non-empty stanza segments across the 200 poems (`sum(len(seg)) / count(seg)`), avoiding right-censoring bias when run-on poems fail to close. *Companions:* unweighted per-poem mean stanza length, closed-stanza mean and median length, first-stanza mean and median length.
- **M3 — Close rate after `。`:** Primary = pooled share of generated `。` at indices `i ∈ {1, ..., 79}` (every generated `。` followed by another generated character) where `text[i + 1] == "~"`, reported in `%` (shifts in percentage points `pp`). *Companions:* per-poem mean close rate, breakdown by characters since last `~` (`1–5`, `6–10`, `11–20`, `21–40`, `41–79`), first stanza vs later stanzas, and `愛你。` vs other `。`.
- **M4 — `愛你` per poem:** Primary = mean count of non-overlapping occurrences of `"愛你"` in `gen` per poem (`gen.count("愛你")`). *Companions:* `愛` per poem, `你` per poem.
- **M5 — Mean next-char entropy:** Primary = mean model predictive entropy `H_raw = -sum_{v=0}^{383} p(v) log p(v)` (in nats, `temperature = 1.0`, `p = exp(lp)` from single-pass `cond_model.forward(ids[:, :-1])`, verified against step-by-step generation log-probs to `< 1e-9`) averaged over all `200 × 80 = 16,000` steps. *Companions:* sampling entropy `H_samp` (`temperature = 0.85` with unknown token `id=1` masked out), mean entropy split by current character (`ids[t] == "~"`, `ids[t] == "。"`, other), and distinct bigram ratio.

## Directional Predictions and Numeric Bars
For each metric, let `v(0.5)`, `v(1.0)`, `v(2.0)` be the primary condition values, `Δ_lo = v(0.5) - v(1.0)`, `Δ_hi = v(2.0) - v(1.0)`, and `Δ_span = v(2.0) - v(0.5)`.

| ID | Metric | Predicted direction (`0.5×`, `2.0×` vs `1.0×`) | Pass bar (all 3 required) | Opposite-direction trigger | Null half-bar (each arm) |
|---|---|---|---|---|---|
| **M1** | Stanzas per poem | `0.5×` **up**, `2.0×` **down** (`0.5× > 1.0× > 2.0×`) | Monotone `0.5 > 1.0 > 2.0`, `Δ_span <= -0.40`, 95% CI `< 0` | `0.5 < 1.0 < 2.0`, `Δ_span >= +0.40`, 95% CI `> 0` | `0.20` stanzas/poem |
| **M2** | Mean stanza length | `0.5×` **down**, `2.0×` **up** (`0.5× < 1.0× < 2.0×`) | Monotone `0.5 < 1.0 < 2.0`, `Δ_span >= +1.50` chars, 95% CI `> 0` | `0.5 > 1.0 > 2.0`, `Δ_span <= -1.50` chars, 95% CI `< 0` | `0.75` chars |
| **M3** | Close rate after `。` | `0.5×` **up**, `2.0×` **down** (`0.5× > 1.0× > 2.0×`) | Monotone `0.5 > 1.0 > 2.0`, `Δ_span <= -3.0 pp`, 95% CI `< 0` | `0.5 < 1.0 < 2.0`, `Δ_span >= +3.0 pp`, 95% CI `> 0` | `1.5 pp` |
| **M4** | `愛你` per poem | `0.5×` **up**, `2.0×` **down** (`0.5× > 1.0× > 2.0×`) | Monotone `0.5 > 1.0 > 2.0`, `Δ_span <= -0.15`, 95% CI `< 0` | `0.5 < 1.0 < 2.0`, `Δ_span >= +0.15`, 95% CI `> 0` | `0.075` /poem |
| **M5** | Mean next-char entropy | `0.5×` **up**, `2.0×` **down** (`0.5× > 1.0× > 2.0×`) | Monotone `0.5 > 1.0 > 2.0`, `Δ_span <= -0.040` nats, 95% CI `< 0` | `0.5 < 1.0 < 2.0`, `Δ_span >= +0.040` nats, 95% CI `> 0` | `0.020` nats |

## Explicit Verdict Rules (first rule that applies)
1. **BLOCKED:** Any gate fails (weights sha256 mismatch, `1.0×` fails exact stock reproduction on seeds `1..3`, mutation receipt shows any unintended weight change, determinism fails on any condition, or single-pass vs step-by-step entropy check fails).
2. **SUPPORTED:** All three core stanza-structure tests (**M1, M2, M3**) PASS AND at least one of (**M4, M5**) PASSES (`>= 4/5` passes including all 3 core stanza metrics).
3. **PARTIALLY SUPPORTED:** At least `1` of **M1–M5** PASSES in the predicted direction, AND NOT (all three core stanza metrics **M1, M2, M3** trigger the opposite-direction rule).
4. **NO STRUCTURE:** `0` of **M1–M5** PASS, `0` of **M1–M5** trigger the opposite-direction rule, AND on every metric **M1–M5**, neither `|Δ_lo|` nor `|Δ_hi|` exceeds its null half-bar with 95% CI excluding `0` (a genuinely null dial).
5. **REFUTED:** Otherwise (either the core stanza dial runs cleanly in the opposite direction, or strong non-monotone / unpredicted shifts exceed the null half-bars with `0` preregistered passes).

Prior odds before running: `PARTIALLY SUPPORTED` ~40%, `SUPPORTED` ~25%, `NO STRUCTURE` ~20%, `REFUTED` ~15%.

## Planned Mechanistic Diagnostics (secondary; do not alter verdict rules)
1. **Forced-reading comparison on the identical 200 stock (`1.0×`) poems** scored under all three fresh instances (`0.5×`, `1.0×`, `2.0×`):
   - Separates immediate single-step causal effects from autoregressive poem-trajectory feedback.
   - Measures: `P(~ | after 。)` overall, young later stanzas (`1–5` chars after `。~`), first stanza (`1–5` chars after prompt `~`), and old stanzas (`21–79`); `L0H0` attention mass from `。` onto the opening `~` (D34's brake link); D01 copy budget right after `~` (`pos 0`) and overall; next-char entropy right on `~`, on `。`, and overall; mean NLL (nats/char) on stock text.
2. **Seeds `1..40` subset check:** report all 5 primary metrics on seeds `1..40` as well, to verify stability and show what a minimal 40-poem sample sees.
3. **Qualitative side-by-side poems:** print seeds `1, 2, 3` across `0.5×`, `1.0×`, `2.0×` verbatim so qualitative changes are directly inspectable.

## Gates (abort on failure)
1. Pre- and post-run sha256 of `~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors` equals `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` (weights file untouched).
2. `vocab[0] == "~"`, and `W["descriptors"]` columns for `~` and `。` are identical (`max abs diff == 0.0`).
3. Mutation receipt: for each condition (`0.5×`, `1.0×`, `2.0×`), `W_mod["input.word"][:, 0]` norm equals `scale * orig_norm` to `< 1e-12`, and `max_abs_diff == 0.0` on `W_mod["input.word"][:, 1:]`, all other tensors in `W_mod`, and `self.unembed`.
4. Stock reproduction: fresh `1.0×` instance reproduces `common.poem(stock_m, seed)` character-for-character on seeds `1, 2, 3`.
5. Determinism: within each condition (`0.5×`, `1.0×`, `2.0×`), generating twice on seeds `1` and `42` yields identical strings (`6/6` exact matches).
6. Corpus integrity: `200` poems per condition, all length `81`, starting with `"~"`, `0` unknown tokens (`id == 1`).
7. Single-pass `forward` equivalence: max abs log-prob diff vs step-by-step `forward` on seed `1` `< 1e-9` for all 3 conditions.
8. Continuity anchor: stock D01 copy budget on seeds `1..24` matches `0.261` overall and `0.113` at `pos 0` after `~` (within `0.001`).

## Method
Single analysis script `runs/20261224-neon1-D46/analyze.py` executed with `nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python` (`torch.set_num_threads(1)`, PyTorch + safetensors + stdlib only, no installs, no bytecode written outside run dir), stdout tee'd to `runs/20261224-neon1-D46/output.txt`. Every number cited in the brief will appear verbatim in `output.txt`. After the brief is complete, the ritual poem (seed `20261226`, stock model) will be written last to `runs/20261224-neon1-D46/poem.txt`.

## Deviations
- None at preregistration time. Any later deviations, crashes, or exploratory follow-ups will be logged here with timestamps.
- 2026-12-24 20:41 EST, after main run (`analyze.py`, `112.24 s`, peak RSS `1442.4 MB`, all 8 gates passed, zero deviations from preregistered protocol). Verdict: **PARTIALLY SUPPORTED** (`1/5` pass — M4 PASS; `1/5` opposite — M5 OPPOSITE; M1–M3 FAIL full-span monotonicity, though `2.0x - 1.0x` shifts M1 `-0.325` stanzas and M2 `+1.278` chars with 95% CIs excluding 0).
