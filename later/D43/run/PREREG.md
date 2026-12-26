# PREREG — D43: poem arcs

Run: `20261224-neon1-D43` (om, CPU, 1 thread, `nice -n 15`). Written 2026-12-24 17:52 EST, **before generating any poems or running any analysis script**.
Weights sha256 verified before start: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` (read-only).

## Question
Do the Daughter's poems end differently than they begin? Specifically, across 500 generated poems (seeds 1..500, prompt `"~"`, 80 generated characters, temperature 0.85), do final stanzas differ systematically from first stanzas in (a) character distributions — especially closure characters (`誰 呢 嗎 永 生 歲 憶 忘`) and opener characters (`我 你 唱 來`), (b) stanza length by position, and (c) first-final character Jaccard echo relative to a cross-poem null?

## Corpus and stanza definitions
- **Generation**: `m = load(threads=1)` from `tools.common`; `m.generate("~", 80, temperature=0.85, seed=S)` for `S = 1..500`. Each string has 81 characters starting with `"~"`.
- **Splitting on `"~"`**: Given `parts = poem.split("~")`, `parts[0]` is always `""` (before the prompt `"~"`).
  - **Closed (complete) stanzas [PRIMARY]**: `[s for s in parts[1:-1] if len(s) > 0]`. Every such stanza is explicitly bounded by `"~"` on both sides (started and closed by the model).
  - **Trailing segment**: `parts[-1]` (empty if the 80th generated char is `"~"`; otherwise right-censored at character 80).
  - **All non-empty segments [SENSITIVITY]**: `[s for s in parts[1:] if len(s) > 0]`, which includes the trailing truncated segment when non-empty.
- **Why closed stanzas are primary**: In a fixed 80-character generation, `parts[-1]` is arbitrarily cut off mid-stanza at step 80 rather than ended by the model. Treating a cut-off stub as a "final stanza" would remove stanza-final particles (such as `呢`, `嗎`) and mechanically compress final stanza length. Because restricting to closed stanzas introduces its own right-censoring bias (late-starting stanzas can close before char 80 only if they are short), **all primary metrics (a, b, c) will also be computed and printed in full on all non-empty segments** as a sensitivity check, alongside an explicit censoring control (S2).
- **Position labels**: Within each poem having `k >= 2` stanzas:
  - `first` = stanza `0`
  - `final` = stanza `k - 1`
  - `middle` = stanzas `1 .. k - 2` (present only when `k >= 3`)
  Poems with `k < 2` (0 or 1 stanza) are counted and reported separately and excluded from first-vs-final comparisons.

## Metric definitions
Let $M$ be the number of qualifying poems (`k >= 2` closed stanzas for primary).
- **(a) Character distributions**: Pool all characters inside `first` stanzas (total $N_{\text{first}}$) and inside `final` stanzas (total $N_{\text{final}}$). For any character $c$ or group $G$:
  - Rate $p_{\text{first}}(G) = n_{\text{first}}(G) / N_{\text{first}}$, $p_{\text{final}}(G) = n_{\text{final}}(G) / N_{\text{final}}$.
  - Absolute shift $\Delta(G) = p_{\text{final}}(G) - p_{\text{first}}(G)$ (also printed per 1,000 characters).
  - Relative shift (final vs first): $(p_{\text{final}}(G) / p_{\text{first}}(G) - 1) \times 100\%$; for openers (first vs final): $(p_{\text{first}}(G) / p_{\text{final}}(G) - 1) \times 100\%$.
  - **Closure group**: $C = \{\text{誰, 呢, 嗎, 永, 生, 歲, 憶, 忘}\}$.
  - **Opener group**: $O = \{\text{我, 你, 唱, 來}\}$.
  - **Uncertainty**: 95% percentile bootstrap confidence intervals from $B = 2000$ resamples of poems (resampling paired `(first_i, final_i)` units with replacement; deterministic RNG seed `4301`).
  - **Top-10 over/under-represented shifts**: Primary table ranked by absolute rate shift $\Delta(c) = p_{\text{final}}(c) - p_{\text{first}}(c)$ across all characters, printing `n_first`, `n_final`, rates per 1000 chars, relative %, and two-proportion z-score. Companion table ranked by Haldane-Anscombe $\log_2$ rate ratio among content characters (excluding `\n`, ` `, `，`, `。`, `？`, `！`) with combined count $n_{\text{first}} + n_{\text{final}} \ge 20$.
  - **Omnibus character-distribution test**: Total variation distance $\text{TV} = \frac{1}{2}\sum_c |p_{\text{final}}(c) - p_{\text{first}}(c)|$, tested against $B = 2000$ random within-poem swaps of `(first_i, final_i)` labels (`omnibus_p = (count(TV_perm >= TV_obs) + 1) / (B + 1)`).
- **(b) Stanza length by position**: Character length $|s|$ (excluding `~`) for every `first`, `middle`, and `final` stanza; report count, mean, median, std, min, max, plus 95% poem-bootstrap CI for `mean(final) - mean(first)`.
- **(c) First-final echo (Jaccard overlap)**:
  - For each qualifying poem $i$, $J_i = |S(\text{first}_i) \cap S(\text{final}_i)| / |S(\text{first}_i) \cup S(\text{final}_i)|$, where $S(s)$ is the set of all unique characters in stanza $s$. Observed mean $\bar{J}_{\text{obs}} = \frac{1}{M}\sum_{i=1}^M J_i$.
  - **Primary cross-poem null (position-matched derangements)**: Generate $B = 2000$ random derangements $\pi_b$ of $\{0, \dots, M-1\}$ with $\pi_b(i) \neq i$ (RNG seed `4302`), pairing `first_i` with `final_{\pi_b(i)}`. For each replicate $b$, compute the null mean $\bar{J}_{\text{null}}^{(b)} = \frac{1}{M}\sum_{i=1}^M J(\text{first}_i, \text{final}_{\pi_b(i)})$. Report:
    - Exact cross-poem null mean over all $M(M-1)$ off-diagonal pairs $(i \neq j)$ and the mean of the 2000 replicate means.
    - **Null 95th percentile (of the permutation null mean distribution)**: the 95th percentile of $\{\bar{J}_{\text{null}}^{(b)}\}_{b=1}^{2000}$ (exact one-sided $\alpha = 0.05$ critical value for $\bar{J}_{\text{obs}}$).
    - Exact one-sided permutation p-value: `echo_p = (count(J_null_mean >= J_obs) + 1) / (B + 1)`.
    - Also report the **pair-level cross-poem null** 95th percentile (95th percentile of individual $J(\text{first}_i, \text{final}_j)$ across all $M(M-1)$ cross-poem pairs) and the fraction of observed poems exceeding that pair-level threshold, plus an **any-stanza cross-poem null** pairing random stanzas from distinct poems.

## Hypotheses and numeric predictions (primary: closed stanzas)
Reasoning before looking at any generated data:
1. The Daughter has an explicit pointer/copy head whose budget grows as context accumulates (D01), plus absolute position biases (`W["bias"][:T]`, `W["position.*"][:T, :T]`). Because the first stanza sits in the 128-char context window while the final stanza is generated, pointer copying and topical persistence should produce a strong within-poem first-final Jaccard echo well above the cross-poem null.
2. When copy budget is low (as in the first stanza), prior experiments (D06/D24) found higher `愛你` rates than at full pointer strength; combined with poetic opening conventions, opener characters (`我 你 唱 來`) should be moderately over-represented in first stanzas.
3. Whether a 638k-parameter 2-layer model also encodes a genuine multi-stanza lexical closure arc (`誰 呢 嗎 永 生 歲 憶 忘` rising in final stanzas) is genuinely open — if her training poems start at `t=0` and progress toward endings, closures should rise; if `~`-delimited stanzas are largely stationary apart from the pointer ramp-up, closures will not rise.
4. For stanza length, 80-char right-censoring strongly favors short final closed stanzas, so length differences must be interpreted with censoring diagnostics (S2) and do not carry verdict weight for a poem arc.

**Preregistered predictions (verdict-bearing):**
- **P1 (Closure enrichment in final stanzas):** Aggregate rate of closure characters (`誰 呢 嗎 永 生 歲 憶 忘`) in final closed stanzas exceeds first closed stanzas by **at least +15.0% relative** ($p_{\text{final}}(C) / p_{\text{first}}(C) \ge 1.15$), AND the 95% poem-bootstrap CI for $p_{\text{final}}(C) - p_{\text{first}}(C)$ lies strictly above 0. *(Prior odds: 40%.)*
- **P2 (Opener enrichment in first stanzas):** Aggregate rate of opener characters (`我 你 唱 來`) in first closed stanzas exceeds final closed stanzas by **at least +10.0% relative** ($p_{\text{first}}(O) / p_{\text{final}}(O) \ge 1.10$), AND the 95% poem-bootstrap CI for $p_{\text{first}}(O) - p_{\text{final}}(O)$ lies strictly above 0. *(Prior odds: 60%.)*
- **P3 (First-final echo):** Mean within-poem first-final Jaccard $\bar{J}_{\text{obs}}$ strictly exceeds the **95th percentile of the cross-poem permutation null mean** (`echo_p < 0.05`) AND exceeds the cross-poem null mean by **at least +0.020** in absolute Jaccard units. *(Prior odds: 90%.)*

**Non-verdict length expectation (diagnostic):**
- **L1 (Right-censored length drop):** In closed stanzas, `mean(length_final) < mean(length_first)` by at least 1.0 char (95% CI below 0), largely due to 80-char horizon right-censoring (to be tested against uncensored-budget early-start stanzas in S2).

## Explicit verdict rules (checked in exact order)
Let `P1_rev` be true iff the 95% bootstrap CI for $p_{\text{final}}(C) - p_{\text{first}}(C)$ lies strictly below 0; let `P2_rev` be true iff the 95% bootstrap CI for $p_{\text{first}}(O) - p_{\text{final}}(O)$ lies strictly below 0.
1. **SUPPORTED**: `P1 and P2 and P3` all hold.
2. **REFUTED**: `P1_rev and P2_rev` (both lexical arc directions are significantly inverted).
3. **PARTIALLY SUPPORTED**: Exactly 1 or 2 of `{P1, P2, P3}` hold (and not rule 2).
4. **NO STRUCTURE**: `0` of `{P1, P2, P3}` hold AND `omnibus_p >= 0.05` AND `echo_p >= 0.05`.
5. **REFUTED**: `0` of `{P1, P2, P3}` hold AND (`omnibus_p < 0.05` or `echo_p < 0.05`) — i.e., real positional/echo structure exists, but none of the preregistered arc predictions held.

## Secondary diagnostics (no verdict weight)
- **S1 (All-segments sensitivity)**: Full (a, b, c) and P1/P2/P3 evaluation on all non-empty `~`-split segments (including trailing truncated segment, poems with `>= 2` non-empty segments).
- **S2 (Length censoring control)**: Mean/median stanza length by ordinal index (`0, 1, 2, 3, 4+`) for closed stanzas and for closed stanzas starting at character index `< 40` (at least 40 chars of remaining budget); plus distribution of trailing truncated segment lengths and single-stanza (0 internal `~`) run-on rate.
- **S3 (Ring arc vs monotonic coherence)**: On poems with `>= 3` closed stanzas, compare mean Jaccard of `(first, second)`, `(first, middle_all)`, `(penultimate, final)`, and `(first, final)` against their cross-poem nulls. If `(first, second) > (first, final)`, echo decays with distance (pointer/topic persistence rather than a ring return).
- **S4 (Content-only Jaccard)**: Recompute primary first-final Jaccard and its cross-poem null after stripping punctuation/whitespace (`\n`, ` `, `，`, `。`, `？`, `！`).
- **S5 (Per-character opener/closure breakdown)**: Exact counts and rates in `first`, `middle`, and `final` for every individual character in $C$ and $O$.
- **S6 (Length-matched & within-stanza-position check)**: Re-check closure and opener shifts on closed stanzas restricted to length `8..20` chars, and compare closure/opener rates in the first 3 chars vs last 3 chars of individual closed stanzas (stanza-level arc vs poem-level arc).
- **S7 (Companion top-10 shifts)**: Content-only characters with combined count `>= 20`, ranked by smoothed $\log_2$ rate ratio.
- **S8 (Positional output bias `W["bias"]` readout)**: Compare mean `W["bias"][t, char]` at early (`t=1..15`) vs late (`t=50..80`) absolute positions for closure vs opener characters.

## Verification gates (abort on failure)
1. Weights sha256 matches `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` before and after execution.
2. Determinism gate: seed 1 generated twice produces byte-for-byte identical 81-char strings starting with `"~"`.
3. Corpus completeness gate: 500 poems generated for seeds `1..500`, each length 81, starting with `"~"`, zero `＊` (unknown) characters.
4. Every number cited in the D43 brief must appear verbatim in `runs/20261224-neon1-D43/output.txt`.

## Deviations
- None at preregistration time. Any later deviations or crashes will be appended here with timestamps, never edited silently.
- 2026-12-24 17:58 EST (before any script creation or poem generation): Worker session restarted after `PREREG.md` had been written at 17:53 EST with no other artifacts present in `runs/20261224-neon1-D43/`. Adopting this preregistration verbatim with zero changes to questions, predictions, metrics, or verdict rules.
