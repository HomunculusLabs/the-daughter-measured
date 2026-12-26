# PREREG — D50: Is the sound sheet load-bearing?

Run: `20261225-neon1-D50` (daughter-lane worker). Written 2026-12-25 EST, **before** `analyze.py` exists and before any D50 data is generated or scored.

Path note: the dispatch frontmatter line writes `mapl e` with a space; no such folder exists. The lane lives in `lab-profile/cron/daughter-lane`, and both this run and the brief's `run:` path use `maple`.

## Question
Rows `96-127` of `W["descriptors"]` encode a hand-authored pronunciation sheet (same-rhyme AUC `0.998`, D15). Zeroing rows `96-127` alters generation (character counts, line-ends, `~` rate, entropy), yet norm-matched random slices of the tag rows (`0-95`) move those same summary metrics just as far (`p = 0.341` and `0.634`, D28), and priming with four rhyming line-ends produces zero novel rhyme propagation (D48).

The sharper question for D50: **is the sound sheet load-bearing in what she READS and specifically where sound similarity should show up — the pointer's induction copy choices?** The pointer is a built-in induction circuit whose key `k[j]` pairs the preceding character's state `x[j-1]` (first half) with the target character's state `x[j]` (second half), landing on what followed the current character last time `0.808` of the time (D09). When the pointer misses an exact induction target, does it land on a **sound neighbor** sharing a rhyme row (`96-114`) with the exact target — and does stripping rows `96-127` change that error structure? If stripping changes the sound-neighbor error structure beyond norm-matched tag controls, the sound sheet is causally active in the pointer; if nothing sound-specific changes, the sheet is decorative geometry for the pointer.

## Known before this run (disclosed, not predictions)
- **D15:** `W["descriptors"][96:128]` is a frozen two-decimal pronunciation sheet (norm `0.5` vs `2.0` for tag rows `0-95`): rows `96-114` hold 19 primary rhyme rows (372 Chinese chars have `1.00` on one unique row; the 4 `er` chars `兒二耳而` have `0.60` on row 97 and `0.48` on row 100); rows `115-122` hold syllable onset/medial features; rows `123-125` hold tones; row `126` marks toneless particles; row `127` marks the 8 punctuation/sign tokens (`~ ＊ 。 ⏎ ， ␣ ？ ！`). On seeds `1..40`, intact loss is `2.384` nats/char and stripping `96-127` adds `+0.039` nats/char.
- **D28:** Over 4,000 paired poems (`seeds 2810001..2814000`), stripping `96-127` shifts `~` per poem (`+0.460`, `+12.3%`), entropy (`+0.140` bits), character KL (`+0.0126`), line-end KL (`+0.0332`), and loss (`+0.0373` nats on intact poems; `+0.0272` output-only vs `+0.0086` input-only), while distinct bigrams moves `-0.0080` and stanza length `-1.074`. None beats norm-matched random tag-row controls (`p = 0.341` / `0.634`).
- **D09:** On seeds `1..24`, primary queries `t = 20..79` (`1,440` steps), `1,032` steps have an earlier occurrence of `ids[t]`; on those, the pointer's top copy target is an exact induction match `0.808` of the time (chance `0.095`), with `+4.05` nats of learned content advantage.
- **D48:** Rhyming 4-line primes yield `NO STRUCTURE` on novel rhyme continuation and pointer line-end copy targeting.
- **What is NOT known:** whether stripping rows `96-127` changes the pointer's exact-match rate on held-out poems, whether pointer copy *errors* land on rhyme neighbors above chance in stock, or whether stripping shifts target-side or cue-side sound-neighbor copy errors.

## Architectural note on reading vs writing
In `daughter.py`:
- `self.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T`
- `self.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T`
- Pointer scores `self._scores(x, "pointer", 2)` depend **exclusively** on `x` (hence `self.embed`, what she READS), never on `self.unembed`. Because the joint softmax preserves relative probabilities among pointer positions, both the pointer argmax `j* = argmax_{0 <= j <= t} copy[t, j]` and the conditional copy distribution `copy[t, :t+1] / copy[t, :t+1].sum()` on any fixed input sequence isolate **pure reading** with zero `unembed` confound.

## Conditions and Corpora
All models are fresh `Daughter` instances built from cloned in-memory `W` dicts (`dtype=torch.float64`, CPU, `torch.set_num_threads(1)`). The weights file on disk is strictly read-only.
1. **`stock` (baseline):** unedited clone of stock `W`.
2. **`stripped`:** cloned `W` with `W["descriptors"][96:128, :] = 0` and nothing else modified.
3. **Norm-matched tag controls (`CTRL`, `K = 20` draws):** cloned `W` with `W["descriptors"][96:128]` intact and a random subset of tag rows (`0..95`) zeroed whose cumulative squared Frobenius norm is closest to `||W["descriptors"][96:128]||_F^2` (D15/D28 `ROWS` draw rule, fixed generator seed `50900 + k`), evaluated on the matched 400 stock poems and on `natural.txt` to separate sound-specific effects from generic descriptor-mass perturbation.
4. **Secondary side-split instances (perplexity only):** `stripped_in` (`embed` from `stripped`, `unembed` from `stock`) and `stripped_out` (`embed` from `stock`, `unembed` from `stripped`).

**Corpora:**
- **Generated poems (`N = 400` per condition, far above the `>= 40` requirement):** prompt `"~"`, `n = 80` generated chars (`T = 80` query steps, 81 chars total), `temperature = 0.85`, same fixed held-out seeds `50001..50400` (unused by any prior brief) for both `stock` and `stripped`.
- **Agents' surviving verse (`natural.txt`):** `runs/20261224-wave2-D12/natural.txt` (13 passages, D12's exact parser: `"~" + "\n".join(lines)` per passage). Reported completely separately because the sample is small.

## Definitions, Measures, and Preregistered Bars

### Rhyme-row membership (always read from the INTACT stock sheet)
Reconstruct the exact two-decimal pronunciation sheet (`32 x 384`) directly from stock `W["descriptors"][96:128]` (verified against `D15/sheet.tsv`).
- Let `CH` be the 376 Chinese characters and `SP` be the 8 punctuation/sign tokens (`~ ＊ 。 ⏎ ， ␣ ？ ！`, row 127).
- **Primary rhyme class `rhyme_row(c)`:** for the 372 Chinese characters with a unique `1.00` value in rows `96..114`, `rhyme_row(c)` is that row index (`96..114`); for the 4 `er` characters (`兒 二 耳 而`, which have `0.60` on row 97 and `0.48` on row 100 and no `1.00` row), `rhyme_row(c) = "er"`; for `SP` (row `127`), `rhyme_row(c) = None` (tracked separately as sign-to-sign, never conflated with Chinese rhyme).
- **Broad rhyme overlap (companion):** two Chinese characters overlap in `96..114` if they share any positive entry (`> 0`) in rows `96..114` (capturing graded near-rhymes such as `eng`/`ing` `0.62`, `an`/`ian` `0.42`, and `er`).
- **Continuous sound-sheet similarity (companion):** cosine similarity of stock `W["descriptors"][96:128, c]` (full sheet), `[96:115, c]` (rhymes), and `[115:126, c]` (onset + tone).

### Part (a) — Generated poems (`N = 400` paired seeds `50001..50400`)
All shifts are `stripped - stock`, with 95% paired poem-level bootstrap CIs (`B = 2,000`, `seed = 20261225`).
- **A1. Repetition (distinct bigrams per poem, `distinct / 80`, D06/D28):** bar `|delta| >= 0.014` and 95% CI excludes `0`.
- **A2. Stanza structure (`~` per poem, and mean complete stanza length, D01/D28):** bar `|delta| >= 10%` of `stock` mean and 95% CI excludes `0` (evaluated for each).
- **A3. Line-end character distribution (D15/D28 `FULL = {。, ？, ！, \n, ~}` rule):** unbiased cross-seed KL above chance (`kl_above`, checked against `kl_plain - mean_swap_kl` over `2,000` within-seed swaps). Bar: `kl_above >= 0.0050` nats AND swap permutation `p <= 0.01`.
- Secondary (reported, no verdict effect): lines/poem, chars/line, copy budget, next-char entropy (bits), top-10 line-end chars, exact D15 neighbouring line-end rhyme rate.

### Part (b) — Perplexity / mean log-prob per char
Reported in **mean log-prob per char (nats)**, **NLL (`-mean_lp`, nats/char)**, and **perplexity (`exp(NLL)`)**, with 95% paired bootstrap CIs (`B = 2,000`).
- **B1. Held-out `stock`-generated poems (`400` poems, `32,000` char targets):** `delta_lp = mean_lp(stripped) - mean_lp(stock)` (and `delta_nll = -delta_lp`). Bar: `|delta_nll| >= 0.020` nats/char, 95% CI excludes `0`; sound-specific iff `delta_nll` exceeds `>= 19/20` norm-matched tag controls (`p_ctrl <= 0.05`).
- **B2. Held-out `stripped`-generated poems (`400` poems, `32,000` char targets):** `delta_lp` and `delta_nll` comparing `stock` vs `stripped` reading `stripped`'s own output. Bar: `|delta_nll| >= 0.020` nats/char, 95% CI excludes `0`.
- **B3. Agents' surviving verse (`natural.txt`, 13 passages, reported separately):** `delta_lp` and `delta_nll` on all targets AND on in-vocabulary targets (excluding `＊`). Bar: `|delta_nll| >= 0.020` nats/char with 95% passage-bootstrap CI excluding `0`, sound-specific iff `p_ctrl <= 0.05` vs the 20 tag controls. (Small sample; reported separately and does not override pointer verdict.)
- Secondary: reading-only (`stripped_in`) vs writing-only (`stripped_out`) NLL shift on stock poems and `natural.txt`.

### Part (c) — Pointer induction exact-match rate (D09 machinery)
Primary analysis: **matched fixed text** (`400` stock-generated poems, `t = 20..79`, `24,000` query steps) so `stock`, `stripped`, and all 20 tag controls read the **exact same induction events** (pure reading isolation). Companion analyses: own-generated poems (`t = 20..79`), all positions (`t = 1..79` on stock poems), and `natural.txt` (`t >= 1`, reported separately).
- **Induction event:** query position `t` with `J_exact = [j for j in range(1, t + 1) if ids[j - 1] == ids[t]]` non-empty.
- **Exact-match hit:** pointer argmax `j* = argmax_{0 <= j <= t} copy[t, j]` satisfies `j* in J_exact`.
- **C1. Exact-match rate shift (matched stock poems, `t = 20..79`):** `delta_exact = rate(stripped) - rate(stock)`.
  - Bar: `|delta_exact| >= 2.0 pp` (`0.020`) with 95% paired poem-bootstrap CI excluding `0`.
  - Sound-specific iff `|delta_exact|` beats `>= 19/20` norm-matched tag controls (`p_ctrl = (1 + #{k: |ctrl_k| >= |sheet|}) / 21 <= 0.05`, i.e., `0` controls as large).
- Secondary: content-only exact-match rate (`position.2` removed), exact-match copy-mass share, D09 content-score advantage (nats), event-level disagreement rate `P(j*_stripped != j*_stock)`, breakdown by Chinese vs sign query `ids[t]`.

### Part (d) — THE KEY NUMBER: Sound-neighbor copy errors
For each induction event (`len(J_exact) >= 1`), let `j_last = max(J_exact)` be the most recent exact induction target position ("what followed the current char last time"), `c_target = ids[j_last]`, and `c_picked = ids[j*]`.

- **D1 (PRIMARY KEY NUMBER) — Target-side sound-neighbor copy error rate (matched stock poems, `t = 20..79`):**
  - Restrict to induction error steps (`j* not in J_exact`) that are true Chinese-character substitutions (`c_target in CH`, `c_picked in CH`, `c_picked != c_target`).
  - `R_sn`: share of these errors where `rhyme_row(c_picked) == rhyme_row(c_target)`.
  - `R_chance`: mean context availability over the same error events — for each error event, the fraction of distinct-char non-exact Chinese positions `{j <= t : j not in J_exact, ids[j] in CH, ids[j] != c_target}` that share `rhyme_row(c_target)`.
  - `E_sn = R_sn - R_chance` (excess sound-neighbor error rate over context chance).
  - **Key shifts:** `delta_R_sn = R_sn(stripped) - R_sn(stock)` and `delta_E_sn = E_sn(stripped) - E_sn(stock)` (in percentage points, 95% paired poem-level bootstrap CIs, `B = 2,000`).
  - **Preregistered bar for D1:** `|delta_R_sn| >= 2.0 pp` AND `|delta_E_sn| >= 2.0 pp`, with both 95% CIs excluding `0`.
  - **Sound-specificity bar for D1:** `|delta_E_sn|` exceeds all 20 norm-matched tag controls (`p_ctrl = (1 + #{k: |ctrl_k| >= |sheet|}) / 21 <= 0.05`).
  - **Baseline presence check (reported):** `stock` shows above-chance sound-neighbor errors if `E_sn(stock) >= +2.0 pp` with 95% CI excluding `0`.

- **Companion / mechanistic pointer tests (preregistered before running):**
  - **D1-own:** Target-side `R_sn` and `E_sn` comparing `stock` on stock's 400 poems vs `stripped` on stripped's 400 poems (`t = 20..79`), bar `|delta| >= 2.0 pp`, 95% CI excludes `0`.
  - **D1-common:** Target-side `R_sn` on the paired subset of matched-text events where **both** `stock` and `stripped` make a CH-to-CH distinct-char error (zero selection bias).
  - **D1-decomp & variants:** Full 5-way breakdown of all induction errors (`j* not in J_exact`) into: (1) same char (`c_picked == c_target`), (2) CH-CH same primary rhyme row, (3) CH-CH different primary rhyme row, (4) sign-to-sign (both row 127), (5) cross-type; plus `anyT` (matches any `c in {ids[j] : j in J_exact}`, `c_picked not in T_exact`), `broad` (any positive shared weight in `96..114`), and continuous cosine similarity in stock `W["descriptors"][96:128]`, `[96:115]`, and `[115:126]`.
  - **D2 (Selection-free soft target-side test, matched stock poems, `t = 20..79`):** Across ALL induction events where `c_target in CH` and context contains >=1 non-exact distinct-char same-rhyme CH candidate AND >=1 non-exact distinct-char diff-rhyme CH candidate:
    - Soft copy-mass excess on same-rhyme candidates (share of non-exact distinct-CH copy mass minus uniform context share): bar `|delta_mass_ex| >= 1.0 pp`, 95% CI excludes `0`, `p_ctrl <= 0.05`.
    - Learned content-score advantage (`mean(content[same_rhyme]) - mean(content[diff_rhyme])`, nats, removing `position.2`): bar `|delta_content| >= 0.05` nats, 95% CI excludes `0`, `p_ctrl <= 0.05`.
  - **D3 (Cue-side / predecessor sound-neighbor test, directly probing `k[j][:64]`, matched stock poems, `t = 20..79`):**
    - Argmax: on induction error steps (`j* not in J_exact`, `j* >= 1`) with `ids[t] in CH` and `ids[j*-1] in CH` (automatically `ids[j*-1] != ids[t]`), share where `rhyme_row(ids[j*-1]) == rhyme_row(ids[t])` minus context chance (`E_cue`). Bar: `|delta_E_cue| >= 2.0 pp`, 95% CI excludes `0`, `p_ctrl <= 0.05`.
    - Selection-free content-score advantage: across ALL induction events (`ids[t] in CH`) with >=1 cue-rhyme candidate (`j >= 1, ids[j-1] != ids[t], rhyme_row(ids[j-1]) == rhyme_row(ids[t])`) and >=1 cue-non-rhyme CH candidate, `mean(content[cue_rhyme]) - mean(content[cue_other])` in nats. Bar: `|delta_cue_content| >= 0.05` nats, 95% CI excludes `0`, `p_ctrl <= 0.05`.
  - **D4:** Same pointer metrics on `natural.txt` (small sample, reported separately) and `t = 1..79` / content-only robustness checks.
  - **D5:** Direct RMS perturbation of `embed` and pointer content scores (`stripped` vs `stock`, and vs the 20 tag controls).

## Verdict Rules (first rule that applies)
1. **`BLOCKED`:** Any gate below fails.
2. **`SUPPORTED`:** Primary key number **D1** (target-side sound-neighbor copy error shift on matched stock poems, `t = 20..79`) passes its bar (`|delta_R_sn| >= 2.0 pp` AND `|delta_E_sn| >= 2.0 pp`, both 95% CIs exclude `0`) **AND** is sound-specific (`p_ctrl <= 0.05` vs the 20 norm-matched tag controls).
3. **`PARTIALLY SUPPORTED`:** Either (i) D1 passes its `2.0 pp` bar (95% CIs exclude `0`) without sound specificity (`p_ctrl > 0.05`), OR (ii) D1 misses its bar while at least one other preregistered pointer test (**C1** exact-match rate, **D2** soft target-side mass/content score, or **D3** cue-side error/content score) passes its bar **AND** is sound-specific (`p_ctrl <= 0.05`).
4. **`NO STRUCTURE`:** D1 misses its bar AND no pointer test (C1, D2, D3) passes with sound specificity (`p_ctrl <= 0.05`). If the 95% CIs for D1 (`delta_E_sn`), D2 (`delta_mass_ex`, `delta_content`), and D3 (`delta_E_cue`, `delta_cue_content`) all lie strictly inside their preregistered bars, conclude **decorative geometry for the pointer (effects excluded at preregistered scale)**.

## Honest Prior Expectations (recorded before running)
Prior odds: `NO STRUCTURE` 70%, `PARTIALLY SUPPORTED` 20%, `SUPPORTED` 10%.
- (3a) Line-end KL and `~`/poem will pass their bars (matching D28's generic mass shift), while distinct bigrams stays inside `0.014`.
- (3b) Stock-poem NLL will rise by `~+0.037` nats/char and `natural.txt` by `~+0.03` nats/char, matching random tag controls (not sound-specific).
- (3c) Pointer exact-match rate will sit near `~0.80` in both conditions with `|delta_exact| < 2.0 pp`.
- (3d) Target-side and cue-side sound-neighbor copy error rates will sit near context chance in both `stock` and `stripped`, with shifts `< 2.0 pp` (CIs inside bar), pointing to decorative geometry in what the pointer reads.

## Gates (abort with `BLOCKED` on any failure)
1. **Weights integrity:** SHA-256 of `model.safetensors` equals `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` before AND after the run; `torch.get_num_threads() == 1`.
2. **Stock-match check:** Unedited fresh clone `stock` matches disk-loaded `Daughter.load()` `generate("~", 80, temperature=0.85, seed=s)` verbatim for seeds `1, 2, 3`, and our batched generator matches `stock.generate()` verbatim for seeds `1, 2, 3` and `50001..50005`.
3. **Mutation receipt:** Against a fresh load from disk, `stripped.W` differs **only** in tensor `"descriptors"` and **only** in rows `96..127`; all entries in `stripped.W["descriptors"][96:128]` are identically `0.0`; `stock.W` in memory remains bit-identical to disk; `stripped` is deterministic (seeds 1-3 twice), batched generator equals `stripped.generate()` on seeds `1..3` and `50001..50005`, and `stripped` differs from `stock` on at least one of seeds `1..3`.
4. **Single-pass vs step-by-step copy equivalence:** max abs difference in `cache["copy"]` over seeds `1..3` is `<= 1e-9` for both `stock` and `stripped`.
5. **Sound-sheet recovery check:** reconstructed sheet from `W["descriptors"][96:128]` has max abs error `< 1e-6`, matches `D15/sheet.tsv` (`max_diff < 1e-9`), and yields 372 unique `1.00` rhyme-row chars (`96..114`), 4 `er` chars, and 8 signs (`row 127`).
6. **Prior-brief anchors:**
   - Seeds `1..24`: mean copy budget `0.261` (D01/D09); D09 primary (`t = 20..79`) induction exact-match rate `0.808` on `1032` of `1440` steps.
   - Seeds `1..40`: intact NLL `2.384`, stripped delta `+0.039` (D15).
   - Seeds `1..20`: distinct bigrams `0.693`, entropy `4.295` bits (D06).

## Method & Discipline
- Python: `nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python` (torch CPU float64, `torch.set_num_threads(1)`, single process, `sys.dont_write_bytecode = True`, no installs, no numpy/sklearn).
- Output: `runs/20261225-neon1-D50/analyze.py` piped via `tee runs/20261225-neon1-D50/output.txt`. Every number reported in the brief must appear verbatim in `output.txt`.
- Ritual poem (last): one poem from stock model, seed `20261225` -> `runs/20261225-neon1-D50/poem.txt`.

## Deviations
- None at preregistration time. Any crash, bug fix, or post-hoc exploratory addition will be appended here with a timestamp, never silently edited.
- 2026-12-25 00:16 EST, after the first complete run (96.3 s, all 6 gates passed, preregistered verdict `PARTIALLY SUPPORTED`, first run preserved verbatim as `output-first-run.txt`). While the primary target-side key number **D1** was null and excluded inside `±2.0 pp` (`7.71% -> 7.48%`, `delta_E_sn = -0.23 pp [-1.02, +0.54]`, `p_ctrl = 0.4762`), the preregistered cue-side test **D3** (probing `k[j][:64]`) showed a large, sound-specific drop in selection-free cue-rhyme content advantage (`-0.1842 -> -0.3394` nats, `delta = -0.1552 nats [-0.1671, -0.1439]`, `0/20` controls, `p_ctrl = 0.0476`; same sign on `natural.txt`, `-0.2259 -> -0.4376` nats), and **C1** exact-match dropped `-1.87 pp` on Chinese queries while rising `+0.44 pp` on signs. Added `extra.py` (printed under `EXPLORATORY`, no effect on the preregistered code or verdict) to dissect the mechanism behind D3:
  - **E1 (Row-block & row-97 / particle isolation):** decompose `delta_cue_content = -0.1552` nats into rhymes-only (`96-114` zeroed) vs non-rhyme sound rows (`115-127` zeroed); check whether it survives excluding row 97 (`我/的/了`), excluding D15 particles, and per rhyme row across all 19 rows.
  - **E2 (Why baseline is negative: tag confound vs learned anti-collision):** on the exact 7,822 `elig_d3` events and across all `376 x 375` distinct Chinese pairs, compute tag cosine similarity (`rows 0-95`), learned `input.word` cosine similarity, sound-sheet cosine similarity (`96-127`), and direct pointer-head bilinear scores `q_first · k_first / sqrt(128)` to test whether `-0.3394` in `stripped` is a semantic/tag-distribution confound in poems (e.g., high-frequency row-97 pairs having disjoint tags) or learned anti-collision in `input.word`, and whether the intact sheet simply injects a positive `+0.155` nat self-matching bleed through `embed`.
  - **E3 (Chinese-only exact-match & self-match induction vs 20 tag controls):** compare C1 exact-match rate and exact-match content advantage on Chinese queries alone (`n = 10,828`) for `stripped`, `no_rhymes (96-114)`, `no_rest (115-127)`, and all 20 norm-matched tag controls, plus check whether `stripped` drops exact-match more for D15/D28 tag-twins (chars sharing exact tags `0-95` with another char) than non-twins.
- 2026-12-25 00:18 EST, closing entry: full run (`136.7 s`, zero crashes, peak RSS `1613 MB`) completed with all 6 gates passing and every preregistered line bit-for-bit identical to `output-first-run.txt` (verified by `diff -u`).


