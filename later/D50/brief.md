---
note_type: project-brief
project_id: daughter-eim1
brief_id: D50
date: 2026-12-25
run: runs/20261225-neon1-D50
tags: [project-brief, miso, daughter-eim1, runner-agy-neon]
---
# D50 — Is the sound sheet load-bearing?

**Question (preregistered):** rows `96-127` of `W["descriptors"]` encode a hand-authored
pronunciation sheet (same-rhyme AUC `0.998`, D15), yet zeroing them looks like generic
table mass on broad poem summaries (`p = 0.341` and `0.634`, D28) and rhyming primes
produce no novel rhyme propagation (D48). Is the sound sheet load-bearing in what she
*reads* — specifically in the pointer's induction copy choices (exact-match rate `0.808`,
D09)? When the pointer misses an exact induction target, does it land on a sound neighbor
sharing a rhyme row (`96-114`) with the exact target, and does stripping rows `96-127`
shift that error structure beyond norm-matched tag-row controls?

## Verified (run 20261225-neon1-D50: 400 paired poems/condition, seeds 50001..50400, n=80, temp 0.85, plus 20 norm-matched tag controls and 13 natural.txt passages)
- **Prereg verdict: `PARTIALLY SUPPORTED`** — split sharply between the two halves of the
  pointer key (`k[j] = [k_prev(x[j-1]), k_curr(x[j])]`):
  - **Key number (D1, target-side rhyme-row copy errors) — NULL, excluded inside `±2.0 pp`:**
    on matched stock poems (`t=20..79`), when the pointer misses an exact induction target
    and picks a distinct Chinese character, it lands on the exact target's primary rhyme
    row (`96-114`) **`7.71%` (`91 / 1181`) in stock vs `7.48%` (`92 / 1230`) when stripped**
    (context chance `7.63%` in both; excess `+0.07 pp [-1.30, +1.63]` vs `-0.15 pp
    [-1.62, +1.36]`). Shift: **`delta_R_sn = -0.23 pp [-1.06, +0.60]`** (`p_ctrl=0.5238`,
    `10/20` tag controls) and **`delta_E_sn = -0.23 pp [-1.02, +0.54]`** (`p_ctrl=0.4762`,
    `9/20` controls). Selection-free target-side soft copy mass (`n=8,478`) and content
    advantage are likewise non-specific (`delta_mass_ex = -0.19 pp [-0.26, -0.13]`,
    `delta_content = -0.0209 nats [-0.0312, -0.0120]`, both `4/20` controls, `p_ctrl=0.2381`).
  - **Cue-side induction key (D3, probing `k[j][:64]`) — REAL & SOUND-SPECIFIC, but
    *negative* (anti-collision):** across all `7,822` eligible induction events on matched
    stock poems, stripping rows `96-127` drops the pointer's cue-side rhyme-neighbor
    content advantage (`ids[j-1]` sharing a rhyme row with current char `ids[t]`) from
    **`-0.1842` to `-0.3394` nats**, a shift of **`-0.1552 nats [-0.1671, -0.1439]`**
    (bar `>=0.05` nats; **`0/20`** norm-matched tag controls reach it, **`p_ctrl=0.0476`**,
    controls median `+0.0089`, range `[-0.0433, +0.0437]`). Selection-free cue-rhyme soft
    copy mass drops `-0.97 pp [-1.07, -0.87]` (`9.29%` -> `8.31%`, chance `11.93%`), and
    argmax cue-rhyme errors fall further below chance from `5.26%` (`102/1940`, excess
    `-2.38 pp [-3.52, -1.20]`) to `4.18%` (`89/2129`, excess `-3.49 pp [-4.49, -2.48]`;
    `delta_E_cue = -1.12 pp [-1.77, -0.52]`, below `2.0 pp` bar, `2/20` controls,
    `p_ctrl=0.1429`).

| test (matched 400 stock poems, `t=20..79`) | stock | stripped | shift `[95% CI]` | tag controls (`p_ctrl`) | bar |
|---|---:|---:|---:|---:|---|
| **C1** exact-match rate (`n=17,370`) | `81.21%` | `80.21%` | `-1.00 pp [-1.23, -0.76]` | `2/20` (`0.1429`) | FAIL (`2.0 pp`) |
| **D1** target rhyme-row errors (raw) | `7.71%` | `7.48%` | `-0.23 pp [-1.06, +0.60]` | `10/20` (`0.5238`) | FAIL / excl. |
| **D1** target rhyme-row errors (excess) | `+0.07 pp` | `-0.15 pp` | `-0.23 pp [-1.02, +0.54]` | `9/20` (`0.4762`) | FAIL / excl. |
| **D2** target soft mass excess (`n=8,478`) | `-0.65 pp` | `-0.84 pp` | `-0.19 pp [-0.26, -0.13]` | `4/20` (`0.2381`) | FAIL (`1.0 pp`) |
| **D2** target content adv (`n=8,478`) | `-0.0467` | `-0.0676` | `-0.0209 [-0.0312, -0.0120]` | `4/20` (`0.2381`) | FAIL (`0.05`) |
| **D3** cue rhyme-row errors (excess) | `-2.38 pp` | `-3.49 pp` | `-1.12 pp [-1.77, -0.52]` | `2/20` (`0.1429`) | FAIL (`2.0 pp`) |
| **D3** cue content adv (`n=7,822`) | `-0.1842` | `-0.3394` | **`-0.1552 [-0.1671, -0.1439]`** | **`0/20` (`0.0476`)** | **PASS** |

- **Part (a) — Generated poems (`400` paired seeds `50001..50400`, replicating D28):**
  - `0` of `400` poems come out identical (median first diverging char: `5`).
  - **A1 distinct bigrams:** `0.6741` -> `0.6727`, delta `-0.0014 [-0.0153, +0.0128]` (bar `>=0.014` -> `False`).
  - **A2 stanza structure:** `~` per poem `3.520` -> `4.303`, delta `+0.783 (+22.2%) [+0.497, +1.073]` (bar `>=10%` -> `True`); complete stanza length `14.449` (`n=1400`) -> `12.558` (`n=1708`), delta `-1.891 (-13.1%) [-2.738, -1.075]` (bar `>=10%` -> `True`).
  - **A3 line-end char distribution:** KL above chance `+0.0372 [+0.0203, +0.0569]` (plain `0.0826`, swap chance `0.0486`, swap `p=0.0005`, bar `>=0.0050` -> `True`). Top line-ends shift from `你 14.4% 了 7.1% 來 6.9% 年 4.3% 的 4.1%` (`6,004` lines) to `你 12.6% 來 6.7% 年 6.1% 了 5.2% 我 4.0%` (`6,252` lines).
  - Secondary: entropy `4.178` -> `4.346` bits (`+0.168`), copy budget `0.2635` -> `0.2902` (`+0.0267`), lines/poem `15.010` -> `15.630` (`+0.620`), chars/line `3.637` -> `3.360` (`-0.277`), D15 neighbouring rhyme unchanged (`6.01%` vs `5.27%`, `delta_ex = -0.60 pp [-1.60, +0.36]`).
- **Part (b) — Perplexity & mean log-prob per char:**
  - **B1 held-out stock poems (`400` poems, `32,000` targets):** stock `mean_lp -2.3574` (`NLL 2.3574`, `ppl 10.563`) -> stripped `-2.3942` (`NLL 2.3942`, `ppl 10.959`); `delta_nll = +0.0368 [+0.0343, +0.0393]` (`1.0375x`; writing-only `+0.0252` vs reading-only `+0.0100`). Ordinary vs controls: `6/20 >= sheet` (`p_ctrl=0.3333`, controls median `+0.0282`).
  - **B2 held-out stripped poems (`400` poems, `32,000` targets):** stock `mean_lp -2.5030` (`ppl 12.220`) vs stripped `-2.4844` (`ppl 11.994`), `delta_nll = -0.0186 [-0.0210, -0.0161]` — stripped reads its own poems better.
  - **B3 agents' surviving verse (`natural.txt`, reported separately — small sample, `13` passages):**
    - ALL targets (`n=292`, incl. `＊`): stock `mean_lp -3.3160` (`ppl 27.550`) -> stripped `-3.3418` (`ppl 28.270`), `delta_nll = +0.0258` (`passage 95% [-0.0083, +0.0473]`, `token 95% [-0.0041, +0.0565]`; reading-only `+0.0255` vs writing-only `-0.0004`; `9/20` controls `>= sheet`, `p_ctrl=0.4762`).
    - IN-VOCAB targets (`n=262`, excl. `＊`): stock `mean_lp -3.3794` (`ppl 29.352`) -> stripped `-3.4145` (`ppl 30.402`), `delta_nll = +0.0352` (`passage 95% [-0.0000, +0.0630]`, `token 95% [+0.0035, +0.0668]`).
- **Part (c) & (d) — Pointer details & robustness:**
  - **C1 exact-match:** `81.21%` (`14,106/17,370`) -> `80.21%` (`13,932/17,370`), `-1.00 pp [-1.23, -0.76]` (`2/20` controls, `p_ctrl=0.1429`); argmax flips on `7.02%` of events (`5/20` controls `>= sheet`); content-only `83.77%` -> `82.75%` (`-1.02 pp`); exact-match copy mass `58.42%` -> `57.66%` (`-0.75 pp`); exact-match content advantage `+4.014` -> `+3.973` nats (`-0.0418`); own-generated poems `81.21%` -> `79.93%` (`-1.28 pp [-2.27, -0.27]`); all `t=1..79` `81.29%` -> `80.32%` (`-0.96 pp`). Splits by query type: Chinese (`n=10,828`) `81.19%` -> `79.31%` (`-1.87 pp`), signs (`n=6,542`) `81.24%` -> `81.69%` (`+0.44 pp`).
  - **D1 5-way breakdown of all induction errors (`3,264` stock / `3,438` stripped):** same-char `12.68%` / `12.71%`, CH-CH same-rhyme `2.79%` / `2.68%` (`-0.11 pp`), CH-CH diff-rhyme `33.39%` / `33.10%`, sign-sign(row 127) `2.30%` / `2.21%`, cross-type `48.84%` / `49.30%`.
  - **D1 variants all null:** paired both-error events (`n=1,081`) `7.59%` -> `7.31%` (`-0.28 pp [-0.74, +0.09]`); own-generated poems `7.71%` -> `6.27%` (`delta_E_sn = -1.43 pp [-3.26, +0.37]`); `anyT` `delta_E = -0.81 pp [-1.62, -0.04]`; broad rhyme `96-114` `-0.18 pp [-1.47, +1.13]`; content-only `-0.21 pp [-1.13, +0.69]`; `t=1..79` `-0.17 pp [-0.90, +0.54]`; continuous sound-sheet cosine excess `96-127` `-0.0007 [-0.0086, +0.0068]` (`96-114` `-0.0018`, `115-125` `-0.0012`).
  - **D4 `natural.txt` pointer (small, separate):** `126/279` induction events, exact-match `66.67%` (`84/126`) -> `68.25%` (`86/126`); D1 target-rhyme `1/2` (`50.00%`) in both; D3 cue-rhyme `0/22` vs `0/24`; selection-free D3 cue content advantage moves in the exact same negative direction as poems (`-0.2259` -> `-0.4376` nats, `n=41`).
  - **D5 direct perturbation:** `embed` RMS shifts `0.0160` (`21.27%` of stock `0.0753`, `0/20` controls `>= sheet`); centered pointer content-score RMS shifts `0.2139` nats (`7/20` controls `>= sheet`, median `0.1853`).
- **Exploratory (`E1-E3`, post-hoc, logged in `PREREG.md` Deviations; no effect on verdict):**
  - **E1 (100% the 19 rhyme rows `96-114`, not row 97 or particles):** zeroing only rows `96-114` reproduces and strengthens D3 (`delta = -0.1816 nats [-0.1914, -0.1726]`), while zeroing `115-127` shifts it slightly up (`+0.0276 [+0.0224, +0.0330]`). Excluding row `97` (`我/的/了`, `delta -0.0090`) widens the drop to `-0.2511 [-0.2680, -0.2332]` (`n=4724`), and excluding both row `97` and particles gives `-0.2483 [-0.2659, -0.2297]` (`-0.0133` -> `-0.2616`). `15` of `16` rhyme classes with `n>=20` shift negative.
  - **E2 (mechanism — learned anti-collision in `input.word`):** there is no tag confound on the `7,822` D3 events (tag cosine diff `-0.0009`; shared tags `0.601` vs `0.593`; stratifying `0` vs `>=1` shared tags keeps `-0.1249` / `-0.1373` nats). Instead, the pointer's self-matching bilinear form `q_first · k_first / sqrt(128)` applied to the sound projection alone (`input.meaning[:, 96:128] @ SND`) injects a massive **`+1.6312` nat** same-rhyme bleed on poem events (`+1.6596` unweighted across all `141,000` distinct Chinese pairs). Training counter-pushed same-rhyme characters *apart* in **`input.word`**: `input.word` cosine is negative for same-rhyme pairs (`-0.0451` vs `-0.0036`, diff `-0.0415` on poem events; `-0.0083` vs `+0.0049`, diff `-0.0133` unweighted across all `141,000` pairs), giving `q_first · k_first (input.word only)` a **`-0.2277` nat** penalty on poem events (`-0.0374` unweighted). Stripping rows `96-127` removes the frozen positive rhyme bleed and leaves that learned anti-collision unopposed (`-0.1842` -> `-0.3394` nats).
  - **E3 (Chinese-only exact-match & tag-twins):** on Chinese queries alone (`n=10,828`), stripping drops exact-match `-1.875 pp` (`rhymes-only -1.330`, `rest-only -0.646`; `1/20` tag controls as large, median `-0.379 pp`). Tag-twins (`90` chars, `271` queries) drop `-2.583 pp` (`3/20` controls), close to non-twins (`-1.857 pp`).
- **Gates:** all `6` passed — weights sha256 `7a1e5c2a1074...6ba90` unchanged pre- and post-run; seeds `1-3` exact clone/batched/disk match (`5 of 5` on probe `50001..50005`); mutation receipt confirmed only `descriptors` rows `96..127` (`12,288` of `49,152` entries) zeroed; single-pass vs step-by-step copy diff `<= 2.50e-15`; sound-sheet recon error `5.59e-08` (`0.00e+00` vs `D15/sheet.tsv`); anchors exact (D01/D09 budget `0.261`, D09 `1032` events & `0.808` exact-match, D15 `2.384` & `+0.039`, D06 `0.693` & `4.295`).

## What it means
The sound sheet is **not** load-bearing for sound-neighbor copying, and it is **not**
purely invisible geometry either — it is **frozen input noise that training learned to
cancel inside the induction circuit**.

On the target side (`D1`, `D2`), the pointer shows zero rhyme-neighbor error structure
(`7.71%` vs `7.63%` chance in stock; `7.48%` stripped; `-0.23 pp` shift). She never
reaches for a rhyming substitute when induction misses. On the cue side (`D3`, `E1-E2`),
the frozen rhyme rows (`96-114`) sit inside `embed`, so the pointer's self-matching
induction head (`q_first · k_first`) inevitably bleeds positive similarity across distinct
characters sharing a rhyme row (`+1.6312` nats from the sound projection alone). Because
she is an exact-character copier, not a rhymer, gradient descent pushed same-rhyme
characters *apart* in `input.word` (`-0.0415` cosine on poem events, `-0.0133` across all
`141,000` distinct pairs) — which also explains D15's unremarked finding that rhyme AUC in
`input.word` is `0.470`, *below* `0.500`. In the intact model, this learned anti-collision
slightly over-cancels the sound sheet's bleed (`-0.1842` nats; cue-rhyme errors suppressed
to `5.26%` vs `7.63%` chance); stripping rows `96-127` takes away the positive bleed and
exposes the unopposed anti-collision (`-0.3394` nats, `delta = -0.1552`, `0/20` controls,
`p_ctrl=0.0476`; cue-rhyme errors drop further to `4.18%`).

Together with D15, D28, and D48, this closes the case on the pronunciation sheet: its
broad poem and perplexity effects are generic descriptor mass (matching norm-matched tag
controls), its target-side pointer error structure is flat zero, and its one genuinely
sound-specific trace in what she reads is *defensive anti-collision* learned to protect
exact-character induction from homophonic interference.

## Open questions
- **Scaling rows `96-114` up (`2x` or `4x`) instead of zeroing (D28 / D48 open question):**
  because `input.word` only cancels the sheet at `1x` gain (`norm 0.5`), doubling or
  quadrupling `W["descriptors"][96:115]` should overwhelm the `-0.2277` nat learned
  anti-collision and flip D3 cue-side errors *positive* (making the pointer actively confuse
  rhyming triggers in `k[j][:64]`). That is a clean, falsifiable prediction of E2.
- **Does `output.word` show the same anti-collision (`D15` rhyme AUC `0.475 < 0.50`)?**
  D15 reported below-chance rhyme AUC in both `input.word` (`0.470`) and `output.word`
  (`0.475`). Checking whether `output.word` pushes same-rhyme characters apart to undo
  unwanted `output.meaning[:, 96:115]` bleed would test if the same defensive geometry
  operates on the writing side.
- **Why did row `97` (`我/的/了/...`) show almost zero D3 shift (`-0.0090` nats) while
  14 other negative rhyme rows dropped `-0.056` to `-0.486` nats?** Row `97` contains the highest-frequency
  pronoun and particles in the corpus; checking `input.meaning[:, 97]`'s norm or projection
  into `pointer.q / pointer.k` would show whether training specifically zeroed out row `97`
  in `input.meaning` instead of compensating in `input.word`.
