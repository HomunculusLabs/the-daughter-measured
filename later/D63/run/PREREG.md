# PREREG — D63: Anti-collision replication (D50 strip anchor & E2 mechanism)

- **Card:** `D63`
- **Run directory:** `runs/20261225-xmas-D63`
- **Engine:** `agy gemini-4-neon` (independent clean-room code re-implementation + independent verification)
- **Written:** 2026-12-25 EST, **before** `analyze.py` or `verify.py` exists and **before** any measurement is executed.
- **Freeze policy:** This file is frozen immediately upon creation; its SHA-256 is computed before any run and logged verbatim in `output.txt` and `verify.txt`. Zero silent edits; any post-freeze change would invalidate the freeze hash.

## Reference & Path Note
- **Original finding being replicated:** D50 ("Is the sound sheet load-bearing?"), specifically the strip anchor (Chinese-query exact-match drop and cue-side pointer discrimination drop when descriptor rows `96-127` are zeroed) and E2 (learned anti-collision in `input.word` opposing the frozen sound sheet's positive same-rhyme bleed in the pointer key).
- **Path note:** The task prompt names `runs/20261225-wave7-D50/`, which does not exist on disk. The actual and unique D50 run directory on disk is `runs/20261225-neon1-D50/` (`PREREG.md`, `analyze.py`, `extra.py`, `output.txt`, `poem.txt`), paired with `Briefs/D50 - is the sound sheet load bearing.md`. Note that `20261225-neon1-D50` was itself executed on the `agy` neon runner; D63 replicates its findings via a completely independent clean-room re-implementation (`analyze.py`) and an independent raw-tensor re-derivation (`verify.py`) directly from the read-only weights.
- **Read-only weights:** `~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors`
  - Required SHA-256 (verified pre-run and post-run): `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`
- **Read-only descriptor reference:** `Sources/descriptor-sheet/sheet.tsv`
- **Compute discipline:** `~/Projects/daughter-eim1/.venv/bin/python` (CPU `torch.float64`, `torch.set_num_threads(1)`, `PYTHONDONTWRITEBYTECODE=1`, `sys.dont_write_bytecode = True`), invoked via `nice -n 15 taskset -c 8-15`. All writes strictly inside this run directory.

## Subject & Mechanism Under Test
The Daughter is a 638,976-parameter character-level poetry transformer (`vocab = 384`, `width = 128`, `layers = 2`, `heads = 2`, `period = 128`) whose token embeddings combine a trained character-specific table with a projection of a frozen 128-row descriptor table:
$$\text{embed} = \left(W_{\text{input.word}} + W_{\text{input.meaning}} W_{\text{descriptors}}\right)^\top \in \mathbb{R}^{384 \times 128}$$
Rows `0..95` of `W["descriptors"]` encode 96 binary semantic/grammatical tags; rows `96..127` encode a frozen two-decimal pronunciation sheet (`96..114`: 19 primary rhyme rows; `115..122`: onset/medial; `123..125`: tones; `126`: toneless particles; `127`: 8 punctuation/sign tokens `~ ＊ 。 ⏎ ， ␣ ？ ！`).

In the copy pointer head, the first half of key `k[j]` (`[:64]`) comes from the preceding position's normalized hidden state `x[j-1]` and is dotted with the first half of query `q[t]` (`[:64]`) from `x[t]`, scaled by `1/sqrt(128)`, plus the positional table `position.2[t, j]`. Because the pointer scores depend only on `x` (hence `embed`, never `unembed`), evaluating `stock` and `stripped` (`W["descriptors"][96:128] = 0`) on the exact same fixed text isolates pure reading with zero `unembed` confound.

D50's core mechanistic discovery (E2) is that the frozen rhyme rows (`96..114`) inside `embed` inject a large positive same-rhyme bleed (`+1.6312` nats) into the pointer's cue-matching bilinear form `q_first · k_first / sqrt(128)`, and gradient descent learned to actively push same-rhyme characters **apart** in `input.word` (negative cosine `-0.0451` vs `-0.0036` for non-rhyme controls, yielding a `-0.2277` nat penalty in `q_first · k_first`). Removing rows `96..127` strips the positive bleed, leaves the learned anti-collision unopposed, lowers cue-side discrimination (by `-0.1552` nats across all eligible events and `-0.2511` / `-0.2483` nats excluding row 97 / row 97 + particles), and drops exact-match induction on Chinese queries by `-1.875 pp`.

## Pre-Measurement Integrity Gates (all required; any failure -> `FAILED`)
1. **G1 — Weights & threads:** SHA-256 of `model.safetensors` equals `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` at both start and end of execution; `torch.get_num_threads() == 1`.
2. **G2 — PREREG freeze:** `PREREG.md` SHA-256 is computed from disk and printed verbatim in `output.txt`.
3. **G3 — Sound-sheet recovery from raw weights:** Reconstruct the `32 x 384` two-decimal pronunciation sheet directly from stock `W["descriptors"][96:128]` via least-squares inversion of the column-normalization and row-centering transform. Required: reconstruction max abs error `< 1e-6`; max abs difference against `Sources/descriptor-sheet/sheet.tsv` `< 1e-9`; exact partition into `8` sign/punctuation tokens (`SP`, row 127 = `1.00`), `376` Chinese characters (`CH`), of which `372` have a unique `1.00` in rows `96..114` (`rhyme_cls = 96..114`) and `4` `er` characters (`兒 而 耳 二`) have `0.60` on row 97 and `0.48` on row 100 (`rhyme_cls = 115`).
4. **G4 — Clean-room model, mutation receipt, and score identity:**
   - Fresh in-memory clones: `stock` (unedited) and `stripped` (`W["descriptors"][96:128, :] = 0.0`, nothing else changed). Verify `stripped` differs from fresh disk weights **only** in `"descriptors"`, **only** in rows `96..127` (`12,288` of `49,152` entries), all entries in `96..127` are identically `0.0`, and `stock` tensors remain bit-identical to disk.
   - Clean-room forward and generator match canonical `Daughter.load()` (`daughter.py`) verbatim on seeds `1, 2, 3` and `50001..50005` (`max |lp_diff| <= 1e-12`, `max |copy_diff| <= 1e-12`, identical generated strings).
   - Centered pointer content score computed from `log(copy) - position.2` matches direct `q @ k^T / sqrt(128)` (centered over `0..t`) to `<= 1e-11`.

## Replication Procedure

### Fixed Corpus & Evaluation Setup (100% deterministic)
- Generate `N = 400` poems from `stock` with prompt `"~"`, `n = 80` generated chars (`ids` shape `[400, 81]`, prefix input `ids[:, :80]`), `temperature = 0.85`, fixed seeds `50001..50400` (`torch.Generator().manual_seed(s)`), CPU `float64`, `torch.set_num_threads(1)`.
- Run forward passes on the **exact same** `400` stock-generated sequences `ids[:, :80]` for:
  - `stock` (intact)
  - `stripped` (rows `96..127` zeroed)
  - Companion row-block ablations: `no_rhymes` (rows `96..114` zeroed), `no_rest` (rows `115..127` zeroed)
  - Specificity controls: `K = 20` norm-matched random tag-row controls (rows from `0..95` selected via `torch.Generator().manual_seed(50900 + k)` taking the prefix of `randperm(96)` whose cumulative squared Frobenius norm is closest to `||W["descriptors"][96:128]||_F^2`, exact D15/D28/D50 control rule).
- Evaluate query positions `t = 20..79` (`24,000` queries total).
- At each query `t`:
  - Exact induction set: `J_exact(t) = { j in 1..t : ids[j-1] == ids[t] }`.
  - Induction event: `|J_exact(t)| >= 1`.
  - Exact-match hit: `j* = argmax_{0 <= j <= t} copy[t, j]` satisfies `j* in J_exact(t)`.
  - Centered pointer content score: `content[t, j] = (log(copy[t, j]) - position.2[t, j]) - mean_{0 <= u <= t}(log(copy[t, u]) - position.2[t, u])`.
  - Cue-side (`D3`) eligible event (`elig_d3`): induction event with `ids[t] in CH`, at least one non-exact cue-rhyme position `M_cue_rhyme = { j in 1..t : j not in J_exact(t), ids[j-1] in CH, rhyme_cls[ids[j-1]] == rhyme_cls[ids[t]] }`, and at least one non-exact cue-other position `M_cue_other = { j in 1..t : j not in J_exact(t), ids[j-1] in CH, rhyme_cls[ids[j-1]] != rhyme_cls[ids[t]] }`.
  - Event-level cue-side content advantage (discrimination): `adv(b, t) = mean_{j in M_cue_rhyme} content[t, j] - mean_{j in M_cue_other} content[t, j]`.

---

## PHASE 1 — ANCHOR TARGETS & TOLERANCES (must pass before Phase 2 counts)

Because generation and inference on CPU `float64` with `threads=1` are fully deterministic, every integer event count must match bit-for-bit (zero tolerance), and every floating-point rate/score must match D50's printed value within the display-rounding bound of D50's `output.txt` (`<= 0.001 pp` for 3-decimal percentages — stricter than a single flipped event out of `10,828`, since `1/10828 = 0.0092 pp` — and `<= 0.0001 nats` for 4-decimal nat values, allowing only `±0.00005` rounding of D50's printed decimals plus `~1e-12` float64 noise).

### Anchor A1 — Pointer exact-match change when stripping rows `96..127`
- **Primary target (Chinese queries, `ids[t] in CH`, D50 E3 / C1):**
  - Event count: `n_ind_ch == 10,828` (exact)
  - `stock`: `81.188%` (`±0.001 pp`)
  - `stripped`: `79.313%` (`±0.001 pp`)
  - **`delta_exact_ch = stripped - stock`:** target **`-1.875 pp`**, tolerance **`<= 0.001 pp`**
- **Companion exact-match anchors (also required exact / within display rounding):**
  - Overall (`C1`, all queries): `n_ind == 17,370`, `stock` hits `== 14,106` (`81.21%`), `stripped` hits `== 13,932` (`80.21%`), `delta = -1.00 pp` (`±0.01 pp`).
  - Sign queries (`ids[t] in SP`): `n_ind_sp == 6,542`, `stock = 81.244%`, `stripped = 81.688%`, `delta = +0.443 pp` (`±0.001 pp`).
  - Row-block split (CH queries): `no_rhymes (96..114)` `delta = -1.330 pp`, `no_rest (115..127)` `delta = -0.646 pp` (`±0.001 pp`).

### Anchor A2 — Pointer cue-side discrimination change (`D3` / `E1`)
In D50, the cue-side pointer discrimination shift is `-0.1552 nats` over all `elig_d3` events and `-0.2511 nats` excluding row 97 (`-0.2483 nats` excluding row 97 and D15 particles `{了,呢,啊,呀,嗎,吧,啦,嘛,也,兮,的,著,過,麼}` — both `-0.25 nats` to 2 d.p.). All three are anchored:
- **A2.1 — All `elig_d3` (`D3` primary):**
  - Event count: `n_d3 == 7,822` (exact)
  - `stock = -0.1842 nats`, `stripped = -0.3394 nats`, **`delta = -0.1552 nats`** (all `±0.0001 nats`)
- **A2.2 — Excluding row 97 (`E1`, primary `-0.25 nats` anchor):**
  - Event count: `n_excl97 == 4,724` (exact)
  - `stock = -0.0775 nats`, `stripped = -0.3286 nats`, **`delta = -0.2511 nats`** (all `±0.0001 nats`; rounds to `-0.25 nats`)
- **A2.3 — Excluding row 97 and D15 particles (`E1`, companion `-0.25 nats` anchor):**
  - Event count: `n_excl97_part == 4,418` (exact)
  - `stock = -0.0133 nats`, `stripped = -0.2616 nats`, **`delta = -0.2483 nats`** (all `±0.0001 nats`; rounds to `-0.25 nats`)
- **Companion specificity & row-block checks (logged, verifying mechanism):**
  - `no_rhymes (96..114)` on all `elig_d3`: `delta = -0.1816 nats`; `no_rest (115..127)`: `delta = +0.0276 nats` (`±0.0001 nats`).
  - `20` norm-matched tag controls on `delta_d3_all`: `0/20` as large (`p_ctrl = 0.0476`); on `delta_exact_ch`: `1/20` as large.

**Anchor pass rule:** Phase 1 **PASSES** iff G1–G4 all pass AND all A1 and A2 targets above land within their preregistered deterministic tolerances.

---

## PHASE 2 — REPLICATION TARGETS & TOLERANCES (D50 E2 anti-collision)

For any character representation matrix $E \in \mathbb{R}^{384 \times 128}$, define the direct embedding-level first-half pointer bilinear score matrix $B(E) \in \mathbb{R}^{384 \times 384}$:
$$H = \frac{E}{\sqrt{\frac{1}{128}\sum_{d=1}^{128} E_{\cdot, d}^2 + 10^{-6}}}, \quad Q_{\text{first}} = (H W_{\text{pointer.q}}^\top)_{:, :64}, \quad K_{\text{first}} = (H W_{\text{pointer.k}}^\top)_{:, :64}, \quad B(E) = \frac{Q_{\text{first}} K_{\text{first}}^\top}{\sqrt{128}}$$
For any column-indexed matrix $M \in \mathbb{R}^{D \times 384}$, define pairwise cosine similarity $\text{Cos}(M) = U^\top U$ where $U_{\cdot, c} = M_{\cdot, c} / \max(\|M_{\cdot, c}\|_2, 10^{-12})$.

Each pairwise matrix $S \in \mathbb{R}^{384 \times 384}$ is averaged over the exact `7,822` `elig_d3` events (`vr = mean_{j in M_cue_rhyme} S[ids[t], ids[j-1]]`, `vo = mean_{j in M_cue_other} S[ids[t], ids[j-1]]`, averaged over `elig_d3`, matching D50 E2(a)), and ALSO evaluated unweighted across all `376 x 375 = 141,000` distinct Chinese character pairs (`7,500` same-rhyme vs `133,500` diff-rhyme, pure-weight check matching D50 E2(b)).

### Target P2(a) — Sound-sheet same-rhyme bleed in the pointer's key
- Representation: $E_{\text{sound}} = (W_{\text{input.meaning}}[:, 96:128] \, W_{\text{descriptors}}[96:128, :])^\top$
- **Primary target (on `7,822` `elig_d3` events):**
  - `rhyme = +1.4945 nats`, `other = -0.1367 nats`, **`diff = +1.6312 nats`**
  - **Deterministic tolerance:** `<= 0.0001 nats` on `diff` (and on `rhyme`, `other`).
- **Pure-weight companion check (`141,000` distinct CH pairs, `7,500` same-rhyme / `133,500` diff-rhyme):**
  - `same_rhyme = +1.5695 nats`, `diff_rhyme = -0.0902 nats`, `diff = +1.6596 nats` (`±0.0001 nats`).

### Target P2(b) — Learned `input.word` pushes same-rhyme characters apart
- Representation: $W_{\text{input.word}} \in \mathbb{R}^{128 \times 384}$, $E_{\text{iword}} = W_{\text{input.word}}^\top$
- **Sub-target P2(b.1) — `input.word` cosine similarity (on `7,822` `elig_d3` events):**
  - `rhyme = -0.0451`, `other = -0.0036`, **`diff = -0.0415`**
  - **Deterministic tolerance:** `<= 0.0001` on `rhyme`, `other`, and `diff`.
  - Pure-weight companion check (`141,000` distinct CH pairs): `same_rhyme = -0.0083`, `diff_rhyme = +0.0049`, `diff = -0.0133` (`±0.0001`).
- **Sub-target P2(b.2) — `direct q_first · k_first (input.word only)` nat penalty (on `7,822` `elig_d3` events):**
  - `rhyme = -0.1536 nats`, `other = +0.0742 nats`, **`diff = -0.2277 nats`**
  - **Deterministic tolerance:** `<= 0.0001 nats` on `rhyme`, `other`, and `diff`.
  - Pure-weight companion check (`141,000` distinct CH pairs): `same_rhyme = -0.0223 nats`, `diff_rhyme = +0.0152 nats`, `diff = -0.0374 nats` (`±0.0001 nats`).

### Companion E2 Mechanistic Controls (reported in `output.txt`)
- Remaining E2(a) & E2(b) decompositions: `tag cosine (0-95)` (`diff -0.0009`), `sound cosine (96-127)` (`diff +0.8653`), `full embed cosine (stock)` (`diff +0.0367`), `full embed cosine (stripped)` (`diff -0.0455`), `direct q_first · k_first` on `stock embed` (`+0.1367`), `stripped embed` (`-0.1541`), and `tags proj only` (`-0.0480`).
- Tag-confound controls E2(c)–(d): mean shared binary tags (`0.601` vs `0.593`) and tag-overlap stratification (`0 shared tags`, `n=5,883`: `-0.1249 nats`; `>=1 shared tags`, `n=4,500`: `-0.1373 nats`).

---

## Decision / Verdict Rules (first rule that applies)
1. **`FAILED`:** Any pre-measurement gate (G1–G4) fails OR Phase 1 ANCHOR fails (either A1 or A2 lands outside its preregistered deterministic tolerance). Phase 2 does not count if the anchor fails; report the anchor failure plainly.
2. **`REPLICATED`:** Phase 1 ANCHOR passes AND BOTH Phase-2 targets pass within preregistered deterministic tolerances — P2(a) (`+1.6312 nats` bleed within `±0.0001`) AND P2(b) (both P2(b.1) `input.word` cosine `-0.0451` vs `-0.0036`, `diff -0.0415`, and P2(b.2) `-0.2277 nats` penalty, all within `±0.0001`).
3. **`PARTIALLY`:** Phase 1 ANCHOR passes, and exactly one of P2(a) or P2(b) passes within preregistered tolerance while the other deviates.
4. **`FAILED (Phase 2)`:** Phase 1 ANCHOR passes, but BOTH P2(a) and P2(b) deviate outside preregistered tolerances.

## Deliverables (all strictly inside this run directory)
1. `PREREG.md` (this frozen document)
2. `analyze.py` (clean-room re-implementation, not a copy of D50's code)
3. `output.txt` (complete numeric output, PREREG SHA-256, pre/post weights SHA-256, gate receipts, verdict)
4. `verify.py` and `verify.txt` (independent raw-tensor re-derivation of every Phase-1 and Phase-2 number, PREREG/weights/deliverable integrity checks, ending `ALL PASS`)
5. `index_line.txt` (one line: card, verdict, key numbers)
6. `poem.txt` (stock Daughter ritual poem, prompt `"~"`, `n=80`, `temperature=0.85`, `seed=20261225`)

## Deviations
- None.
