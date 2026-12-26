# PREREG — D64: Independent-Engine Replication of D48 ("Rhyme by echo" Null & Seed-Coupling Collapse)

- **Run directory:** `runs/20261225-xmas-D64`
- **Card:** `D64` (daughter-lane independent-engine replication child)
- **Engine:** `agy gemini-4-neon` (CPU torch, `torch.set_num_threads(1)`, `nice -n 15 taskset -c 8-15`)
- **Date:** 2026-12-25 (frozen and sha256-hashed BEFORE running any generation or measurement)
- **Target replicated:** Run `20261225-neon1-D48` (`PREREG.md`, `analyze.py`, `output.txt`)
- **Subject (read-only):** The Daughter (638,976-param poetry model, 384-char vocab), loaded from `~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors`. Expected sha256 (verified at start AND end): `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`.

## Question & Replication Scope
Run `20261225-neon1-D48` tested whether handing the Daughter rhyming line-end couplets on the page (four consecutive clause-ends sharing a primary rhyme row from `96-114` of her descriptor table) causes her to propagate rhyme in 80-character continuations. D48 reported two headline findings:
1. **Headline Null (D48 T1, coupled seeds `4801..4810`):** Across 24 matched prime pairs × 10 seeds (`240` rhyming continuations `R` vs `240` character-multiset-matched non-rhyming controls `C`), subsequent within-stanza neighbouring distinct-character line-ends shared a rhyme row `6.41%` (`175/2729`) of the time under `R` vs `4.74%` (`127/2682`) under `C` (`Δ_pair = +1.68 pp`, 95% CI `[+0.39, +2.89]`, shuffled-row `p_shuf = 0.2044`), failing D48's preregistered propagation bar (`R >= 8.5%`, `R - U >= +2.0 pp`, `R - C >= +1.5 pp` with CI `> 0`, `p_shuf <= 0.01`) and yielding verdict **NO STRUCTURE**.
2. **Seed-Coupling Collapse (D48 E1, independent per-prime seeds):** Because Phase 1 shared seeds `4801..4810` across all 24 primes, cross-prime RNG coupling inflated the apparent `R - C` gap. Re-running with independent per-prime seeds (`480000 + 100*prime_idx + s_idx`, paired `R` vs `C` within each prime) caused the `+1.68 pp` gap to collapse to `+0.03 pp` (`R = 6.59%` [`177/2684`] vs `C = 6.56%` [`179/2728`], 95% CI `[-1.40, +1.35]`, `p_shuf = 0.1399`).

Card **D64** independently re-implements the sound-sheet recovery, batched autoregressive generation, line-end extraction, prime-cluster bootstrap, and shuffled-row permutation test from scratch in `analyze.py`, and executes:
- **Phase 1 (Anchor):** Exact-budget reproduction of D48 T1 (coupled seeds `4801..4810`, `240 R + 240 C` + `240 U` unprimed baseline poems).
- **Phase 2 (Replication):** Exact-budget reproduction of D48 E1 (independent per-prime seeds `480000 + 100*prime_idx + s_idx`, `240 R + 240 C`), re-deriving both coupled-seed and independent-seed numbers with our own generation code.
- **Planned Secondary Robustness Checks** (reported cleanly without altering primary verdict rules):
  - **Phase 2b (Fresh unseen independent seeds):** `240 R + 240 C` on brand-new independent per-prime seeds (`640000 + 100*prime_idx + s_idx`, never used in D48) to verify the independent-seed null out-of-sample.
  - **Phase 2c (D48 E2 clause-identical cross-family control `C_x`):** `230` continuations on the 23 4-char primes using cyclically permuted identical clauses (eliminating `C`'s clause-inversion NLL gap) on the Phase 2 independent seeds.
  - **Secondary D48 T2 & Stanza-0 & Verbatim-vs-Novel checks:** Re-deriving target-row propagation `P(row(c) == r*)` and its prime-end echo vs truly-novel same-row decomposition under Phase 1, Phase 2, and Phase 2b.

## Exact Operational Definitions
1. **Direct Sound-Sheet Recovery from `W["descriptors"][96:128]`:**
   - No external sheet file is required to define rhyme classes. From `SND = W["descriptors"][96:128]` (shape `[32, 384]`, `float64`), the 8 non-Chinese signs (`~ ＊ 。 \n ， ␣ ？ ！`) are identified (verified to coincide with the 8 tokens whose row-127 entry is positive/maximal) and the remaining `376` tokens are Chinese characters (`CH`).
   - Solving the exact least-squares sphere-center inversion (`2 SND_j^T rho + c0 = -||SND_j||^2`, recovering `B = SND + rho`, rescaling by `1 / (-B[31, CH] * 377)`, restoring the row mean, and rounding to 2 decimals) recovers the frozen `32 × 384` pronunciation sheet directly from the model weights. Reconstruction error against raw `SND` must be `< 1e-6`.
   - Each of the `372` Chinese characters with a unique `1.00` entry in rows `96..114` is assigned its primary rhyme row `r ∈ {96, ..., 114}`. The `4` `er` characters (`兒 而 耳 二`), which carry no `1.00` row in `96..114`, receive a dedicated 20th class `-1`. The `8` non-Chinese signs receive class `-2` (excluded from Chinese line-ends).
   - Two Chinese characters `a, b` **share a rhyme row** iff `row(a) == row(b)`.
2. **Line-End Extraction:**
   - Clause delimiters: `DELIMS = {"。", "，", "~", "\n"}`.
   - Walking left-to-right over token indices `p = 0 .. len(seq) - 1`, track `stanza_id = 0` and the most recent Chinese character `(last_pos, last_id)` (`row >= -1`).
   - Whenever `seq[p] ∈ DELIMS`: if `last_id is not None`, emit a closed line-end `(pos=last_pos, ch_id=last_id, delim_pos=p, delim_id=seq[p], stanza_id=stanza_id, is_subseq=(last_pos >= len(prompt)))` and reset `(last_pos, last_id) = (None, None)`. If `p > 0` and `seq[p] == "~"`, increment `stanza_id += 1`.
   - Any trailing fragment not closed by a delimiter before the 80-character limit is dropped.
3. **Primary Metric T1 (Neighbouring Subsequent Line-End Rhyme-Row Sharing, `a != b`):**
   - Over all consecutive extracted line-ends `(prev, curr)` in a sequence where `curr.is_subseq` (`curr.pos >= len(prompt)`), `prev.stanza_id == curr.stanza_id`, and `prev.ch_id != curr.ch_id` (excluding exact character repeats, matching D48/D15):
     `R_pair = count(row(prev) == row(curr)) / count(distinct-char pairs)`.
   - Evaluated separately for all subsequent pairs (primary), primed stanza only (`stanza_id == 0`), and post-`~` stanzas (`stanza_id >= 1`).
4. **Secondary Metric T2 (Target-Row Propagation Rate):**
   - Over all subsequent line-ends `c` (`pos >= len(prompt)`) in continuations of prime pair `i` (with target row `r*_i`):
     `R_tgt = P(row(c) == r*_i)` in `R` vs `C_tgt = P(row(c) == r*_i)` in `C`.
   - Partitioned into: (i) prime `R`-end echo (`c ∈ R_i_ends`), (ii) prime mid-clause `r*` echo (`row(c) == r*_i`, `c ∈ prompt \ R_i_ends`), and (iii) truly novel `r*` (`row(c) == r*_i`, `c ∉ prompt`).

## Exact 24 Matched Prime Pairs (From D48; 8 Rhyme Families × 3 Delimiter Styles)
All 24 pairs `(R_i, C_i)` satisfy the 6 hard static constraints (verified in Gate 3): (1) 0 OOV chars, (2) `Counter(R_i) == Counter(C_i)`, (3) identical length `<= 37` (`len(prompt) + 80 <= 117 < 128`, zero window slide), (4) leading `~`, trailing delimiter, and identical delimiter indices, (5) `R_i` has 4 clause-ends all on target row `r*`, (6) `C_i` has 4 clause-ends on 4 distinct non-`r*` rows.

| ID | Row `r*` | Style | Rhyming prime `R` (`⏎` = `\n`) | Matched control prime `C` (`⏎` = `\n`) |
|---|---|---|---|---|
| `100-a` | `100` | `period` | `~日生一寸夜夢春時。春風吹衣秋雨如絲。白髮成舟明月成詩。春衣還君又見春時。` | `~夜夢春時日生一寸。秋雨如絲春風吹衣。明月成詩白髮成舟。又見春時春衣還君。` |
| `100-b` | `100` | `comma` | `~今夜春時，花落新枝。我心相思，你來相知，` | `~春時今夜，新枝花落。相思我心，相知你來，` |
| `100-c` | `100` | `nl` | `~明月照日⏎白髮成絲⏎紅燈寫字⏎長歌成詩⏎` | `~照日明月⏎成絲白髮⏎寫字紅燈⏎成詩長歌⏎` |
| `103-a` | `103` | `period` | `~春風吹來。梨花早開。明月猶在。我心相愛。` | `~吹來春風。早開梨花。猶在明月。相愛我心。` |
| `103-b` | `103` | `comma` | `~秋霜初白，故人未還。長夜相待，舊夢猶懷，` | `~初白秋霜，未還故人。相待長夜，猶懷舊夢，` |
| `103-c` | `103` | `nl` | `~春花初開⏎清風再來⏎金玉能買⏎青絲輕帶⏎` | `~初開春花⏎再來清風⏎能買金玉⏎輕帶青絲⏎` |
| `104-a` | `104` | `period` | `~秋風輕吹。青雲遠飛。故人未歸。今夜相隨。` | `~輕吹秋風。遠飛青雲。未歸故人。相隨今夜。` |
| `104-b` | `104` | `comma` | `~寒江流水，春花落淚。長夜又醉，此情為誰，` | `~流水寒江，落淚春花。又醉長夜，為誰此情，` |
| `104-c` | `104` | `nl` | `~清酒滿杯⏎寒燈已睡⏎白髮多歲⏎春山早回⏎` | `~滿杯清酒⏎已睡寒燈⏎多歲白髮⏎早回春山⏎` |
| `106-a` | `106` | `period` | `~別離幾年。與君初見。星光照天。此歌長念。` | `~幾年別離。初見與君。照天星光。長念此歌。` |
| `106-b` | `106` | `comma` | `~秋風過原，白雲江邊。清歌一弦，此情長戀，` | `~過原秋風，江邊白雲。一弦清歌，長戀此情，` |
| `106-c` | `106` | `nl` | `~寒雨落點⏎長路行遠⏎燈火窗前⏎君心所願⏎` | `~落點寒雨⏎行遠長路⏎窗前燈火⏎所願君心⏎` |
| `109-a` | `109` | `period` | `~明月入窗。梨花生香。秋風過江。此情未忘。` | `~入窗明月。生香梨花。過江秋風。未忘此情。` |
| `109-b` | `109` | `comma` | `~我歌輕唱，寒星初亮。秋雨成霜，今夜猶望，` | `~輕唱我歌，初亮寒星。成霜秋雨，猶望今夜，` |
| `109-c` | `109` | `nl` | `~玉燈微光⏎青絲初長⏎金鈴輕響⏎我心猶想⏎` | `~微光玉燈⏎初長青絲⏎輕響金鈴⏎猶想我心⏎` |
| `110-a` | `110` | `period` | `~秋山清風。小窗寒燈。故人初逢。今夜有夢。` | `~清風秋山。寒燈小窗。初逢故人。有夢今夜。` |
| `110-b` | `110` | `comma` | `~白雪初冷，青草重生。聽你歌聲，花前久等，` | `~初冷白雪，重生青草。歌聲聽你，久等花前，` |
| `110-c` | `110` | `nl` | `~玉杯未冷⏎春花已成⏎夜歌餘聲⏎我心輕疼⏎` | `~未冷玉杯⏎已成春花⏎餘聲夜歌⏎輕疼我心⏎` |
| `111-a` | `111` | `period` | `~秋夜月明。寒江水清。桃花風輕。故人未醒。` | `~月明秋夜。水清寒江。風輕桃花。未醒故人。` |
| `111-b` | `111` | `comma` | `~你歌我聽，我記你名。春山初青，不忘此情，` | `~我聽你歌，你名我記。初青春山，此情不忘，` |
| `111-c` | `111` | `nl` | `~明月照影⏎秋風過鈴⏎燈火流螢⏎君字留名⏎` | `~照影明月⏎過鈴秋風⏎流螢燈火⏎留名君字⏎` |
| `114-a` | `114` | `period` | `~寒江水流。白雲輕舟。寒山初秋。故人長留。` | `~水流寒江。輕舟白雲。初秋寒山。長留故人。` |
| `114-b` | `114` | `comma` | `~玉杯清酒，青衣紅袖。夜雪白頭，此情長久，` | `~清酒玉杯，紅袖青衣。白頭夜雪，長久此情，` |
| `114-c` | `114` | `nl` | `~花枝依舊⏎清歌相候⏎寒夜暖手⏎秋山同走⏎` | `~依舊花枝⏎相候清歌⏎暖手寒夜⏎同走秋山⏎` |

## Generation Budget & Statistical Protocol
We match D48's **full original poem-count budget** exactly (no downscaling):
- **Settings:** `n = 80`, `temperature = 0.85`, `dtype = torch.float64`, `torch.set_num_threads(1)`, `id=1` (`＊`) masked to `-inf`, zero window slide (`len(prompt) + 80 <= 117 < 128`).
- **Phase 1 (Anchor — coupled seeds):** `24` pairs × `10` coupled seeds (`4801..4810`) = `240 R` + `240 C` continuations, plus `240` unprimed stock poems (`U`, `prompt="~"`, seeds `48001..48240`).
- **Phase 2 (Replication — D48 E1 independent per-prime seeds):** `24` pairs × `10` independent per-prime seeds (`seed = 480000 + 100 * prime_idx + s_idx`, `prime_idx ∈ 0..23`, `s_idx ∈ 0..9`, paired `R_i` vs `C_i` within each prime) = `240 R` + `240 C` continuations.
- **Phase 2b (Secondary robustness — fresh unseen independent seeds):** `24` pairs × `10` fresh independent per-prime seeds (`seed = 640000 + 100 * prime_idx + s_idx`, `prime_idx ∈ 0..23`, `s_idx ∈ 0..9`) = `240 R` + `240 C` continuations.
- **Phase 2c (Secondary robustness — D48 E2 cross-family clause-identical control `C_x`):** `23` 4-char primes × `10` independent seeds (`480000 + 100 * prime_idx + s_idx`) = `230 C_x` continuations, compared against the corresponding `230` Phase 2 `R_23` continuations.
- **Inference:**
  - **Paired prime-cluster percentile bootstrap:** `B = 2000` resamples of the `24` prime-pair indices (or `23` for Phase 2c) sampled identically across `R` and `C`, fixed seed `20261225` (`20261248` for 23-cluster Phase 2c), reporting 2.5th and 97.5th percentiles.
  - **Shuffled row-assignment null:** `B_shuf = 2000` random permutations of rhyme-row labels across the `376` Chinese characters preserving exact row cardinalities, fixed seed `20261226`, one-sided `p_shuf = (1 + count(null >= obs)) / (B_shuf + 1)`.

## Pre-Measurement Gates (Abort -> `FAILED` / `BLOCKED` on any failure)
1. **Gate 1 (Weights immutability):** Pre-run AND post-run sha256 of `~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors` equals `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`.
2. **Gate 2 (Direct sound-sheet recovery):** Algebraic recovery from `W["descriptors"][96:128]` achieves `max_abs_recon_err < 1e-6`, yields `(372, 4, 8)` vocab split, and confirms `時`, `絲`, `詩` all carry `1.00` on row `100`.
3. **Gate 3 (Prime-pair static constraints):** All `24` `(R_i, C_i)` pairs satisfy all 6 matching constraints.
4. **Gate 4 (Independent generator equivalence):** Our own batched KV-cache sampler matches stock `Daughter.generate(prompt, n=80, temperature=0.85, seed=s)` character-for-character on `18/18` spot checks spanning `L=37`, `L=21`, `L=1`, all 3 delimiter styles, both `R` and `C`, and both Phase 1 (`4801`) and Phase 2 (`480000+`) seeds.
5. **Gate 5 (Corpus integrity):** `0` unknown tokens (`id=1`) emitted across all generated sequences (`1,910` total sequences across Phase 1, Phase 2, Phase 2b, and Phase 2c).

## Anchor Targets, Tolerances, and Verdict Rules
### Phase 1 — Anchor Targets (D48 T1, coupled seeds `4801..4810`)
- **Original D48 T1:** `R_pair = 6.41%` (`175/2729`), `C_pair = 4.74%` (`127/2682`), `Δ_pair = R - C = +1.68 pp` (95% CI `[+0.39, +2.89]`), `p_shuf = 0.2044`, unprimed `U_pair = 8.45%` (`197/2332`).
- **Original D48 T1 propagation bar:** `R_pair >= 8.5%`, `R_pair - U_pair >= +2.0 pp`, `Δ_pair >= +1.5 pp` with 95% CI `> 0`, `p_shuf <= 0.01`. Original verdict: **FAILS bar (null)**.
- **Phase 1 Anchor PASS Criteria:**
  1. `|R_pair - 6.41%| <= 0.25 pp`, `|C_pair - 4.74%| <= 0.25 pp`, and `|Δ_pair - (+1.68 pp)| <= 0.25 pp`.
  2. Direction matches: `Δ_pair > 0` with 95% prime-cluster bootstrap CI strictly `> 0`.
  3. Null bar verdict matches: fails D48's propagation bar (`R_pair < 8.5%` and `p_shuf > 0.01`, and `R_pair - U_pair < +2.0 pp`).

### Phase 2 — Replication Targets (D48 E1, independent per-prime seeds `480000 + 100*i + s`)
- **Original D48 E1:** `R_pair_E1 = 6.59%` (`177/2684`), `C_pair_E1 = 6.56%` (`179/2728`), `Δ_pair_E1 = +0.03 pp` (95% CI `[-1.40, +1.35]`), `p_shuf = 0.1399`.
- **Phase 2 Collapse PASS Criteria:**
  1. Numeric reproduction of D48 E1: `|R_pair_E1 - 6.59%| <= 0.25 pp`, `|C_pair_E1 - 6.56%| <= 0.25 pp`, and `|Δ_pair_E1 - (+0.03 pp)| <= 0.25 pp`.
  2. Seed-coupling collapse confirmed: `|Δ_pair_E1| <= 0.50 pp`, drop `Δ_pair - Δ_pair_E1 >= +1.00 pp`, 95% prime-cluster bootstrap CI for `Δ_pair_E1` straddles zero (`CI_lo < 0 < CI_hi`), and null bar holds (`R_pair_E1 < 8.5%` and `p_shuf_E1 > 0.01`).

### Decision Rules (First Matching Rule Applies)
1. **FAILED:** Any Gate (1–5) fails, OR Phase 1 Anchor FAILS (our independent pipeline cannot reproduce the original coupled-seed gap within `±0.25 pp`, its positive direction, or the null bar verdict).
2. **REPLICATED:** All Gates (1–5) PASS, AND Phase 1 Anchor PASSES, AND Phase 2 Collapse PASSES.
3. **PARTIALLY:** All Gates (1–5) PASS, AND Phase 1 Anchor PASSES (null holds and coupled-seed gap reproduces), BUT Phase 2 Collapse FAILS (seed-collapse deviates from the preregistered Phase 2 criteria).

## Deliverables & Execution Hygiene
- All outputs written strictly inside `runs/20261225-xmas-D64`: `PREREG.md`, `analyze.py`, `output.txt`, `verify.py`, `verify.txt`, `index_line.txt`, `poem.txt` (ritual, seed `20261225`).
- Executed with `nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python -B analyze.py` (`sys.dont_write_bytecode = True`), stdout tee'd to `output.txt`.
- `PREREG.md` is frozen upon writing; its sha256 digest is recorded in `output.txt` and audited in `verify.py`.

## Deviations
- None.
