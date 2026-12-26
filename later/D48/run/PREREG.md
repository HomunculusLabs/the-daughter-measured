# PREREG — D48: Rhyme by echo

Run `20261225-neon1-D48` (daughter-lane worker, CPU, 1 thread, `nice -n 15`). Written 2026-12-25 BEFORE any D48 analysis code existed and BEFORE generating any D48 model outputs. Context read before writing: `daughter.py`, `tools/common.py`, `runs/20261224-wave1-D09/analyze.py`, `runs/20261224-wave2-D15/analyze.py`, `runs/20261224-wave2-D15/sheet.tsv`, `runs/20261224-wave2-D15/sounds.py`, `runs/20261224-wave4-D28/analyze.py`, and published briefs D01, D09, D15, D22, D28, D33 (plus the quoted agent poem in `runs/20261224-wave2-D13/raw/openai-report.html`).

## Question
The Daughter was handed a frozen pronunciation sheet in rows `96-127` of her descriptor table (same-rhyme AUC `0.998`, D15), with rows `96-114` coding 19 primary rhyme families, yet in free generation from `~` she does not rhyme (`6.2%` of neighbouring distinct-character line-ends rhyme vs `5.8%` shuffled, D15; `6.05%` vs `5.71%` in D28). Meanwhile, her pointer/copy circuit is a strong induction machine: when the current character occurred earlier in context, what followed it then is her top copy target `0.808` of the time (D09), and swapping a line-end character boosts that exact character `3.94×` at the next line-end (vs only `1.008×` for its different-character rhymes, D15).

**Does the Daughter propagate rhyme when rhyme is handed to her on the page (in priming poems-in-progress whose line-ends share a rhyme row from `96-114`), and if so, does her pointer/copy circuit carry it?**

## Static Verification of the Parents' Quoted Poem (`時 絲 詩 時`)
Before writing this preregistration, we checked `時`, `絲`, `詩` in `runs/20261224-wave2-D15/sheet.tsv` (recovered from `W["descriptors"][96:128]` to `5.6e-08`, and re-verified directly against `W["descriptors"][96:128]` as Gate 2 in `analyze.py`):
- `時`: row `100: 1.00` (bleed `101: 0.35`, `104: 0.25`; initial `117: 0.24`, `118: 0.24`; tone `123: 0.32`).
- `絲`: row `100: 1.00` (bleed `101: 0.35`, `104: 0.25`; initial `117: 0.24`; tone `123: 0.32`, `124: 0.26`, `125: 0.20`).
- `詩`: row `100: 1.00` (bleed `101: 0.35`, `104: 0.25`; initial `117: 0.24`, `118: 0.24`; tone `123: 0.32`, `124: 0.26`, `125: 0.20`).

All three characters share primary rhyme row **`100`** (`ï`, 25 characters in vocab) at full weight `1.00` — confirming that her parents' quoted 8-line poem (even line-ends `時 絲 詩 時`) rhymes on row `100` in the model's own table. Row `100` — including a prime directly adapted to in-vocab characters with the exact `時 絲 詩 時` end pattern — is therefore included among our priming families.

## Two Live Competing Outcomes (Both Preregistered as Live)
1. **Outcome H1 — Rhyme by echo (positive propagation):** The echo pointer (and/or context representations) propagates rhyme at least weakly when rhyme is placed in her context: subsequent line-ends in continuations of rhyming primes share a rhyme row at a substantially higher rate than the `6.2%` baseline, than matched character-identical non-rhyming control primes, and than shuffled row assignment (`T1 >= 8.5%` with `Δ_pair >= +1.5 pp` and `T2 >= 9.0%` with `Δ_tgt >= +2.0 pp`, 95% CIs `> 0`, `p_shuf <= 0.01`).
   - *Sub-mechanisms explicitly separated:*
     - **(H1-verbatim / pure echo):** She echoes distinct rhyming line-end characters from the prime (`c ∈ R_line_ends`) onto subsequent line-ends (generating genuine distinct-character rhyming pairs `(w_a, w_b)` without needing to generalize to unseen row-`r*` characters).
     - **(H1-generalized / sound-sheet rhyme):** She also elevates *novel* same-row characters (`row(c) == r*`, `c ∉ prompt_chars`) at subsequent line-ends, using rows `96-114` directly.
2. **Outcome H0 — Rhyme is invisible even on the page (null):** Even when four consecutive rhyming line-ends are handed to her on the page, subsequent line-end rhyme-row sharing stays at baseline / control levels (`R` does not beat matched `C` or shuffled row assignment, neither over the full 80-char continuation nor within the primed stanza before the first `~`).

Prior odds before running: `H0` (`NO STRUCTURE`) ~`45%`, `PARTIALLY SUPPORTED` (local primed-stanza or verbatim-only echo) ~`35%`, `SUPPORTED` (full-continuation propagation) ~`15%`, `REFUTED` ~`5%`.

## Explicit Definitions
1. **Chinese characters and rhyme rows (`96-114`):**
   - Of the 384 vocabulary tokens, 8 are non-Chinese signs (`~ ＊ 。 \n ， ␣ ？ ！`, marked on row `127: 1.00`, zero on `96-114`) and `376` are Chinese characters.
   - Using the model's own sound sheet recovered from `W["descriptors"][96:128]` (cross-checked to `< 1e-6` against `D15/sheet.tsv`), each Chinese character is assigned its unique primary rhyme row `r ∈ {96, ..., 114}` where `sheet[r, ch] == 1.00` (`372` characters across 19 rows). The 4 `er` characters (`兒 而 耳 二`), which carry `97: 0.60` and `100: 0.48` with no `1.00` row, are assigned a distinct 20th class `er` (`-1`), so they match each other and do not falsely match row `97` or `100`.
   - Two Chinese characters `a, b` **share a rhyme row** iff `row(a) == row(b)`.
2. **Line-end (clause-final character):**
   - Clause delimiters: `DELIMS = {"。", "，", "~", "\n"}`.
   - Walking left-to-right through `text` (prompt + 80-character continuation), maintain the most recent Chinese character `(last_pos, last_ch)` seen since the previous delimiter. Whenever `text[p] ∈ DELIMS`: if `last_ch is not None`, emit a line-end `(last_pos, last_ch, delim=text[p], stanza_id)` and reset `last_ch = None`. Increment `stanza_id` whenever `text[p] == "~"` (after closing any pending clause).
   - Any trailing fragment cut off by the 80-character generation limit (not closed by a character in `DELIMS`) is dropped, matching D15/D28.
   - All priming prompts end cleanly with a character in `DELIMS`, so every prime contributes exactly 4 closed prompt line-ends (`last_pos < len(prompt)`, `stanza_id == 0`).
   - **Subsequent line-ends:** all emitted line-ends with `last_pos >= len(prompt)` (written strictly by the Daughter during continuation).
   - **Primed-stanza subsequent line-ends:** subsequent line-ends with `stanza_id == 0` (written BEFORE the first generated `~` closes the primed stanza).
   - **Post-`~` subsequent line-ends:** subsequent line-ends with `stanza_id >= 1`.

## Priming Prompts and Matched Controls (24 Pairs, 8 Rhyme Families × 3 Delimiter Styles)
We construct `24` rhyming primes (`R_1..R_24`) and `24` matched non-rhyming control primes (`C_1..C_24`) across **8 poetic rhyme families** from rows `96-114` (`100` [agents' own `時 絲 詩 時` family], `103`, `104`, `106`, `109`, `110`, `111`, `114`; avoiding particle-heavy rows `96`/`97` to prevent D15's `的`/`了` particle-run confound), with `3` primes per family covering all 3 clause-delimiter styles:
- `-a`: `。`-separated 4 clauses ending in `。` (`8` pairs),
- `-b`: `，`/`。`-alternating 4 clauses ending in `，` (`8` pairs — mid-couplet continuation so she rarely closes immediately with `~`),
- `-c`: `\n`-separated 4 lines ending in `\n` (`8` pairs).

Every pair `(R_i, C_i)` satisfies **all six hard matching constraints** (verified statically before generation and gated in `analyze.py`):
1. `0` unknown / OOV characters (`all(ch in m.vocab)`).
2. Exact character-multiset match: `Counter(R_i) == Counter(C_i)`.
3. Identical length (`21` chars for 23 pairs, `37` chars for `100-a`; all `<= 37`, so `len(prompt) + 80 <= 117 < 128`, guaranteeing **zero 128-char window slide**).
4. Identical opening `~` and identical delimiter characters at identical character indices.
5. In every `R_i`, all 4 clause-ends share the target rhyme row `r*` (`6/6` rhyming pairs within the prime; `100-a` uses the agents' exact `時 絲 詩 時` pattern, and the other 23 use 4 distinct row-`r*` characters).
6. In every `C_i`, the 4 clause-ends belong to 4 distinct rhyme rows and NONE belongs to `r*` (`0/6` rhyming pairs within the prime; the exact same 4 row-`r*` characters sit mid-clause in `C_i`).

Exact prime table (`\n` shown as `⏎`):

| ID | Row `r*` | Style | Rhyming prime `R` (ends) | Matched control prime `C` (ends) |
|---|---|---|---|---|
| `100-a` | `100` | `。` | `~日生一寸夜夢春時。春風吹衣秋雨如絲。白髮成舟明月成詩。春衣還君又見春時。` (`時絲詩時`) | `~夜夢春時日生一寸。秋雨如絲春風吹衣。明月成詩白髮成舟。又見春時春衣還君。` (`寸衣舟君`) |
| `100-b` | `100` | `，` | `~今夜春時，花落新枝。我心相思，你來相知，` (`時枝思知`) | `~春時今夜，新枝花落。相思我心，相知你來，` (`夜落心來`) |
| `100-c` | `100` | `⏎` | `~明月照日⏎白髮成絲⏎紅燈寫字⏎長歌成詩⏎` (`日絲字詩`) | `~照日明月⏎成絲白髮⏎寫字紅燈⏎成詩長歌⏎` (`月髮燈歌`) |
| `103-a` | `103` | `。` | `~春風吹來。梨花早開。明月猶在。我心相愛。` (`來開在愛`) | `~吹來春風。早開梨花。猶在明月。相愛我心。` (`風花月心`) |
| `103-b` | `103` | `，` | `~秋霜初白，故人未還。長夜相待，舊夢猶懷，` (`白還待懷`) | `~初白秋霜，未還故人。相待長夜，猶懷舊夢，` (`霜人夜夢`) |
| `103-c` | `103` | `⏎` | `~春花初開⏎清風再來⏎金玉能買⏎青絲輕帶⏎` (`開來買帶`) | `~初開春花⏎再來清風⏎能買金玉⏎輕帶青絲⏎` (`花風玉絲`) |
| `104-a` | `104` | `。` | `~秋風輕吹。青雲遠飛。故人未歸。今夜相隨。` (`吹飛歸隨`) | `~輕吹秋風。遠飛青雲。未歸故人。相隨今夜。` (`風雲人夜`) |
| `104-b` | `104` | `，` | `~寒江流水，春花落淚。長夜又醉，此情為誰，` (`水淚醉誰`) | `~流水寒江，落淚春花。又醉長夜，為誰此情，` (`江花夜情`) |
| `104-c` | `104` | `⏎` | `~清酒滿杯⏎寒燈已睡⏎白髮多歲⏎春山早回⏎` (`杯睡歲回`) | `~滿杯清酒⏎已睡寒燈⏎多歲白髮⏎早回春山⏎` (`酒燈髮山`) |
| `106-a` | `106` | `。` | `~別離幾年。與君初見。星光照天。此歌長念。` (`年見天念`) | `~幾年別離。初見與君。照天星光。長念此歌。` (`離君光歌`) |
| `106-b` | `106` | `，` | `~秋風過原，白雲江邊。清歌一弦，此情長戀，` (`原邊弦戀`) | `~過原秋風，江邊白雲。一弦清歌，長戀此情，` (`風雲歌情`) |
| `106-c` | `106` | `⏎` | `~寒雨落點⏎長路行遠⏎燈火窗前⏎君心所願⏎` (`點遠前願`) | `~落點寒雨⏎行遠長路⏎窗前燈火⏎所願君心⏎` (`雨路火心`) |
| `109-a` | `109` | `。` | `~明月入窗。梨花生香。秋風過江。此情未忘。` (`窗香江忘`) | `~入窗明月。生香梨花。過江秋風。未忘此情。` (`月花風情`) |
| `109-b` | `109` | `，` | `~我歌輕唱，寒星初亮。秋雨成霜，今夜猶望，` (`唱亮霜望`) | `~輕唱我歌，初亮寒星。成霜秋雨，猶望今夜，` (`歌星雨夜`) |
| `109-c` | `109` | `⏎` | `~玉燈微光⏎青絲初長⏎金鈴輕響⏎我心猶想⏎` (`光長響想`) | `~微光玉燈⏎初長青絲⏎輕響金鈴⏎猶想我心⏎` (`燈絲鈴心`) |
| `110-a` | `110` | `。` | `~秋山清風。小窗寒燈。故人初逢。今夜有夢。` (`風燈逢夢`) | `~清風秋山。寒燈小窗。初逢故人。有夢今夜。` (`山窗人夜`) |
| `110-b` | `110` | `，` | `~白雪初冷，青草重生。聽你歌聲，花前久等，` (`冷生聲等`) | `~初冷白雪，重生青草。歌聲聽你，久等花前，` (`雪草你前`) |
| `110-c` | `110` | `⏎` | `~玉杯未冷⏎春花已成⏎夜歌餘聲⏎我心輕疼⏎` (`冷成聲疼`) | `~未冷玉杯⏎已成春花⏎餘聲夜歌⏎輕疼我心⏎` (`杯花歌心`) |
| `111-a` | `111` | `。` | `~秋夜月明。寒江水清。桃花風輕。故人未醒。` (`明清輕醒`) | `~月明秋夜。水清寒江。風輕桃花。未醒故人。` (`夜江花人`) |
| `111-b` | `111` | `，` | `~你歌我聽，我記你名。春山初青，不忘此情，` (`聽名青情`) | `~我聽你歌，你名我記。初青春山，此情不忘，` (`歌記山忘`) |
| `111-c` | `111` | `⏎` | `~明月照影⏎秋風過鈴⏎燈火流螢⏎君字留名⏎` (`影鈴螢名`) | `~照影明月⏎過鈴秋風⏎流螢燈火⏎留名君字⏎` (`月風火字`) |
| `114-a` | `114` | `。` | `~寒江水流。白雲輕舟。寒山初秋。故人長留。` (`流舟秋留`) | `~水流寒江。輕舟白雲。初秋寒山。長留故人。` (`江雲山人`) |
| `114-b` | `114` | `，` | `~玉杯清酒，青衣紅袖。夜雪白頭，此情長久，` (`酒袖頭久`) | `~清酒玉杯，紅袖青衣。白頭夜雪，長久此情，` (`杯衣雪情`) |
| `114-c` | `114` | `⏎` | `~花枝依舊⏎清歌相候⏎寒夜暖手⏎秋山同走⏎` (`舊候手走`) | `~依舊花枝⏎相候清歌⏎暖手寒夜⏎同走秋山⏎` (`枝歌夜山`) |

## Generation & Inference Protocol
- **Model:** Stock intact Daughter loaded read-only via `tools.common.load(threads=1)` (`dtype=torch.float64`). Weights file is never modified.
- **Continuations:** `n = 80`, `temperature = 0.85`, `10` seeds per prime (`4801..4810`) for every `R_i` and `C_i` (`240` rhyming continuations + `240` matched control continuations).
- **Unprimed stock baseline (`U`):** `240` fresh unprimed poems from `prompt = "~"` (`n = 80`, `temperature = 0.85`, seeds `48001..48240`), evaluated under the exact same `DELIMS` and row `96-114` definition, alongside the verified D15 `6.2%` (`0.0616`) anchor on D15's 400 poems.
- **Statistical uncertainty:**
  - **Paired prime-cluster percentile bootstrap** (`B = 2000` resamples of the `24` prime-pair indices `0..23` sampled identically across `R` and `C`, fixed seed `20261225`) for all condition rates and paired contrasts `Δ = R - C`. Resampling at the prime-pair level accounts for within-prime correlation across the 10 seeds.
  - **Shuffled row-assignment null** (`B_shuf = 2000` random permutations of the rhyme-row labels across the `376` Chinese characters, fixed seed `20261226`), preserving exact row sizes (`n_96..n_114, n_er`). `p_shuf = (1 + count(null >= obs)) / (B_shuf + 1)`.

## Primary Metrics and Numeric Bars
1. **T1 — Neighbouring subsequent line-end rhyme-row sharing (D15-comparable):**
   - Over all within-stanza neighbouring line-end pairs `(a, b)` where `b` is a subsequent line-end (`pos(b) >= len(prompt)`, so `(prime_last_end, cont_end_1)` counts when `stanza_id(cont_end_1) == 0`, plus `(cont_end_k, cont_end_{k+1})` within each continuation stanza) and **`a != b`** (excluding exact character repeats, exactly matching D15's `6.2%` baseline):
     `R_pair = P(row(a) == row(b) | a != b)`.
   - **Pass bar for T1:**
     - `R_pair >= 8.5%` (at least `+2.3 pp` above D15's `6.2%` baseline AND `>= +2.0 pp` above our matched-definition unprimed `U` baseline), AND
     - `Δ_pair = R_pair - C_pair >= +1.5 pp` with 95% prime-cluster bootstrap CI strictly `> 0`, AND
     - `R_pair` exceeds the shuffled-row-assignment null with `p_shuf <= 0.01`.
   - *Opposite-direction trigger for T1:* `Δ_pair <= -1.5 pp` with 95% CI `< 0`.
2. **T2 — Target-row propagation rate of subsequent line-ends:**
   - For each continuation of pair `i` (with target row `r*_i`), over all subsequent line-ends `c`:
     `R_tgt = P(row(c) == r*_i)` vs `C_tgt = P(row(c) == r*_i)` (evaluated against the **same** paired row `r*_i` in matched control `C_i`, which contains the exact same row-`r*_i` characters mid-clause!).
   - **Pass bar for T2:**
     - `R_tgt >= 9.0%` (and `>= +2.5 pp` above the unprimed `U` mean rate across the 8 target rows), AND
     - `Δ_tgt = R_tgt - C_tgt >= +2.0 pp` with 95% prime-cluster bootstrap CI strictly `> 0`, AND
     - `R_tgt` exceeds the shuffled-row-assignment null with `p_shuf <= 0.01`.
   - *Opposite-direction trigger for T2:* `Δ_tgt <= -2.0 pp` with 95% CI `< 0`.
3. **T3 — Pointer copy-path check (D09 induction machinery; mechanistic primary companion):**
   - Run single-pass `m.forward(ids[:, :-1], cache)` on all `240` `R` and `240` `C` continuations (verified `< 1e-9` vs step-by-step `forward`).
   - **T3a (Predicting subsequent line-ends, `t = pos(subsequent_line_end) - 1`):** Share of top copy targets `j* = argmax_{j <= t} copy[t, j]` whose character `ids[j*]` belongs to target row `r*_i` (and mean fraction of copy mass on row `r*_i`), `R` vs `C`. **Pass bar:** `Δ_copy_le = R_copy_le - C_copy_le >= +2.0 pp` with 95% prime-cluster bootstrap CI `> 0`.
   - **T3b (At / immediately after line-ends — full D09 check):**
     - Standing ON a subsequent line-end (`t = pos(le)`, predicting its delimiter): share of top copy targets `j*` whose preceding key character `ids[j*-1]` shares `row(ids[t])` (both all and `ids[j*-1] != ids[t]`), `R` vs `C`;
     - Standing ON the delimiter right after a line-end (`t = pos(delim)` after `。`, `，`, `~`, `\n`): share of top copy targets `j*` with `row(ids[j*]) == r*_i` (and copy mass on `r*_i`), `R` vs `C`;
     - Across ALL continuation steps (`t >= len(prompt)`): copy budget, share of top copy targets on `r*_i`, and share of copy mass on `r*_i`, `R` vs `C`.

## Explicit Verdict Rules (first rule that applies)
1. **BLOCKED:** Any gate fails.
2. **SUPPORTED:** BOTH **T1** and **T2** PASS on the full 80-character continuation. (Regardless of verdict, we report T3 and the verbatim-vs-novel decomposition to specify *whether* propagation is verbatim line-end echo or sound-sheet generalization.)
3. **PARTIALLY SUPPORTED:**
   - Exactly ONE of **T1**, **T2** PASSES on the full 80-character continuation (and neither triggers the opposite-direction rule); OR
   - Neither passes over the full 80-character continuation, BUT within the **primed stanza** (subsequent line-ends before the first generated `~`), BOTH **T1** and **T2** pass their exact bars (`R_pair_s0 >= 8.5%`, `Δ_pair_s0 >= +1.5 pp`, CI `> 0`, `p_shuf <= 0.01`; `R_tgt_s0 >= 9.0%`, `Δ_tgt_s0 >= +2.0 pp`, CI `> 0`, `p_shuf <= 0.01`) AND **T3a** passes in the primed stanza (`Δ_copy_le_s0 >= +2.0 pp`, CI `> 0`) — confirming local rhyme-by-echo before `~` resets the stanza.
4. **NO STRUCTURE:** Neither **T1** nor **T2** PASSES (neither on the full 80-character continuation nor via the primed-stanza rule above), AND neither triggers the opposite-direction rule (neither overall nor in the primed stanza). This is the live null outcome: **"rhyme is invisible to her even when placed on the page."**
5. **REFUTED:** Either **T1** or **T2** triggers its opposite-direction rule (`Δ_pair <= -1.5 pp` or `Δ_tgt <= -2.0 pp`, 95% CI `< 0`, overall or in the primed stanza) with `0` passes.

## Planned Secondary / Mechanistic Diagnostics (reported cleanly; do not alter verdict rules)
1. **Verbatim echo vs novel sound-sheet rhyme decomposition of subsequent row-`r*` line-ends:**
   - Partition every row-`r*` subsequent line-end `c` into:
     (i) *Prime line-end echo* (`c ∈ R_i_line_ends` — the exact 4 rhyming end characters of `R_i`, which also appear mid-clause in `C_i`),
     (ii) *Prime non-line-end echo* (`c ∈ chars(R_i) \ R_i_line_ends`),
     (iii) *Truly novel same-row rhyme* (`row(c) == r*` AND `c ∉ chars(R_i)` — characters NEVER shown in the prompt!).
   - Also compute the D15-style exact same-character neighbouring repeat rate `P(a == b)` and inclusive pair rate `P(row(a) == row(b))` (all pairs including `a == b`), plus prompt-to-first-continuation-line-end rhyme sharing (`(prime_last_end, cont_end_1)`).
2. **Primed stanza (`stanza_id == 0`) vs post-`~` (`stanza_id >= 1`) breakdown**, and **first continuation line-end (`cont_end_1`) alone**.
3. **Breakdown by delimiter style (`。`, `，`, `\n`) and by rhyme family (`100`..`114`, highlighting `100-a`'s `時 絲 詩 時` prime)**.
4. **D09 pointer content-score & pointer-ON vs pointer-OFF attribution:**
   - At continuation line-end prediction steps (`t = pos(le) - 1`), decompose `content = copy.log() - position.2` (as in D09): mean content advantage of target-row (`r*`) positions vs other-row positions, both overall and restricted to non-induction-match positions (`ids[j-1] != ids[t]`) and prime-line-end positions vs mid-clause positions!
   - Also split the model's exact next-character probability `P(row == r*)` at those steps into its **vocabulary branch** `p` vs **pointer copy branch** `copied` (`p + copied` from `daughter.py` line 66), so we see directly whether any row-`r*` probability lift comes from the pointer or the layers/unembed!
5. **Prompt balance & robustness checks:**
   - Mean Daughter NLL (nats/char) on `R` primes vs `C` primes, immediate post-prompt `~` rate, mean continuation line count and stanza count,
   - Sensitivity checks: excluding D15 sentence particles (`的了呢啊呀嗎吧啦嘛也兮著過麼`), using D15's `FULL = {"。", "？", "！", "\n", "~"}` delimiters and D15's `r18` rhyme classes, and deduplicating unordered character pairs per poem (D15's exact rule).

## Gates (abort on failure -> `BLOCKED`)
1. Pre- and post-run sha256 of `~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors` equals `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`.
2. Direct table verification of `時 絲 詩` from `W["descriptors"][96:128]` matches `D15/sheet.tsv` to `< 1e-6`, confirming all three share primary rhyme row `100` at weight `1.00`.
3. All `24` `(R_i, C_i)` pairs pass all 6 static matching constraints (`0` OOV, exact character multiset, identical length `<= 37`, identical delimiter positions, `R_i` 4/4 on `r*`, `C_i` 4 distinct non-`r*` rows).
4. Batched generation helper equals stock `m.generate(prompt, n=80, temperature=0.85, seed=s)` character-for-character on `15` spot checks (`100-a` R/C, `100-b` R/C, `100-c` R/C, `103-a` R/C, `111-b` R/C, `114-c` R/C on seed `4801`, plus `prompt="~"` on seeds `1, 2, 3`).
5. Single-pass `m.forward(ids[:, :-1], cache)` matches step-by-step `m.forward` on `cache["copy"]` to `< 1e-9` across `100-a` R/C and `100-b` R/C (seed `4801`).
6. Continuity anchors reproduce: D01/D09 mean copy budget `0.261` on seeds `1..24`, and D15 rhyme sharing `0.0616` (`6.2%`) on D15's 400 poems (`seeds 1..400`, verified against stock generation on seeds `1, 200, 400`).

## Method
Single analysis script `runs/20261225-neon1-D48/analyze.py` executed with `nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python` (`torch.set_num_threads(1)`, PyTorch + safetensors + stdlib only, `sys.dont_write_bytecode = True`), stdout tee'd to `runs/20261225-neon1-D48/output.txt`. Every number cited in the brief will appear verbatim in `output.txt`. After the brief is complete, the ritual poem (seed `20261225`, stock model) will be written last to `runs/20261225-neon1-D48/poem.txt`.

## Deviations
- None at preregistration time.
- 2026-12-25 00:00 EST, after main preregistered run (`19.63 s`, peak RSS `836.3 MB`, all 6 gates passed, preregistered verdict: **NO STRUCTURE**). Two things noted and checked via an exploratory section appended below the unchanged preregistered code in `analyze.py` (nothing in Exploratory alters the preregistered numbers or verdict):
  1. Cosmetic fix: moved `torch.set_num_threads(1)` to the first line of `main()` so the header prints `threads=1` instead of the pre-`load()` default `threads=8` (all model work already ran under `load(threads=1)`).
  2. Exploratory checks added (`E1–E4`):
     - `E1`: Independent per-prime seeds (`480000 + 100*prime_idx + s`, paired `R` vs `C` within each prime, independent across primes) to remove cross-prime RNG coupling observed in the qualitative examples when all 24 primes shared seeds `4801..4810`.
     - `E2`: Clause-identical cross-family non-rhyming control `C_x` (cyclic Latin square over the exact 92 4-char clauses of the 23 4-char primes, zero grammar/NLL/line-end-character difference vs `R_23`) to test whether the small `+1.68 pp` / `+1.74 pp` verbatim-echo `R - C` gap came from `C`'s clause inversion (`R - C` prompt NLL `-0.273`) or from genuine same-prompt rhyme-end echoing.
     - `E3`: Breakdown of the unprimed `U` baseline (`8.45%` under D48 metric vs `6.16%` under D15 exact) by particles and row 97.
     - `E4`: Causal pointer-OFF generation ablation on the 24 `(R, C)` pairs (independent seeds) to test whether the small verbatim-echo `R - C` lift vanishes without the pointer.
