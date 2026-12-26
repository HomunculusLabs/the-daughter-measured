---
note_type: project-brief
project_id: daughter-eim1
brief_id: D44
date: 2026-12-24
run: runs/20261224-neon1-D44
tags: [project-brief, miso, daughter-eim1, runner-agy-neon]
---
# D44 — Who reads the signs

**Question (preregistered):** D39 found that her own trained character vectors are only 15.5% of her keystrokes
overall yet dominate the punctuation signs (`~` 89.3% self-voice, line break `\n` 81.5%), because the fixed
descriptor table gives `~`, `。`, `\n`, `？`, and `！` one shared entry. D34 found a specific `L0H0` attention
link from `。` back to the opening `~` that brakes young-stanza closing. Which attention head(s) actually USE
the sign distinction (`~` vs `。` vs `\n`) in their attention maps, query vectors, and causal outputs, and does
`L0H0` own the distinction alone or share it across heads?

**Short answer:** `L0H0` is uniquely the cross-position **sign brake**, but reading the signs is **distributed**
across three heads (`L0H0`, `L1H0`, `L1H1`), the pointer, and the residual stream itself — with `L0H1` largely
indifferent. Knocking down `L0H0` alone shifts `P(~ | after 。)` by **+8.04 pp** and `P(\n | after 。)` by
**+2.75 pp**, yet **L1H1** (`r_q = 1.1897`) and **L1H0** (`0.8046`) have larger `~` vs `。` query shifts than
`L0H0` (`0.5462`), and zeroing **all four heads at once** leaves immediate `~` vs `。` output separation almost
intact (`JSD` `0.1368` → `0.1244`, `-9.1%`) and never blurs `。` into `~` sites (`-0.27 pp`).

## Verified (run 20261224-neon1-D44: 200 poems, seeds 1..200, temp 0.85, 16,000 steps; 144 fixed contrast prompts)

**Preregistered verdict: PARTIALLY SUPPORTED** (2 of 5 tests passed on the L0H0-exclusive hypothesis).
- **T1 FAIL** (matched-prefix query-side attention redirection `S_attn_A`, 24 Family A prefixes): `L1H0` `7.03 pp`,
  `L0H0` `6.43 pp`, `L1H1` `4.76 pp`, `L0H1` `3.78 pp` (`top/2nd = 1.09x`; bars: `L0H0` top, `>=8.00 pp`,
  `>=1.50x`). On `。`-ending prefixes (A2): `L1H0` `13.58 pp`, `L0H0` `11.38 pp`, `L1H1` `7.93 pp`, `L0H1` `5.26 pp`.
- **T2 FAIL** (matched-prefix query-vector separation `r_q_A = mean ||Δq(~ - 。)|| / rms_corpus ||q||`):
  `L1H1` `1.1897`, `L1H0` `0.8046`, `L0H0` `0.5462`, `L0H1` `0.5019` (`top/2nd = 1.48x`; bars: `L0H0` top,
  `>=0.30`, `>=1.20x`). Companion pointer `PTR`: `0.8364`.
- **T3 PASS** (single-head knockdown `ΔP(~ | after 。)`, stock `18.54%`, `n=2846`): **only `L0H0`** clears
  `>3.00 pp` with `+8.04 pp [+7.20,+8.86]`, vs `L1H1` `+2.00 pp [+1.55,+2.43]`, `L1H0` `+0.17 pp [-0.11,+0.45]`,
  `L0H1` `+0.09 pp [-0.27,+0.44]`.
- **T4 FAIL** (output sign blurring `ΔP(。 | actual ~ sites)`, stock `2.77%`, `n=754`; bar `L0H0` `>=+1.00 pp`):
  no head blurs `。` into `~` sites — `L0H0` `-0.39 pp [-0.66,-0.15]`, `L0H1` `-0.37 pp [-0.55,-0.22]`, `L1H1`
  `-0.06 pp [-0.18,+0.05]`, `L1H0` `-0.01 pp [-0.25,+0.24]`, and all four heads zeroed (`-ALL4`) `-0.27 pp
  [-0.61,+0.08]`. Same on high-`P(~)>=0.15` sites (`n=1543`, stock `1.24%`): `-0.08` to `-0.28 pp` (`-ALL4` `-0.44 pp`).
- **T5 PASS** (line-break separation `ΔP(\n | after 。)`, stock `8.97%`, `n=2846`): **only `L0H0`** clears
  `>1.50 pp` with `+2.75 pp [+2.38,+3.17]`, vs `L1H1` `-1.37 pp [-2.00,-0.79]`, `L0H1` `+1.20 pp [+0.89,+1.55]`,
  `L1H0` `+0.60 pp [+0.39,+0.82]`.

**Per-head knockdown summary (200 stock poems, forced reading; 95% poem-bootstrap CIs):**

| condition | `ΔP(~ \| 。)` pp | `ΔP(~ \| 。)` young 1–5 | `ΔP(\n \| 。)` pp | `ΔP(。 \| ~ sites)` pp | `P(\n \| \n sites)` |
|---|---:|---:|---:|---:|---:|
| stock | `18.54%` | `16.83%` | `8.97%` | `2.77%` | `40.72%` |
| `-L0H0` | **+8.04** `[+7.20,+8.86]` | **+23.00** | **+2.75** `[+2.38,+3.17]` | `-0.39` `[-0.66,-0.15]` | `43.34%` |
| `-L0H1` | `+0.09` `[-0.27,+0.44]` | `+1.03` | `+1.20` `[+0.89,+1.55]` | `-0.37` `[-0.55,-0.22]` | `45.77%` |
| `-L1H0` | `+0.17` `[-0.11,+0.45]` | `+0.97` | `+0.60` `[+0.39,+0.82]` | `-0.01` `[-0.25,+0.24]` | `42.96%` |
| `-L1H1` | `+2.00` `[+1.55,+2.43]` | `-0.87` | **-1.37** `[-2.00,-0.79]` | `-0.06` `[-0.18,+0.05]` | **30.40%** |
| `-ALL4` | `+1.04` `[+0.35,+1.73]` | `+8.72` | `-1.54` `[-2.24,-0.85]` | `-0.27` `[-0.61,+0.08]` | `27.73%` |
| `-PTR` | `+2.99` `[+2.15,+3.88]` | `-4.10` | **-4.20** `[-5.96,-2.59]` | `-0.04` `[-0.25,+0.20]` | **8.76%** |
| `mean-L0H0` | `+5.70` `[+4.98,+6.41]` | `+20.78` | `+1.66` `[+1.36,+1.99]` | `-0.24` `[-0.55,+0.05]` | — |
| `cut-L0H0` | `+4.18` `[+3.80,+4.57]` | `+12.11` | `+0.06` `[-0.07,+0.21]` | `-0.05` `[-0.08,-0.03]` | — |

- Mean-ablation confirms `L0H0`'s effect is input-dependent routing (`+5.70 pp` overall, `+20.78 pp` in young later
  stanzas), not a constant offset. Cutting only D34's `。→~` link (`cut-L0H0`) accounts for `+4.18 pp` overall
  (`+12.11 pp` young later) and `+0.06 pp` on `\n`, so whole-`L0H0` knockdown removes an additional general brake
  that also suppresses `\n` and old-stanza `~` (`+3.46 pp` at `6+` chars).
- Free writing (200 poems per head, seeds `1..200`, temp `0.85`) matches forced reading: `-L0H0` raises `~` after
  `。` from `22.87%` to `33.84%`, `\n` after `。` from `10.79%` to `15.66%`, `~`/poem from `3.770` to `4.505`, and
  cuts median closed stanza length from `10` to `6`. `-L1H1` drops `\n` after `。` from `10.79%` to `7.25%` (`\n`/poem
  `1.800` → `1.290`). Double periods `。|。` stay below stock (`0.70%`) under every knockdown (`0.10%` to `0.38%`).
  `-L0H1` leaves sign rates nearly intact (`~|。` `22.15%`, `\n|。` `9.65%`) while degenerating seed 1 into `一年` loops.

**Instrumented read — attention maps and query geometry (200 poems + contrast Families A, B, C):**
- **Attention specialization (200 poems, `t=1..79`, strictly-earlier `j<t` vs self `j=t`):**
  - `L0H0` switches mode completely between boundary types: on `~` (`n=745`) and `\n` (`n=347`) it locks onto itself
    (`77.53%` and `68.40%` self-attention), whereas on `。` (`n=2846`) self-attention collapses to `8.43%` and it looks
    back (`22.99%` on earlier `~`, `55.89%` on words; `70.35%` on the opening `~` in young later stanzas `1-5` chars
    after `。~`, replicating D34's `71.2%`). At post-sign steps (`ids[t-1] = sign`), `L0H0` attends `61.50%` to `~`,
    `41.40%` to `。`, and `59.60%` to `\n`.
  - `L1H0` attends `94.85%` to earlier words on `。` (`1.38%` self) vs `22.54%` self and `15.71%` earlier `。` on `~`;
    at post-sign steps it attends `42.39%` to `~`, `35.01%` to `。`, and `41.25%` to `\n`.
  - `L1H1` puts `9.03%` on earlier `~` and `5.21%` on `\n` at `。` (vs `4.59%` and `0.89%` at `~`).
  - `L0H1` barely reacts to sign identity (`2.88 pp` natural-corpus shift; `80.67%` vs `81.24%` on earlier words).
- **Query vector geometry (`Δq = q(~) - q(。)`, projected onto the model's own directions):**
  - All four heads and the pointer separate `~` from `。` in query space, with Layer 1 and the pointer **amplifying**
    the direct input-embedding axis `(u_~ - u_。) @ W_q^T` (`cos = +0.9324` to `+0.9770`, direct norm ratio `0.6312`
    to `0.6894` of `||Δq||`; Layer 0 `cos = +1.0000` by construction):

| head | `rms_corpus \|\|q\|\|` | `\|\|Δq(~-。)\|\|` | `r_q(~-。)` | `r_q(。-\n)` | prev-key `[:64]` | `SVD(W_k)` `top10` | `Δq·k_obs/√128` (`~`, `。`, `\n` nats) |
|---|---:|---:|---:|---:|---:|---:|---|
| `L0H0` | `6.3940` | `3.4924` | `0.5462` | `0.6137` | `55.0%` | `30.4%` (`gain 1.622`) | `-0.994`, `-0.243`, `-0.896` |
| `L0H1` | `5.8430` | `2.9327` | `0.5019` | `0.5532` | `47.5%` | `27.9%` (`gain 1.500`) | `-0.233`, `-0.487`, `-0.319` |
| `L1H0` | `6.3508` | `5.1098` | `0.8046` | `0.8032` | `72.7%` | `73.3%` (`gain 2.240`) | `-1.862`, `+0.359`, `-1.573` |
| `L1H1` | `5.2277` | `6.2196` | **1.1897** | **1.3580** | `61.7%` | `61.4%` (`gain 2.130`) | `-1.544`, `+0.384`, `-1.634` |
| `PTR` | `8.8717` | `7.4199` | `0.8364` | `0.8565` | `48.9%` | `26.6%` (`gain 1.687`) | `-3.942`, `-0.354`, `-4.506` |

  - In `L1H0` and `L1H1`, `Δq` aligns sharply with the head's principal key subspace (`73.3%` and `61.4%` of energy
    in `top10` singular vectors of `W_k`, `cos(Δq, Δk_obs) = -0.6823` and `-0.5711`) and pushes attention **away**
    from `~`/`\n` keys and **toward** `。` keys when standing on `~` (in `L1H0`, direct prev-key shifts peak at
    `。(-1.92)`, `？(-1.70)`, `！(-1.66)`, `~(-1.25)` nats). In `PTR`, `Δq` suppresses `~` (`-3.942` nats) and `\n`
    (`-4.506` nats) keys right after `~`.

**Three-distance reconciliation with D34 and D39 (Contrast Families A, B, C & sign-averaging):**
- **Distance 0 (Family A, `P + X`, reading the sign directly):** stock `JSD(P(·|P+~), P(·|P+。)) = 0.1368` nats.
  Zeroing all four heads (`-ALL4`) leaves `0.1244` (`-9.1%`); single heads move it `-1.1%` (`-L0H1`) to `+23.0%`
  (`-L1H0`). Immediate `~` vs `。` separation is carried overwhelmingly by the **residual stream + MLPs** reading
  `input.word` directly. By contrast, `-L0H0` alone halves `JSD(~, \n)` from `0.0385` to `0.0178` (`-ALL4` `0.0189`).
- **Distance 1 (Family B, `P + X + Y`, one character past the sign — residual identical):** stock `JSD(~, 。) = 0.0154`
  nats, `JSD(~, \n) = 0.0164`. `-ALL4` eliminates it (`0.0000`, `-99.8%`). Two heads carry it: **`L0H0`** removes
  `-48.1%` (`0.0080`; `~` vs `\n` `0.0164` → `0.0041`) and **`L1H0`** removes `-28.6%` (`0.0110`), while `-L0H1`
  (`+2.7%`) and `-L1H1` (`-3.8%`) do almost nothing.
- **Distance 4–5 (Family C, `head + X + span + 。`, D34 young-stanza contrast):**
  - Key-side attention at final `。` onto `j_X` (and `{j_X, j_X+1}` span): `L0H0` targets `~` (`79.73%` vs `29.98%`
    `。`, `61.79%` `\n`; `|Δspan| = 22.91 pp`); `L1H0` targets the word right after `。` (`span` `79.12%` for `。` vs
    `48.83%` for `~`, `|Δspan| = 30.29 pp`); `L1H1` peaks on `\n` (`43.06%` on `j_X` vs `18.46%` `~`); `PTR` locks
    onto `\n` (`82.37%` on `j_X` vs `19.43%` `~`, `5.30%` `。`); `L0H1` ignores `X` (`|Δspan| = 1.08 pp`).
  - Causal closing gap `P(~ | X=。) - P(~ | X=~)`: stock `+10.77 pp` (`24.26%` vs `13.49%`; `JSD = 0.0430`).
    Zeroing **`L0H0`** reverses the gap to **`-15.65 pp`** (`31.25%` vs `46.90%`, removed `+245.3%`; `JSD` `-43.7%`)
    — because without `L0H0`'s brake, the **pointer** copies the earlier `~` (`-PTR` widens the gap to `+15.74 pp`,
    `-46.2%` removed). `-L1H0` widens the gap to `+14.50 pp` (`-34.7%` removed), `-L1H1` removes `+7.2%`, and `-L0H1`
    removes `+34.3%`.
- **D39 reading-side sign-averaging (`avg(~, 。, \n)` on `input.word`):** globally shifts every head's output on sign
  positions — `L1H1` `50.61%`, `L0H0` `46.40%`, `L1H0` `37.71%`, `L0H1` `25.24%` — cuts `L0H0`'s D34 link from `70.35%`
  to `35.60%` (`attn_TV(at 。) = 23.22%`, `L1H1` `22.50%`), and collapses `P(~ | 。)` by `-15.50 pp` and `P(\n | 。)` by
  `-8.00 pp` (`avg(~, 。)` alone: `-12.70 pp` and `-4.30 pp`, D34 link `35.99%`). Feeding `avg(~, 。, \n)` selectively
  into **`L0H0` only** produces the **opposite sign**: `ΔP(~ | 。) = +2.81 pp` (`+11.04 pp` in young later stanzas),
  vs `-0.48 pp` (`-0.30 pp` young later) for `L0H1` only.

**Checks:** Weights sha256 `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` unchanged start and
end; shared descriptor max abs diff `0.000e+00` (`||embed[~]-embed[。]|| = 0.867051`); reimplemented `forward` matches
stock with `0.000e+00` max abs log-prob diff on 3 fixed inputs (lengths `5`, `10`, `81`); all 4 head knockdowns match
weight-zeroed fresh stock `Daughter` to `0.000e+00`; batched generation matches `common.poem` on `10/10` seeds (and
`5/5` in crosscheck); single-pass vs step-by-step max diff `7.550e-15`; `0` unknown tokens across all `144` contrast
prompts; D01 copy budget reproduces (`0.261` overall, `0.113` at `n=117` after `~`). Independent `crosscheck.py`
(separate code using stock `Daughter.forward` + weight-zeroed copies) passes `40/40` checks.

## What it means
The answer to "who reads the signs?" splits cleanly by **distance and job** rather than collapsing onto a single head:

1. **Right on the sign (distance 0): the residual stream + MLPs do the heavy lifting.** Removing all four attention
   heads leaves `JSD(~, 。)` almost unchanged (`0.1368` → `0.1244`, `-9.1%`) and never causes `。` to bleed into `~`
   sites (`-0.27 pp`). When global input-side `avg(~, 。, \n)` collapses `P(~ | 。)` by `-15.50 pp`, that drop is
   driven primarily by depriving the direct residual/MLP pathway of knowing it stands on a `。` — NOT by blinding
   `L0H0` (whose selective blinding pushes `P(~ | 。)` *up* by `+2.81 pp`).
2. **Across positions (distances 1–5): `L0H0` is uniquely the sign brake.** Reconciling with D34: `L0H0` is indeed
   the sole head whose removal breaks young-stanza inhibition (`+23.00 pp` young later, `+8.04 pp` overall, Family C
   gap reversed from `+10.77 pp` to `-15.65 pp`), and it also suppresses `\n` after `。` (`+2.75 pp`) and carries half
   of distance-1 `~` vs `。` memory (`-48.1%` JSD) and three-quarters of `~` vs `\n` memory (`0.0164` → `0.0041`).
   Without `L0H0`, the pointer's own attraction to earlier `~` (`19.43%` in Family C) actually *pulls* her to close
   early — `L0H0` is what holds that copy pull down.
3. **The rest of the sign circuit is specialized and distributed across `L1H0`, `L1H1`, and `PTR` — not `L0H1`.**
   - **`L1H0`** carries the other share of distance-1 sign memory (`-28.6%` Family B JSD), has the largest matched
     query-side attention shift (`7.03 pp`; `13.58 pp` on A2), and on Family C does the mirror image of `L0H0`
     (attending to the word right after `。` rather than `~`, `79.12%` vs `48.83%`).
   - **`L1H1`** has the largest `~` vs `。` (`r_q = 1.1897`) and `。` vs `\n` (`1.3580`) query shifts of any head,
     the largest output shift under global sign-blinding (`50.61%`), peaks on earlier `\n` (`43.06%`), and works with
     the **pointer** (`82.37%` attention on earlier `\n`; `-PTR` drops `P(\n)` at `\n` sites from `40.72%` to `8.76%`)
     to keep a poem in line-break formatting (`-L1H1` drops `P(\n | \n sites)` to `30.40%` and free-writing `\n | 。`
     from `10.79%` to `7.25%`).
   - **`L0H1`** is the content/repetition head, not a sign head: smallest attention shift (`3.78 pp` Family A,
     `2.88 pp` corpus, `1.08 pp` Family C), smallest sign-blinding impact (`25.24%`), near-zero effect on `P(~ | 。)`
     (`+0.09 pp`), and removing it causes word-loop collapse (`一年，一年...` on seed 1).

Caveats: one prompt (`~`), one temperature (`0.85`), 200 poems for corpus/free-writing estimates, and 12–24 synthetic
templates per contrast family. Whole-head zeroing puts downstream layers slightly off-distribution (partially controlled
by mean-ablation and selective Layer-0 sign-blinding).

## Open questions
- **How do Layer 0 and Layer 1 MLPs split the distance-0 sign distinction?** Since `-ALL4` keeps `0.1244` of `0.1368`
  nats in Family A `JSD(~, 。)`, which MLP neurons (or direct `input.word` → `output.word` skip) decide between `~`,
  `\n`, and content words right after `。`?
- **The `\n` formatting lock (`PTR` + `L1H1`):** `PTR` puts `82.37%` conditional attention on an earlier `\n` and
  `-PTR` drops `P(\n)` at `\n` sites from `40.72%` to `8.76%`, while `-L1H1` drops it to `30.40%`. Does a single
  injected `\n` early in a prompt switch a poem into line-break mode via `PTR` + `L1H1`?
- **Why does `-L1H0` *increase* distance-0 `JSD(~, 。)` by `+23.0%` (`0.1368` → `0.1682`) and widen the Family C brake
  from `+10.77 pp` to `+14.50 pp`?** Is `L1H0` partially damping or smoothing the sign boundary signal written by
  Layer 0?
