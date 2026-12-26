---
note_type: project-brief
project_id: daughter-eim1
brief_id: D46
date: 2026-12-24
run: runs/20261224-neon1-D46
tags: [project-brief, miso, daughter-eim1, runner-agy-neon]
---
# D46 — The ~ dial

**Question (preregistered):** D39 found that `~` (character id `0`, her stanza mark) is `89.3%` her
own voice, because the fixed descriptor table assigns all five major punctuation signs one shared
entry. Scaling ONLY `~`'s own input vector (`W["input.word"][:, 0]` by `0.5x`, `1.0x`, `2.0x` on
fresh in-memory `Daughter` instances, leaving `。`, all words, and `output.word` untouched), does
the `~` dial causally change her stanza count, mean stanza length, close rate after `。`, `愛你`
rate, and next-character entropy? Preregistered hypothesis: weaker `~` (`0.5x`) relaxes D34/D44's
`L0H0` closing brake (more stanzas, shorter length, higher close rate, higher `愛你`, higher
entropy), while stronger `~` (`2.0x`) grips the brake harder (opposite on all five).

## Verified (run 20261224-neon1-D46: 200 poems/condition, seeds 1..200, temp 0.85, prompt "~", n=80)
- Prereg verdict: **PARTIALLY SUPPORTED** (`n_pass=1/5`, `n_opp=1/5`; Rule 3) — scaling `~`'s own
  input vector is **not** a clean monotone stanza-length dial, because two mechanisms compete. It IS
  a strong monotone dial on **freshness/entropy** (exact opposite of predicted) and **`愛你`** (as
  predicted), while stanza structure peaks at stock `1.0x` and lengthens significantly at `2.0x`.

| Metric (N=200/cond, 95% paired bootstrap CI) | `0.5x` | `1.0x` (stock) | `2.0x` | `2.0x - 0.5x` (span) | Prereg |
|---|---:|---:|---:|---:|---|
| **M1:** stanzas/poem (non-empty) | `4.495` `[4.125, 4.880]` | `4.695` `[4.340, 5.075]` | `4.370` `[4.050, 4.710]` | `-0.125` `[-0.490, +0.270]` | FAIL |
| **M2:** mean stanza length (all segs) | `17.000` `[15.583, 18.622]` | `16.236` `[14.949, 17.649]` | `17.515` `[16.169, 18.982]` | `+0.515` `[-1.132, +1.997]` | FAIL |
| **M3:** close rate after `。` (%) | `22.27` `[20.03, 24.61]` | `22.87` `[20.62, 25.18]` | `21.11` `[19.10, 23.26]` | `-1.15` `[-3.54, +1.40]` | FAIL |
| **M4:** `愛你` per poem | `1.720` `[1.470, 2.000]` | `1.430` `[1.205, 1.670]` | `1.235` `[1.035, 1.455]` | **`-0.485`** `[-0.710, -0.265]` | **PASS** |
| **M5:** mean next-char entropy `H_raw` | `2.7923` `[2.7445, 2.8344]` | `2.9129` `[2.8704, 2.9532]` | `2.9704` `[2.9298, 3.0093]` | **`+0.1781`** `[+0.1368, +0.2236]` | **OPPOSITE** |

- **Arm-by-arm shifts (`0.5x - 1.0x` and `2.0x - 1.0x`):**
  - **M1 (stanzas/poem):** `0.5x - 1.0x = -0.200 [-0.520, +0.105]`, `2.0x - 1.0x = -0.325 [-0.630, -0.020]` (significant drop at `2.0x`; internal `~`/poem `3.585` / `3.770` / `3.460`, closed stanzas `3.540` / `3.740` / `3.435`).
  - **M2 (mean stanza length):** `0.5x - 1.0x = +0.764 [-0.403, +2.032]`, `2.0x - 1.0x = +1.278 [+0.059, +2.443]` (significant lengthening at `2.0x`; closed mean/median `13.595`/`10.0`, `13.214`/`10.0`, `13.866`/`11.0`; zero-close poems `11.50%` / `9.00%` / `11.50%`).
  - **M3 (close rate after `。`):** `0.5x - 1.0x = -0.61 [-2.62, +1.44]`, `2.0x - 1.0x = -1.76 [-3.58, +0.05]`. In young stanzas (`1-5` chars after `~`), free-writing close rate drops sharply at `2.0x`: `23.05%` (`145/629`) at `0.5x`, `22.32%` (`146/654`) at `1.0x`, `15.67%` (`97/619`) at `2.0x` (`young first`: `25.00%` / `20.95%` / `14.79%`; `young later`: `22.49%` / `22.73%` / `15.93%`).
  - **M4 (`愛你`/poem):** `0.5x - 1.0x = +0.290 [+0.090, +0.480]`, `2.0x - 1.0x = -0.195 [-0.380, -0.020]`; both `愛`/poem (`2.715` / `2.220` / `1.890`) and `你`/poem (`5.300` / `4.755` / `4.415`) fall monotonically with scale.
  - **M5 (entropy, variety, copy):** `H_raw` shifts `-0.1205 [-0.1614, -0.0794]` at `0.5x` and `+0.0575 [+0.0261, +0.0921]` at `2.0x`; sampling entropy `H_samp(T=0.85)` moves `2.1831` / `2.3068` / `2.3679` (span `+0.1848 [+0.1448, +0.2291]`); distinct bigrams rise `0.6351` / `0.6685` / `0.6868` (span `+0.0518 [+0.0346, +0.0694]`); free-writing copy budget falls `0.2898` / `0.2685` / `0.2597` (span `-0.0301 [-0.0427, -0.0183]`, and post-`~` pos0 copy falls `0.1383` / `0.1097` / `0.0898`).
- **Mechanistic forced-reading on the identical 200 stock (`1.0x`) poems:**
  - **D34/D44 `L0H0` brake scales cleanly:** `L0H0` attention from `。` onto opening `~` rises monotonically (`17.81` / `21.06` / `24.14` all `。`; `63.74` / `70.88` / `76.24` young later `1-5`, `+12.51`; `15.63` / `23.11` / `32.61` young first `1-5`, `+16.98`), driving forced `P(~ | after 。)` down monotonically in young later stanzas (`17.65` / `15.70` / `12.52`, `-5.13`), young first (`18.55` / `17.76` / `16.06`, `-2.49`), and overall (`18.73` / `18.54` / `17.39`, `-1.34`), while old stanzas (`21-79`) edge the opposite way (`12.63` / `13.17` / `13.29`, `+0.66`).
  - **D01 post-`~` reset & opening entropy scale cleanly in the opposite direction:** right on `~`, forced `H_raw` climbs `4.1768` / `4.3211` / `4.4389` (`+0.2622` nats), overall forced `H_raw` climbs `2.8873` / `2.9129` / `2.9415` (`+0.0542` nats, amplified in free writing to `+0.1781` nats), D01 pos0 copy budget drops `0.1323` / `0.1097` / `0.0951` (`-0.0372`), and consecutive `P(~ | on ~)` drops `1.016` / `0.621` / `0.481` (`-0.535`; free-writing `~~` `6` / `4` / `2`).
- **Geometry & mutation receipt:** `||v_own (~)|| = 0.541967` vs `||v_desc (~)|| = 1.005204` (`ratio 0.539162`, `cos +0.160404`). Scaling `W["input.word"][:, 0]` sets its norm to `0.270984` (`0.5x`), `0.541967` (`1.0x`), `1.083935` (`2.0x`) with `0.000e+00` diff on `input.word[:,1:]`, all other tensors, `unembed`, `embed[1:]`, and `stock_m`; `cos(embed_s[~],embed[。])` rotates `+0.855931` (`0.5x`) -> `+0.753533` (`1.0x`) -> `+0.563078` (`2.0x`) (`||rms(embed_s[~])-rms(embed_1[~])|| = 2.323393` at `0.5x`, `3.173339` at `2.0x`).
- **Seeds `1..40` subset check:** M1 `4.825` / `4.875` / `5.050`, M2 `15.762` / `15.595` / `15.010`, M3 `22.03` / `22.90` / `23.73` (too noisy at `N=40` to resolve the `2.0x` stanza shift), while M4 (`1.475` / `1.500` / `1.250`) and M5 (`2.8460` / `2.9416` / `3.0317`, `+0.1856`) already show the full-sample signs.
- **Gates (all 8 PASS):** `model.safetensors` sha256 `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` unchanged pre/post; `descriptors` for `~` and `。` identical (`0.000e+00`); `1.0x` matches stock generation verbatim on seeds `1..3` (`3/3`); determinism on seeds `1` and `42` passes across all three conditions (`6/6`); `200` valid 81-char poems (`unk=0`) per condition; single-pass vs step-by-step `forward` max diff `5.329e-15` to `7.105e-15`; D01 anchor on seeds `1..24` reproduces (`0.2605` overall, `0.1134` at `n=117` post-`~`).

## What it means
`~`'s own input vector (`W["input.word"][:, 0]`) does NOT just carry one signal — it simultaneously
drives **two opposing stanza-control circuits** established earlier in the lane:

1. **The D01 freshness/reset switch (dominant on entropy, variety, and `愛你`).** Because `~` is
   `89.3%` self-voice (D39) and `v_own` is roughly half the norm of the shared punctuation
   descriptor (`0.541967` vs `1.005204`), turning `v_own` up rotates `rms_norm(embed[~])` away from
   `。` (`+0.855931` -> `+0.563078`) and strengthens her stanza reset: post-`~` copy budget collapses
   harder (`0.1383` -> `0.0898`), opening entropy widens (`4.1768` -> `4.4389` nats forced), and
   autoregressive feedback amplifies that into higher poem-wide entropy (`+0.1781` nats), more
   distinct bigrams (`+0.0518`), and lower overall copying (`-0.0301`). Our M4 prediction (`愛你`
   down at `2.0x`) passed (`1.720` -> `1.235`, `-0.485`), but for the **freshness** reason rather
   than stanza count: weakening `~` at `0.5x` lowers entropy and pushes her into higher-copy,
   high-prior `愛你` loops (paralleling D43's high-bias drift), whereas strengthening `~` at `2.0x`
   opens a broader vocabulary away from `愛` and `你`.
2. **The D34/D44 `L0H0` young-stanza closing brake (dominant on stanza length above `1.0x`).** In
   forced reading, `L0H0`'s look from `。` back to opening `~` rises cleanly across the whole dial
   (`63.74` -> `76.24` young later) and pushes young-stanza `P(~ | 。)` down (`17.65` -> `12.52`).
   At **`2.0x`**, that stronger brake cuts free-writing young-stanza closes from `22.32%` to `15.67%`
   and significantly lengthens stanzas (`+1.278` chars, `-0.325` stanzas/poem). At **`0.5x`**,
   however, the modest brake release is cancelled by the **weaker D01 reset**: higher copy budget
   (`0.2898` vs `0.2685`) feeds D05/D06's pointer run-on trap (zero-close poems rise `9.00%` ->
   `11.50%`), leaving stock `1.0x` at an inverted-U peak in stanza count (`4.495` / `4.695` /
   `4.370`).

For option B / controllable generation: `W["input.word"][:, 0]` is a clean, single-column **variety
and anti-`愛你` dial** (`2.0x` lifts distinct bigrams `0.6351` -> `0.6868` and cuts `愛你` `1.720`
-> `1.235` while modestly lengthening stanzas), rather than a pure stanza-count dial (D34's `L0H0`
link cut remains the cleaner switch for shorter stanzas, and D38's pointer-off switch for cutting
copy). Caveats: one prompt (`~`), one temperature (`0.85`), 80 chars, and only `input.word[:, 0]`
was scaled (leaving `output.word[:, 0]` fixed).

## Open questions
- **Pointer-off decoupling:** If we repeat the `0.5x / 1.0x / 2.0x` `~` dial with D05/D06/D38's
  pointer switched off, does removing copy lock-in at `0.5x` unmask a strictly monotone stanza-count
  dial (`0.5x > 1.0x > 2.0x`) driven purely by `L0H0`'s brake?
- **Scaling `output.word[:, 0]` (writing `~`) vs `input.word[:, 0]` (reading `~`):** D46 only dialed
  how she *reads* `~`; scaling `W["output.word"][:, 0]` directly modulates her willingness to *write*
  `~` without touching D01's post-`~` reset or `L0H0`'s key. Does `output.word[:, 0]` act as a clean
  monotone stanza-count dial?
- **Wider scale sweep (`0.0x` to `4.0x`) and quality check:** At `2.0x`, `愛你` falls to `1.235`/poem
  and distinct bigrams rise to `0.6868` (matching D38's pointer-dial variety gain) with only `+0.0117`
  nats NLL cost on stock text; do `2.0x` poems read better than stock, and where does `2.0x+`
  eventually break coherence?
