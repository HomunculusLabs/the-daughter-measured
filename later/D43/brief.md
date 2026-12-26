---
note_type: project-brief
project_id: daughter-eim1
brief_id: D43
date: 2026-12-24
run: runs/20261224-neon1-D43
tags: [project-brief, miso, daughter-eim1, runner-agy-neon]
---
# D43 — Poem arcs

**Question (preregistered):** Across 500 generated poems (80 chars from `~`), do final stanzas differ systematically from first stanzas in closure/opener character rates, stanza length, and first-final Jaccard echo against a cross-poem null?

## Verified (numbers exactly as printed in output.txt)
- Prereg verdict: **REFUTED** (`1/3` preregistered predictions passed; verdict rule `2` triggered because both `P1_rev=True` and `P2_rev=True` — the lexical arc is real and highly significant, but runs in the exact opposite direction from the preregistered closure/opener hypothesis).
- Gates: weights sha256 `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90` `PASS` pre- and post-run; determinism on seed `1` `PASS` (`len=81`, `starts_with_tilde=True`); corpus completeness `PASS` (`n=500`, `all_len=81`, `unknown_chars=0`, `gen_seconds=89.56`).
- Corpus stanza geometry: `1874` internal `~` markers (`mean 3.748/poem`), `15` consecutive `~~` empty segments skipped, `47/500` (`9.40%`) poems with `0` internal `~`, `19/500` (`3.80%`) ending on `~`; `481` non-empty trailing truncated segments (`mean=27.019`, `median=16.0`, `std=26.261`, `min=1`, `max=80`).
- Primary sample (`k >= 2` closed stanzas): `M = 384 / 500` (`76.80%`); `first=384` (`N_first=5346`), `middle=1022` (`N_middle=11509`), `final=384` (`N_final=6186`).
- **(a) Closure group (`誰 呢 嗎 永 生 歲 憶 忘`) — P1 FAIL (`P1_rev=True`):** drops monotonically from `first=150/5346` (`28.06/1k`, `2.806%`) to `middle=259/11509` (`22.50/1k`, `2.250%`) to `final=126/6186` (`20.37/1k`, `2.037%`). Shift (`final - first`): `delta=-0.007690` (`-7.69/1k`, `95% CI [-14.55, -0.62]/1k`), `ratio=0.7259`, `rel=-27.41%` (`95% CI [-46.30%, -2.76%]`), `z=-2.694`. Per-character (`n_first`/`n_mid`/`n_final`): `誰` `14`/`23`/`11` (`-32.1%`, `z=-0.97`), `呢` `7`/`7`/`2` (`-75.3%`, `z=-1.89`), `嗎` `34`/`29`/`20` (`-49.2%`, `z=-2.45`), `永` `0`/`3`/`0`, `生` `38`/`33`/`28` (`-36.3%`, `z=-1.83`), `歲` `37`/`121`/`43` (`+0.4%`, `z=+0.02`), `憶` `1`/`5`/`0` (`-100.0%`, `z=-1.08`), `忘` `19`/`38`/`22` (`+0.1%`, `z=+0.00`).
- **(a) Opener group (`我 你 唱 來`) — P2 FAIL (`P2_rev=True`):** rises monotonically from `first=857/5346` (`160.31/1k`, `16.031%`) to `middle=2025/11509` (`175.95/1k`, `17.595%`) to `final=1203/6186` (`194.47/1k`, `19.447%`). Shift (`first - final`): `delta=-0.034165` (`-34.16/1k`, `95% CI [-51.40, -17.01]/1k`), `ratio=0.8243`, `rel=-17.57%` (`95% CI [-25.47%, -9.13%]`), `z=-4.776`. Per-character (`n_first`/`n_mid`/`n_final`, `first - final` `rel%`, `z`): `我` `349`/`847`/`546` (`-26.0%`, `z=-4.60`), `你` `332`/`780`/`427` (`-10.0%`, `z=-1.50`), `唱` `28`/`64`/`48` (`-32.5%`, `z=-1.67`), `來` `148`/`334`/`182` (`-5.9%`, `z=-0.56`).
- **(a) Top-10 over-represented in final closed stanzas (`n_first`/`n_final`, `d/1k`, `rel%`, `z`):**
  1. `我` (`349`/`546`, `+22.98`, `+35.2%`, `+4.60`)
  2. `兒` (`26`/`73`, `+6.94`, `+142.6%`, `+4.03`)
  3. `你` (`332`/`427`, `+6.92`, `+11.1%`, `+1.50`)
  4. `了` (`67`/`118`, `+6.54`, `+52.2%`, `+2.79`)
  5. `聽` (`51`/`99`, `+6.46`, `+67.8%`, `+3.06`)
  6. `\n` (`48`/`94`, `+6.22`, `+69.2%`, `+3.02`)
  7. `見` (`28`/`70`, `+6.08`, `+116.1%`, `+3.55`)
  8. `也` (`131`/`189`, `+6.05`, `+24.7%`, `+1.97`)
  9. `夢` (`12`/`48`, `+5.51`, `+245.7%`, `+4.10`)
  10. `春` (`19`/`53`, `+5.01`, `+141.1%`, `+3.41`)
- **(a) Top-10 under-represented in final closed stanzas (`n_first`/`n_final`, `d/1k`, `rel%`, `z`):**
  1. `月` (`122`/`98`, `-6.98`, `-30.6%`, `-2.73`)
  2. `千` (`35`/`9`, `-5.09`, `-77.8%`, `-4.42`)
  3. `，` (`150`/`143`, `-4.94`, `-17.6%`, `-1.68`)
  4. `？` (`51`/`29`, `-4.85`, `-50.9%`, `-3.13`)
  5. `愛` (`189`/`192`, `-4.32`, `-12.2%`, `-1.29`)
  6. `時` (`48`/`34`, `-3.48`, `-38.8%`, `-2.22`)
  7. `嗎` (`34`/`20`, `-3.13`, `-49.2%`, `-2.45`)
  8. `們` (`23`/`9`, `-2.85`, `-66.2%`, `-2.90`)
  9. `生` (`38`/`28`, `-2.58`, `-36.3%`, `-1.83`)
  10. `輕` (`23`/`11`, `-2.52`, `-58.7%`, `-2.49`)
- **(a) Companion content log2 RR (S7) & omnibus test:** Strongest log2 RR gains in final are `夢` (`+1.746`), `兒` (`+1.261`), `春` (`+1.246`), `見` (`+1.096`); strongest drops are `千` (`-2.112`), `們` (`-1.517`), `好` (`-1.368`), `夜` (`-1.258`), `輕` (`-1.242`). Omnibus within-poem swap test (`B=2000`): `TV_obs=0.138616` vs `TV_null_mean=0.103215`, `TV_null_p95=0.115611`, `TV_null_max=0.133384`, `ge_count=0/2000`, `omnibus_p=0.000500`.
- **(b) Stanza length by position (L1 diagnostic FAIL — final stanzas are longer):** `first`: `n=384`, `mean=13.922`, `median=11.0`, `std=11.806`, `min=1`, `max=71`; `middle`: `n=1022`, `mean=11.261`, `median=9.0`, `std=8.575`, `min=1`, `max=55`; `final`: `n=384`, `mean=16.109`, `median=13.0`, `std=12.417`, `min=1`, `max=65`; `all_in_corpus`: `n=1859`, `mean=13.518`, `median=10.0`. Shift (`final - first`): `diff=+2.188` chars, `95% CI [+0.435, +3.940]`.
- **(b) Censoring control (S2):** Pooled ordinal means shrink (`ord=0: 16.413`, `ord=1: 15.789`, `ord=2: 13.775`, `ord=3: 12.462`, `ord=4+: 9.254`) from stanza-count composition, yet within-poem paired ordinal `0` vs `1` (both `start_pos < 40`, `n=367`) lengthens: `mean_ord0=12.253`, `mean_ord1=15.965`, `diff(ord1-ord0)=+3.711`, `95% CI [+2.212, +5.136]`. When `final` starts `< 40` (`n=120`): `mean_first=12.775`, `mean_final=25.458`, `diff=+12.683`, `95% CI [+9.550, +15.925]`.
- **(c) First-final echo (Jaccard) — P3 PASS:** Observed (`M=384`): `mean=0.1708` (`95% CI [0.1605, 0.1812]`), `median=0.1500`, `std=0.1056`, `min=0.0000`, `max=0.5833`. Position-matched cross-poem null (`147072` pairs): `exact_mean=0.1452`, `pair_p95=0.3182` (`36/384` or `9.38%` of observed poems exceed `pair_p95`). Derangement null of the mean (`B=2000`): `perm_mean=0.1452`, `perm_p95=0.1511`, `perm_max=0.1560`, `diff(obs-exact_null)=+0.0256`, `ge_count=0/2000`, `echo_p=0.000500`. Any-stanza cross-poem null (`1859` stanzas, `1722772` pairs): `exact_mean=0.1467`, `pair_p95=0.3333`, `rep_p95=0.1554`, `p=0.000500`. Content-only Jaccard (S4, `0/384` empty): `obs=0.1121` (`95% CI [0.1013, 0.1231]`), `exact_null=0.0867`, `diff=+0.0254`, `perm_p95=0.0930`, `pair_p95=0.2727` (`31/384`, `8.07%`), `echo_p=0.000500`.
- **Ring arc vs monotonic coherence (S3, `M3 = 315` poems with `k >= 3`):** `(first, second)` `obs=0.1916` (`null=0.1422`, `diff=+0.0494`), `(first, middle_all)` `obs=0.1787` (`null=0.1438`, `diff=+0.0349`), `(first, final)` `obs=0.1700` (`null=0.1471`, `diff=+0.0229`), `(penultimate, final)` `obs=0.2309` (`null=0.1627`, `diff=+0.0682`). Paired `(first, second) - (first, final) = +0.0216` (`95% CI [+0.0071, +0.0366]`); paired `(penultimate, final) - (first, final) = +0.0609` (`95% CI [+0.0428, +0.0802]`). Content-only S3 mirrors this (`+0.0523`, `+0.0227`, `+0.0696`).
- **Sensitivities & mechanism checks (S1, S6, S8):**
  - S1 (all non-empty segments including trailing, `M = 453 / 500`, `90.60%`): same directions — closure `rel=-21.86%` (`95% CI [-40.16%, +4.64%]`, `z=-2.628`), opener `rel=-16.74%` (`95% CI [-23.90%, -8.83%]`, `z=-5.613`), `\n` rises `+298.6%` (`11.97` to `47.71/1k`, `z=+13.11`) while `愛` drops `-45.4%` (`z=-6.34`) and `。` drops `-12.9%` (`z=-4.15`); lengths `16.413` / `12.557` / `21.004` (`diff=+4.592`, `95% CI [+2.198, +6.914]`); Jaccard `obs=0.1571` vs `exact_null=0.1263` (`diff=+0.0308`, `perm_p95=0.1315`, `echo_p=0.000500`); `TV_obs=0.159101` (`omnibus_p=0.000500`).
  - S6 (length-matched `8..20` chars, paired `n_poems=83`): closure `rel=-35.80%` (`z=-1.435`), opener `rel=-23.23%` (`z=-2.788`) — the lexical shift survives length control. Within-stanza content-only arc (`n=1200`, `first3` vs `last3`): closure leans higher at stanza end (`26.67` vs `32.22/1k`, `+20.83%`, `z=+1.394`) while openers are also higher at stanza end (`209.17` vs `256.94/1k`, `first3_vs_last3_rel=-18.59%`, `z=-4.795`).
  - S8 (`W['bias']`, shape `(128, 384)`): strictly constant across all positions (`early(t=1..15)=-1.2928`, `late(t=50..80)=-1.2928`, `shift=+0.0000` for every character); opener group carries a much higher static base bias (`+2.4176`, with `我` `+3.1671` and `你` `+2.8869`) than the closure group (`-0.1742`).

## What it means
Her poems **do** end differently than they begin (`TV_obs=0.138616`, `omnibus_p=0.000500`), but the arc is not a literary opener-to-closure progression — it is a **context-and-pointer drift** that inverts both lexical predictions.

First stanzas, written when the context window is nearly empty and the vocabulary branch dominates, carry her freshest imagery and rhetorical questions (`月`, `千`, `時`, `輕`, `夜`, `風`, `？`, `嗎`, `呢`, `生`, `愛`). As the poem accumulates text, `W['bias']` contributes zero positional drift (`shift=+0.0000`), yet dynamic attention and pointer copying steadily pull her toward high-base-bias lyric pronouns, sensory refrains, and line breaks (`我`, `兒`, `你`, `了`, `聽`, `\n`, `見`, `也`, `夢`, `春`, `唱`). That same pointer ramp-up explains the other two surprises:
1. **Stanzas lengthen rather than shorten** (`+2.188` chars overall; `+3.711` chars from ordinal `0` to `1` even with ample remaining budget), matching earlier pointer-suppression of `~` closure — later stanzas stay open longer before closing.
2. **Echo is monotonic decay plus strengthening local copy, not a ring return.** First-final Jaccard (`0.1708` vs `0.1452` null) is genuinely elevated, but on `k >= 3` poems it is weaker than adjacent early overlap (`(first, second)` `diff=+0.0494` vs `(first, final)` `+0.0229`), while late adjacent overlap jumps highest of all (`(penultimate, final)` `diff=+0.0682`). She is not circling back to close a thematic frame; she is becoming more locally self-similar as her pointer takes over.

## Open questions
- **Pointer-off control:** If we re-run D43 with the pointer branch cut (silence arm), does the inverted lexical drift (`我/兒/了/聽/\n` rising, `月/千/？/嗎/生` falling) and the ordinal `0` -> `1` length growth (`+3.711` chars) vanish, or do the two transformer attention layers carry a genuine multi-stanza drift of their own?
- **Longer horizon (`128`+ chars, past window wrap):** At `80` chars the first stanza stays inside the `128`-char window throughout; past `128` chars (`_push` keeps the last `64`), does first-final echo collapse to the cross-poem null once the first stanza scrolls out of pointer reach?
- **Training-corpus origin of the imagery-to-lyric shift:** In the EIM-1 training poems themselves, did agents actually open with moon/thousand/question phrasing (`月`/`千`/`？`/`嗎`) and drift into `我`/`聽見`/`夢`/`兒`, or is the shift purely an emergent feedback loop between static unigram bias (`我` `+3.1671`) and autoregressive copying?

## Qualification (2026-12-25, parent, from D47's crosscheck)
D47's 30,000-poem replication qualifies two specifics: (1) the positional arc SURVIVES with the pointer off (images 1.02, persons 0.95), so the arc is not pointer-driven — the mechanism remains open; (2) the -27.41% closure-character drop in final stanzas is mostly small-sample at N=500 (490 of 10,000 resamples of 500 poems come out that low; on 10,000 poems the closers hardly fall). The headline — opener characters rise in final stanzas, final stanzas lengthen, the echo is decay — stands; read the closer-drop with its interval.
