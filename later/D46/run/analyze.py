"""D46 — The ~ dial (run 20261224-neon1-D46).

Preregistered in PREREG.md next to this file. Every number quoted in the brief
appears verbatim in output.txt.
"""
import hashlib
import json
import os
import resource
import sys
import time

sys.dont_write_bytecode = True  # leave no files outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = "lab-profile/cron/daughter-lane"
sys.path.insert(0, LANE)

from tools.common import ROOT, WDIR, load, poem  # noqa: E402

sys.path.insert(0, ROOT)
from daughter import Daughter, rms_norm  # noqa: E402

import torch  # noqa: E402

T0 = time.time()
EXPECTED_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SCALES = (0.5, 1.0, 2.0)
N_POEMS = 200
GEN_LEN = 80
TEMP = 0.85
PROMPT = "~"
BOOT_B = 2000
BOOT_SEED = 20261224


def hdr(title):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def cos_sim(a, b):
    return float((a @ b) / (a.norm() * b.norm()))


def ci95(samples):
    lo = float(torch.quantile(samples, 0.025))
    hi = float(torch.quantile(samples, 0.975))
    return lo, hi


def make_scaled_model(stock_model, config, scale):
    W_mod = {k: v.clone() for k, v in stock_model.W.items()}
    W_mod["input.word"][:, 0] = W_mod["input.word"][:, 0] * float(scale)
    return Daughter(W_mod, config, dtype=torch.float64)


def parse_poem_stats(text):
    """Compute per-poem stanza, close-rate, and lexical counts from an 81-char poem."""
    gen = text[1:]
    parts = gen.split("~")
    segs = [s for s in parts if len(s) > 0]
    closed_segs = [s for s in parts[:-1] if len(s) > 0]
    n_tilde = gen.count("~")
    n_double_tilde = sum(1 for i in range(len(gen) - 1) if gen[i] == "~" and gen[i + 1] == "~")
    first_len = len(parts[0])
    first_closed = len(parts) > 1

    # Close rate after 。 (indices 1..79 in 81-char text, so text[i+1] exists)
    n_period = 0
    n_close = 0
    buckets = {k: [0, 0] for k in ("1-5", "6-10", "11-20", "21-40", "41-79")}
    first_st = [0, 0]
    later_st = [0, 0]
    young_first = [0, 0]
    young_later = [0, 0]
    aini_p = [0, 0]
    other_p = [0, 0]

    last_tilde = 0
    for i in range(1, len(text) - 1):
        ch = text[i]
        if ch == "~":
            last_tilde = i
        elif ch == "。":
            dist = i - last_tilde
            closed = 1 if text[i + 1] == "~" else 0
            n_period += 1
            n_close += closed
            if dist <= 5:
                bk = "1-5"
            elif dist <= 10:
                bk = "6-10"
            elif dist <= 20:
                bk = "11-20"
            elif dist <= 40:
                bk = "21-40"
            else:
                bk = "41-79"
            buckets[bk][0] += closed
            buckets[bk][1] += 1
            if last_tilde == 0:
                first_st[0] += closed
                first_st[1] += 1
                if dist <= 5:
                    young_first[0] += closed
                    young_first[1] += 1
            else:
                later_st[0] += closed
                later_st[1] += 1
                if dist <= 5:
                    young_later[0] += closed
                    young_later[1] += 1
            if i >= 3 and text[i - 2:i + 1] == "愛你。":
                aini_p[0] += closed
                aini_p[1] += 1
            else:
                other_p[0] += closed
                other_p[1] += 1

    n_bigrams = len(gen) - 1
    dist_bi = len(set(gen[i:i + 2] for i in range(n_bigrams))) / n_bigrams if n_bigrams > 0 else 0.0

    return {
        "n_stanzas": len(segs),
        "stanza_chars": sum(len(s) for s in segs),
        "seg_lens": [len(s) for s in segs],
        "closed_lens": [len(s) for s in closed_segs],
        "n_closed": len(closed_segs),
        "n_tilde": n_tilde,
        "zero_close": 1 if n_tilde == 0 else 0,
        "n_double_tilde": n_double_tilde,
        "first_len": first_len,
        "first_closed": 1 if first_closed else 0,
        "n_period": n_period,
        "n_close": n_close,
        "buckets": buckets,
        "first_st": first_st,
        "later_st": later_st,
        "young_first": young_first,
        "young_later": young_later,
        "aini_p": aini_p,
        "other_p": other_p,
        "n_aini": gen.count("愛你"),
        "n_ai": gen.count("愛"),
        "n_ni": gen.count("你"),
        "dist_bi": dist_bi,
    }


def compute_entropy_and_copy(model, poems_list):
    """Single-pass batched forward over all poems (T=80 <= 128)."""
    ids = torch.tensor([model.encode(p) for p in poems_list], dtype=torch.long)
    cache = {}
    with torch.no_grad():
        lp = model.forward(ids[:, :-1], cache=cache)  # [N, 80, 384]
    p_raw = lp.exp()
    h_raw = torch.where(p_raw > 0, -p_raw * lp, torch.zeros_like(p_raw)).sum(dim=-1)  # [N, 80]

    lp_s = lp.clone()
    lp_s[:, :, 1] = -torch.inf
    lps = (lp_s / TEMP).log_softmax(dim=-1)
    ps = lps.exp()
    h_samp = torch.where(ps > 0, -ps * lps, torch.zeros_like(ps)).sum(dim=-1)  # [N, 80]

    copy_budget = cache["copy"].sum(dim=-1)  # [N, 80]
    nll = -lp.gather(2, ids[:, 1:, None]).squeeze(-1)  # [N, 80]
    return ids, lp, h_raw, h_samp, copy_budget, nll, cache


print("D46 — The ~ dial (run 20261224-neon1-D46)")
print(f"config: scales={SCALES}, N={N_POEMS}, seeds=1..{N_POEMS}, prompt='{PROMPT}', n={GEN_LEN}, temp={TEMP}, boot_B={BOOT_B}")

# ======================================================================================
hdr("GATES 1-3 — Weights integrity, shared descriptor check, and mutation receipts")
# ======================================================================================
weights_path = os.path.join(WDIR, "model.safetensors")
config_path = os.path.join(WDIR, "config.json")
sha_pre = sha256_file(weights_path)
cfg_sha_pre = sha256_file(config_path)
print(f"gate1_pre: model.safetensors sha256 = {sha_pre} (expected {EXPECTED_SHA}) -> {'PASS' if sha_pre == EXPECTED_SHA else 'FAIL'}")
print(f"gate1_pre: config.json       sha256 = {cfg_sha_pre}")
if sha_pre != EXPECTED_SHA:
    print("VERDICT: BLOCKED (weights sha256 mismatch)")
    sys.exit(1)

config = json.load(open(config_path, encoding="utf8"))
stock_m = load(threads=1)
assert stock_m.vocab[0] == "~" and stock_m.id["~"] == 0, "char id 0 is not ~"
id_tilde = stock_m.id["~"]
id_period = stock_m.id["。"]
id_nl = stock_m.id["\n"]
desc_diff = float((stock_m.W["descriptors"][:, id_tilde] - stock_m.W["descriptors"][:, id_period]).abs().max())
print(f"gate2: vocab[0]='{stock_m.vocab[0]}' (id={id_tilde}), id['。']={id_period}, id['\\n']={id_nl}, "
      f"max_abs_diff(descriptors[:,~], descriptors[:,。]) = {desc_diff:.3e} -> {'PASS' if desc_diff == 0.0 else 'FAIL'}")
if desc_diff != 0.0:
    print("VERDICT: BLOCKED (descriptor check failed)")
    sys.exit(1)

# Geometry of stock ~ input embedding decomposition
v_own_orig = stock_m.W["input.word"][:, 0].clone()
v_desc_orig = (stock_m.W["input.meaning"] @ stock_m.W["descriptors"])[:, 0].clone()
v_embed_orig = stock_m.embed[0].clone()
v_embed_period = stock_m.embed[id_period].clone()
v_embed_nl = stock_m.embed[id_nl].clone()
own_norm_orig = float(v_own_orig.norm())
desc_norm_orig = float(v_desc_orig.norm())
print("\nStock ~ input embedding decomposition (embed[0] = input.word[:,0] + (input.meaning @ descriptors)[:,0]):")
print(f"  ||v_own (~)||  = {own_norm_orig:.6f}")
print(f"  ||v_desc (~)|| = {desc_norm_orig:.6f}")
print(f"  ||v_own|| / ||v_desc|| = {own_norm_orig / desc_norm_orig:.6f}")
print(f"  cos(v_own, v_desc)     = {cos_sim(v_own_orig, v_desc_orig):+.6f}")
print(f"  ||embed[~]||   = {float(v_embed_orig.norm()):.6f}")
print(f"  ||embed[。]||  = {float(v_embed_period.norm()):.6f}")
print(f"  ||embed[~] - embed[。]|| = {float((v_embed_orig - v_embed_period).norm()):.6f}")
print(f"  cos(embed[~], embed[。]) = {cos_sim(v_embed_orig, v_embed_period):+.6f}")

# Build fresh instances and print mutation receipts
models = {}
gate3_ok = True
print("\nMutation receipts (fresh Daughter instances from cloned in-memory W dicts):")
for sc in SCALES:
    m_sc = make_scaled_model(stock_m, config, sc)
    models[sc] = m_sc
    col_after = m_sc.W["input.word"][:, 0]
    norm_after = float(col_after.norm())
    ratio = norm_after / own_norm_orig
    norm_err = abs(norm_after - sc * own_norm_orig)
    diff_other_cols = float((m_sc.W["input.word"][:, 1:] - stock_m.W["input.word"][:, 1:]).abs().max())
    diff_other_tensors = max(
        float((m_sc.W[k] - stock_m.W[k]).abs().max())
        for k in stock_m.W.keys() if k != "input.word"
    )
    diff_unembed = float((m_sc.unembed - stock_m.unembed).abs().max())
    diff_embed_rest = float((m_sc.embed[1:] - stock_m.embed[1:]).abs().max())
    e0 = m_sc.embed[0]
    r0 = rms_norm(e0)
    r0_stock = rms_norm(v_embed_orig)
    r_period = rms_norm(v_embed_period)
    cond_ok = (norm_err < 1e-12 and diff_other_cols == 0.0 and diff_other_tensors == 0.0
               and diff_unembed == 0.0 and diff_embed_rest == 0.0)
    gate3_ok = gate3_ok and cond_ok
    print(f"  [scale={sc:.1f}x] tensor='input.word' col=0 (char='~'):")
    print(f"    norm_before = {own_norm_orig:.6f}, norm_after = {norm_after:.6f}, ratio = {ratio:.6f}, err = {norm_err:.3e}")
    print(f"    untouched checks: input.word[:,1:] max_diff={diff_other_cols:.3e}, other_W max_diff={diff_other_tensors:.3e}, "
          f"unembed max_diff={diff_unembed:.3e}, embed[1:] max_diff={diff_embed_rest:.3e} -> {'PASS' if cond_ok else 'FAIL'}")
    print(f"    embed[0] geometry: ||embed_s[~]||={float(e0.norm()):.6f}, "
          f"||embed_s[~]-embed_1[~]||={float((e0 - v_embed_orig).norm()):.6f}, "
          f"cos(embed_s[~],embed_1[~])={cos_sim(e0, v_embed_orig):+.6f}, "
          f"cos(embed_s[~],embed[。])={cos_sim(e0, v_embed_period):+.6f}, "
          f"||rms(embed_s[~])-rms(embed_1[~])||={float((r0 - r0_stock).norm()):.6f}, "
          f"cos(rms_s[~],rms[。])={cos_sim(r0, r_period):+.6f}")

stock_untouched = float((stock_m.W["input.word"][:, 0] - v_own_orig).abs().max())
print(f"  stock_m untouched check: max_diff = {stock_untouched:.3e}")
print(f"gate3 (mutation receipts): {'PASS' if (gate3_ok and stock_untouched == 0.0) else 'FAIL'}")
if not (gate3_ok and stock_untouched == 0.0):
    print("VERDICT: BLOCKED (mutation receipt failed)")
    sys.exit(1)

# ======================================================================================
hdr("GATES 4-5 — Stock reproduction (1.0x, seeds 1-3) and determinism (2 seeds/cond)")
# ======================================================================================
gate4_matches = 0
for s in (1, 2, 3):
    p_stock = poem(stock_m, s, n=GEN_LEN, temperature=TEMP, prompt=PROMPT)
    p_one = models[1.0].generate(PROMPT, n=GEN_LEN, temperature=TEMP, seed=s)
    match = (p_stock == p_one)
    gate4_matches += int(match)
    print(f"  stock vs 1.0x fresh instance, seed {s}: exact_match={match} (len={len(p_one)})")
print(f"gate4 (1.0x reproduces stock exactly on seeds 1-3): {gate4_matches}/3 -> {'PASS' if gate4_matches == 3 else 'FAIL'}")
if gate4_matches != 3:
    print("VERDICT: BLOCKED (1.0x did not reproduce stock generation)")
    sys.exit(1)

det_seeds = (1, 42)
det_matches = 0
for sc in SCALES:
    for s in det_seeds:
        pa = models[sc].generate(PROMPT, n=GEN_LEN, temperature=TEMP, seed=s)
        pb = models[sc].generate(PROMPT, n=GEN_LEN, temperature=TEMP, seed=s)
        ok = (pa == pb)
        det_matches += int(ok)
        print(f"  determinism scale={sc:.1f}x seed={s}: exact_match={ok}")
print(f"gate5 (determinism within each condition on 2 seeds): {det_matches}/6 -> {'PASS' if det_matches == 6 else 'FAIL'}")
if det_matches != 6:
    print("VERDICT: BLOCKED (determinism check failed)")
    sys.exit(1)

# ======================================================================================
hdr(f"GENERATION — {N_POEMS} poems per condition (seeds 1..{N_POEMS}, temp={TEMP}, prompt='{PROMPT}', n={GEN_LEN})")
# ======================================================================================
poems_by_scale = {}
t_gen0 = time.time()
for sc in SCALES:
    ts = time.time()
    m_sc = models[sc]
    plist = [m_sc.generate(PROMPT, n=GEN_LEN, temperature=TEMP, seed=s) for s in range(1, N_POEMS + 1)]
    poems_by_scale[sc] = plist
    print(f"  generated {len(plist)} poems for scale={sc:.1f}x in {time.time() - ts:.2f} s")
print(f"total generation time: {time.time() - t_gen0:.2f} s")

# Gate 6: Corpus integrity
gate6_ok = True
for sc in SCALES:
    plist = poems_by_scale[sc]
    bad_len = sum(1 for p in plist if len(p) != GEN_LEN + 1)
    bad_start = sum(1 for p in plist if not p.startswith(PROMPT))
    unk_cnt = sum(models[sc].encode(p).count(1) for p in plist)
    ok = (len(plist) == N_POEMS and bad_len == 0 and bad_start == 0 and unk_cnt == 0)
    gate6_ok = gate6_ok and ok
    print(f"  integrity scale={sc:.1f}x: n={len(plist)}, bad_len={bad_len}, bad_start={bad_start}, unk={unk_cnt} -> {'PASS' if ok else 'FAIL'}")
print(f"gate6 (corpus integrity): {'PASS' if gate6_ok else 'FAIL'}")
if not gate6_ok:
    print("VERDICT: BLOCKED (corpus integrity failed)")
    sys.exit(1)

# Gate 7: Single-pass forward vs step-by-step forward on seed 1 for all 3 conditions
gate7_ok = True
for sc in SCALES:
    m_sc = models[sc]
    ids1 = torch.tensor([m_sc.encode(poems_by_scale[sc][0])], dtype=torch.long)
    with torch.no_grad():
        lp_full = m_sc.forward(ids1[:, :-1])[0]  # [80, 384]
        diffs = []
        for t in range(GEN_LEN):
            lp_step = m_sc.forward(ids1[:, :t + 1])[0, -1]
            diffs.append(float((lp_full[t] - lp_step).abs().max()))
    max_d = max(diffs)
    ok = max_d < 1e-9
    gate7_ok = gate7_ok and ok
    print(f"  single-pass vs step-by-step scale={sc:.1f}x seed=1: max_abs_diff = {max_d:.3e} -> {'PASS' if ok else 'FAIL'}")
print(f"gate7 (single-pass forward equivalence): {'PASS' if gate7_ok else 'FAIL'}")
if not gate7_ok:
    print("VERDICT: BLOCKED (single-pass forward mismatch)")
    sys.exit(1)

# Compute entropy, copy budget, and parsed stats for all 3 conditions
stats_by_scale = {}
fwd_by_scale = {}
for sc in SCALES:
    plist = poems_by_scale[sc]
    parsed = [parse_poem_stats(p) for p in plist]
    ids, lp, h_raw, h_samp, copy_b, nll, cache = compute_entropy_and_copy(models[sc], plist)
    stats_by_scale[sc] = parsed
    fwd_by_scale[sc] = {
        "ids": ids, "lp": lp, "h_raw": h_raw, "h_samp": h_samp,
        "copy": copy_b, "nll": nll, "cache": cache,
    }

# Gate 8: Continuity anchor (D01 copy budget on 1.0x seeds 1..24)
ids24 = fwd_by_scale[1.0]["ids"][:24, :-1]
copy24 = fwd_by_scale[1.0]["copy"][:24]
d01_overall = float(copy24.mean())
d01_post_tilde_mask = (ids24 == id_tilde)
d01_post_tilde = float(copy24[d01_post_tilde_mask].mean())
d01_n = int(d01_post_tilde_mask.sum())
gate8_ok = (abs(d01_overall - 0.261) < 0.0015 and abs(d01_post_tilde - 0.113) < 0.0015)
print(f"gate8 (D01 continuity anchor, seeds 1..24): overall copy={d01_overall:.4f} (D01: 0.261), "
      f"post-~ pos0 copy={d01_post_tilde:.4f} (n={d01_n}, D01: 0.113, n=117) -> {'PASS' if gate8_ok else 'FAIL'}")
if not gate8_ok:
    print("VERDICT: BLOCKED (D01 anchor failed)")
    sys.exit(1)

# ======================================================================================
hdr("PRIMARY RESULTS — Free writing across scales (N=200 poems/condition, seeds 1..200)")
# ======================================================================================
# Build per-poem arrays for exact point estimates and paired bootstrap
arr = {}
for sc in SCALES:
    ps = stats_by_scale[sc]
    h_raw_pm = fwd_by_scale[sc]["h_raw"].mean(dim=1)    # [N]
    h_samp_pm = fwd_by_scale[sc]["h_samp"].mean(dim=1)  # [N]
    copy_pm = fwd_by_scale[sc]["copy"].mean(dim=1)      # [N]
    arr[sc] = {
        "n_stanzas": torch.tensor([x["n_stanzas"] for x in ps], dtype=torch.float64),
        "stanza_chars": torch.tensor([x["stanza_chars"] for x in ps], dtype=torch.float64),
        "poem_mean_len": torch.tensor([x["stanza_chars"] / x["n_stanzas"] if x["n_stanzas"] > 0 else 0.0 for x in ps], dtype=torch.float64),
        "n_tilde": torch.tensor([x["n_tilde"] for x in ps], dtype=torch.float64),
        "n_closed": torch.tensor([x["n_closed"] for x in ps], dtype=torch.float64),
        "zero_close": torch.tensor([x["zero_close"] for x in ps], dtype=torch.float64),
        "n_double_tilde": torch.tensor([x["n_double_tilde"] for x in ps], dtype=torch.float64),
        "first_len": torch.tensor([x["first_len"] for x in ps], dtype=torch.float64),
        "first_closed": torch.tensor([x["first_closed"] for x in ps], dtype=torch.float64),
        "n_period": torch.tensor([x["n_period"] for x in ps], dtype=torch.float64),
        "n_close": torch.tensor([x["n_close"] for x in ps], dtype=torch.float64),
        "n_aini": torch.tensor([x["n_aini"] for x in ps], dtype=torch.float64),
        "n_ai": torch.tensor([x["n_ai"] for x in ps], dtype=torch.float64),
        "n_ni": torch.tensor([x["n_ni"] for x in ps], dtype=torch.float64),
        "dist_bi": torch.tensor([x["dist_bi"] for x in ps], dtype=torch.float64),
        "h_raw": h_raw_pm,
        "h_samp": h_samp_pm,
        "copy": copy_pm,
    }

# Shared paired bootstrap indices
g_boot = torch.Generator().manual_seed(BOOT_SEED)
boot_idx = torch.randint(0, N_POEMS, (BOOT_B, N_POEMS), generator=g_boot)


def metric_val_and_boot(sc, name):
    a = arr[sc]
    if name == "M1_stanzas":
        val = float(a["n_stanzas"].mean())
        bs = a["n_stanzas"][boot_idx].mean(dim=1)
    elif name == "M2_len":
        val = float(a["stanza_chars"].sum() / a["n_stanzas"].sum())
        bs = a["stanza_chars"][boot_idx].sum(dim=1) / a["n_stanzas"][boot_idx].sum(dim=1)
    elif name == "M3_close":
        val = float(a["n_close"].sum() / a["n_period"].sum())
        bs = a["n_close"][boot_idx].sum(dim=1) / a["n_period"][boot_idx].sum(dim=1)
    elif name == "M4_aini":
        val = float(a["n_aini"].mean())
        bs = a["n_aini"][boot_idx].mean(dim=1)
    elif name == "M5_entropy":
        val = float(a["h_raw"].mean())
        bs = a["h_raw"][boot_idx].mean(dim=1)
    else:
        val = float(a[name].mean())
        bs = a[name][boot_idx].mean(dim=1)
    return val, bs


PRIMARY_SPECS = [
    # (key, label, unit, scale_disp, pred_dir, span_bar, half_bar, fmt)
    # pred_dir: -1 means 0.5 > 1.0 > 2.0 (delta_span < 0); +1 means 0.5 < 1.0 < 2.0 (delta_span > 0)
    ("M1_stanzas", "M1: stanzas per poem (non-empty)", "stanzas", 1.0, -1, 0.40, 0.20, ".3f"),
    ("M2_len",     "M2: mean stanza length (all segs)", "chars",   1.0, +1, 1.50, 0.75, ".3f"),
    ("M3_close",   "M3: close rate after 。",           "%",     100.0, -1, 3.00, 1.50, ".2f"),
    ("M4_aini",    "M4: 愛你 per poem",                  "/poem",   1.0, -1, 0.15, 0.075, ".3f"),
    ("M5_entropy", "M5: mean next-char entropy (raw)",  "nats",    1.0, -1, 0.040, 0.020, ".4f"),
]

primary_results = {}
print(f"{'Metric':36s} | {'0.5x [95% CI]':25s} | {'1.0x [95% CI]':25s} | {'2.0x [95% CI]':25s}")
print("-" * 120)
for key, label, unit, mult, pred_dir, span_bar, half_bar, fmt in PRIMARY_SPECS:
    vals, boots = {}, {}
    for sc in SCALES:
        v, b = metric_val_and_boot(sc, key)
        vals[sc] = v * mult
        boots[sc] = b * mult
    d_lo = vals[0.5] - vals[1.0]
    ci_lo = ci95(boots[0.5] - boots[1.0])
    d_hi = vals[2.0] - vals[1.0]
    ci_hi = ci95(boots[2.0] - boots[1.0])
    d_span = vals[2.0] - vals[0.5]
    ci_span = ci95(boots[2.0] - boots[0.5])
    primary_results[key] = {
        "label": label, "unit": unit, "pred_dir": pred_dir,
        "span_bar": span_bar, "half_bar": half_bar, "fmt": fmt,
        "vals": vals, "cis": {sc: ci95(boots[sc]) for sc in SCALES},
        "d_lo": d_lo, "ci_lo": ci_lo,
        "d_hi": d_hi, "ci_hi": ci_hi,
        "d_span": d_span, "ci_span": ci_span,
    }
    cols = []
    for sc in SCALES:
        lo, hi = primary_results[key]["cis"][sc]
        cols.append(f"{vals[sc]:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
    print(f"{label:36s} | {cols[0]:25s} | {cols[1]:25s} | {cols[2]:25s}")

print("\nPaired contrasts (same 200 seeds, 95% paired poem-bootstrap CIs):")
print(f"{'Metric':36s} | {'0.5x - 1.0x [95% CI]':27s} | {'2.0x - 1.0x [95% CI]':27s} | {'2.0x - 0.5x (span) [95% CI]':29s}")
print("-" * 128)
for key, label, unit, mult, pred_dir, span_bar, half_bar, fmt in PRIMARY_SPECS:
    r = primary_results[key]
    s_lo = f"{r['d_lo']:+{fmt}} [{r['ci_lo'][0]:+{fmt}}, {r['ci_lo'][1]:+{fmt}}]"
    s_hi = f"{r['d_hi']:+{fmt}} [{r['ci_hi'][0]:+{fmt}}, {r['ci_hi'][1]:+{fmt}}]"
    s_sp = f"{r['d_span']:+{fmt}} [{r['ci_span'][0]:+{fmt}}, {r['ci_span'][1]:+{fmt}}]"
    print(f"{label:36s} | {s_lo:27s} | {s_hi:27s} | {s_sp:29s}")

# ======================================================================================
hdr("COMPANION FREE-WRITING METRICS (counts, closed stanzas, close-rate by age, entropy splits)")
# ======================================================================================
print("Stanza & lexical companions (N=200 poems per condition):")
for sc in SCALES:
    ps = stats_by_scale[sc]
    all_segs = [l for x in ps for l in x["seg_lens"]]
    closed_lens = [l for x in ps for l in x["closed_lens"]]
    all_segs_t = torch.tensor(all_segs, dtype=torch.float64)
    closed_t = torch.tensor(closed_lens, dtype=torch.float64) if closed_lens else torch.tensor([0.0])
    n_p = int(arr[sc]["n_period"].sum())
    n_c = int(arr[sc]["n_close"].sum())
    n_ti = int(arr[sc]["n_tilde"].sum())
    n_dt = int(arr[sc]["n_double_tilde"].sum())
    per_poem_close = [x["n_close"] / x["n_period"] for x in ps if x["n_period"] > 0]
    print(f"\n  [scale={sc:.1f}x]")
    print(f"    total non-empty stanzas={len(all_segs)}, mean/poem={arr[sc]['n_stanzas'].mean():.3f}, "
          f"median seg len={float(all_segs_t.median()):.1f}, per-poem mean seg len={float(arr[sc]['poem_mean_len'].mean()):.3f}")
    print(f"    internal ~={n_ti} ({n_ti / N_POEMS:.3f}/poem), closed stanzas={len(closed_lens)} ({len(closed_lens) / N_POEMS:.3f}/poem), "
          f"closed mean len={float(closed_t.mean()):.3f}, closed median len={float(closed_t.median()):.1f}")
    print(f"    zero-close poems={int(arr[sc]['zero_close'].sum())}/{N_POEMS} ({100 * float(arr[sc]['zero_close'].mean()):.2f}%), "
          f"consecutive ~~={n_dt}, first-stanza mean len={float(arr[sc]['first_len'].mean()):.3f} "
          f"(median={float(arr[sc]['first_len'].median()):.1f}, closed={100 * float(arr[sc]['first_closed'].mean()):.1f}%)")
    print(f"    。 total={n_p}, followed by ~={n_c}, pooled close rate={100 * n_c / n_p:.2f}%, "
          f"per-poem mean close rate={100 * sum(per_poem_close) / len(per_poem_close):.2f}% (n_poems_with_period={len(per_poem_close)})")
    print(f"    愛你/poem={float(arr[sc]['n_aini'].mean()):.3f} (total={int(arr[sc]['n_aini'].sum())}), "
          f"愛/poem={float(arr[sc]['n_ai'].mean()):.3f}, 你/poem={float(arr[sc]['n_ni'].mean()):.3f}, "
          f"distinct bigrams={float(arr[sc]['dist_bi'].mean()):.4f}")
    # Entropy & copy splits
    ids_in = fwd_by_scale[sc]["ids"][:, :-1]
    hr = fwd_by_scale[sc]["h_raw"]
    hs = fwd_by_scale[sc]["h_samp"]
    cb = fwd_by_scale[sc]["copy"]
    m_ti = (ids_in == id_tilde)
    m_pe = (ids_in == id_period)
    m_ot = (~m_ti) & (~m_pe)
    print(f"    entropy H_raw={float(hr.mean()):.4f} nats (on ~: {float(hr[m_ti].mean()):.4f} [n={int(m_ti.sum())}], "
          f"on 。: {float(hr[m_pe].mean()):.4f} [n={int(m_pe.sum())}], other: {float(hr[m_ot].mean()):.4f})")
    print(f"    entropy H_samp(T=0.85)={float(hs.mean()):.4f} nats; "
          f"copy budget overall={float(cb.mean()):.4f}, post-~ pos0={float(cb[m_ti].mean()):.4f}, on 。={float(cb[m_pe].mean()):.4f}")

print("\nClose rate after 。 by characters since last ~ (free writing):")
print(f"  {'bucket':18s} | {'0.5x':22s} | {'1.0x':22s} | {'2.0x':22s}")
print("  " + "-" * 92)
for bname in ("1-5", "6-10", "11-20", "21-40", "41-79"):
    row = []
    for sc in SCALES:
        c = sum(x["buckets"][bname][0] for x in stats_by_scale[sc])
        n = sum(x["buckets"][bname][1] for x in stats_by_scale[sc])
        pct = 100.0 * c / n if n > 0 else float("nan")
        row.append(f"{pct:6.2f}% ({c:4d}/{n:4d})")
    print(f"  {bname:18s} | {row[0]:22s} | {row[1]:22s} | {row[2]:22s}")

for label, field in (
    ("first stanza all", "first_st"),
    ("later stanza all", "later_st"),
    ("young first (1-5)", "young_first"),
    ("young later (1-5)", "young_later"),
    ("after 愛你。", "aini_p"),
    ("after other 。", "other_p"),
):
    row = []
    for sc in SCALES:
        c = sum(x[field][0] for x in stats_by_scale[sc])
        n = sum(x[field][1] for x in stats_by_scale[sc])
        pct = 100.0 * c / n if n > 0 else float("nan")
        row.append(f"{pct:6.2f}% ({c:4d}/{n:4d})")
    print(f"  {label:18s} | {row[0]:22s} | {row[1]:22s} | {row[2]:22s}")

# Paired bootstrap on key companions (internal ~, closed mean len, H_samp, copy budget, young_later close)
print("\nKey companion paired contrasts (2.0x - 0.5x, 95% paired bootstrap CI):")
for cname, label, mult, fmt in (
    ("n_tilde", "internal ~ per poem", 1.0, ".3f"),
    ("n_closed", "closed stanzas per poem", 1.0, ".3f"),
    ("zero_close", "zero-close run-on share (%)", 100.0, ".2f"),
    ("poem_mean_len", "per-poem mean stanza len", 1.0, ".3f"),
    ("first_len", "first stanza mean len", 1.0, ".3f"),
    ("h_samp", "sampling entropy H_samp (nats)", 1.0, ".4f"),
    ("dist_bi", "distinct bigrams", 1.0, ".4f"),
    ("copy", "free-writing copy budget", 1.0, ".4f"),
):
    v05, b05 = metric_val_and_boot(0.5, cname)
    v10, b10 = metric_val_and_boot(1.0, cname)
    v20, b20 = metric_val_and_boot(2.0, cname)
    sp = (v20 - v05) * mult
    lo, hi = ci95((b20 - b05) * mult)
    print(f"  {label:32s}: 0.5x={v05*mult:{fmt}}, 1.0x={v10*mult:{fmt}}, 2.0x={v20*mult:{fmt}}, "
          f"span={sp:+{fmt}} [{lo:+{fmt}}, {hi:+{fmt}}]")

# ======================================================================================
hdr("SENSITIVITY — Seeds 1..40 subset (preregistered secondary check)")
# ======================================================================================
print(f"  {'Metric':34s} | {'0.5x':10s} | {'1.0x':10s} | {'2.0x':10s} | {'2.0x - 0.5x':12s}")
print("  " + "-" * 86)
for key, label, unit, mult, pred_dir, span_bar, half_bar, fmt in PRIMARY_SPECS:
    vs = {}
    for sc in SCALES:
        a = arr[sc]
        if key == "M1_stanzas":
            vs[sc] = float(a["n_stanzas"][:40].mean()) * mult
        elif key == "M2_len":
            vs[sc] = float(a["stanza_chars"][:40].sum() / a["n_stanzas"][:40].sum()) * mult
        elif key == "M3_close":
            vs[sc] = float(a["n_close"][:40].sum() / a["n_period"][:40].sum()) * mult
        elif key == "M4_aini":
            vs[sc] = float(a["n_aini"][:40].mean()) * mult
        elif key == "M5_entropy":
            vs[sc] = float(a["h_raw"][:40].mean()) * mult
    print(f"  {label:34s} | {vs[0.5]:10{fmt}} | {vs[1.0]:10{fmt}} | {vs[2.0]:10{fmt}} | {vs[2.0] - vs[0.5]:+12{fmt}}")

# ======================================================================================
hdr("MECHANISTIC DIAGNOSTICS — Forced reading on the identical 200 stock (1.0x) poems")
# ======================================================================================
stock_poems = poems_by_scale[1.0]
ids_st = torch.tensor([models[1.0].encode(p) for p in stock_poems], dtype=torch.long)  # [200, 81]
ids_in = ids_st[:, :-1]   # [200, 80]
ids_tgt = ids_st[:, 1:]   # [200, 80]

# Precompute position masks on the stock 200 poems
mask_tilde = (ids_in == id_tilde)
mask_period = (ids_in == id_period)
mask_other = (~mask_tilde) & (~mask_period)
mask_tgt_tilde = (ids_tgt == id_tilde)

# Per-position last_tilde index and distance for every (b, t) in [200, 80]
last_tilde_idx = torch.zeros_like(ids_in)
dist_since_tilde = torch.zeros_like(ids_in)
mask_young_later = torch.zeros_like(mask_period)
mask_young_first = torch.zeros_like(mask_period)
mask_mid_period = torch.zeros_like(mask_period)
mask_old_period = torch.zeros_like(mask_period)
mask_aini_period = torch.zeros_like(mask_period)
mask_other_period = torch.zeros_like(mask_period)

for b in range(N_POEMS):
    lt = 0
    for t in range(GEN_LEN):
        ch = int(ids_in[b, t])
        if ch == id_tilde:
            lt = t
            last_tilde_idx[b, t] = t
            dist_since_tilde[b, t] = 0
        else:
            last_tilde_idx[b, t] = lt
            d = t - lt
            dist_since_tilde[b, t] = d
            if ch == id_period:
                if d <= 5:
                    if lt == 0:
                        mask_young_first[b, t] = True
                    else:
                        mask_young_later[b, t] = True
                elif d <= 20:
                    mask_mid_period[b, t] = True
                else:
                    mask_old_period[b, t] = True
                if t >= 2 and int(ids_in[b, t - 2]) == stock_m.id["愛"] and int(ids_in[b, t - 1]) == stock_m.id["你"]:
                    mask_aini_period[b, t] = True
                else:
                    mask_other_period[b, t] = True

forced = {}
for sc in SCALES:
    cache = {}
    with torch.no_grad():
        lp = models[sc].forward(ids_in, cache=cache)  # [200, 80, 384]
    probs = lp.exp()
    h_raw = torch.where(probs > 0, -probs * lp, torch.zeros_like(probs)).sum(dim=-1)
    nll = -lp.gather(2, ids_tgt[:, :, None]).squeeze(-1)
    p_tilde = probs[:, :, id_tilde]
    p_period = probs[:, :, id_period]
    p_nl = probs[:, :, id_nl]
    copy_b = cache["copy"].sum(dim=-1)

    # Attention mass from position t onto opening ~ at last_tilde_idx[b, t]
    b_idx = torch.arange(N_POEMS)[:, None].expand(N_POEMS, GEN_LEN)
    t_idx = torch.arange(GEN_LEN)[None, :].expand(N_POEMS, GEN_LEN)
    l0h0_open = cache["layers.0.heads.0"][b_idx, t_idx, last_tilde_idx]
    l0h1_open = cache["layers.0.heads.1"][b_idx, t_idx, last_tilde_idx]
    l1h0_open = cache["layers.1.heads.0"][b_idx, t_idx, last_tilde_idx]
    l1h1_open = cache["layers.1.heads.1"][b_idx, t_idx, last_tilde_idx]
    ptr_open = cache["copy"][b_idx, t_idx, last_tilde_idx]

    # Self-attention on ~ positions
    l0h0_self = cache["layers.0.heads.0"][b_idx, t_idx, t_idx]
    l1h0_self = cache["layers.1.heads.0"][b_idx, t_idx, t_idx]

    forced[sc] = {
        "p_tilde": p_tilde, "p_period": p_period, "p_nl": p_nl,
        "h_raw": h_raw, "nll": nll, "copy": copy_b,
        "l0h0_open": l0h0_open, "l0h1_open": l0h1_open,
        "l1h0_open": l1h0_open, "l1h1_open": l1h1_open,
        "ptr_open": ptr_open,
        "l0h0_self": l0h0_self, "l1h0_self": l1h0_self,
    }

print(f"Stock forced-reading counts: all 。={int(mask_period.sum())}, young_later(1-5)={int(mask_young_later.sum())}, "
      f"young_first(1-5)={int(mask_young_first.sum())}, mid(6-20)={int(mask_mid_period.sum())}, "
      f"old(21-79)={int(mask_old_period.sum())}, ~ steps={int(mask_tilde.sum())}, actual ~ targets={int(mask_tgt_tilde.sum())}")

diag_rows = [
    ("P(~ | after 。) all (%)",           lambda f: 100.0 * float(f["p_tilde"][mask_period].mean()), ".2f"),
    ("P(~ | after 。) young later 1-5 (%)", lambda f: 100.0 * float(f["p_tilde"][mask_young_later].mean()), ".2f"),
    ("P(~ | after 。) young first 1-5 (%)", lambda f: 100.0 * float(f["p_tilde"][mask_young_first].mean()), ".2f"),
    ("P(~ | after 。) mid 6-20 (%)",        lambda f: 100.0 * float(f["p_tilde"][mask_mid_period].mean()), ".2f"),
    ("P(~ | after 。) old 21-79 (%)",       lambda f: 100.0 * float(f["p_tilde"][mask_old_period].mean()), ".2f"),
    ("P(~ | after 愛你。) (%)",             lambda f: 100.0 * float(f["p_tilde"][mask_aini_period].mean()), ".2f"),
    ("P(~ | after other 。) (%)",           lambda f: 100.0 * float(f["p_tilde"][mask_other_period].mean()), ".2f"),
    ("L0H0 attn 。->open ~ all (%)",       lambda f: 100.0 * float(f["l0h0_open"][mask_period].mean()), ".2f"),
    ("L0H0 attn 。->open ~ young later (%)", lambda f: 100.0 * float(f["l0h0_open"][mask_young_later].mean()), ".2f"),
    ("L0H0 attn 。->open ~ young first (%)", lambda f: 100.0 * float(f["l0h0_open"][mask_young_first].mean()), ".2f"),
    ("L1H0 attn 。->open ~ young later (%)", lambda f: 100.0 * float(f["l1h0_open"][mask_young_later].mean()), ".2f"),
    ("L1H1 attn 。->open ~ young later (%)", lambda f: 100.0 * float(f["l1h1_open"][mask_young_later].mean()), ".2f"),
    ("PTR copy 。->open ~ young later (%)",  lambda f: 100.0 * float(f["ptr_open"][mask_young_later].mean()), ".2f"),
    ("L0H0 self-attn on ~ (%)",            lambda f: 100.0 * float(f["l0h0_self"][mask_tilde].mean()), ".2f"),
    ("Copy budget overall",                lambda f: float(f["copy"].mean()), ".4f"),
    ("Copy budget pos 0 right after ~",    lambda f: float(f["copy"][mask_tilde].mean()), ".4f"),
    ("Copy budget on 。",                  lambda f: float(f["copy"][mask_period].mean()), ".4f"),
    ("P(~ | on ~) consecutive ~~ (%)",     lambda f: 100.0 * float(f["p_tilde"][mask_tilde].mean()), ".3f"),
    ("P(。 | on ~) (%)",                   lambda f: 100.0 * float(f["p_period"][mask_tilde].mean()), ".3f"),
    ("P(\\n | on ~) (%)",                  lambda f: 100.0 * float(f["p_nl"][mask_tilde].mean()), ".3f"),
    ("Entropy H_raw overall (nats)",       lambda f: float(f["h_raw"].mean()), ".4f"),
    ("Entropy H_raw on ~ (nats)",          lambda f: float(f["h_raw"][mask_tilde].mean()), ".4f"),
    ("Entropy H_raw on 。 (nats)",         lambda f: float(f["h_raw"][mask_period].mean()), ".4f"),
    ("Entropy H_raw on other (nats)",      lambda f: float(f["h_raw"][mask_other].mean()), ".4f"),
    ("NLL overall on stock (nats)",        lambda f: float(f["nll"].mean()), ".4f"),
    ("NLL right after ~ (nats)",           lambda f: float(f["nll"][mask_tilde].mean()), ".4f"),
    ("NLL right after 。 (nats)",          lambda f: float(f["nll"][mask_period].mean()), ".4f"),
    ("NLL at actual ~ targets (nats)",     lambda f: float(f["nll"][mask_tgt_tilde].mean()), ".4f"),
]

print(f"\n  {'Diagnostic (identical stock 200 poems)':38s} | {'0.5x':10s} | {'1.0x':10s} | {'2.0x':10s} | {'0.5-1.0':10s} | {'2.0-1.0':10s} | {'2.0-0.5':10s}")
print("  " + "-" * 116)
for label, fn, fmt in diag_rows:
    v05, v10, v20 = fn(forced[0.5]), fn(forced[1.0]), fn(forced[2.0])
    print(f"  {label:38s} | {v05:10{fmt}} | {v10:10{fmt}} | {v20:10{fmt}} | {v05-v10:+10{fmt}} | {v20-v10:+10{fmt}} | {v20-v05:+10{fmt}}")

# ======================================================================================
hdr("SAMPLE POEMS — Seeds 1, 2, 3 across 0.5x, 1.0x, 2.0x")
# ======================================================================================
for s in (1, 2, 3):
    print(f"\nSeed {s}:")
    for sc in SCALES:
        print(f"  [{sc:.1f}x] {show(poems_by_scale[sc][s - 1])}")

# ======================================================================================
hdr("PREREGISTERED VERDICT EVALUATION (rules from PREREG.md)")
# ======================================================================================
passes = {}
opposites = {}
arm_signals = {}
for key, label, unit, mult, pred_dir, span_bar, half_bar, fmt in PRIMARY_SPECS:
    r = primary_results[key]
    v05, v10, v20 = r["vals"][0.5], r["vals"][1.0], r["vals"][2.0]
    d_lo, (lo_l, lo_h) = r["d_lo"], r["ci_lo"]
    d_hi, (hi_l, hi_h) = r["d_hi"], r["ci_hi"]
    d_sp, (sp_l, sp_h) = r["d_span"], r["ci_span"]

    if pred_dir == -1:
        mono_pred = (v05 > v10 > v20)
        bar_pred = (d_sp <= -span_bar) and (sp_h < 0.0)
        mono_opp = (v05 < v10 < v20)
        bar_opp = (d_sp >= span_bar) and (sp_l > 0.0)
    else:
        mono_pred = (v05 < v10 < v20)
        bar_pred = (d_sp >= span_bar) and (sp_l > 0.0)
        mono_opp = (v05 > v10 > v20)
        bar_opp = (d_sp <= -span_bar) and (sp_h < 0.0)

    passed = mono_pred and bar_pred
    opp = mono_opp and bar_opp
    lo_sig = (abs(d_lo) > half_bar) and ((lo_l > 0.0) or (lo_h < 0.0))
    hi_sig = (abs(d_hi) > half_bar) and ((hi_l > 0.0) or (hi_h < 0.0))
    passes[key] = passed
    opposites[key] = opp
    arm_signals[key] = lo_sig or hi_sig

    status = "PASS" if passed else ("OPPOSITE" if opp else "FAIL")
    print(f"  {key:12s}: {status:8s} | mono_pred={str(mono_pred):5s} bar_pred={str(bar_pred):5s} | "
          f"mono_opp={str(mono_opp):5s} bar_opp={str(bar_opp):5s} | "
          f"arm_sig(>{half_bar:{fmt}} & CI!=0)={str(lo_sig or hi_sig):5s} | "
          f"span={d_sp:+{fmt}} [{sp_l:+{fmt}}, {sp_h:+{fmt}}]")

n_pass = sum(passes.values())
n_opp = sum(opposites.values())
core_keys = ("M1_stanzas", "M2_len", "M3_close")
sec_keys = ("M4_aini", "M5_entropy")
core_all_pass = all(passes[k] for k in core_keys)
sec_any_pass = any(passes[k] for k in sec_keys)
core_all_opp = all(opposites[k] for k in core_keys)
any_arm_sig = any(arm_signals.values())

if core_all_pass and sec_any_pass:
    verdict = "SUPPORTED"
    rule_hit = "Rule 2 (all 3 core stanza tests M1-M3 pass and >=1 of M4-M5 passes)"
elif n_pass >= 1 and not core_all_opp:
    verdict = "PARTIALLY SUPPORTED"
    rule_hit = f"Rule 3 ({n_pass}/5 passed in predicted direction; not all 3 core stanza metrics reversed)"
elif n_pass == 0 and n_opp == 0 and not any_arm_sig:
    verdict = "NO STRUCTURE"
    rule_hit = "Rule 4 (0/5 pass, 0/5 opposite, no arm exceeds half-bar with CI excluding 0)"
else:
    verdict = "REFUTED"
    rule_hit = f"Rule 5 (n_pass={n_pass}, n_opp={n_opp}, core_all_opp={core_all_opp}, any_arm_sig={any_arm_sig})"

print(f"\nSummary counts: n_pass={n_pass}/5, n_opp={n_opp}/5, core_all_pass={core_all_pass}, "
      f"core_all_opp={core_all_opp}, any_arm_sig={any_arm_sig}")
print(f"VERDICT: {verdict}")
print(f"TRIGGERED: {rule_hit}")

# Post-run weights integrity check
sha_post = sha256_file(weights_path)
cfg_sha_post = sha256_file(config_path)
print(f"\ngate1_post: model.safetensors sha256 = {sha_post} -> {'PASS' if sha_post == EXPECTED_SHA else 'FAIL'}")
print(f"gate1_post: config.json       sha256 = {cfg_sha_post} -> {'PASS' if cfg_sha_post == cfg_sha_pre else 'FAIL'}")
if sha_post != EXPECTED_SHA or cfg_sha_post != cfg_sha_pre:
    print("ERROR: weights or config changed on disk!")
    sys.exit(1)

print(f"\nruntime {time.time() - T0:.2f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MB")
