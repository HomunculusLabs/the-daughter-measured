#!/usr/bin/env python3
"""D43 — Poem arcs: do the Daughter's poems end differently than they begin?

Implements the preregistered analysis in runs/20261224-neon1-D43/PREREG.md.
Uses only Python stdlib + torch + safetensors (via tools.common).
"""

import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter

import torch

torch.set_num_threads(1)

LANE_ROOT = "lab-profile/cron/daughter-lane"
RUN_DIR = os.path.join(LANE_ROOT, "runs", "20261224-neon1-D43")
WEIGHTS_FILE = "~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors"
EXPECTED_SHA256 = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"

sys.path.insert(0, LANE_ROOT)
from tools.common import load  # noqa: E402

CLOSURE_CHARS = ["誰", "呢", "嗎", "永", "生", "歲", "憶", "忘"]
OPENER_CHARS = ["我", "你", "唱", "來"]
CLOSURE_SET = set(CLOSURE_CHARS)
OPENER_SET = set(OPENER_CHARS)
PUNCT_WS = set("\n ，。？！")

N_POEMS = 500
N_CHARS = 80
TEMP = 0.85
PROMPT = "~"
B_BOOT = 2000
B_PERM = 2000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def quantile(sorted_vals, q):
    """Linear-interpolation quantile on a pre-sorted non-empty list."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def ci95(vals):
    s = sorted(vals)
    return quantile(s, 0.025), quantile(s, 0.975)


def char_label(ch):
    if ch == "\n":
        return "\\n"
    if ch == " ":
        return "<SP>"
    return ch


def two_prop_z(k1, n1, k2, n2):
    """Two-proportion z-score for p2 - p1 where p1 = k1/n1, p2 = k2/n2."""
    if n1 == 0 or n2 == 0:
        return 0.0
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    var = p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)
    if var <= 0.0:
        return 0.0
    return (p2 - p1) / math.sqrt(var)


def jaccard(a, b):
    u = len(a | b)
    if u == 0:
        return 0.0
    return len(a & b) / u


def sample_derangement(n, rng):
    """Exact uniform random derangement of 0..n-1 via rejection sampling."""
    perm = list(range(n))
    while True:
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm


def split_poem(text):
    """Split a generated poem starting with '~' into closed stanzas (with start positions)
    and all non-empty segments.

    text[0] == '~'. Positions of characters in text[1:] are 0..79.
    """
    assert text[0] == "~"
    body = text[1:]
    parts = body.split("~")
    # parts[0 .. len(parts)-2] are bounded by '~' on both sides (closed).
    # parts[-1] is the trailing segment after the last '~' (empty if text ends with '~').
    closed = []
    closed_starts = []
    empty_internal = 0
    pos = 0
    for idx, seg in enumerate(parts[:-1]):
        if len(seg) > 0:
            closed.append(seg)
            closed_starts.append(pos)
        else:
            empty_internal += 1
        pos += len(seg) + 1  # +1 for the closing '~'

    trailing = parts[-1]
    all_segs = list(closed)
    all_starts = list(closed_starts)
    if len(trailing) > 0:
        all_segs.append(trailing)
        all_starts.append(pos)

    return {
        "n_internal_tilde": len(parts) - 1,
        "closed": closed,
        "closed_starts": closed_starts,
        "empty_internal": empty_internal,
        "trailing": trailing,
        "all_segs": all_segs,
        "all_starts": all_starts,
    }


def summarize_lengths(lengths):
    if not lengths:
        return dict(n=0, mean=float("nan"), median=float("nan"), std=float("nan"), mn=0, mx=0)
    n = len(lengths)
    mean = sum(lengths) / n
    med = statistics.median(lengths)
    std = statistics.stdev(lengths) if n > 1 else 0.0
    return dict(n=n, mean=mean, median=med, std=std, mn=min(lengths), mx=max(lengths))


def compute_omnibus_tv(first_list, final_list, vocab, b_perm, seed):
    """Exact observed TV and within-poem swap permutation null using float64 torch tensors."""
    m = len(first_list)
    v = len(vocab)
    char_to_id = {ch: i for i, ch in enumerate(vocab)}

    c_first = torch.zeros((m, v), dtype=torch.float64)
    c_final = torch.zeros((m, v), dtype=torch.float64)
    for i, (s1, s2) in enumerate(zip(first_list, final_list)):
        for ch in s1:
            c_first[i, char_to_id[ch]] += 1.0
        for ch in s2:
            c_final[i, char_to_id[ch]] += 1.0

    tot_first = c_first.sum(dim=0)
    tot_final = c_final.sum(dim=0)
    p_first = tot_first / tot_first.sum()
    p_final = tot_final / tot_final.sum()
    tv_obs = float(0.5 * (p_final - p_first).abs().sum().item())

    g = torch.Generator()
    g.manual_seed(seed)
    swaps = torch.randint(0, 2, (b_perm, m), generator=g, dtype=torch.float64)
    one_minus = 1.0 - swaps
    perm_first = one_minus @ c_first + swaps @ c_final
    perm_final = swaps @ c_first + one_minus @ c_final
    perm_p_first = perm_first / perm_first.sum(dim=1, keepdim=True)
    perm_p_final = perm_final / perm_final.sum(dim=1, keepdim=True)
    tv_perms = (0.5 * (perm_p_final - perm_p_first).abs().sum(dim=1)).tolist()

    ge_count = sum(1 for x in tv_perms if x >= tv_obs - 1e-15)
    p_val = (ge_count + 1) / (b_perm + 1)
    s_perms = sorted(tv_perms)
    return {
        "tv_obs": tv_obs,
        "tv_null_mean": sum(tv_perms) / b_perm,
        "tv_null_p95": quantile(s_perms, 0.95),
        "tv_null_max": s_perms[-1],
        "omnibus_p": p_val,
        "ge_count": ge_count,
    }


def compute_jaccard_echo(first_sets, final_sets, b_perm, seed_perm, seed_boot):
    """Observed first-final Jaccard vs exact cross-poem off-diagonal pairs and derangement null."""
    m = len(first_sets)
    j_mat = [[0.0] * m for _ in range(m)]
    obs_vals = [0.0] * m
    off_diag = []
    for i in range(m):
        si = first_sets[i]
        row = j_mat[i]
        for j in range(m):
            val = jaccard(si, final_sets[j])
            row[j] = val
            if i == j:
                obs_vals[i] = val
            else:
                off_diag.append(val)

    obs_mean = sum(obs_vals) / m
    obs_med = statistics.median(obs_vals)
    obs_std = statistics.stdev(obs_vals) if m > 1 else 0.0

    # Poem bootstrap CI for observed mean
    rng_b = random.Random(seed_boot)
    boot_means = []
    for _ in range(B_BOOT):
        s = 0.0
        for _ in range(m):
            s += obs_vals[rng_b.randrange(m)]
        boot_means.append(s / m)
    obs_ci = ci95(boot_means)

    # Exact cross-poem pair-level distribution
    off_diag.sort()
    n_off = len(off_diag)
    exact_null_mean = sum(off_diag) / n_off
    pair_med = quantile(off_diag, 0.5)
    pair_p95 = quantile(off_diag, 0.95)
    pair_mean_sq = sum((x - exact_null_mean) ** 2 for x in off_diag) / (n_off - 1)
    pair_std = math.sqrt(pair_mean_sq)
    n_gt_pair_p95 = sum(1 for x in obs_vals if x > pair_p95)
    n_ge_pair_p95 = sum(1 for x in obs_vals if x >= pair_p95)

    # Derangement permutation null for the mean
    rng_p = random.Random(seed_perm)
    perm_means = []
    for _ in range(b_perm):
        perm = sample_derangement(m, rng_p)
        s = 0.0
        for i in range(m):
            s += j_mat[i][perm[i]]
        perm_means.append(s / m)
    s_perm = sorted(perm_means)
    perm_mean = sum(perm_means) / b_perm
    perm_std = statistics.stdev(perm_means)
    perm_p95 = quantile(s_perm, 0.95)
    perm_max = s_perm[-1]
    ge_count = sum(1 for x in perm_means if x >= obs_mean - 1e-15)
    echo_p = (ge_count + 1) / (b_perm + 1)

    return {
        "m": m,
        "obs_vals": obs_vals,
        "obs_mean": obs_mean,
        "obs_ci": obs_ci,
        "obs_median": obs_med,
        "obs_std": obs_std,
        "obs_min": min(obs_vals),
        "obs_max": max(obs_vals),
        "exact_null_mean": exact_null_mean,
        "diff_mean": obs_mean - exact_null_mean,
        "pair_median": pair_med,
        "pair_std": pair_std,
        "pair_p95": pair_p95,
        "n_gt_pair_p95": n_gt_pair_p95,
        "frac_gt_pair_p95": n_gt_pair_p95 / m,
        "n_ge_pair_p95": n_ge_pair_p95,
        "frac_ge_pair_p95": n_ge_pair_p95 / m,
        "perm_mean": perm_mean,
        "perm_std": perm_std,
        "perm_p95": perm_p95,
        "perm_max": perm_max,
        "ge_count": ge_count,
        "echo_p": echo_p,
    }


def compute_anystanza_null(stanzas_by_poem, m_target, obs_mean, b_perm, seed):
    """Cross-poem null pairing random stanzas from distinct poems (exact mean, pair p95, and perm mean p95)."""
    # Flatten all stanzas from poems with >= 1 stanza in this mode, tracking poem id
    items = []
    for pid, stanzas in enumerate(stanzas_by_poem):
        for s in stanzas:
            items.append((pid, frozenset(s)))

    # Group by poem for exact cross-poem pair statistics
    # Compute exact cross-poem pairs (ordered pairs of stanzas from distinct poems)
    # Wait: ~1600 stanzas -> ~2.5M unordered/ordered pairs; let's sample 200,000 exact random pairs?
    # Wait: 1600*1600/2 = 1.28M pairs in pure Python takes ~0.6s, very fast! Let's check len(items).
    n_items = len(items)
    poem_ids = [pid for pid, _ in items]
    sets = [st for _, st in items]

    # Exact cross-poem unordered pairs
    sum_j = 0.0
    n_pairs = 0
    # To avoid storing >2M floats if huge, check size; for ~1600 items, ~1.25M floats is ~10MB — fine!
    pair_vals = []
    for i in range(n_items):
        pi = poem_ids[i]
        si = sets[i]
        for j in range(i + 1, n_items):
            if poem_ids[j] != pi:
                v = jaccard(si, sets[j])
                pair_vals.append(v)
                sum_j += v
                n_pairs += 1
    pair_vals.sort()
    exact_mean = sum_j / n_pairs
    pair_p95 = quantile(pair_vals, 0.95)

    # Permutation-style null: B_PERM draws of m_target random cross-poem stanza pairs
    rng = random.Random(seed)
    rep_means = []
    for _ in range(b_perm):
        s = 0.0
        for _ in range(m_target):
            i = rng.randrange(n_items)
            j = rng.randrange(n_items)
            while poem_ids[j] == poem_ids[i]:
                j = rng.randrange(n_items)
            s += jaccard(sets[i], sets[j])
        rep_means.append(s / m_target)
    rep_means.sort()
    rep_mean = sum(rep_means) / b_perm
    rep_p95 = quantile(rep_means, 0.95)
    ge_count = sum(1 for x in rep_means if x >= obs_mean - 1e-15)
    p_val = (ge_count + 1) / (b_perm + 1)
    return {
        "n_stanzas": n_items,
        "n_pairs": n_pairs,
        "exact_mean": exact_mean,
        "pair_p95": pair_p95,
        "rep_mean": rep_mean,
        "rep_p95": rep_p95,
        "rep_max": rep_means[-1],
        "p_val": p_val,
    }


def run_full_suite(label, stanzas_by_poem, vocab, seed_boot, seed_perm, seed_tv, seed_any):
    """Run (a) char distributions, (b) lengths, (c) Jaccard echo, and P1/P2/P3 evaluation."""
    qual = [(pid, stz) for pid, stz in enumerate(stanzas_by_poem) if len(stz) >= 2]
    m = len(qual)
    first_list = [stz[0] for _, stz in qual]
    final_list = [stz[-1] for _, stz in qual]
    middle_list = [s for _, stz in qual for s in stz[1:-1]]
    k_counts = Counter(len(stz) for stz in stanzas_by_poem)

    c_first = Counter("".join(first_list))
    c_middle = Counter("".join(middle_list))
    c_final = Counter("".join(final_list))
    n_first = sum(c_first.values())
    n_middle = sum(c_middle.values())
    n_final = sum(c_final.values())

    # Group counts per qualifying poem for paired bootstrap
    per_poem = []
    for s1, s2 in zip(first_list, final_list):
        l1 = len(s1)
        l2 = len(s2)
        cl1 = sum(1 for ch in s1 if ch in CLOSURE_SET)
        cl2 = sum(1 for ch in s2 if ch in CLOSURE_SET)
        op1 = sum(1 for ch in s1 if ch in OPENER_SET)
        op2 = sum(1 for ch in s2 if ch in OPENER_SET)
        per_poem.append((l1, l2, cl1, cl2, op1, op2))

    cl_first = sum(x[2] for x in per_poem)
    cl_final = sum(x[3] for x in per_poem)
    cl_middle = sum(c_middle[ch] for ch in CLOSURE_CHARS)
    op_first = sum(x[4] for x in per_poem)
    op_final = sum(x[5] for x in per_poem)
    op_middle = sum(c_middle[ch] for ch in OPENER_CHARS)

    p_cl_first = cl_first / n_first
    p_cl_final = cl_final / n_final
    p_cl_middle = cl_middle / n_middle if n_middle > 0 else float("nan")
    cl_diff = p_cl_final - p_cl_first
    cl_ratio = p_cl_final / p_cl_first if p_cl_first > 0 else float("inf")
    cl_rel_pct = (cl_ratio - 1.0) * 100.0
    cl_z = two_prop_z(cl_first, n_first, cl_final, n_final)

    p_op_first = op_first / n_first
    p_op_final = op_final / n_final
    p_op_middle = op_middle / n_middle if n_middle > 0 else float("nan")
    op_diff = p_op_first - p_op_final
    op_ratio = p_op_first / p_op_final if p_op_final > 0 else float("inf")
    op_rel_pct = (op_ratio - 1.0) * 100.0
    op_z = two_prop_z(op_final, n_final, op_first, n_first)

    # Paired poem bootstrap (B_BOOT resamples)
    rng_b = random.Random(seed_boot)
    b_cl_diff = []
    b_cl_rel = []
    b_op_diff = []
    b_op_rel = []
    b_len_diff = []
    for _ in range(B_BOOT):
        sl1 = sl2 = scl1 = scl2 = sop1 = sop2 = 0
        for _ in range(m):
            l1, l2, cl1, cl2, op1, op2 = per_poem[rng_b.randrange(m)]
            sl1 += l1
            sl2 += l2
            scl1 += cl1
            scl2 += cl2
            sop1 += op1
            sop2 += op2
        pf1 = scl1 / sl1
        pf2 = scl2 / sl2
        b_cl_diff.append(pf2 - pf1)
        b_cl_rel.append((pf2 / pf1 - 1.0) * 100.0 if pf1 > 0 else float("inf"))
        po1 = sop1 / sl1
        po2 = sop2 / sl2
        b_op_diff.append(po1 - po2)
        b_op_rel.append((po1 / po2 - 1.0) * 100.0 if po2 > 0 else float("inf"))
        b_len_diff.append((sl2 - sl1) / m)

    cl_diff_ci = ci95(b_cl_diff)
    cl_rel_ci = ci95(b_cl_rel)
    op_diff_ci = ci95(b_op_diff)
    op_rel_ci = ci95(b_op_rel)
    len_diff_ci = ci95(b_len_diff)

    # All-character shifts
    all_chars = sorted(set(c_first.keys()) | set(c_final.keys()))
    char_rows = []
    for ch in all_chars:
        k1 = c_first[ch]
        k2 = c_final[ch]
        r1 = k1 / n_first
        r2 = k2 / n_final
        delta = r2 - r1
        rel = ((r2 / r1) - 1.0) * 100.0 if r1 > 0 else float("inf")
        z = two_prop_z(k1, n_first, k2, n_final)
        log2_rr = math.log2(((k2 + 0.5) / (n_final + 1.0)) / ((k1 + 0.5) / (n_first + 1.0)))
        char_rows.append(
            dict(
                ch=ch,
                k1=k1,
                k2=k2,
                km=c_middle[ch],
                r1=r1,
                r2=r2,
                rm=(c_middle[ch] / n_middle if n_middle > 0 else float("nan")),
                delta=delta,
                rel=rel,
                z=z,
                log2_rr=log2_rr,
            )
        )

    top10_over = sorted(char_rows, key=lambda d: (-d["delta"], -d["k2"], d["ch"]))[:10]
    top10_under = sorted(char_rows, key=lambda d: (d["delta"], -d["k1"], d["ch"]))[:10]

    content_rows = [d for d in char_rows if (d["ch"] not in PUNCT_WS) and (d["k1"] + d["k2"] >= 20)]
    top10_log2_over = sorted(content_rows, key=lambda d: (-d["log2_rr"], -d["k2"], d["ch"]))[:10]
    top10_log2_under = sorted(content_rows, key=lambda d: (d["log2_rr"], -d["k1"], d["ch"]))[:10]

    # Omnibus TV test
    tv_res = compute_omnibus_tv(first_list, final_list, vocab, B_PERM, seed_tv)

    # Lengths
    len_first = summarize_lengths([len(s) for s in first_list])
    len_middle = summarize_lengths([len(s) for s in middle_list])
    len_final = summarize_lengths([len(s) for s in final_list])
    len_all = summarize_lengths([len(s) for stz in stanzas_by_poem for s in stz])
    len_diff = len_final["mean"] - len_first["mean"]

    # Jaccard echo
    first_sets = [frozenset(s) for s in first_list]
    final_sets = [frozenset(s) for s in final_list]
    echo = compute_jaccard_echo(first_sets, final_sets, B_PERM, seed_perm, seed_boot + 50)
    anystanza = compute_anystanza_null(stanzas_by_poem, m, echo["obs_mean"], B_PERM, seed_any)

    # Breakdown of Jaccard by stanza count k
    j_by_k = {}
    for idx, (_, stz) in enumerate(qual):
        k = len(stz)
        bucket = str(k) if k <= 4 else "5+"
        j_by_k.setdefault(bucket, []).append(echo["obs_vals"][idx])

    # Evaluate preregistered criteria
    p1_pass = (cl_ratio >= 1.15) and (cl_diff_ci[0] > 0.0)
    p1_rev = cl_diff_ci[1] < 0.0
    p2_pass = (op_ratio >= 1.10) and (op_diff_ci[0] > 0.0)
    p2_rev = op_diff_ci[1] < 0.0
    p3_pass = (echo["obs_mean"] > echo["perm_p95"]) and (echo["echo_p"] < 0.05) and (echo["diff_mean"] >= 0.020)
    l1_pass = (len_diff <= -1.0) and (len_diff_ci[1] < 0.0)

    n_pass = int(p1_pass) + int(p2_pass) + int(p3_pass)
    if p1_pass and p2_pass and p3_pass:
        verdict = "SUPPORTED"
    elif p1_rev and p2_rev:
        verdict = "REFUTED"
    elif n_pass in (1, 2):
        verdict = "PARTIALLY SUPPORTED"
    elif n_pass == 0 and tv_res["omnibus_p"] >= 0.05 and echo["echo_p"] >= 0.05:
        verdict = "NO STRUCTURE"
    else:
        verdict = "REFUTED"

    # Print formatted results
    print("=" * 80)
    print(f"SECTION: {label}")
    print("=" * 80)
    print(f"Qualifying poems (k >= 2): M = {m} / {len(stanzas_by_poem)} ({m / len(stanzas_by_poem) * 100:.2f}%)")
    k_summary = ", ".join(f"k={k}:{k_counts[k]}" for k in sorted(k_counts))
    print(f"Stanza count distribution across 500 poems: {k_summary}")
    print(
        f"Pooled stanza counts: first={len(first_list)}, middle={len(middle_list)}, "
        f"final={len(final_list)}, total_in_qual={len(first_list)+len(middle_list)+len(final_list)}"
    )
    print(
        f"Pooled character counts: N_first={n_first}, N_middle={n_middle}, N_final={n_final}"
    )

    print("\n--- (a) Character distributions: closure and opener groups ---")
    print(
        f"Closure group (誰 呢 嗎 永 生 歲 憶 忘): "
        f"first={cl_first}/{n_first} ({p_cl_first*1000:.2f}/1k, {p_cl_first*100:.3f}%), "
        f"middle={cl_middle}/{n_middle} ({p_cl_middle*1000:.2f}/1k, {p_cl_middle*100:.3f}%), "
        f"final={cl_final}/{n_final} ({p_cl_final*1000:.2f}/1k, {p_cl_final*100:.3f}%)"
    )
    print(
        f"Closure shift (final - first): delta={cl_diff:+.6f} ({cl_diff*1000:+.2f}/1k), "
        f"95% CI [{cl_diff_ci[0]:+.6f}, {cl_diff_ci[1]:+.6f}] "
        f"([{cl_diff_ci[0]*1000:+.2f}, {cl_diff_ci[1]*1000:+.2f}]/1k), "
        f"ratio={cl_ratio:.4f}, rel={cl_rel_pct:+.2f}% (95% CI [{cl_rel_ci[0]:+.2f}%, {cl_rel_ci[1]:+.2f}%]), "
        f"z={cl_z:+.3f}"
    )
    print(
        f"Opener group (我 你 唱 來): "
        f"first={op_first}/{n_first} ({p_op_first*1000:.2f}/1k, {p_op_first*100:.3f}%), "
        f"middle={op_middle}/{n_middle} ({p_op_middle*1000:.2f}/1k, {p_op_middle*100:.3f}%), "
        f"final={op_final}/{n_final} ({p_op_final*1000:.2f}/1k, {p_op_final*100:.3f}%)"
    )
    print(
        f"Opener shift (first - final): delta={op_diff:+.6f} ({op_diff*1000:+.2f}/1k), "
        f"95% CI [{op_diff_ci[0]:+.6f}, {op_diff_ci[1]:+.6f}] "
        f"([{op_diff_ci[0]*1000:+.2f}, {op_diff_ci[1]*1000:+.2f}]/1k), "
        f"ratio={op_ratio:.4f}, rel={op_rel_pct:+.2f}% (95% CI [{op_rel_ci[0]:+.2f}%, {op_rel_ci[1]:+.2f}%]), "
        f"z={op_z:+.3f}"
    )

    print("\nPer-character closure breakdown (final vs first):")
    print(f"{'char':>4} {'n_first':>8} {'r1/1k':>8} {'n_mid':>7} {'rm/1k':>8} {'n_final':>8} {'r2/1k':>8} {'d/1k':>8} {'rel%':>9} {'z':>7}")
    for ch in CLOSURE_CHARS:
        k1, km, k2 = c_first[ch], c_middle[ch], c_final[ch]
        r1, r2 = k1 / n_first, k2 / n_final
        rm = km / n_middle if n_middle > 0 else float("nan")
        rel_s = f"{((r2/r1)-1)*100:+.1f}%" if r1 > 0 else "inf"
        z = two_prop_z(k1, n_first, k2, n_final)
        print(f"{ch:>4} {k1:>8} {r1*1000:>8.2f} {km:>7} {rm*1000:>8.2f} {k2:>8} {r2*1000:>8.2f} {(r2-r1)*1000:>+8.2f} {rel_s:>9} {z:>+7.2f}")

    print("\nPer-character opener breakdown (first vs final; delta = first - final):")
    print(f"{'char':>4} {'n_first':>8} {'r1/1k':>8} {'n_mid':>7} {'rm/1k':>8} {'n_final':>8} {'r2/1k':>8} {'d/1k':>8} {'rel%':>9} {'z':>7}")
    for ch in OPENER_CHARS:
        k1, km, k2 = c_first[ch], c_middle[ch], c_final[ch]
        r1, r2 = k1 / n_first, k2 / n_final
        rm = km / n_middle if n_middle > 0 else float("nan")
        rel_s = f"{((r1/r2)-1)*100:+.1f}%" if r2 > 0 else "inf"
        z = two_prop_z(k2, n_final, k1, n_first)
        print(f"{ch:>4} {k1:>8} {r1*1000:>8.2f} {km:>7} {rm*1000:>8.2f} {k2:>8} {r2*1000:>8.2f} {(r1-r2)*1000:>+8.2f} {rel_s:>9} {z:>+7.2f}")

    print("\nTop-10 OVER-represented in final stanzas (all chars, ranked by p_final - p_first):")
    print(f"{'rank':>4} {'char':>5} {'n_first':>8} {'n_final':>8} {'r1/1k':>8} {'r2/1k':>8} {'d/1k':>8} {'rel%':>9} {'z':>7}")
    for idx, d in enumerate(top10_over, 1):
        rel_s = f"{d['rel']:+.1f}%" if math.isfinite(d["rel"]) else "inf"
        print(
            f"{idx:>4} {char_label(d['ch']):>5} {d['k1']:>8} {d['k2']:>8} "
            f"{d['r1']*1000:>8.2f} {d['r2']*1000:>8.2f} {d['delta']*1000:>+8.2f} {rel_s:>9} {d['z']:>+7.2f}"
        )

    print("\nTop-10 UNDER-represented in final stanzas (over-represented in first; ranked by p_final - p_first):")
    print(f"{'rank':>4} {'char':>5} {'n_first':>8} {'n_final':>8} {'r1/1k':>8} {'r2/1k':>8} {'d/1k':>8} {'rel%':>9} {'z':>7}")
    for idx, d in enumerate(top10_under, 1):
        rel_s = f"{d['rel']:+.1f}%" if math.isfinite(d["rel"]) else "inf"
        print(
            f"{idx:>4} {char_label(d['ch']):>5} {d['k1']:>8} {d['k2']:>8} "
            f"{d['r1']*1000:>8.2f} {d['r2']*1000:>8.2f} {d['delta']*1000:>+8.2f} {rel_s:>9} {d['z']:>+7.2f}"
        )

    print("\nCompanion S7: Top-10 content chars OVER-represented in final (n_first+n_final >= 20, ranked by Haldane-Anscombe log2 RR):")
    print(f"{'rank':>4} {'char':>5} {'n_first':>8} {'n_final':>8} {'r1/1k':>8} {'r2/1k':>8} {'log2RR':>8} {'z':>7}")
    for idx, d in enumerate(top10_log2_over, 1):
        print(
            f"{idx:>4} {char_label(d['ch']):>5} {d['k1']:>8} {d['k2']:>8} "
            f"{d['r1']*1000:>8.2f} {d['r2']*1000:>8.2f} {d['log2_rr']:>+8.3f} {d['z']:>+7.2f}"
        )

    print("\nCompanion S7: Top-10 content chars UNDER-represented in final (n_first+n_final >= 20, ranked by Haldane-Anscombe log2 RR):")
    print(f"{'rank':>4} {'char':>5} {'n_first':>8} {'n_final':>8} {'r1/1k':>8} {'r2/1k':>8} {'log2RR':>8} {'z':>7}")
    for idx, d in enumerate(top10_log2_under, 1):
        print(
            f"{idx:>4} {char_label(d['ch']):>5} {d['k1']:>8} {d['k2']:>8} "
            f"{d['r1']*1000:>8.2f} {d['r2']*1000:>8.2f} {d['log2_rr']:>+8.3f} {d['z']:>+7.2f}"
        )

    print(
        f"\nOmnibus TV test (B={B_PERM} within-poem swaps): "
        f"TV_obs={tv_res['tv_obs']:.6f}, TV_null_mean={tv_res['tv_null_mean']:.6f}, "
        f"TV_null_p95={tv_res['tv_null_p95']:.6f}, TV_null_max={tv_res['tv_null_max']:.6f}, "
        f"ge_count={tv_res['ge_count']}/{B_PERM}, omnibus_p={tv_res['omnibus_p']:.6f}"
    )

    print("\n--- (b) Stanza length by position ---")
    for name, st in [
        ("first", len_first),
        ("middle", len_middle),
        ("final", len_final),
        ("all_in_corpus", len_all),
    ]:
        print(
            f"Length [{name:>13}]: n={st['n']:>4}, mean={st['mean']:.3f}, "
            f"median={st['median']:.1f}, std={st['std']:.3f}, min={st['mn']}, max={st['mx']}"
        )
    print(
        f"Length shift (final - first): diff={len_diff:+.3f} chars, "
        f"95% CI [{len_diff_ci[0]:+.3f}, {len_diff_ci[1]:+.3f}]"
    )

    print("\n--- (c) First-final echo (Jaccard overlap) ---")
    print(
        f"Observed first-final Jaccard (M={echo['m']}): "
        f"mean={echo['obs_mean']:.4f} (95% CI [{echo['obs_ci'][0]:.4f}, {echo['obs_ci'][1]:.4f}]), "
        f"median={echo['obs_median']:.4f}, std={echo['obs_std']:.4f}, "
        f"min={echo['obs_min']:.4f}, max={echo['obs_max']:.4f}"
    )
    print(
        f"Cross-poem position-matched null (exact M*(M-1)={m*(m-1)} pairs): "
        f"exact_mean={echo['exact_null_mean']:.4f}, median={echo['pair_median']:.4f}, "
        f"std={echo['pair_std']:.4f}, pair_p95={echo['pair_p95']:.4f}"
    )
    print(
        f"Observed poems exceeding pair_p95 ({echo['pair_p95']:.4f}): "
        f"strictly_gt={echo['n_gt_pair_p95']}/{m} ({echo['frac_gt_pair_p95']*100:.2f}%), "
        f"ge={echo['n_ge_pair_p95']}/{m} ({echo['frac_ge_pair_p95']*100:.2f}%)"
    )
    print(
        f"Cross-poem derangement null of the mean (B={B_PERM} derangements): "
        f"perm_mean={echo['perm_mean']:.4f}, perm_std={echo['perm_std']:.4f}, "
        f"perm_p95={echo['perm_p95']:.4f}, perm_max={echo['perm_max']:.4f}, "
        f"diff(obs-exact_null)={echo['diff_mean']:+.4f}, "
        f"ge_count={echo['ge_count']}/{B_PERM}, echo_p={echo['echo_p']:.6f}"
    )
    print(
        f"Any-stanza cross-poem null ({anystanza['n_stanzas']} stanzas, {anystanza['n_pairs']} cross-poem pairs): "
        f"exact_mean={anystanza['exact_mean']:.4f}, pair_p95={anystanza['pair_p95']:.4f}, "
        f"rep_mean={anystanza['rep_mean']:.4f}, rep_p95={anystanza['rep_p95']:.4f}, "
        f"rep_max={anystanza['rep_max']:.4f}, p={anystanza['p_val']:.6f}"
    )
    print("Observed first-final Jaccard by stanza count k:")
    for bucket in ["2", "3", "4", "5+"]:
        vals = j_by_k.get(bucket, [])
        if vals:
            print(
                f"  k={bucket:>2}: n={len(vals):>3}, mean={sum(vals)/len(vals):.4f}, "
                f"median={statistics.median(vals):.4f}"
            )

    print("\n--- Prediction & Verdict Check ---")
    print(f"P1 (closure ratio >= 1.15 AND CI_lo > 0): {'PASS' if p1_pass else 'FAIL'} "
          f"[ratio={cl_ratio:.4f}, rel={cl_rel_pct:+.2f}%, CI_lo={cl_diff_ci[0]:+.6f}, P1_rev={p1_rev}]")
    print(f"P2 (opener ratio >= 1.10 AND CI_lo > 0): {'PASS' if p2_pass else 'FAIL'} "
          f"[ratio={op_ratio:.4f}, rel={op_rel_pct:+.2f}%, CI_lo={op_diff_ci[0]:+.6f}, P2_rev={p2_rev}]")
    print(f"P3 (obs > perm_p95 AND echo_p < 0.05 AND diff >= 0.020): {'PASS' if p3_pass else 'FAIL'} "
          f"[obs={echo['obs_mean']:.4f}, perm_p95={echo['perm_p95']:.4f}, diff={echo['diff_mean']:+.4f}, echo_p={echo['echo_p']:.6f}]")
    print(f"L1 (non-verdict diagnostic: len_diff <= -1.0 AND CI_hi < 0): {'PASS' if l1_pass else 'FAIL'} "
          f"[diff={len_diff:+.3f}, CI_hi={len_diff_ci[1]:+.3f}]")
    print(f"VERDICT ({label}): {verdict} ({n_pass}/3 preregistered predictions passed)")

    return {
        "qual": qual,
        "m": m,
        "first_list": first_list,
        "final_list": final_list,
        "middle_list": middle_list,
        "cl_ratio": cl_ratio,
        "cl_rel_pct": cl_rel_pct,
        "cl_diff": cl_diff,
        "cl_diff_ci": cl_diff_ci,
        "op_ratio": op_ratio,
        "op_rel_pct": op_rel_pct,
        "op_diff": op_diff,
        "op_diff_ci": op_diff_ci,
        "tv_res": tv_res,
        "len_first": len_first,
        "len_middle": len_middle,
        "len_final": len_final,
        "len_diff": len_diff,
        "len_diff_ci": len_diff_ci,
        "echo": echo,
        "anystanza": anystanza,
        "p1_pass": p1_pass,
        "p2_pass": p2_pass,
        "p3_pass": p3_pass,
        "l1_pass": l1_pass,
        "verdict": verdict,
    }


def main():
    t0 = time.time()
    pre_sha = sha256_file(WEIGHTS_FILE)
    print("D43 — POEM ARCS ANALYSIS")
    print(f"Run dir: {RUN_DIR}")
    print(f"PyTorch: {torch.__version__}, threads={torch.get_num_threads()}")
    print(f"Weights pre-run sha256: {pre_sha}")
    assert pre_sha == EXPECTED_SHA256, f"Weights sha256 mismatch: {pre_sha}"

    m = load(threads=1)
    assert torch.get_num_threads() == 1
    vocab = m.vocab
    print(f"Loaded Daughter: vocab={len(vocab)}, period={m.c['period']}, layers={m.c['layers']}, heads={m.c['heads']}, width={m.c['width']}")

    # Gate 2: Determinism
    g1 = m.generate(PROMPT, N_CHARS, temperature=TEMP, seed=1)
    g2 = m.generate(PROMPT, N_CHARS, temperature=TEMP, seed=1)
    assert g1 == g2, "Determinism gate failed on seed 1!"
    assert len(g1) == N_CHARS + 1 and g1[0] == PROMPT, "Prompt/length gate failed on seed 1!"
    print(f"GATE determinism (seed 1 generated twice): PASS (len={len(g1)}, starts_with_tilde=True)")

    # Generate 500 poems (seeds 1..500)
    t_gen0 = time.time()
    poems = []
    for seed in range(1, N_POEMS + 1):
        txt = m.generate(PROMPT, N_CHARS, temperature=TEMP, seed=seed)
        poems.append(txt)
        if seed % 100 == 0:
            print(f"[progress] generated {seed}/{N_POEMS} poems ({time.time() - t_gen0:.1f}s)", file=sys.stderr, flush=True)
    t_gen = time.time() - t_gen0

    # Gate 3: Corpus completeness
    assert len(poems) == N_POEMS
    assert all(len(p) == N_CHARS + 1 for p in poems), "Length mismatch!"
    assert all(p[0] == PROMPT for p in poems), "Leading ~ missing!"
    n_unk = sum(p.count("＊") for p in poems)
    assert n_unk == 0, f"Found {n_unk} unknown chars!"
    assert poems[0] == g1, "Seed 1 mismatch!"
    print(
        f"GATE corpus completeness: PASS (n={len(poems)}, all_len={N_CHARS+1}, "
        f"all_start_tilde=True, unknown_chars={n_unk}, gen_seconds={t_gen:.2f})"
    )

    # Save poems cache inside RUN_DIR for auditability
    poems_path = os.path.join(RUN_DIR, "poems.json")
    with open(poems_path, "w", encoding="utf8") as f:
        json.dump([{"seed": i + 1, "text": txt} for i, txt in enumerate(poems)], f, ensure_ascii=False, indent=2)

    # Split all poems
    parsed = [split_poem(p) for p in poems]
    closed_by_poem = [x["closed"] for x in parsed]
    allseg_by_poem = [x["all_segs"] for x in parsed]

    n_internal_tildes = sum(x["n_internal_tilde"] for x in parsed)
    n_empty_internal = sum(x["empty_internal"] for x in parsed)
    n_zero_tilde = sum(1 for x in parsed if x["n_internal_tilde"] == 0)
    n_exact_end_tilde = sum(1 for x in parsed if len(x["trailing"]) == 0)
    trailing_nonempty_lens = [len(x["trailing"]) for x in parsed if len(x["trailing"]) > 0]
    tr_stats = summarize_lengths(trailing_nonempty_lens)

    print("\n--- Corpus Stanza Geometry ---")
    print(f"Total internal '~' markers: {n_internal_tildes} (mean {n_internal_tildes/N_POEMS:.3f}/poem)")
    print(f"Consecutive '~~' empty segments skipped: {n_empty_internal}")
    print(f"Poems with 0 internal '~' (run-on single segment): {n_zero_tilde}/{N_POEMS} ({n_zero_tilde/N_POEMS*100:.2f}%)")
    print(f"Poems ending exactly on '~' (empty trailing segment): {n_exact_end_tilde}/{N_POEMS} ({n_exact_end_tilde/N_POEMS*100:.2f}%)")
    print(
        f"Non-empty trailing truncated segments: n={tr_stats['n']}, mean={tr_stats['mean']:.3f}, "
        f"median={tr_stats['median']:.1f}, std={tr_stats['std']:.3f}, min={tr_stats['mn']}, max={tr_stats['mx']}"
    )

    # PRIMARY SUITE: Closed stanzas
    primary = run_full_suite(
        "PRIMARY — CLOSED STANZAS",
        closed_by_poem,
        vocab,
        seed_boot=4301,
        seed_perm=4302,
        seed_tv=4303,
        seed_any=4304,
    )

    # S1: ALL NON-EMPTY SEGMENTS SENSITIVITY
    s1 = run_full_suite(
        "S1 SENSITIVITY — ALL NON-EMPTY SEGMENTS (INCLUDING TRAILING)",
        allseg_by_poem,
        vocab,
        seed_boot=4311,
        seed_perm=4312,
        seed_tv=4313,
        seed_any=4314,
    )

    # S2: LENGTH CENSORING CONTROL
    print("\n" + "=" * 80)
    print("SECTION: S2 — LENGTH CENSORING CONTROL (CLOSED STANZAS)")
    print("=" * 80)
    by_ord_all = {}
    by_ord_early = {}
    for x in parsed:
        for idx, (seg, start_pos) in enumerate(zip(x["closed"], x["closed_starts"])):
            b = str(idx) if idx <= 3 else "4+"
            by_ord_all.setdefault(b, []).append(len(seg))
            if start_pos < 40:
                by_ord_early.setdefault(b, []).append(len(seg))

    print("All closed stanzas by ordinal index (0=first, 1=second, ...):")
    for b in ["0", "1", "2", "3", "4+"]:
        st = summarize_lengths(by_ord_all.get(b, []))
        print(f"  ord={b:>2}: n={st['n']:>4}, mean={st['mean']:.3f}, median={st['median']:.1f}, std={st['std']:.3f}, min={st['mn']}, max={st['mx']}")

    print("Early-start closed stanzas (start_pos < 40, >=40 chars remaining budget) by ordinal index:")
    for b in ["0", "1", "2", "3", "4+"]:
        st = summarize_lengths(by_ord_early.get(b, []))
        if st["n"] > 0:
            print(f"  ord={b:>2}: n={st['n']:>4}, mean={st['mean']:.3f}, median={st['median']:.1f}, std={st['std']:.3f}, min={st['mn']}, max={st['mx']}")
        else:
            print(f"  ord={b:>2}: n=   0")

    # Paired first vs second among poems where second closed stanza starts < 40
    pair01 = []
    for x in parsed:
        if len(x["closed"]) >= 2 and x["closed_starts"][1] < 40:
            pair01.append((len(x["closed"][0]), len(x["closed"][1])))
    if pair01:
        m0 = sum(a for a, _ in pair01) / len(pair01)
        m1 = sum(b for _, b in pair01) / len(pair01)
        rng_s2 = random.Random(4321)
        b_d01 = []
        for _ in range(B_BOOT):
            s = 0.0
            for _ in range(len(pair01)):
                a, b = pair01[rng_s2.randrange(len(pair01))]
                s += (b - a)
            b_d01.append(s / len(pair01))
        ci01 = ci95(b_d01)
        print(
            f"Paired ordinal 0 vs 1 (both start_pos < 40, n={len(pair01)} poems): "
            f"mean_ord0={m0:.3f}, mean_ord1={m1:.3f}, diff(ord1-ord0)={m1-m0:+.3f}, "
            f"95% CI [{ci01[0]:+.3f}, {ci01[1]:+.3f}]"
        )

    # Paired first vs final among qualifying poems whose FINAL closed stanza starts < 40
    pair_ff_early = []
    for x in parsed:
        if len(x["closed"]) >= 2 and x["closed_starts"][-1] < 40:
            pair_ff_early.append((len(x["closed"][0]), len(x["closed"][-1])))
    if pair_ff_early:
        mf1 = sum(a for a, _ in pair_ff_early) / len(pair_ff_early)
        mf2 = sum(b for _, b in pair_ff_early) / len(pair_ff_early)
        rng_s2b = random.Random(4322)
        b_dff = []
        for _ in range(B_BOOT):
            s = 0.0
            for _ in range(len(pair_ff_early)):
                a, b = pair_ff_early[rng_s2b.randrange(len(pair_ff_early))]
                s += (b - a)
            b_dff.append(s / len(pair_ff_early))
        ciff = ci95(b_dff)
        print(
            f"Paired first vs final when final starts < 40 (n={len(pair_ff_early)} poems): "
            f"mean_first={mf1:.3f}, mean_final={mf2:.3f}, diff={mf2-mf1:+.3f}, "
            f"95% CI [{ciff[0]:+.3f}, {ciff[1]:+.3f}]"
        )

    # S3: RING ARC VS MONOTONIC COHERENCE (k >= 3 closed stanzas)
    print("\n" + "=" * 80)
    print("SECTION: S3 — RING ARC VS MONOTONIC COHERENCE (k >= 3 CLOSED STANZAS)")
    print("=" * 80)
    qual3 = [stz for stz in closed_by_poem if len(stz) >= 3]
    m3 = len(qual3)
    print(f"Poems with k >= 3 closed stanzas: M3 = {m3}/{N_POEMS}")
    if m3 >= 2:
        f3 = [frozenset(stz[0]) for stz in qual3]
        s2_3 = [frozenset(stz[1]) for stz in qual3]
        pen3 = [frozenset(stz[-2]) for stz in qual3]
        fin3 = [frozenset(stz[-1]) for stz in qual3]
        mid_all3 = [[frozenset(s) for s in stz[1:-1]] for stz in qual3]

        e_f_s2 = compute_jaccard_echo(f3, s2_3, B_PERM, 4331, 4332)
        e_pen_fin = compute_jaccard_echo(pen3, fin3, B_PERM, 4333, 4334)
        e_f_fin = compute_jaccard_echo(f3, fin3, B_PERM, 4335, 4336)

        # (first, middle_all): poem-averaged and pair-averaged
        obs_fm_poem = []
        obs_fm_pairs = []
        for i in range(m3):
            vals = [jaccard(f3[i], ms) for ms in mid_all3[i]]
            obs_fm_poem.append(sum(vals) / len(vals))
            obs_fm_pairs.extend(vals)
        # Cross-poem null for (first, middle_all): exact mean over all i != j
        null_fm_sum = 0.0
        null_fm_cnt = 0
        for i in range(m3):
            for j in range(m3):
                if i != j:
                    vals = [jaccard(f3[i], ms) for ms in mid_all3[j]]
                    null_fm_sum += sum(vals) / len(vals)
                    null_fm_cnt += 1
        obs_fm_mean = sum(obs_fm_poem) / m3
        null_fm_mean = null_fm_sum / null_fm_cnt

        for name, res in [
            ("(first, second) [adj early]", e_f_s2),
            ("(penultimate, final) [adj late]", e_pen_fin),
            ("(first, final) [endpoints]", e_f_fin),
        ]:
            print(
                f"  {name:>32}: obs={res['obs_mean']:.4f} (CI [{res['obs_ci'][0]:.4f}, {res['obs_ci'][1]:.4f}]), "
                f"null={res['exact_null_mean']:.4f}, diff={res['diff_mean']:+.4f}, perm_p95={res['perm_p95']:.4f}, p={res['echo_p']:.6f}"
            )
        print(
            f"  {'(first, middle_all) [poem-avg]':>32}: obs={obs_fm_mean:.4f}, "
            f"null={null_fm_mean:.4f}, diff={obs_fm_mean - null_fm_mean:+.4f} "
            f"(pair-avg obs={sum(obs_fm_pairs)/len(obs_fm_pairs):.4f}, n_pairs={len(obs_fm_pairs)})"
        )

        # Paired diffs on M3 poems
        rng_s3 = random.Random(4337)
        diff_fs2_ffin = [e_f_s2["obs_vals"][i] - e_f_fin["obs_vals"][i] for i in range(m3)]
        diff_pf_ffin = [e_pen_fin["obs_vals"][i] - e_f_fin["obs_vals"][i] for i in range(m3)]
        b1 = []
        b2 = []
        for _ in range(B_BOOT):
            s1v = s2v = 0.0
            for _ in range(m3):
                idx = rng_s3.randrange(m3)
                s1v += diff_fs2_ffin[idx]
                s2v += diff_pf_ffin[idx]
            b1.append(s1v / m3)
            b2.append(s2v / m3)
        ci_d1 = ci95(b1)
        ci_d2 = ci95(b2)
        print(
            f"Paired (first, second) - (first, final): diff={sum(diff_fs2_ffin)/m3:+.4f}, "
            f"95% CI [{ci_d1[0]:+.4f}, {ci_d1[1]:+.4f}]"
        )
        print(
            f"Paired (penultimate, final) - (first, final): diff={sum(diff_pf_ffin)/m3:+.4f}, "
            f"95% CI [{ci_d2[0]:+.4f}, {ci_d2[1]:+.4f}]"
        )

        # Also check content-only S3
        f3c = [frozenset(ch for ch in stz[0] if ch not in PUNCT_WS) for stz in qual3]
        s2_3c = [frozenset(ch for ch in stz[1] if ch not in PUNCT_WS) for stz in qual3]
        pen3c = [frozenset(ch for ch in stz[-2] if ch not in PUNCT_WS) for stz in qual3]
        fin3c = [frozenset(ch for ch in stz[-1] if ch not in PUNCT_WS) for stz in qual3]
        ec_f_s2 = compute_jaccard_echo(f3c, s2_3c, B_PERM, 4338, 4339)
        ec_pen_fin = compute_jaccard_echo(pen3c, fin3c, B_PERM, 4340, 4341)
        ec_f_fin = compute_jaccard_echo(f3c, fin3c, B_PERM, 4342, 4343)
        print("Content-only S3 (stripping punct/whitespace):")
        for name, res in [
            ("(first, second) content", ec_f_s2),
            ("(penultimate, final) content", ec_pen_fin),
            ("(first, final) content", ec_f_fin),
        ]:
            print(
                f"  {name:>32}: obs={res['obs_mean']:.4f}, null={res['exact_null_mean']:.4f}, "
                f"diff={res['diff_mean']:+.4f}, perm_p95={res['perm_p95']:.4f}, p={res['echo_p']:.6f}"
            )

    # S4: CONTENT-ONLY JACCARD (PRIMARY CLOSED STANZAS)
    print("\n" + "=" * 80)
    print("SECTION: S4 — CONTENT-ONLY FIRST-FINAL JACCARD (PRIMARY CLOSED STANZAS)")
    print("=" * 80)
    f_cont_all = [frozenset(ch for ch in s if ch not in PUNCT_WS) for s in primary["first_list"]]
    l_cont_all = [frozenset(ch for ch in s if ch not in PUNCT_WS) for s in primary["final_list"]]
    n_empty_either = sum(1 for a, b in zip(f_cont_all, l_cont_all) if len(a) == 0 or len(b) == 0)
    s4_all = compute_jaccard_echo(f_cont_all, l_cont_all, B_PERM, 4305, 4351)
    print(f"Qualifying poems with empty content set in first or final: {n_empty_either}/{primary['m']}")
    print(
        f"Content-only Jaccard (all M={s4_all['m']}): obs={s4_all['obs_mean']:.4f} "
        f"(95% CI [{s4_all['obs_ci'][0]:.4f}, {s4_all['obs_ci'][1]:.4f}]), "
        f"exact_null={s4_all['exact_null_mean']:.4f}, diff={s4_all['diff_mean']:+.4f}, "
        f"perm_p95={s4_all['perm_p95']:.4f}, pair_p95={s4_all['pair_p95']:.4f}, "
        f"gt_pair_p95={s4_all['n_gt_pair_p95']}/{s4_all['m']} ({s4_all['frac_gt_pair_p95']*100:.2f}%), "
        f"echo_p={s4_all['echo_p']:.6f}"
    )
    if n_empty_either > 0:
        nonempty = [(a, b) for a, b in zip(f_cont_all, l_cont_all) if len(a) > 0 and len(b) > 0]
        s4_ne = compute_jaccard_echo(
            [a for a, _ in nonempty], [b for _, b in nonempty], B_PERM, 4352, 4353
        )
        print(
            f"Content-only Jaccard (non-empty both, M={s4_ne['m']}): obs={s4_ne['obs_mean']:.4f}, "
            f"exact_null={s4_ne['exact_null_mean']:.4f}, diff={s4_ne['diff_mean']:+.4f}, "
            f"perm_p95={s4_ne['perm_p95']:.4f}, echo_p={s4_ne['echo_p']:.6f}"
        )

    # S6: LENGTH-MATCHED (8..20 CHARS) AND WITHIN-STANZA POSITION CHECK
    print("\n" + "=" * 80)
    print("SECTION: S6 — LENGTH-MATCHED (8..20 CHARS) & WITHIN-STANZA ARC CHECK")
    print("=" * 80)
    # (1) Pooled length-matched first vs final stanzas
    lm_first = [s for s in primary["first_list"] if 8 <= len(s) <= 20]
    lm_final = [s for s in primary["final_list"] if 8 <= len(s) <= 20]
    n_lm1 = sum(len(s) for s in lm_first)
    n_lm2 = sum(len(s) for s in lm_final)
    cl_lm1 = sum(1 for s in lm_first for ch in s if ch in CLOSURE_SET)
    cl_lm2 = sum(1 for s in lm_final for ch in s if ch in CLOSURE_SET)
    op_lm1 = sum(1 for s in lm_first for ch in s if ch in OPENER_SET)
    op_lm2 = sum(1 for s in lm_final for ch in s if ch in OPENER_SET)
    r_cl_lm1, r_cl_lm2 = cl_lm1 / n_lm1, cl_lm2 / n_lm2
    r_op_lm1, r_op_lm2 = op_lm1 / n_lm1, op_lm2 / n_lm2
    print(f"Length-matched (8..20 chars, pooled): n_first_stanzas={len(lm_first)} (chars={n_lm1}), n_final_stanzas={len(lm_final)} (chars={n_lm2})")
    print(
        f"  Closure (final vs first): first={cl_lm1}/{n_lm1} ({r_cl_lm1*1000:.2f}/1k), "
        f"final={cl_lm2}/{n_lm2} ({r_cl_lm2*1000:.2f}/1k), "
        f"rel={((r_cl_lm2/r_cl_lm1)-1)*100:+.2f}%, z={two_prop_z(cl_lm1, n_lm1, cl_lm2, n_lm2):+.3f}"
    )
    print(
        f"  Opener  (first vs final): first={op_lm1}/{n_lm1} ({r_op_lm1*1000:.2f}/1k), "
        f"final={op_lm2}/{n_lm2} ({r_op_lm2*1000:.2f}/1k), "
        f"rel={((r_op_lm1/r_op_lm2)-1)*100:+.2f}%, z={two_prop_z(op_lm2, n_lm2, op_lm1, n_lm1):+.3f}"
    )

    # (2) Paired length-matched (poems where BOTH first and final are in 8..20)
    lm_pairs = [(s1, s2) for s1, s2 in zip(primary["first_list"], primary["final_list"]) if 8 <= len(s1) <= 20 and 8 <= len(s2) <= 20]
    n_p1 = sum(len(s1) for s1, _ in lm_pairs)
    n_p2 = sum(len(s2) for _, s2 in lm_pairs)
    cl_p1 = sum(1 for s1, _ in lm_pairs for ch in s1 if ch in CLOSURE_SET)
    cl_p2 = sum(1 for _, s2 in lm_pairs for ch in s2 if ch in CLOSURE_SET)
    op_p1 = sum(1 for s1, _ in lm_pairs for ch in s1 if ch in OPENER_SET)
    op_p2 = sum(1 for _, s2 in lm_pairs for ch in s2 if ch in OPENER_SET)
    rp_cl1, rp_cl2 = cl_p1 / n_p1, cl_p2 / n_p2
    rp_op1, rp_op2 = op_p1 / n_p1, op_p2 / n_p2
    print(f"Length-matched (8..20 chars, paired both in 8..20): n_poems={len(lm_pairs)} (N_first={n_p1}, N_final={n_p2})")
    print(
        f"  Closure (final vs first): first={cl_p1}/{n_p1} ({rp_cl1*1000:.2f}/1k), "
        f"final={cl_p2}/{n_p2} ({rp_cl2*1000:.2f}/1k), "
        f"rel={((rp_cl2/rp_cl1)-1)*100:+.2f}%, z={two_prop_z(cl_p1, n_p1, cl_p2, n_p2):+.3f}"
    )
    print(
        f"  Opener  (first vs final): first={op_p1}/{n_p1} ({rp_op1*1000:.2f}/1k), "
        f"final={op_p2}/{n_p2} ({rp_op2*1000:.2f}/1k), "
        f"rel={((rp_op1/rp_op2)-1)*100:+.2f}%, z={two_prop_z(op_p2, n_p2, op_p1, n_p1):+.3f}"
    )

    # (3) Within-stanza arc: first 3 chars vs last 3 chars across all closed stanzas of length >= 6
    all_closed_ge6 = [s for stz in closed_by_poem for s in stz if len(s) >= 6]
    head3 = "".join(s[:3] for s in all_closed_ge6)
    tail3 = "".join(s[-3:] for s in all_closed_ge6)
    mid_inner = "".join(s[3:-3] for s in all_closed_ge6)
    n_h3, n_t3, n_mi = len(head3), len(tail3), len(mid_inner)
    cl_h3 = sum(1 for ch in head3 if ch in CLOSURE_SET)
    cl_t3 = sum(1 for ch in tail3 if ch in CLOSURE_SET)
    cl_mi = sum(1 for ch in mid_inner if ch in CLOSURE_SET)
    op_h3 = sum(1 for ch in head3 if ch in OPENER_SET)
    op_t3 = sum(1 for ch in tail3 if ch in OPENER_SET)
    op_mi = sum(1 for ch in mid_inner if ch in OPENER_SET)
    print(f"\nWithin-stanza arc (all closed stanzas len >= 6, n={len(all_closed_ge6)} stanzas):")
    print(
        f"  Closure: first3={cl_h3}/{n_h3} ({cl_h3/n_h3*1000:.2f}/1k), "
        f"inner={cl_mi}/{n_mi} ({cl_mi/n_mi*1000:.2f}/1k), "
        f"last3={cl_t3}/{n_t3} ({cl_t3/n_t3*1000:.2f}/1k), "
        f"last3_vs_first3_rel={((cl_t3/n_t3)/(cl_h3/n_h3)-1)*100:+.2f}%, z={two_prop_z(cl_h3, n_h3, cl_t3, n_t3):+.3f}"
    )
    print(
        f"  Opener:  first3={op_h3}/{n_h3} ({op_h3/n_h3*1000:.2f}/1k), "
        f"inner={op_mi}/{n_mi} ({op_mi/n_mi*1000:.2f}/1k), "
        f"last3={op_t3}/{n_t3} ({op_t3/n_t3*1000:.2f}/1k), "
        f"first3_vs_last3_rel={((op_h3/n_h3)/(op_t3/n_t3)-1)*100:+.2f}%, z={two_prop_z(op_t3, n_t3, op_h3, n_h3):+.3f}"
    )
    # Also content-only first-3 vs last-3 within stanzas having >= 6 content chars
    all_closed_cge6 = []
    for stz in closed_by_poem:
        for s in stz:
            sc = "".join(ch for ch in s if ch not in PUNCT_WS)
            if len(sc) >= 6:
                all_closed_cge6.append(sc)
    ch3 = "".join(sc[:3] for sc in all_closed_cge6)
    ct3 = "".join(sc[-3:] for sc in all_closed_cge6)
    n_ch3, n_ct3 = len(ch3), len(ct3)
    cl_ch3 = sum(1 for ch in ch3 if ch in CLOSURE_SET)
    cl_ct3 = sum(1 for ch in ct3 if ch in CLOSURE_SET)
    op_ch3 = sum(1 for ch in ch3 if ch in OPENER_SET)
    op_ct3 = sum(1 for ch in ct3 if ch in OPENER_SET)
    print(f"Within-stanza content-only arc (closed stanzas with >= 6 content chars, n={len(all_closed_cge6)}):")
    print(
        f"  Closure: first3={cl_ch3}/{n_ch3} ({cl_ch3/n_ch3*1000:.2f}/1k), "
        f"last3={cl_ct3}/{n_ct3} ({cl_ct3/n_ct3*1000:.2f}/1k), "
        f"last3_vs_first3_rel={((cl_ct3/n_ct3)/(cl_ch3/n_ch3)-1)*100:+.2f}%, z={two_prop_z(cl_ch3, n_ch3, cl_ct3, n_ct3):+.3f}"
    )
    print(
        f"  Opener:  first3={op_ch3}/{n_ch3} ({op_ch3/n_ch3*1000:.2f}/1k), "
        f"last3={op_ct3}/{n_ct3} ({op_ct3/n_ct3*1000:.2f}/1k), "
        f"first3_vs_last3_rel={((op_ch3/n_ch3)/(op_ct3/n_ct3)-1)*100:+.2f}%, z={two_prop_z(op_ct3, n_ct3, op_ch3, n_ch3):+.3f}"
    )

    # S8: POSITIONAL OUTPUT BIAS W["bias"] READOUT
    print("\n" + "=" * 80)
    print("SECTION: S8 — POSITIONAL OUTPUT BIAS W['bias'] READOUT")
    print("=" * 80)
    bias = m.W["bias"]
    print(f"W['bias'] shape: {tuple(bias.shape)}, dtype: {bias.dtype}")
    if bias.ndim == 2 and bias.shape[1] == len(vocab):
        # Early t=1..15 (inclusive -> slice 1:16), Late t=50..80 (inclusive -> slice 50:81)
        # Also check t=0 (step immediately after leading '~')
        early = bias[1:16].mean(dim=0)
        late = bias[50:81].mean(dim=0)
        diff_b = late - early
        # Center relative to vocab mean shift (since softmax is shift-invariant per position!)
        vocab_early_mean = float(early.mean().item())
        vocab_late_mean = float(late.mean().item())
        diff_centered = diff_b - (vocab_late_mean - vocab_early_mean)
        print(
            f"Vocab-wide mean W['bias']: early(t=1..15)={vocab_early_mean:+.4f}, "
            f"late(t=50..80)={vocab_late_mean:+.4f}, shift={vocab_late_mean - vocab_early_mean:+.4f}"
        )

        cl_ids = [m.id[ch] for ch in CLOSURE_CHARS]
        op_ids = [m.id[ch] for ch in OPENER_CHARS]
        print(
            f"Closure group mean bias: early={early[cl_ids].mean().item():+.4f}, "
            f"late={late[cl_ids].mean().item():+.4f}, "
            f"raw_shift={diff_b[cl_ids].mean().item():+.4f}, "
            f"centered_shift={diff_centered[cl_ids].mean().item():+.4f}"
        )
        print(
            f"Opener group mean bias:  early={early[op_ids].mean().item():+.4f}, "
            f"late={late[op_ids].mean().item():+.4f}, "
            f"raw_shift={diff_b[op_ids].mean().item():+.4f}, "
            f"centered_shift={diff_centered[op_ids].mean().item():+.4f}"
        )
        print("Per-char W['bias'] (t=0, early t=1..15, late t=50..80, centered late-early):")
        for grp_name, chars in [("CLOSURE", CLOSURE_CHARS), ("OPENER", OPENER_CHARS), ("DELIM", ["~", "\n", "。", "，", "？"])]:
            for ch in chars:
                cid = m.id[ch]
                print(
                    f"  [{grp_name:>7}] {char_label(ch):>4}: t0={bias[0, cid].item():+.4f}, "
                    f"early={early[cid].item():+.4f}, late={late[cid].item():+.4f}, "
                    f"centered_shift={diff_centered[cid].item():+.4f}"
                )
        # Top-5 positive and top-5 negative centered bias shifts across whole vocab
        order_pos = torch.argsort(diff_centered, descending=True)[:8].tolist()
        order_neg = torch.argsort(diff_centered, descending=False)[:8].tolist()
        pos_str = ", ".join(f"{char_label(vocab[i])}({diff_centered[i].item():+.3f})" for i in order_pos)
        neg_str = ", ".join(f"{char_label(vocab[i])}({diff_centered[i].item():+.3f})" for i in order_neg)
        print(f"Top-8 late-favored bias shifts (centered):  {pos_str}")
        print(f"Top-8 early-favored bias shifts (centered): {neg_str}")
    else:
        print(f"Note: W['bias'] is not 2D [T, V]; shape={tuple(bias.shape)}. Printing early/late means directly.")
        print(f"  early(1..15) mean={bias[1:16].mean().item():+.4f}, late(50..80) mean={bias[50:81].mean().item():+.4f}")

    # Qualitative inspection: 3 deterministic examples (seed 1, first qualifying seed, highest-Jaccard qualifying seed)
    print("\n" + "=" * 80)
    print("SECTION: QUALITATIVE EXAMPLES")
    print("=" * 80)
    first_qual_pid = primary["qual"][0][0]
    best_j_idx = max(range(primary["m"]), key=lambda i: primary["echo"]["obs_vals"][i])
    best_j_pid = primary["qual"][best_j_idx][0]
    med_target = primary["echo"]["obs_median"]
    med_j_idx = min(range(primary["m"]), key=lambda i: abs(primary["echo"]["obs_vals"][i] - med_target))
    med_j_pid = primary["qual"][med_j_idx][0]
    shown = []
    for tag, pid in [("seed_1", 0), ("first_qual", first_qual_pid), ("median_J_qual", med_j_pid), ("max_J_qual", best_j_pid)]:
        if pid in shown:
            continue
        shown.append(pid)
        stz = closed_by_poem[pid]
        j_str = ""
        if len(stz) >= 2:
            j_str = f", J(first,final)={jaccard(frozenset(stz[0]), frozenset(stz[-1])):.4f}"
        print(f"[{tag}] seed={pid+1}, n_closed={len(stz)}{j_str}")
        print("  TEXT: " + poems[pid].replace("\n", "\\n"))

    # Final Weights Integrity Gate
    post_sha = sha256_file(WEIGHTS_FILE)
    assert post_sha == EXPECTED_SHA256, f"Post-run weights sha256 mismatch: {post_sha}"
    print("\n" + "=" * 80)
    print(f"GATE weights post-run sha256: PASS ({post_sha})")
    print(f"FINAL PREREGISTERED VERDICT: {primary['verdict']}")
    print(f"Total elapsed seconds: {time.time() - t0:.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
