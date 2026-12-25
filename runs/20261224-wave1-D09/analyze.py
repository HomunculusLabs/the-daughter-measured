"""D09 — pointer offset preference vs position.2's bias-by-offset (run 20261224-wave1-D09).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
Offset k = t - j: the query at position t predicts character t+1, copying the character at j.
"""
import os
import sys
from collections import Counter

sys.dont_write_bytecode = True  # wave workers may write only inside their own run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, LANE)
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402

SEEDS = list(range(1, 25))
T = 80                      # query positions 0..79, one per generated character
T0 = 20                     # primary queries start here
KMAX = 20
NEAR = 2                    # "near" = k <= 2
BUCKETS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, T)]
BOOT, BOOT_SEED = 2000, 20261224


# ---------- small statistics (no numpy in this venv) ----------
def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def median(v):
    v = sorted(v)
    n = len(v)
    if not n:
        return float("nan")
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def ranks(x):
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(1, len(x) + 1, dtype=x.dtype)
    for v in x.unique():
        tie = x == v
        if int(tie.sum()) > 1:
            r[tie] = r[tie].mean()
    return r


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def interval(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def show(ch):
    return {"\n": "⏎", " ": "␣"}.get(ch, ch)


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


# ---------- corpus ----------
m = load()
P = m.W["position.2"]
TILDE = m.id["~"]
assert f"position.{m.c['heads']}" == "position.2" and tuple(P.shape) == (128, 128)

poems, copies = [], []
with torch.no_grad():
    for s in SEEDS:
        text = poem(m, s)
        ids = m.encode(text)
        assert len(ids) == T + 1 and m.decode(ids) == text
        cache = {}
        m.forward(torch.tensor([ids[:T]]), cache)
        poems.append(ids)
        copies.append(cache["copy"][0])
    worst = 0.0
    for i in range(3):
        for t in range(T):
            cache = {}
            m.forward(torch.tensor([poems[i][:t + 1]]), cache)
            worst = max(worst, float((cache["copy"][0, -1] - copies[i][t, :t + 1]).abs().max()))

hdr("D09 — pointer offset preference vs position.2 (run 20261224-wave1-D09)")
print(f"poems: {len(SEEDS)} (seeds 1..{len(SEEDS)}), {T} characters each, temp 0.85, prompt '~'")
print(f"check, one pass == step by step (seeds 1-3): largest difference {worst:.1e} (limit 1e-9)")
if worst > 1e-9:
    print("FATAL: single-pass rows differ from step-by-step rows")
    sys.exit(1)

# ---------- anchors ----------
b = torch.stack([P.diagonal(-k).mean() for k in range(KMAX + 1)])                 # whole table
rowsT = torch.arange(T0, T)
b_play = torch.stack([P[rowsT, rowsT - k].mean() for k in range(KMAX + 1)])       # t = 20..79
budget_all = mean(float(c.sum(-1).mean()) for c in copies)
anchor_pos = "/".join(f"{float(v):+.2f}" for v in b[:4])
print(f"anchor, mean copy budget over all {len(SEEDS) * T} steps: {budget_all:.3f} (D01: 0.261)")
print(f"anchor, position.2 mean bias at k=0..3: {anchor_pos} (evening 1: +0.39/+0.70/+0.39/+0.21)")
if f"{budget_all:.3f}" != "0.261" or anchor_pos != "+0.39/+0.70/+0.39/+0.21":
    print("FATAL: an anchor check failed")
    sys.exit(1)

# ---------- one record per query ----------
rows = []
for i, (ids, C) in enumerate(zip(poems, copies)):
    latest = 0
    for t in range(T):
        if ids[t] == TILDE:
            latest = t
        row, bias = C[t, :t + 1], P[t, :t + 1]
        off = torch.arange(t, -1, -1, dtype=row.dtype)       # offset of j = 0..t
        B = float(row.sum())
        content = row.log() - bias                           # content score + a per-query constant
        S = float(content.exp().sum())
        r = dict(i=i, t=t, depth=t - latest, B=B, B0=S / (S + 1 - B),
                 sd_table=float(bias.std(unbiased=False)),
                 sd_content=float(content.std(unbiased=False)))
        for name, d in (("obs", row / B), ("pos", bias.softmax(-1)), ("con", content.softmax(-1))):
            j = int(d.argmax())
            occ = [q for q in range(t + 1) if ids[q] == ids[j]]
            r[name] = dict(k=t - j, j=j, ch=ids[j], near=float(d[off <= NEAR].sum()),
                           mo=float((d * off).sum()), m=len(occ), recent=(j == occ[-1]))
        r["base"] = min(NEAR + 1, t + 1) / (t + 1)
        rows.append(r)
prim = [r for r in rows if r["t"] >= T0]
print(f"queries: {len(rows)} in all (t = 0..{T - 1}); primary set {len(prim)} (t = {T0}..{T - 1})")


def near_share(rs, name="obs"):
    return mean(r[name]["k"] <= NEAR for r in rs)


# ---------- the distribution ----------
def bucket_table(rs, title):
    hdr(title)
    total = sum(r["B"] for r in rs)
    print(f"{'offset k':>9s} {'argmax n':>9s} {'share':>7s} {'uniform':>8s} {'ratio':>6s} "
          f"{'mean mass':>10s} {'of all mass':>12s} {'mass per target':>16s}")
    for lab, lo, hi in BUCKETS:
        n = sum(lo <= r["obs"]["k"] <= hi for r in rs)
        uni = mean(sum(lo <= k <= hi for k in range(r["t"] + 1)) / (r["t"] + 1) for r in rs)
        mass, cells = 0.0, 0
        for r in rs:
            ks = range(lo, min(hi, r["t"]) + 1)
            cells += len(ks)
            if len(ks):
                t = r["t"]
                mass += float(copies[r["i"]][t, t - ks[-1]:t - ks[0] + 1].sum())
        print(f"{lab:>9s} {n:9d} {n / len(rs):7.3f} {uni:8.3f} {n / len(rs) / uni:6.2f} "
              f"{mass / len(rs):10.4f} {mass / total:12.3f} {mass / cells:16.5f}")
    ks = [r["obs"]["k"] for r in rs]
    print(f"mean copy budget {total / len(rs):.3f}; argmax offset: median {median(ks):g}, "
          f"mean {mean(ks):.1f}; probability-weighted mean offset {mean(r['obs']['mo'] for r in rs):.1f}"
          f" (uniform choice {mean(r['t'] / 2 for r in rs):.1f})")
    for cut in (2, 5, 10):
        got = sum(float(copies[r["i"]][r["t"], max(0, r["t"] - cut):r["t"] + 1].sum()) for r in rs)
        print(f"k <= {cut}: argmax share {mean(k <= cut for k in ks):.3f}, "
              f"share of all copy mass {got / total:.3f}")


bucket_table(prim, f"PRIMARY DISTRIBUTION (t = {T0}..{T - 1}, n = {len(prim)})")
bucket_table(rows, f"ALL QUERIES (t = 0..{T - 1}, n = {len(rows)}; reported, decides nothing)")

# ---------- profile against the table, k = 0..20 ----------
hdr("PROFILE BY SINGLE OFFSET, primary queries")
per_poem_c = torch.stack([torch.stack([C[rowsT, rowsT - k].mean() for k in range(KMAX + 1)])
                          for C in copies])
c = per_poem_c.mean(0)
hist = Counter(r["obs"]["k"] for r in prim)
print(f"{'k':>3s} {'table bias':>11s} {'bias t20-79':>12s} {'mean copy mass':>15s} {'argmax n':>9s} "
      f"{'argmax share':>13s}")
for k in range(KMAX + 1):
    print(f"{k:3d} {float(b[k]):+11.2f} {float(b_play[k]):+12.2f} {float(c[k]):15.4f} {hist[k]:9d} "
          f"{hist[k] / len(prim):13.3f}")
beyond = sum(n for k, n in hist.items() if k > KMAX)
print(f"argmax beyond k = {KMAX}: {beyond} ({beyond / len(prim):.3f})")
print(f"peak offset: table k = {int(b.argmax())}, copy mass k = {int(c.argmax())}, "
      f"argmax histogram k = {max(hist, key=hist.get)}")

# ---------- preregistered verdict ----------
hdr("VERDICT (rules from PREREG.md)")
near, base, rho = near_share(prim), mean(r["base"] for r in prim), spearman(b, c)
near_i = torch.tensor([near_share([r for r in prim if r["i"] == i]) for i in range(len(SEEDS))],
                      dtype=torch.float64)
g = torch.Generator().manual_seed(BOOT_SEED)
bs_near, bs_rho = [], []
for _ in range(BOOT):
    pick = torch.randint(0, len(SEEDS), (len(SEEDS),), generator=g)
    bs_near.append(float(near_i[pick].mean()))
    bs_rho.append(spearman(b, per_poem_c[pick].mean(0)))
(nl, nh), (rl, rh) = interval(bs_near), interval(bs_rho)
a_ok, b_ok = near >= 0.50, rho >= 0.70
print(f"(a) argmax share at k <= 2: {near:.3f}  [95% {nl:.3f}, {nh:.3f}]  need >= 0.50 -> {a_ok}")
print(f"    uniform-choice baseline {base:.3f}; ratio {near / base:.2f}")
print(f"(b) Spearman, table bias vs mean copy mass, k = 0..20: {rho:.3f}  [95% {rl:.3f}, {rh:.3f}]"
      f"  need >= 0.70 -> {b_ok}")
print(f"    robustness: with the bias of rows t = 20..79 only {spearman(b_play, c):.3f}; "
      f"Pearson on log mass {pearson(b, c.log()):.3f}")
print(f"    per-poem near share: min {float(near_i.min()):.3f}, median "
      f"{median(near_i.tolist()):.3f}, max {float(near_i.max()):.3f}; "
      f"poems at or above 0.50: {int((near_i >= 0.50).sum())} of {len(SEEDS)}")
if 1 / 1.25 <= near / base <= 1.25 and abs(rho) < 0.30:
    verdict = "NO STRUCTURE"
elif a_ok and b_ok:
    verdict = "SUPPORTED"
elif a_ok or b_ok:
    verdict = "PARTIALLY SUPPORTED"
else:
    verdict = "REFUTED"
print(f"verdict: {verdict}")

# ---------- S1: table vs content ----------
hdr("S1 — table vs content (exact split of the pointer scores), primary queries")
print(f"{'pointer':<22s} {'argmax k<=2':>12s} {'mass k<=2':>10s} {'median argmax k':>16s} "
      f"{'mean offset':>12s}")
print(f"{'uniform choice':<22s} {base:12.3f} {base:10.3f} {'-':>16s} "
      f"{mean(r['t'] / 2 for r in prim):12.1f}")
for name, lab in (("pos", "position table only"), ("con", "content only"), ("obs", "observed (both)")):
    print(f"{lab:<22s} {near_share(prim, name):12.3f} {mean(r[name]['near'] for r in prim):10.3f} "
          f"{median(r[name]['k'] for r in prim):16g} {mean(r[name]['mo'] for r in prim):12.1f}")
print("(mass k<=2 = mean over queries of the share of that query's own copy mass)")
gap = near - near_share(prim, "con")
print(f"observed minus content-only argmax share: {gap:+.3f} (reading rule: 0.05)")
same = mean(r["obs"]["j"] == r["con"]["j"] for r in prim)
print(f"removing the table leaves the top target unchanged on {same:.3f} of queries")
pos_hist = Counter(int(P[t, :t + 1].flip(0).argmax()) for t in range(T0, T))
print("table's own favourite offset over the 60 rows: "
      + ", ".join(f"k={k} x{n}" for k, n in sorted(pos_hist.items())))
L = torch.stack([torch.stack([C[rowsT, rowsT - k].log().mean() for k in range(KMAX + 1)])
                 for C in copies]).mean(0)
content_prof = L - b_play
Lc, Pc, Cc = L - L.mean(), b_play - b_play.mean(), content_prof - content_prof.mean()
share_table = float((Lc @ Pc) / (Lc @ Lc))
print(f"mean log-copy profile over k = 0..20: table part {share_table:.3f}, content part "
      f"{1 - share_table:.3f} of its variance")
print(f"range over k = 0..20 (nats): table {float(Pc.max() - Pc.min()):.2f}, content "
      f"{float(Cc.max() - Cc.min()):.2f}, total {float(Lc.max() - Lc.min()):.2f}")
print("content part by offset (nats, centred), k = 0..20: "
      + " ".join(f"{float(v):+.2f}" for v in Cc))
print("table part by offset (nats, centred), k = 0..20:   "
      + " ".join(f"{float(v):+.2f}" for v in Pc))
print(f"Spearman, table part vs content part: {spearman(b_play, content_prof):.3f}")
print(f"spread across targets within a query (sd, nats): table {mean(r['sd_table'] for r in prim):.2f}"
      f", content {mean(r['sd_content'] for r in prim):.2f}")
print(f"mean copy budget: observed {mean(r['B'] for r in prim):.3f}, with the table zeroed "
      f"{mean(r['B0'] for r in prim):.3f}")

# ---------- S2: drift ----------
hdr("S2 — drift as material accumulates, primary queries")
print(f"{'bucket':<14s} {'n':>5s} {'budget':>7s} {'argmax k<=2':>12s} {'uniform':>8s} {'ratio':>6s} "
      f"{'median k':>9s} {'mean offset':>12s} {'uniform':>8s}")


def drift_line(lab, rs):
    s, u = near_share(rs), mean(r["base"] for r in rs)
    print(f"{lab:<14s} {len(rs):5d} {mean(r['B'] for r in rs):7.3f} {s:12.3f} {u:8.3f} {s / u:6.2f} "
          f"{median(r['obs']['k'] for r in rs):9g} {mean(r['obs']['mo'] for r in rs):12.1f} "
          f"{mean(r['t'] / 2 for r in rs):8.1f}")
    return s


ts = [drift_line(f"t {lo}-{hi}", [r for r in prim if lo <= r["t"] <= hi])
      for lo, hi in ((20, 39), (40, 59), (60, 79))]
ds = [drift_line(f"depth {lab}", [r for r in prim if lo <= r["depth"] <= hi])
      for lab, lo, hi in (("0-1", 0, 1), ("2-5", 2, 5), ("6-15", 6, 15), ("16+", 16, T))]
for lab, d in (("t 20-39 -> t 60-79", ts[-1] - ts[0]), ("depth 2-5 -> depth 16+", ds[-1] - ds[1])):
    word = "no drift" if abs(d) < 0.10 else ("drifts near" if d > 0 else "drifts far")
    print(f"near-share change, {lab}: {d:+.3f} (rule: 0.10) -> {word}")

# ---------- S3: same-character recency ----------
hdr("S3 — which copy of a repeated character? primary queries whose argmax character recurs")
for name, lab in (("obs", "observed"), ("con", "content only")):
    rs = [r[name] for r in prim if r[name]["m"] >= 2]
    s, ch = mean(q["recent"] for q in rs), mean(1 / q["m"] for q in rs)
    print(f"{lab:<13s} n = {len(rs)}; mean copies in context {mean(q['m'] for q in rs):.1f}; "
          f"most recent one chosen {s:.3f}, chance {ch:.3f}, ratio {s / ch:.2f} (rule: 1.5)")

# ---------- S4: sink check and target characters ----------
hdr("S4 — sink check and what gets copied, primary queries")
at0, at_tilde = mean(r["obs"]["j"] == 0 for r in prim), mean(r["obs"]["ch"] == TILDE for r in prim)
print(f"argmax at j = 0 (opening '~'): {at0:.3f} (rule: 0.10); at any '~': {at_tilde:.3f}")
top = Counter(r["obs"]["ch"] for r in prim)
for cid, n in top.most_common(10):
    ctx = mean(poems[r["i"]][:r["t"] + 1].count(cid) / (r["t"] + 1) for r in prim)
    ks = [r["obs"]["k"] for r in prim if r["obs"]["ch"] == cid]
    print(f"  {show(m.vocab[cid])}  argmax n {n:4d}  share {n / len(prim):.3f}  share of context "
          f"{ctx:.3f}  ratio {n / len(prim) / ctx:.2f}  median k {median(ks):g}")

# ---------- S5: is the table a function of offset? ----------
hdr("S5 — how offset-like position.2 is (cells t = 20..79, j <= t)")
groups = {}
for t in range(T0, T):
    for j in range(t + 1):
        groups.setdefault(t - j, []).append(float(P[t, j]))
cells = [v for vs in groups.values() for v in vs]
gm = mean(cells)
ss_tot = sum((v - gm) ** 2 for v in cells)
ss_in = sum((v - mean(vs)) ** 2 for vs in groups.values() for v in vs)
print(f"cells {len(cells)}, offsets {len(groups)}; variance explained by offset alone: "
      f"{1 - ss_in / ss_tot:.3f} (rule: 0.50)")
print("bias sd across rows at fixed k = 0, 1, 2, 5, 10: "
      + ", ".join(f"{float(P[rowsT, rowsT - k].std(unbiased=False)):.2f}" for k in (0, 1, 2, 5, 10)))
far = [v for k, vs in groups.items() if k > NEAR for v in vs]
print(f"mean bias at k <= 2: {mean(v for k in range(3) for v in groups[k]):+.2f}; beyond k = 2: "
      f"{mean(far):+.2f}")

# ---------- examples ----------
hdr("EXAMPLES — the five largest single copies (one per poem)")
seen = set()
for r in sorted(prim, key=lambda r: -float(copies[r["i"]][r["t"], r["obs"]["j"]])):
    if r["i"] in seen:
        continue
    seen.add(r["i"])
    i, t = r["i"], r["t"]
    ctx = "".join(show(m.vocab[q]) for q in poems[i][t - 14:t + 1])
    print(f"  seed {SEEDS[i]:2d} t={t}: …{ctx} → copies {show(m.vocab[r['obs']['ch']])} from k = "
          f"{r['obs']['k']} (p {float(copies[i][t, r['obs']['j']]):.2f}); she wrote "
          f"{show(m.vocab[poems[i][t + 1]])}")
    if len(seen) == 5:
        break


# =====================================================================================
# EXPLORATORY — added after the preregistered results above had been seen (PREREG.md,
# Deviations). Nothing below feeds the verdict; the code above is unchanged.
# =====================================================================================
hdr("EXPLORATORY — added after seeing the results above, not preregistered")

# E1: the tables look like a formula
print("E1. Are the position tables a formula? Fit a - c * ln(1 + |k - k0|) over all 8,256 cells j <= t")
idx = torch.arange(128)
kk = idx[:, None] - idx[None, :]
low = kk >= 0
for name in ("position.0", "position.1", "position.2"):
    y, best = m.W[name][low], None
    for k0 in range(9):
        x = torch.log1p((kk[low].to(y.dtype) - k0).abs())
        slope = -float(((x - x.mean()) @ (y - y.mean())) / ((x - x.mean()) @ (x - x.mean())))
        icept = float(y.mean() + slope * x.mean())
        err = float((y - (icept - slope * x)).abs().max())
        if best is None or err < best[0]:
            best = (err, k0, icept, slope)
    err, k0, icept, slope = best
    wob = max(float(m.W[name].diagonal(-k).std(unbiased=False)) for k in range(128))
    print(f"  {name} = {abs(icept):.2f} - {slope:.2f} * ln(1 + |k - {k0}|), largest error {err:.1e} "
          f"(unrounded a = {icept:.6f}, c = {slope:.6f}); largest sd across rows {wob:.1e}")
total = sum(v.numel() for v in m.W.values())
fixed = sum(m.W[n].numel() for n in ("descriptors", "bias", "position.0", "position.1", "position.2"))
print(f"  numbers in the file {total:,}; the card counts 491,520 as trainable, leaving "
      f"{total - 491520:,}; descriptors + bias + three position tables = {fixed:,}")
print(f"  output bias identical at every position: "
      f"{bool((m.W['bias'] == m.W['bias'][:1]).all())} (shape {tuple(m.W['bias'].shape)})")

# E2: how fragile is (b), and where does the mismatch sit
print("\nE2. Criterion (b) up close")
print(f"  {abs(rho - 0.70):.3f} {'short of' if rho < 0.70 else 'above'} the 0.70 bar")
print(f"  table bias at k = 0 minus k = 2: {float(b[0] - b[2]):.1e} (a tie, given average ranks above)")
for up, lab in ((0, "k = 0 above k = 2"), (2, "k = 2 above k = 0")):
    nudged = b.clone()
    nudged[up] += 1e-9
    print(f"  tie broken with {lab}: Spearman {spearman(nudged, c):.3f}")
print(f"  Spearman over k = 2..20 only: {spearman(b[2:], c[2:]):.3f}")
print(f"  bootstrap resamples at or above 0.70: {mean(v >= 0.70 for v in bs_rho):.3f}")
print("  argmax share by offset bucket (primary queries):")
print(f"    {'':<20s}" + "".join(f"{lab:>7s}" for lab, _, _ in BUCKETS))
print(f"    {'uniform choice':<20s}" + "".join(
    f"{mean(sum(lo <= k <= hi for k in range(r['t'] + 1)) / (r['t'] + 1) for r in prim):7.3f}"
    for _, lo, hi in BUCKETS))
for name, lab in (("con", "content only"), ("obs", "observed (both)")):
    print(f"    {lab:<20s}" + "".join(
        f"{mean(lo <= r[name]['k'] <= hi for r in prim):7.3f}" for _, lo, hi in BUCKETS))

# E3: does content follow the character match built into the keys?
print("\nE3. Character match: a target j 'matches' when the character before it equals the current one")
rate = torch.tensor([mean(poems[r["i"]][r["t"] - k - 1] == poems[r["i"]][r["t"]]
                          for r in prim if r["t"] - k - 1 >= 0) for k in range(KMAX + 1)],
                    dtype=torch.float64)
print("  match rate by offset, k = 0..20: " + " ".join(f"{float(v):.3f}" for v in rate))
print(f"  match rate vs content part over k = 0..20: Spearman {spearman(rate, content_prof):.3f}, "
      f"Pearson {pearson(rate, content_prof):.3f}")
adv, hit, hit_con, chance, k_hit, k_miss = [], [], [], [], [], []
newest = {"obs": [], "con": [], "chance": []}
by_bucket = {lab: [] for lab, _, _ in BUCKETS}
for r in prim:
    ids, t = poems[r["i"]], r["t"]
    match = torch.tensor([j >= 1 and ids[j - 1] == ids[t] for j in range(t + 1)])
    r["match"] = bool(match[r["obs"]["j"]])
    r["any_match"] = bool(match.any())
    if not match.any():
        continue
    js = match.nonzero().flatten().tolist()
    if len(js) >= 2:
        newest["chance"].append(1 / len(js))
        for name in ("obs", "con"):
            if r[name]["j"] in js:
                newest[name].append(r[name]["j"] == js[-1])
    content = copies[r["i"]][t, :t + 1].log() - P[t, :t + 1]
    adv.append(float(content[match].mean() - content[~match].mean()))
    for j in js:
        lab = next(lab for lab, lo, hi in BUCKETS if lo <= t - j <= hi)
        by_bucket[lab].append(float(content[j] - content[~match].mean()))
    hit.append(bool(match[r["obs"]["j"]]))
    hit_con.append(bool(match[r["con"]["j"]]))
    chance.append(float(match.double().mean()))
    (k_hit if hit[-1] else k_miss).append(r["obs"]["k"])
print(f"  queries with at least one match: {len(hit)} of {len(prim)} ({len(hit) / len(prim):.3f})")
print(f"  on those, top target is a match: observed {mean(hit):.3f}, content only {mean(hit_con):.3f}, "
      f"chance {mean(chance):.3f}")
print(f"  matching targets score {mean(adv):+.2f} nats of content over the rest")
print("  the same advantage by offset of the match: " + ", ".join(
    f"k = {lab}: {mean(v):+.2f} (n = {len(v)})" for lab, v in by_bucket.items()))
span = float(b_play.max() - b_play.min())
print(f"  as factors on a target's weight: a match x{float(torch.tensor(mean(adv)).exp()):.0f}; the table "
      f"from k = {int(b_play.argmin())} to k = {int(b_play.argmax())} x{float(torch.tensor(span).exp()):.2f}")
print(f"  median offset when the top target is a match {median(k_hit):g} (n = {len(k_hit)}), "
      f"when it is not {median(k_miss):g} (n = {len(k_miss)})")
print(f"  with two or more matches and one of them on top, it is the newest: observed "
      f"{mean(newest['obs']):.3f} (n = {len(newest['obs'])}), content only {mean(newest['con']):.3f} "
      f"(n = {len(newest['con'])}), chance {mean(newest['chance']):.3f}")
print("  share of top targets that are matches, by offset: " + ", ".join(
    f"k = {k}: {mean(r['match'] for r in prim if r['obs']['k'] == k):.3f}" for k in range(6)))
print(f"  mean copy budget: with a match in context {mean(r['B'] for r in prim if r['any_match']):.3f}, "
      f"without {mean(r['B'] for r in prim if not r['any_match']):.3f}")
for k in range(4):
    chars = Counter(r["obs"]["ch"] for r in prim if r["obs"]["k"] == k)
    print(f"  top targets at k = {k}: "
          + "  ".join(f"{show(m.vocab[q])} x{n}" for q, n in chars.most_common(5)))

# E4: intervals for the two drift readings of S2
print("\nE4. Poem-level bootstrap for the S2 near-share changes")


def tally(test):
    out = []
    for i in range(len(SEEDS)):
        rs = [r for r in prim if r["i"] == i and test(r)]
        out.append((sum(r["obs"]["k"] <= NEAR for r in rs), len(rs)))
    return torch.tensor(out, dtype=torch.float64)


for lab, early, late in (
        ("t 20-39 -> t 60-79", lambda r: r["t"] <= 39, lambda r: r["t"] >= 60),
        ("depth 2-5 -> depth 16+", lambda r: 2 <= r["depth"] <= 5, lambda r: r["depth"] >= 16)):
    A, Z = tally(early), tally(late)
    g = torch.Generator().manual_seed(BOOT_SEED)
    diffs = []
    for _ in range(BOOT):
        pick = torch.randint(0, len(SEEDS), (len(SEEDS),), generator=g)
        a, z = A[pick].sum(0), Z[pick].sum(0)
        if a[1] > 0 and z[1] > 0:
            diffs.append(float(z[0] / z[1] - a[0] / a[1]))
    lo, hi = interval(diffs)
    a, z = A.sum(0), Z.sum(0)
    print(f"  {lab}: {float(z[0] / z[1] - a[0] / a[1]):+.3f}  [95% {lo:+.3f}, {hi:+.3f}]")
