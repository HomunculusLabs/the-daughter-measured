"""D04 — singing is calling: robustness of 唱 = 喚 (run 20261224-wave1-D04).

Preregistered in PREREG.md beside this file. Every number the brief quotes is
printed here.
"""
import os
import sys
from math import comb

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, LANE)
from tools.common import load  # noqa: E402

import torch  # noqa: E402

TOP, NEED = 6, 3
PROBE, CALL = "唱", "喚叫喊呼"
RIVALS = [
    ("mouth radical, not calling", "嗎呀呢啊吧吹啦哪嘛吻"),
    ("speaking, not calling", "說問答告訴"),
    ("plain verbs", "看走寫做學穿買睡飛搬"),
    ("music", "歌曲琴弦"),
]
PRIOR = {"唱": [("喚", 0.64), ("叫", 0.60), ("喊", 0.58), ("做", 0.56), ("學", 0.55), ("呼", 0.54)],
         "愛": [("疼", 0.64), ("思", 0.48), ("夢", 0.42)]}

m = load()
V, N = m.vocab, len(m.vocab)
POOL = list(range(2, N))  # ids 0 (~) and 1 (＊) excluded everywhere
D = m.W["descriptors"]
q = m.id[PROBE]
call = [m.id[c] for c in CALL]
for _, chars in RIVALS:
    assert all(c in m.id for c in chars)


def fmt(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def hdr(s):
    print("\n" + "=" * 72 + f"\n{s}\n" + "=" * 72)


def cosine(X):
    Y = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return Y @ Y.T


class Space:
    """Cosine table plus 1-based neighbour ranks (self and ids 0, 1 pushed last)."""

    def __init__(self, name, X):
        self.name, self.X, self.sim = name, X, cosine(X)
        s = self.sim.clone()
        s[:, :2] = -torch.inf
        s.fill_diagonal_(-torch.inf)
        self.order = s.argsort(dim=1, descending=True)
        self.rank = torch.empty_like(self.order)
        self.rank.scatter_(1, self.order, torch.arange(1, N + 1).repeat(N, 1))

    def top(self, i, n=TOP):
        return self.order[i, :n].tolist()

    def show(self, i, n=TOP):
        return " · ".join(f"{fmt(j)} {self.sim[i, j]:.2f}" for j in self.top(i, n))

    def hits(self, i, chars):
        return sum(int(self.rank[i, j]) <= TOP for j in chars)


E = Space("embed", m.embed)
U = Space("unembed", m.unembed)
P = Space("descriptors", D.T)
SPACES = [E, U, P]

hdr("0. SETUP AND ANCHOR CHECK")
print(f"vocabulary {N}, width {m.embed.shape[1]}, descriptor matrix {tuple(D.shape)}")
print(f"candidates per probe: {len(POOL) - 1} (ids 2..{N - 1} minus the probe itself)")
print("mean cosine over all pairs of different characters (how high 'unrelated' sits):")
idx = torch.tensor(POOL)
for S in SPACES:
    sub = S.sim[idx][:, idx]
    off = sub[~torch.eye(len(POOL), dtype=torch.bool)]
    print(f"  {S.name:<12s} mean {off.mean():.3f}  sd {off.std():.3f}  "
          f"99th percentile {off.quantile(0.99):.2f}")
norms = D.norm(dim=0)[idx]
print(f"descriptor columns: norm min {norms.min():.3f}, max {norms.max():.3f}; "
      f"share of exact zeros {float((D[:, idx] == 0).double().mean()):.3f}")
ok = sum(f"{E.sim[m.id[a], m.id[b]]:.2f}" == f"{v:.2f}" for a, l in PRIOR.items() for b, v in l)
total = sum(len(l) for l in PRIOR.values())
same_order = "".join(V[j] for j in E.top(q)) == "".join(b for b, _ in PRIOR[PROBE])
print(f"anchor check: {ok} of {total} prior cosines reproduce at 2 decimals; "
      f"唱 embed top-6 in the same order: {same_order}")
if ok != total or not same_order:
    print("FATAL: anchor check failed — verdict BLOCKED")
    sys.exit(1)

hdr("1. PRIMARY — 唱's top-6 neighbours, raw cosine")
k = {}
for S in SPACES:
    k[S.name] = S.hits(q, call)
    nxt = S.order[q, TOP].item()
    print(f"{S.name:<12s} {S.show(q)}   (7th: {fmt(nxt)} {S.sim[q, nxt]:.2f})")
    where = ", ".join(f"{fmt(j)} rank {int(S.rank[q, j])} ({S.sim[q, j]:.2f})" for j in call)
    print(f"{'':<12s} call-cluster in top-6: {k[S.name]} of {len(call)}   [{where}]")
passed = [n for n, v in k.items() if v >= NEED]
others = sum(n in passed for n in ("unembed", "descriptors"))
verdict = ("BLOCKED" if "embed" not in passed else
           {2: "SUPPORTED", 1: "PARTIALLY SUPPORTED", 0: "REFUTED"}[others])
print(f"rule: at least {NEED} of {len(call)} in the top-6; passed in: {', '.join(passed) or 'none'}")
print(f"VERDICT: {verdict}")

hdr("S1. WHERE THE CLOSENESS LIVES — own vector vs projected descriptor")
parts = {}
for S, side in ((E, "input"), (U, "output")):
    own = m.W[f"{side}.word"].T
    proj = (m.W[f"{side}.meaning"] @ D).T
    assert torch.allclose(own + proj, S.X)
    parts[S.name] = (own, proj)
    nn = S.X.norm(dim=1)
    print(f"{S.name}: size of 唱's own part {own[q].norm():.2f}, "
          f"descriptor part {proj[q].norm():.2f}, sum {nn[q]:.2f}")
    tot = torch.zeros(4, dtype=torch.float64)
    for j in call:
        z = nn[q] * nn[j]
        oo, dd = own[q] @ own[j] / z, proj[q] @ proj[j] / z
        cr = (own[q] @ proj[j] + proj[q] @ own[j]) / z
        tot += torch.stack([oo, dd, cr, S.sim[q, j]])
        assert abs(float(oo + dd + cr - S.sim[q, j])) < 1e-9
        print(f"  唱-{fmt(j)}  cosine {S.sim[q, j]:.2f} = own·own {oo:+.3f}  "
              f"descriptor·descriptor {dd:+.3f}  cross {cr:+.3f}")
    if float(tot[3]) / len(call) >= 0.10:
        so, sd, sc = (float(tot[i] / tot[3]) for i in range(3))
        big = [n for n, v in (("own·own", so), ("descriptor·descriptor", sd)) if v >= 0.5]
        print(f"  shares: own·own {so:.0%}, descriptor·descriptor {sd:.0%}, cross {sc:.0%}"
              f"  → reading: {big[0] if len(big) == 1 else 'mixed'}")
    else:
        print("  mean cosine below 0.10: shares not reported")
    for lab, X in (("own part alone", own), ("descriptor part alone", proj)):
        T = Space(lab, X)
        print(f"  {lab:<22s} {T.show(q)}   call-cluster: {T.hits(q, call)} of {len(call)}")

hdr("S2. HOW SPECIAL SURVIVAL IS — same rule for the other characters")
rest = [c for c in POOL if c != q]
hit_u, hit_p = {}, {}
for c in POOL:
    A = [E.order[c, r - 1].item() for r in (1, 2, 3, 6)]
    hit_u[c], hit_p[c] = U.hits(c, A), P.hits(c, A)
pu = [c for c in rest if hit_u[c] >= NEED]
pp = [c for c in rest if hit_p[c] >= NEED]
both = [c for c in pu if hit_p[c] >= NEED]
n = len(rest)
print(f"characters tested: {n}; embed neighbours at ranks 1, 2, 3 and 6, at least {NEED} of 4 kept")
print(f"  kept in unembed:     {len(pu)} of {n} = {len(pu) / n:.1%}")
print(f"  kept in descriptors: {len(pp)} of {n} = {len(pp) / n:.1%}")
print(f"  kept in both:        {len(both)} of {n} = {len(both) / n:.1%}"
      + (f"   [{' '.join(fmt(c) for c in both)}]" if len(both) <= 60 else ""))
print(f"  唱 itself: {hit_u[q]} of 4 in unembed, {hit_p[q]} of 4 in descriptors")
rate = len(both) / n
print("  reading: survival in both is "
      + ("unusual (<= 10%)" if rate <= 0.10 else "ordinary (> 50%)" if rate > 0.50 else
         "in between (10% to 50%)"))
c_all = comb(n, TOP)
p0 = sum(comb(4, i) * comb(n - 4, TOP - i) for i in range(NEED, 5)) / c_all
print(f"  for scale, chance of 3+ of 4 in a random top-6 of {n}: {p0:.1e}")

hdr("S3. RIVAL EXPLANATIONS — is it calling, or just shape / speech / verbs / music?")
for S in SPACES:
    cm = float(S.sim[q, call].mean())
    print(f"{S.name}: calling ({CALL}) mean cosine {cm:.2f}")
    for lab, chars in RIVALS:
        ids = [m.id[c] for c in chars]
        won = sum(bool(S.sim[q, a] > S.sim[q, b]) for a in call for b in ids)
        pairs = len(call) * len(ids)
        best = min(ids, key=lambda j: int(S.rank[q, j]))
        print(f"  vs {lab:<27s} mean {float(S.sim[q, ids].mean()):.2f}; closest {fmt(best)} "
              f"rank {int(S.rank[q, best])}; calling wins {won} of {pairs} pairs = "
              f"{won / pairs:.0%} → {'ruled out' if won / pairs >= 0.90 else 'NOT ruled out'}")

hdr("S4. BOTH WAYS ROUND, AND HUBS")
for S in SPACES:
    deg = {j: int((S.rank[idx][:, j] <= TOP).sum()) - int(S.rank[j, j] <= TOP) for j in call + [q]}
    print(f"{S.name}:")
    print("  唱's rank in their lists: "
          + ", ".join(f"{fmt(j)} {int(S.rank[j, q])}" for j in call))
    print("  characters listing them in a top-6 (6 on average): "
          + ", ".join(f"{fmt(j)} {deg[j]}{' HUB' if deg[j] > 18 else ''}" for j in call + [q]))

hdr("S5. CONTROLS — 愛 and 月")
for ch in "愛月":
    i = m.id[ch]
    for S in SPACES:
        print(f"{ch} {S.name:<12s} {S.show(i)}")
print("embed top-6 neighbours that reappear in the top-6 of the other spaces:")
kept = {c: (U.hits(c, E.top(c)), P.hits(c, E.top(c))) for c in POOL}
for ch in "唱愛月":
    a, b = kept[m.id[ch]]
    print(f"  {ch}: {a} of 6 in unembed, {b} of 6 in descriptors")
print(f"  average over all {len(POOL)} characters: "
      f"{sum(a for a, _ in kept.values()) / len(POOL):.2f} in unembed, "
      f"{sum(b for _, b in kept.values()) / len(POOL):.2f} in descriptors")

hdr("S6. CENTERED COSINE — subtract each space's mean vector first")
for S in SPACES:
    C = Space(S.name, S.X - S.X[idx].mean(0, keepdim=True))
    kc = C.hits(q, call)
    flag = "FRAGILE" if k[S.name] >= NEED and kc < NEED else "same side of the rule" \
        if (kc >= NEED) == (k[S.name] >= NEED) else "passes only when centered"
    print(f"{S.name:<12s} {C.show(q)}   call-cluster: {kc} of {len(call)} "
          f"(raw {k[S.name]}) → {flag}")

hdr("X. EXPLORATORY (added after the first run, see PREREG deviations)")


def split(S, c, js):
    """Summed cosine of c with js, and its own·own / descriptor·descriptor / cross parts."""
    own, proj = parts[S.name]
    oo = dd = cs = 0.0
    for j in js:
        z = S.X[c].norm() * S.X[j].norm()
        oo += float(own[c] @ own[j] / z)
        dd += float(proj[c] @ proj[j] / z)
        cs += float(S.sim[c, j])
    return cs, oo, dd, cs - oo - dd


print("X1. S1's descriptor share for the other characters (embed neighbours at ranks 1, 2, 3, 6)")
for S in (E, U):
    sh = []
    for c in rest:
        cs, oo, dd, cr = split(S, c, [E.order[c, r - 1].item() for r in (1, 2, 3, 6)])
        if cs / 4 >= 0.10:
            sh.append(dd / cs)
    cs, oo, dd, cr = split(S, q, call)
    mine = dd / cs
    t = torch.tensor(sh, dtype=torch.float64)
    half = int((t >= 0.5).sum())
    above = int((t >= mine).sum())
    print(f"  {S.name}: {len(sh)} of {n} characters eligible; median share {t.median():.0%}; "
          f"share >= 50% in {half} of {len(sh)} = {half / len(sh):.0%}; "
          f"唱 {mine:.0%}, matched or beaten by {above} of {len(sh)} = {above / len(sh):.0%}")
    print("    reading: descriptor-driven closeness is "
          + ("the general rule for her vocabulary" if half / len(sh) > 0.50
             else "not the general rule"))

print("X2. The same split for each control's closest embed neighbour")
for ch in "愛月":
    i = m.id[ch]
    j = E.top(i)[0]
    for S in (E, U):
        cs, oo, dd, cr = split(S, i, [j])
        print(f"  {ch}-{fmt(j)} {S.name:<8s} cosine {cs:.2f} = own·own {oo:+.3f}  "
              f"descriptor·descriptor {dd:+.3f}  cross {cr:+.3f}  (descriptor share {dd / cs:.0%})")
    print(f"  {ch}-{fmt(j)} raw descriptors: cosine {P.sim[i, j]:.2f}, rank {int(P.rank[i, j])} of {n}")

print("\nEND OF OUTPUT")
