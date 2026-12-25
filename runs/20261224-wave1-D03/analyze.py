"""D03 — pronoun geometry (run 20261224-wave1-D03).

Preregistered in PREREG.md next to this file. Every number the brief quotes is
printed here.
"""
import hashlib
import itertools
import os
import resource
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True  # leave no files outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

T0 = time.time()
SEED = 20261224
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"

m = load()
V, ID = m.vocab, m.id

# ---------- definitions, exactly as preregistered ----------
CORE8 = "妳你她我他汝吾們"
ALL9 = CORE8 + "君"
CLASSICAL = "何亦未之與此若猶而兮於者"
MODERN_P = "那呢啊就沒吧個很啦哪怎嘛"
SPECIAL = "~＊。，？！\n "
SP = [CORE8.index(c) for c in "我吾"]        # speaker rows inside CORE8
AD = [CORE8.index(c) for c in "你妳汝"]      # addressee rows
TH = [CORE8.index(c) for c in "她他"]        # third person rows
ARCH = [CORE8.index(c) for c in "吾汝"]
MOD = [CORE8.index(c) for c in "我你妳"]
FIVE = "我吾你妳汝"
CORE_IDS = [ID[c] for c in CORE8]
NEUTRAL = [i for i, c in enumerate(V) if c not in ALL9 and c not in SPECIAL]
POOL = [i for i in NEUTRAL if 135 <= i <= 265 and V[i] not in CLASSICAL + MODERN_P]
PCT = 0.95


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def cos(a, b):
    return (unit(a) * unit(b)).sum(-1)


def show(ch):
    return {"\n": "⏎", " ": "␣"}.get(ch, ch)


def pct_below(null, x):
    """Percent of the null strictly below x."""
    return 100.0 * float((null < x).double().mean())


def hdr(s):
    print("\n" + "=" * 72 + f"\n{s}\n" + "=" * 72)


# ---------- shared routines (same code for the pronouns and for every null) ----------
def pca_scores(X):
    """X [..., 8, 128] -> scores [..., 8, 7] on PC1..PC7, variance shares [..., 7]."""
    C = X - X.mean(-2, keepdim=True)
    lam, U = torch.linalg.eigh(C @ C.transpose(-1, -2))
    lam, U = lam.flip(-1)[..., :7].clamp_min(0), U.flip(-1)[..., :7]
    return U * lam.sqrt().unsqueeze(-2), lam / lam.sum(-1, keepdim=True)


def margin(S, a, b):
    """Gap between groups a and b over the range of all rows, per PC; 0 if they overlap."""
    A, B = S[..., a, :], S[..., b, :]
    gap = torch.maximum(A.amin(-2) - B.amax(-2), B.amin(-2) - A.amax(-2))
    return (gap / (S.amax(-2) - S.amin(-2))).clamp_min(0)


def standins(n=10000, radius=20):
    """Each pronoun -> a random NEUTRAL character within +-radius ranks, no repeats."""
    g = torch.Generator().manual_seed(SEED)
    cols = []
    for c in CORE8:
        cand = torch.tensor([i for i in NEUTRAL if abs(i - ID[c]) <= radius])
        cols.append(cand[torch.randint(len(cand), (6 * n,), generator=g)])
    D = torch.stack(cols, 1)
    s = D.sort(1).values
    D = D[(s[:, 1:] != s[:, :-1]).all(1)][:n]
    assert len(D) == n, "not enough repeat-free stand-in draws"
    return D


DRAWS = standins()


def test1(E):
    S, share = pca_scores(E[CORE_IDS])
    Sn, _ = pca_scores(E[DRAWS])
    mo, mn = margin(S, SP, AD), margin(Sn, SP, AD)
    q95 = torch.quantile(mn, PCT, dim=0)
    return dict(S=S, share=share, margin=mo, null=mn, q95=q95,
                ok=bool(mo[0] >= 0.10 and mo[0] > q95[0]))


def pair_null(E, axis, xs, ys):
    """cos(axis, x - y) over all ordered pairs with x != y."""
    X, Y = E[xs], E[ys]
    D = X[:, None] - Y[None]
    keep = torch.tensor(xs)[:, None] != torch.tensor(ys)[None]
    return cos(axis, D[keep])


def test2(E):
    axis = E[ID["我"]] - (E[ID["你"]] + E[ID["妳"]]) / 2
    c = float(cos(axis, E[ID["吾"]] - E[ID["汝"]]))
    null = pair_null(E, axis, POOL, POOL)
    q95 = float(torch.quantile(null, PCT))
    return dict(c=c, null=null, q95=q95, pct=pct_below(null, c), ok=c > q95)


def cuts(E):
    """All ten 2|3 cuts of the five speaker/addressee words, by between-group share."""
    X = E[[ID[c] for c in FIVE]]
    tss = float((X - X.mean(0)).pow(2).sum())
    out = []
    for pair in itertools.combinations(range(5), 2):
        rest = [i for i in range(5) if i not in pair]
        d = X[list(pair)].mean(0) - X[rest].mean(0)
        out.append((1.2 * float(d @ d) / tss,
                    "".join(FIVE[i] for i in pair), "".join(FIVE[i] for i in rest)))
    return sorted(out, reverse=True)


def particle_axis(E):
    return unit(E[[ID[c] for c in CLASSICAL]].mean(0) - E[[ID[c] for c in MODERN_P]].mean(0))


def test3(E):
    table = cuts(E)
    a_ok = set(table[0][1]) == set("吾汝")
    proj = E @ particle_axis(E)
    obs = float((proj[ID["吾"]] + proj[ID["汝"]]) / 2)
    P = proj[POOL]
    i, j = torch.triu_indices(len(POOL), len(POOL), offset=1)
    null = (P[i] + P[j]) / 2
    q95 = float(torch.quantile(null, PCT))
    return dict(table=table, a_ok=a_ok, proj=proj, obs=obs, null=null, q95=q95,
                pct=pct_below(null, obs), b_ok=obs > q95, ok=a_ok and obs > q95)


def verdict(t1, t2, t3):
    if t1 and t2:
        return "SUPPORTED"
    if t1 or t2:
        return "PARTIALLY SUPPORTED"
    return "REFUTED" if t3 else "NO STRUCTURE"


# ---------- sanity gates ----------
print("D03 — pronoun geometry (run 20261224-wave1-D03)")
with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()
if sha != SHA:
    print("BLOCKED: weights sha256 mismatch")
    sys.exit(1)
print(f"gate: weights sha256 {sha[:12]}... OK")

E = m.embed
ANCHORS = [("妳", "你", 0.83), ("我", "她", 0.64), ("我", "他", 0.61), ("我", "你", 0.60)]
for a, b, want in ANCHORS:
    got = float(cos(E[ID[a]], E[ID[b]]))
    if round(got, 2) != want:
        print(f"BLOCKED: evening-1 anchor {a}-{b} is {got:.4f}, expected {want:.2f}")
        sys.exit(1)
print("gate: evening-1 cosines reproduce: " + "  ".join(f"{a}-{b} {w:.2f}" for a, b, w in ANCHORS))

X8 = E[CORE_IDS]
C8 = X8 - X8.mean(0)
U, s, Vh = torch.linalg.svd(C8, full_matrices=False)
S_svd = (U * s)[:, :7]
S_eig, share = pca_scores(X8)
err = float((S_svd.abs() - S_eig.abs()).abs().max())
if err > 1e-8:
    print(f"BLOCKED: SVD and batched routine disagree by {err:.2e}")
    sys.exit(1)
print("gate: SVD and the batched null routine give the same scores: OK")
print(f"sets: NEUTRAL {len(NEUTRAL)} characters, POOL {len(POOL)} characters, "
      f"stand-in draws {len(DRAWS)}")

# ---------- S1 cosine table ----------
hdr("S1 — cosine table (raw m.embed rows)")
E9 = E[[ID[c] for c in ALL9]]
C = unit(E9) @ unit(E9).T
print("      " + "     ".join(ALL9))
for i, c in enumerate(ALL9):
    print(f"{c}  " + " ".join(f"{float(v):6.2f}" for v in C[i]))
Nn = unit(E[NEUTRAL])
i, j = torch.triu_indices(len(NEUTRAL), len(NEUTRAL), offset=1)
base = (Nn @ Nn.T)[i, j]
print(f"arbitrary NEUTRAL pairs: mean {base.mean():.2f}, 95th percentile "
      f"{torch.quantile(base, 0.95):.2f}, 99th percentile {torch.quantile(base, 0.99):.2f}")
i, j = torch.triu_indices(8, 8, offset=1)
core_pairs = C[:8, :8][i, j]
print(f"the 28 CORE8 pairs: mean {core_pairs.mean():.2f}, min {core_pairs.min():.2f}, "
      f"max {core_pairs.max():.2f}")
print("row norms: " + "  ".join(f"{c} {float(E[ID[c]].norm()):.2f}" for c in ALL9))
sim = unit(E) @ unit(E).T
print("nearest neighbours (all characters except ~ and ＊):")
for c in ALL9:
    order = [k for k in torch.argsort(sim[ID[c]], descending=True).tolist()
             if k not in (0, 1, ID[c])][:6]
    print(f"  {c} -> " + "  ".join(f"{show(V[k])} {float(sim[ID[c], k]):.2f}" for k in order))

# ---------- T1 + S2 ----------
r1 = test1(E)
S = r1["S"] * torch.where(r1["S"][CORE8.index("我")] < 0, -1.0, 1.0)  # orient: 我 positive
hdr("S2 — centered SVD of the 8 rows (sign fixed so that 我 is positive on every PC)")
print("singular values: " + "  ".join(f"{float(x):.2f}" for x in s[:7]))
print("variance share:  " + "  ".join(f"PC{k + 1} {100 * float(share[k]):.1f}%" for k in range(7)))
print("coordinates:")
print("        " + "".join(f"{'PC' + str(k + 1):>8s}" for k in range(7)))
for r, c in enumerate(CORE8):
    print(f"  {c}    " + "".join(f"{float(v):8.2f}" for v in S[r]))
Vk = Vh[:7] * torch.where(U[CORE8.index("我"), :7] < 0, -1.0, 1.0)[:, None]
jun = (E[ID["君"]] - X8.mean(0)) @ Vk.T
print("  君*   " + "".join(f"{float(v):8.2f}" for v in jun) + "   (* projected, not fitted)")
print("margins per PC (gap between groups / range of the 8 scores; 0 = overlap):")
print("                        " + "".join(f"{'PC' + str(k + 1):>7s}" for k in range(7)))
print("  speaker|addressee     " + "".join(f"{float(v):7.3f}" for v in r1["margin"]))
print("  stand-ins, 95th pct   " + "".join(f"{float(v):7.3f}" for v in r1["q95"]))
print("  third|other pronouns  " + "".join(f"{float(v):7.3f}" for v in margin(S, TH, SP + AD)))
print("  archaic|modern        " + "".join(f"{float(v):7.3f}" for v in margin(S, ARCH, MOD)))
null = r1["null"]
print(f"stand-in sets with PC1 margin >= 0.10: {100 * float((null[:, 0] >= 0.10).double().mean()):.1f}%")
best, bestn = r1["margin"].max(0), null.max(1).values
print(f"best speaker|addressee margin over 7 PCs: {float(best.values):.3f} on PC{int(best.indices) + 1}; "
      f"the same maximum in stand-in sets: median {float(bestn.median()):.3f}, "
      f"95th percentile {float(torch.quantile(bestn, 0.95)):.3f}; "
      f"observed is above {pct_below(bestn, best.values):.1f}% of them")

# ---------- T2 ----------
r2 = test2(E)
hdr("T2 — does the modern speaker->addressee direction predict the archaic pair?")
print(f"cos(我 - mean(你,妳), 吾 - 汝) = {r2['c']:.3f}")
print(f"matched pairs ({len(r2['null'])} ordered pairs from POOL): mean {float(r2['null'].mean()):.3f}, "
      f"sd {float(r2['null'].std()):.3f}, 95th percentile {r2['q95']:.3f}")
print(f"observed is above {r2['pct']:.1f}% of matched pairs")

# ---------- T3 + S3 ----------
r3 = test3(E)
hdr("T3 / S3 — role against register")
print("the ten ways to cut 我吾你妳汝 into 2|3, by between-group share of variance:")
for rank, (eta, a, b) in enumerate(r3["table"], 1):
    tag = {"我吾": "  <- role (speaker|addressee)", "吾汝": "  <- register (archaic|modern)"}.get(a, "")
    print(f"  {rank:2d}. {a}|{b}  {eta:.3f}{tag}")
print("  (five unrelated vectors would give 0.250 for every cut)")
print(f"particle axis: 吾,汝 mean projection {r3['obs']:.3f}; matched pairs ({len(r3['null'])}): "
      f"mean {float(r3['null'].mean()):.3f}, 95th percentile {r3['q95']:.3f}; "
      f"observed is above {r3['pct']:.1f}% of matched pairs")
print("particle axis, each pronoun against NEUTRAL characters within +-60 ranks "
      "(100 = most classical):")
for c in ALL9:
    near = [i for i in NEUTRAL if abs(i - ID[c]) <= 60]
    print(f"  {c}  projection {float(r3['proj'][ID[c]]):7.3f}   percentile "
          f"{pct_below(r3['proj'][near], r3['proj'][ID[c]]):5.1f}")
C5 = unit(E[[ID[c] for c in FIVE]])
C5 = C5 @ C5.T


def own_side(groups):
    """For each of the five: mean cosine to its own group vs to the other group."""
    rows = []
    for k, c in enumerate(FIVE):
        own = next(g for g in groups if c in g)
        a = [FIVE.index(x) for x in own if x != c]
        b = [FIVE.index(x) for x in FIVE if x not in own]
        rows.append((c, float(C5[k, a].mean()), float(C5[k, b].mean())))
    return rows


for name, groups in [("role", ("我吾", "你妳汝")), ("register", ("吾汝", "我你妳"))]:
    rows = own_side(groups)
    n_own = sum(a > b for _, a, b in rows)
    print(f"own side, {name}: {n_own}/5 closer to their own group:  "
          + "  ".join(f"{c} {a:.2f} vs {b:.2f}" for c, a, b in rows))

# ---------- S4 role axis positions ----------
hdr("S4 — positions on the role axis (addressee centroid 0, speaker centroid 1)")
mu_s = E[[ID[c] for c in "我吾"]].mean(0)
mu_a = E[[ID[c] for c in "你妳汝"]].mean(0)
d = mu_s - mu_a
pos = (E - mu_a) @ d / (d @ d)
print("  labelled (in-sample): " + "  ".join(f"{c} {float(pos[ID[c]]):.2f}" for c in FIVE))
print("  unlabelled:           " + "  ".join(f"{c} {float(pos[ID[c]]):.2f}" for c in "她他們君"))
pn = pos[NEUTRAL]
print(f"  NEUTRAL characters:   mean {float(pn.mean()):.2f}, sd {float(pn.std()):.2f}")

# ---------- S5 們 ----------
hdr("S5 — mean cosine to the other seven")
means = [(float((C[k, :8].sum() - 1) / 7), c) for k, c in enumerate(CORE8)]
for v, c in sorted(means, reverse=True):
    print(f"  {c}  {v:.3f}")

# ---------- S6 frequency ----------
hdr("S6 — frequency")
poems = [poem(m, sd) for sd in range(40)]
text = "".join(poems)
cnt = Counter(text)
print(f"40 poems (seeds 0..39): {len(text)} characters; 愛你 {text.count('愛你') / 40:.1f} per poem "
      f"(evening-1 anchor: 1.6)")


def ranks(x):
    """Average ranks, ties shared."""
    x = torch.as_tensor(x, dtype=torch.float64)
    return (x[:, None] > x[None]).double().sum(1) + ((x[:, None] == x[None]).double().sum(1) + 1) / 2


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


chars = [i for i, c in enumerate(V) if c not in SPECIAL]
rho = corr(ranks([float(i) for i in chars]), ranks([float(cnt[V[i]]) for i in chars]))
print(f"Spearman(vocabulary rank, her own character counts) over {len(chars)} characters: {rho:.2f}")
print("her counts: " + "  ".join(f"{c} {cnt[c]}" for c in ALL9))
lr = torch.tensor([float(ID[c]) for c in CORE8], dtype=torch.float64).log()
print("correlation of PC scores with log vocabulary rank (n=8): "
      + "  ".join(f"PC{k + 1} {corr(S[:, k], lr):.2f}" for k in range(7)))

# ---------- S7 robustness ----------
hdr("S7 — the same three tests on other versions of the vectors")
W = m.W
common = [i for i in NEUTRAL if 2 <= i <= 129]
rare = [i for i in NEUTRAL if 256 <= i <= 383]
f_dir = unit(E[common].mean(0) - E[rare].mean(0))
VARIANTS = [
    ("raw m.embed (primary)", E),
    ("unit-length rows", unit(E)),
    ("input.word part only", W["input.word"].T),
    ("descriptor part only", (W["input.meaning"] @ W["descriptors"]).T),
    ("m.unembed", m.unembed),
    ("frequency direction out", E - (E @ f_dir)[:, None] * f_dir),
]
for name, M in VARIANTS:
    a, b, c3 = test1(M), test2(M), test3(M)
    top = c3["table"][0]
    print(f"{name}")
    print(f"    T1 PC1 margin {float(a['margin'][0]):.3f} (95th pct {float(a['q95'][0]):.3f}) "
          f"{'pass' if a['ok'] else 'fail'} | T2 cos {b['c']:.3f} (95th pct {b['q95']:.3f}, "
          f"above {b['pct']:.1f}%) {'pass' if b['ok'] else 'fail'}")
    print(f"    T3 top cut {top[1]}|{top[2]} {top[0]:.3f}, particle axis above {c3['pct']:.1f}% "
          f"{'pass' if c3['ok'] else 'fail'} | rules give: {verdict(a['ok'], b['ok'], c3['ok'])}")

# ---------- S8 gender ----------
hdr("S8 — gender side-check")
g_axis = E[ID["妳"]] - E[ID["你"]]
g = float(cos(g_axis, E[ID["她"]] - E[ID["他"]]))
xs = [i for i in NEUTRAL if abs(i - ID["她"]) <= 20]
ys = [i for i in NEUTRAL if abs(i - ID["他"]) <= 20]
gn = pair_null(E, g_axis, xs, ys)
print(f"cos(妳 - 你, 她 - 他) = {g:.3f}; matched pairs ({len(gn)}): mean {float(gn.mean()):.3f}, "
      f"sd {float(gn.std()):.3f}, 95th percentile {float(torch.quantile(gn, 0.95)):.3f}; "
      f"observed is above {pct_below(gn, g):.1f}% of matched pairs")

# ---------- verdict ----------
hdr("prediction check (rules from PREREG.md)")
print(f"T1 leading axis: PC1 margin {float(r1['margin'][0]):.3f}, needs >= 0.10 and > "
      f"{float(r1['q95'][0]):.3f} -> {'PASS' if r1['ok'] else 'FAIL'}")
print(f"T2 transfer: cos {r2['c']:.3f}, needs > {r2['q95']:.3f} -> {'PASS' if r2['ok'] else 'FAIL'}")
print(f"T3 register: (a) top cut {r3['table'][0][1]}|{r3['table'][0][2]} -> "
      f"{'PASS' if r3['a_ok'] else 'FAIL'}; (b) projection {r3['obs']:.3f}, needs > {r3['q95']:.3f} -> "
      f"{'PASS' if r3['b_ok'] else 'FAIL'}; together {'PASS' if r3['ok'] else 'FAIL'}")
print(f"verdict: {verdict(r1['ok'], r2['ok'], r3['ok'])}")

# ---------- exploratory, added after the first run (see PREREG.md, Deviations) ----------
hdr("X — EXPLORATORY, added after the results above were seen; no effect on the verdict")
RAWD = W["descriptors"].T
a, b, c3 = test1(RAWD), test2(RAWD), test3(RAWD)
top = c3["table"][0]
print("X1 raw descriptors, before her learned projection")
print(f"    T1 PC1 margin {float(a['margin'][0]):.3f} (95th pct {float(a['q95'][0]):.3f}) "
      f"{'pass' if a['ok'] else 'fail'} | T2 cos {b['c']:.3f} (95th pct {b['q95']:.3f}, "
      f"above {b['pct']:.1f}%) {'pass' if b['ok'] else 'fail'}")
print(f"    T3 top cut {top[1]}|{top[2]} {top[0]:.3f}, particle axis above {c3['pct']:.1f}% "
      f"{'pass' if c3['ok'] else 'fail'}")

print("X2 transfer test with other partners (raw m.embed)")
axis = E[ID["我"]] - (E[ID["你"]] + E[ID["妳"]]) / 2
near_jun = [i for i in NEUTRAL if abs(i - ID["君"]) <= 20]
cj = float(cos(axis, E[ID["吾"]] - E[ID["君"]]))
nj = pair_null(E, axis, POOL, near_jun)
print(f"    cos(我 - mean(你,妳), 吾 - 君) = {cj:.3f}; matched pairs ({len(nj)}): "
      f"95th percentile {float(torch.quantile(nj, PCT)):.3f}; observed is above {pct_below(nj, cj):.1f}%")
for you in "你妳":
    one = E[ID["我"]] - E[ID[you]]
    n1 = pair_null(E, one, POOL, POOL)
    c1 = float(cos(one, E[ID["吾"]] - E[ID["汝"]]))
    print(f"    cos(我 - {you}, 吾 - 汝) = {c1:.3f}; 95th percentile {float(torch.quantile(n1, PCT)):.3f}; "
          f"observed is above {pct_below(n1, c1):.1f}%")

print("X3 which PC holds which contrast (best margin over 7 PCs), and how tight the group is")
for name, M in VARIANTS + [("raw descriptors", RAWD)]:
    Sv, sh = pca_scores(M[CORE_IDS])
    role, reg = margin(Sv, SP, AD).max(0), margin(Sv, ARCH, MOD).max(0)
    Cv = unit(M[CORE_IDS]) @ unit(M[CORE_IDS]).T
    i, j = torch.triu_indices(8, 8, offset=1)
    print(f"    {name:26s} role PC{int(role.indices) + 1} {float(role.values):.3f}   "
          f"register PC{int(reg.indices) + 1} {float(reg.values):.3f}   "
          f"PC1 {100 * float(sh[0]):.1f}% PC2 {100 * float(sh[1]):.1f}%   "
          f"mean pair cosine {float(Cv[i, j].mean()):.2f}, 妳-你 {float(Cv[0, 1]):.2f}")

print("X4 gender side-check by part: cos(妳 - 你, 她 - 他)")
for name, M in [("input.word part only", W["input.word"].T),
                ("descriptor part only", (W["input.meaning"] @ W["descriptors"]).T),
                ("raw descriptors", RAWD), ("m.unembed", m.unembed)]:
    ax = M[ID["妳"]] - M[ID["你"]]
    g1 = float(cos(ax, M[ID["她"]] - M[ID["他"]]))
    n1 = pair_null(M, ax, xs, ys)
    print(f"    {name:26s} {g1:.3f}   95th percentile {float(torch.quantile(n1, PCT)):.3f}   "
          f"above {pct_below(n1, g1):.1f}%")

print("X5 are the per-character vectors trained, or noise? (iid edge = spread * (sqrt 384 + sqrt 128))")
DPART = (W["input.meaning"] @ W["descriptors"]).T
rank_all = ranks([float(i) for i in chars])
for name, M in [("input.word", W["input.word"].T), ("output.word", W["output.word"].T),
                ("descriptor part (input)", DPART)]:
    Mc = M - M.mean(0)
    sv = torch.linalg.svdvals(Mc)
    edge = float(Mc.pow(2).mean().sqrt()) * (384 ** 0.5 + 128 ** 0.5)
    rl = corr(rank_all, ranks(M[chars].norm(dim=1)))
    print(f"    {name:26s} top singular value / edge {float(sv[0]) / edge:.2f}, "
          f"{int((sv > edge).sum())} of 128 above the edge; "
          f"Spearman(row length, vocabulary rank) {rl:.2f}")
wl, dl = W["input.word"].T.norm(dim=1), DPART.norm(dim=1)
print(f"    row length, word part / descriptor part: CORE8 mean {float(wl[CORE_IDS].mean()):.2f} / "
      f"{float(dl[CORE_IDS].mean()):.2f}, NEUTRAL mean {float(wl[NEUTRAL].mean()):.2f} / "
      f"{float(dl[NEUTRAL].mean()):.2f}")

print("X6 the raw descriptor table read directly")
DT = W["descriptors"]
distinct = [len(torch.unique((row * 1e6).round())) for row in DT]
tags = DT[:96]
on = tags > 0.3
print(f"    distinct values per row: rows 0-95 at most {max(distinct[:96])}, "
      f"rows 96-127 at least {min(distinct[96:])}")
print(f"    rows 0-95 are on/off: lowest on value {float(tags[on].min()):.2f}, "
      f"highest off value {float(tags[~on].max()):.2f}")
print("    every tag carried by any of the nine pronouns (all members, strongest first):")
nine = [ID[c] for c in ALL9]
for k in range(96):
    if bool(on[k, nine].any()):
        members = [i for i in torch.argsort(tags[k], descending=True).tolist() if bool(on[k, i])]
        print(f"      row {k} ({len(members)} characters): " + "".join(show(V[i]) for i in members))
print("    tags per pronoun: " + "  ".join(
    f"{c} " + ",".join(str(k) for k in range(96) if bool(on[k, ID[c]])) for c in ALL9))
print("    four of the continuous rows, top 12 characters (lead only, nothing tested):")
for k in (103, 109, 112, 113):
    order = torch.argsort(DT[k], descending=True)[:12].tolist()
    print(f"      row {k}: " + "".join(show(V[i]) for i in order))

print(f"\nruntime {time.time() - T0:.0f} s, peak RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
