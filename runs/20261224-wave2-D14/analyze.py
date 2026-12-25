"""D14 — her dictionary: full vocabulary atlas with the given/own split (run 20261224-wave2-D14).

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed
here, and the atlas rows are printed exactly as the brief shows them. All splits go to
atlas.tsv.
"""
import hashlib
import os
import sys
import time
from itertools import combinations

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402  (tools.common puts the model folder on the path)

T0 = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
K, NOTABLE, TOP = 6, 0.48, 0.99          # neighbours per character, wave-1 cut, top-1% rule
EVENING1 = [("愛", "疼思夢念情"), ("唱", "喚叫喊呼"), ("妳", "你"), ("姊", "姐妹娘"),
            ("霜", "雪冬"), ("忘", "憶記"), ("債", "價買笑醉換"), ("淚", "手髮眼心")]

m = load(threads=1)
W = m.W
CH = [{"\n": "⏎", " ": "␣"}.get(c, c) for c in m.vocab[2:]]     # ids 2..383, rows 0..381
N = len(CH)
AT = {c: i for i, c in enumerate(CH)}
GLOSS = dict(line.rstrip("\n").split("\t") for line in
             open(os.path.join(RUN, "gloss.tsv"), encoding="utf8"))
assert list(GLOSS) == CH, "gloss.tsv must cover the 382 characters in vocabulary order"
NAMES = dict(line.rstrip("\n").split("\t") for line in
             open(os.path.join(RUN, "names.tsv"), encoding="utf8"))
OWN = W["input.word"].T[2:]
DESC = (W["input.meaning"] @ W["descriptors"]).T[2:]
RAW = W["descriptors"].T[2:]
UP = torch.triu_indices(N, N, offset=1)
BANDS = list(torch.arange(N).tensor_split(8))


def hdr(s):
    print("\n" + "=" * 72 + f"\n{s}\n" + "=" * 72)


def cosine(X):
    Y = X / X.norm(dim=1, keepdim=True)
    return Y @ Y.T


def lists(S):
    """Six nearest per row, nearest first."""
    S = S.clone()
    S.fill_diagonal_(-torch.inf)
    return S.topk(K, dim=1).indices


def pairs(S):
    return S[UP[0], UP[1]]


def cut(S):
    return float(torch.quantile(pairs(S), TOP))


def overlap(L1, L2):
    """Mean number of shared entries between two sets of six-neighbour lists."""
    return float((L1[:, :, None] == L2[:, None, :]).any(-1).double().sum(1).mean())


def inside(L, S):
    """For every entry of L: is it also in the six nearest of S?"""
    return (L[:, :, None] == lists(S)[:, None, :]).any(-1)


def ranks(S):
    """1-based neighbour ranks, self last."""
    S = S.clone()
    S.fill_diagonal_(-torch.inf)
    order = S.argsort(dim=1, descending=True)
    return torch.empty_like(order).scatter_(1, order, torch.arange(1, N + 1).repeat(N, 1))


class Split:
    """The full table A = own part B + descriptor part C, with every cosine split exactly."""

    def __init__(self, B, C):
        self.B, self.C, self.A = B, C, B + C
        self.a, self.b, self.c = cosine(self.A), cosine(B), cosine(C)
        nn = self.A.norm(dim=1)
        z = self.z = nn[:, None] * nn[None]
        self.oo, self.dd = B @ B.T / z, C @ C.T / z
        self.cr = (B @ C.T + C @ B.T) / z
        assert float((self.oo + self.dd + self.cr - self.a).abs().max()) < 1e-9
        self.La, self.Lb, self.Lc = lists(self.a), lists(self.b), lists(self.c)
        self.cut_a, self.cut_b, self.cut_c = cut(self.a), cut(self.b), cut(self.c)

    def classes(self, rule="cut"):
        """Boolean 382 x 6 masks over the relations: led by the descriptors, survives in own."""
        led = (self.dd.gather(1, self.La) >= 0.5 * self.a.gather(1, self.La)) \
            & (self.a.gather(1, self.La) >= 0.10)
        surv = self.b.gather(1, self.La) >= self.cut_b if rule == "cut" else inside(self.La, self.b)
        return led, surv

    def shuffles(self, rule="cut", bands=BANDS, draws=1000):
        """Own vectors handed to other characters: survivors, and mean own cosine over (c)."""
        n_surv, agree = [], []
        for k in range(draws):
            p = shuffle(k, bands)
            bp = self.b[p][:, p]
            L = lists(cosine(self.B[p] + self.C))
            hit = bp.gather(1, L) >= self.cut_b if rule == "cut" else inside(L, bp)
            n_surv.append(float(hit.sum()))
            agree.append(float(bp.gather(1, self.Lc).mean()))
        return torch.tensor(n_surv, dtype=torch.float64), torch.tensor(agree, dtype=torch.float64)


def rebuilt(B, own_cos, keep_cut):
    """With B as own vectors: share of given relations, neighbours kept, closest neighbour kept."""
    t = Split(B, DESC)
    led_ = t.dd.gather(1, t.La) >= 0.5 * t.a.gather(1, t.La)
    given_ = led_ & (t.a.gather(1, t.La) >= 0.10) & (own_cos.gather(1, t.La) < keep_cut)
    return (float(given_.double().mean()), overlap(t.La, t.Lc),
            float((t.La[:, 0] == t.Lc[:, 0]).double().sum()))


def shuffle(k, bands=BANDS):
    """Shuffle number k: row i gets the own vector of character shuffle(k)[i]."""
    g = torch.Generator().manual_seed(2000 + k)
    return torch.cat([b[torch.randperm(len(b), generator=g)] for b in bands])


def q(t, p):
    return float(torch.quantile(t, p))


# ---------------------------------------------------------------- gates
print("D14 — her dictionary (run 20261224-wave2-D14)")
sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
s = Split(OWN, DESC)
raw, une = cosine(RAW), cosine(m.unembed[2:])
Lraw, Lune = lists(raw), lists(une)
anchors = [("唱", "喚", .64), ("唱", "叫", .60), ("唱", "喊", .58), ("唱", "做", .56), ("唱", "學", .55),
           ("唱", "呼", .54), ("愛", "疼", .64), ("愛", "思", .48), ("愛", "夢", .42), ("妳", "你", .83)]
own_sing = " · ".join(f"{CH[j]} {s.b[AT['唱'], j]:.2f}" for j in s.Lb[AT["唱"]].tolist())
full = cosine(m.embed)
up_all = torch.triu_indices(384, 384, offset=1)
cut_all = q(full[up_all[0], up_all[1]], TOP)
gates = [
    ("weights sha256", sha == SHA),
    ("own + descriptor part = m.embed", torch.allclose(s.A, m.embed[2:], atol=1e-12)),
    ("ten evening-1 cosines at 2 decimals",
     all(f"{s.a[AT[x], AT[y]]:.2f}" == f"{v:.2f}" for x, y, v in anchors)),
    (f"D04's own-part list for 唱: {own_sing}",
     own_sing == "娘 0.25 · 吹 0.22 · 荷 0.22 · 疼 0.22 · 每 0.21 · 買 0.21"),
    (f"D04's reappearance averages: {overlap(s.La, Lune):.2f} in unembed, "
     f"{overlap(s.La, Lraw):.2f} in the raw table",
     f"{overlap(s.La, Lune):.2f}/{overlap(s.La, Lraw):.2f}" == "3.23/4.00"),
    (f"D07's top-1% cut over all 384 characters: {cut_all:.2f}", f"{cut_all:.2f}" == "0.48"),
]
for name, ok in gates:
    print(f"gate: {name}: {'OK' if ok else 'FAILED'}")
if not all(ok for _, ok in gates):
    print("VERDICT: BLOCKED")
    sys.exit(1)

# ---------------------------------------------------------------- spaces and chance levels
hdr("1. THE THREE SPACES, AND WHAT RANDOM DIRECTIONS GIVE")
print(f"characters {N}, unordered pairs {UP.shape[1]}, relations {N * K}")
print(f"{'space':<34s} {'mean':>6s} {'sd':>6s} {'top-1% cut':>11s} {'highest pair':>13s}")
for name, S, k in (("(a) full embedding", s.a, s.cut_a), ("(b) own vectors", s.b, s.cut_b),
                   ("(c) descriptor part", s.c, s.cut_c), ("raw descriptor table", raw, cut(raw))):
    v = pairs(S)
    print(f"{name:<34s} {float(v.mean()):6.3f} {float(v.std()):6.3f} {k:11.3f} {float(v.max()):13.3f}")
own_len, best_rand, cut_rand, noise_marks, noise_lists = OWN.norm(dim=1, keepdim=True), [], [], [], []
for seed in range(1000, 1200):
    X = torch.randn(N, 128, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    S = cosine(X)
    cut_rand.append(cut(S))
    best_rand.append(S.clone().fill_diagonal_(-1).max(1).values)
    L = lists(cosine(X / X.norm(dim=1, keepdim=True) * own_len + DESC))
    noise_marks.append(float((S.gather(1, L) >= s.cut_b).sum()))
    noise_lists.append(rebuilt(X / X.norm(dim=1, keepdim=True) * own_len, S, s.cut_b))
best_rand, noise_marks = torch.stack(best_rand), torch.tensor(noise_marks, dtype=torch.float64)
t_fw = q(best_rand.max(1).values, 0.95)
print(f"random directions, 200 tables: top-1% cut {sum(cut_rand) / 200:.3f} on average, "
      f"highest pair {float(best_rand.max(1).values.mean()):.3f} on average")
print(f"t_fw = {t_fw:.3f}: a random table holds a pair this close 5% of the time")
print(f"a character's best match among random directions: {float(best_rand.mean()):.2f} on average; "
      f"in her own vectors {float(s.b.clone().fill_diagonal_(-1).max(1).values.mean()):.2f}")
print(f"row lengths: own part median {float(OWN.norm(dim=1).median()):.2f}, "
      f"descriptor part median {float(DESC.norm(dim=1).median()):.2f}")

# ---------------------------------------------------------------- P1, P2
hdr("2. PRIMARY — given or own, over all relations")
led, surv = s.classes()
kinds = {"given": led & ~surv, "shared": led & surv, "own": ~led & surv, "unclear": ~led & ~surv}
for k, mask in kinds.items():
    print(f"  {k:<8s} {int(mask.sum()):5d} of {N * K} = {float(mask.double().mean()):.1%}")
cosA = s.a.gather(1, s.La)
big = cosA >= NOTABLE
print(f"notable relations (cosine >= {NOTABLE}): {int(big.sum())} of {N * K}")
for k, mask in kinds.items():
    print(f"  {k:<8s} {int((mask & big).sum()):5d} of {int(big.sum())} = "
          f"{float((mask & big).sum() / big.sum()):.1%}")
share = s.dd.gather(1, s.La) / cosA
print(f"descriptor share of a relation's cosine: median {float(share.median()):.0%}, "
      f"middle half {q(share.flatten(), .25):.0%} to {q(share.flatten(), .75):.0%}; "
      f"smallest cosine in any list {float(cosA.min()):.2f}")
tot = float(cosA.sum())
print("what the closeness is made of, summed over all relations: "
      + ", ".join(f"{k} {float(x.gather(1, s.La).sum()) / tot:.0%}" for k, x in
                  (("descriptor·descriptor", s.dd), ("own·own", s.oo), ("cross", s.cr))))
p1 = float(kinds["given"].double().mean())
n_surv = int(surv.sum())
null, agree_null = s.shuffles()
noise_lists = torch.tensor(noise_lists, dtype=torch.float64)
shuf_lists = torch.tensor([rebuilt(OWN[shuffle(k)], s.b[shuffle(k)][:, shuffle(k)], s.cut_b)
                           for k in range(200)], dtype=torch.float64)
print(f"P1  given {p1:.1%}, needs >= 80% -> {'PASS' if p1 >= 0.80 else 'FAIL'}")
print(f"    for scale: random directions as own vectors give {float(noise_lists[:, 0].mean()):.1%}, "
      f"shuffles {float(shuf_lists[:, 0].mean()):.1%}")
p2 = n_surv > q(null, 0.95)
print(f"P2  survivors {n_surv}; frequency-matched shuffles mean {float(null.mean()):.1f}, "
      f"95th percentile {q(null, .95):.0f}, max {float(null.max()):.0f}; ratio to the mean "
      f"{n_surv / float(null.mean()):.2f} -> {'PASS' if p2 else 'FAIL'}")
print(f"    marks expected if her own vectors were random directions: "
      f"mean {float(noise_marks.mean()):.1f}, max {float(noise_marks.max()):.0f} (200 draws)")

# ---------------------------------------------------------------- S1, S2
hdr("S1. DO HER OWN VECTORS AGREE WITH THE GIVEN TABLE? (nothing mechanical here)")
obs = float(s.b.gather(1, s.Lc).mean())
lo, hi = q(agree_null, .025), q(agree_null, .975)
print(f"mean own cosine over the {N * K} nearest pairs of the descriptor part: {obs:+.4f}")
print(f"shuffles: mean {float(agree_null.mean()):+.4f}, middle 95% {lo:+.4f} to {hi:+.4f}")
print("reading: her own vectors "
      + ("agree with" if obs > hi else "push against" if obs < lo else "ignore") + " the given table")

hdr("S2. TAKE ONE PART AWAY")
print("neighbours in the full embedding that stay, out of 6 (chance 0.09):")
print(f"  own vectors removed (descriptor part alone): {overlap(s.La, s.Lc):.2f}")
print(f"  descriptor part removed (own vectors alone): {overlap(s.La, s.Lb):.2f}")
print(f"  for scale, own vectors replaced instead of removed: random directions of the same lengths keep "
      f"{float(noise_lists[:, 1].mean()):.2f}, shuffled own vectors {float(shuf_lists[:, 1].mean()):.2f}")
print(f"  the closest neighbour stays the same: own vectors removed {int((s.La[:, 0] == s.Lc[:, 0]).sum())} of {N}, "
      f"descriptor part removed {int((s.La[:, 0] == s.Lb[:, 0]).sum())} of {N} "
      f"(random directions as own vectors: {float(noise_lists[:, 2].mean()):.0f})")
kept = (s.La[:, :, None] == s.Lc[:, None, :]).any(-1).sum(1)
print("  characters by number kept with own vectors removed: "
      + ", ".join(f"{k}: {int((kept == k).sum())}" for k in range(7)))
g = kinds["given"]
in_raw = inside(s.La, raw) | (raw.gather(1, s.La) >= cut(raw))
in_c = inside(s.La, s.c) | (s.c.gather(1, s.La) >= s.cut_c)
print(f"given relations already in the raw table (six nearest there, or its top 1%): "
      f"{int((g & in_raw).sum())} of {int(g.sum())} = {float((g & in_raw).sum() / g.sum()):.1%}")
print(f"given relations in the projected descriptor part (same test): "
      f"{int((g & in_c).sum())} of {int(g.sum())} = {float((g & in_c).sum() / g.sum()):.1%}")

# ---------------------------------------------------------------- S3
hdr("S3. CHARACTERS WITH AT LEAST ONE OWN RELATION ABOVE THRESHOLD")
best_own = s.b.clone().fill_diagonal_(-1).max(1).values
b_in = s.b.gather(1, s.La)
print(f"{'own cosine at least':<26s} {'inside the atlas':>17s} {'against all 381':>16s} "
      f"{'random directions, all 381':>28s}")
for name, t in (("0.48 (wave-1 number)", NOTABLE), (f"{t_fw:.3f} (t_fw)", t_fw),
                (f"{s.cut_b:.3f} (cut of b)", s.cut_b)):
    print(f"{name:<26s} {int((b_in >= t).any(1).sum()):17d} {int((best_own >= t).sum()):16d} "
          f"{float((best_rand >= t).double().sum(1).mean()):28.1f}")
print(f"characters with a notable relation that survives in own: {int((big & surv).any(1).sum())} of {N}")
print(f"characters with any notable relation: {int(big.any(1).sum())} of {N}")
print("the 40 closest pairs in her own vectors (own cosine; full; descriptor part):")
v, o = pairs(s.b).sort(descending=True)
for r in range(40):
    i, j = int(UP[0][o[r]]), int(UP[1][o[r]])
    print(f"  {CH[i]}-{CH[j]}  own {s.b[i, j]:.2f}  full {s.a[i, j]:+.2f}  descriptor part {s.c[i, j]:+.2f}"
          f"   {'atlas' if bool((s.La[i] == j).any() or (s.La[j] == i).any()) else ''}")
print(f"pairs in her own vectors above t_fw: {int((v >= t_fw).sum())}")

# ---------------------------------------------------------------- S4
RA, RB, RC, RR = ranks(s.a), ranks(s.b), ranks(s.c), ranks(raw)
CT = (W["input.meaning"][:, :96] @ W["descriptors"][:96]).T[2:]
CC = (W["input.meaning"][:, 96:] @ W["descriptors"][96:]).T[2:]
tt, cc = CT @ CT.T / s.z, CC @ CC.T / s.z
ON = RAW[:, :96] > 0.3


def label(ps):
    """Given / own / mixed for a list of pairs, plus the numbers behind it."""
    i, j = torch.tensor(ps).T
    tot, d = float(s.a[i, j].sum()), float(s.dd[i, j].sum())
    f = float((s.b[i, j] >= s.cut_b).double().mean())
    k = "given" if d / tot >= .5 and f < .25 else "own" if d / tot < .5 and f >= .5 else "mixed"
    t, c = float(tt[i, j].sum()) / d, float(cc[i, j].sum()) / d
    held = "tags" if t >= .5 and c < .5 else "continuous rows" if c >= .5 else "both"
    return dict(kind=k, share=d / tot, own=int((s.b[i, j] >= s.cut_b).sum()), n=len(ps),
                mean=tot / len(ps), t=t, c=c, held=held, mb=float(s.b[i, j].mean()),
                mc=float(s.c[i, j].mean()), low=float(s.a[i, j].min()))


hdr("S4. THE EVENING-1 CLUSTERS, SPLIT")
for h, ps in EVENING1:
    i = AT[h]
    r = label([(i, AT[p]) for p in ps])
    print(f"{h} → {' '.join(ps)}: {r['kind']}; descriptor share {r['share']:.0%}; "
          f"{r['own']} of {r['n']} survive in own; held by {r['held']} "
          f"(tags {r['t']:.0%}, continuous {r['c']:.0%})")
    for p in ps:
        j = AT[p]
        print(f"    {h}-{p} {s.a[i, j]:.2f} = own {s.oo[i, j]:+.3f}, descriptor {s.dd[i, j]:+.3f}, "
              f"cross {s.cr[i, j]:+.3f} | alone: own {s.b[i, j]:+.2f} (rank {int(RB[i, j])}), "
              f"descriptor part {s.c[i, j]:+.2f} (rank {int(RC[i, j])}), raw table {raw[i, j]:+.2f} (rank {int(RR[i, j])})"
              f" | rank in full {int(RA[i, j])}{'  SURVIVES' if s.b[i, j] >= s.cut_b else ''}")
links = [(AT[h], AT[p]) for h, ps in EVENING1 for p in ps]
print(f"links that survive in own: {sum(bool(s.b[i, j] >= s.cut_b) for i, j in links)} of {len(links)}")
print("what each head was given: six nearest in the descriptor part (own cosine; rank in full)")
for h, _ in EVENING1:
    i = AT[h]
    print(f"    {h}: " + " · ".join(f"{CH[j]} {s.c[i, j]:.2f} ({s.b[i, j]:+.2f}; {int(RA[i, j])})"
                                    for j in s.Lc[i].tolist()))
print("as the brief shows it:")
for h, ps in EVENING1:
    i, js = AT[h], [AT[p] for p in ps]
    r = label([(i, j) for j in js])
    keep = "".join(CH[j] for j in js if s.b[i, j] >= s.cut_b)
    print(f"| {h} → {' '.join(ps)} | {r['kind']} | {r['share']:.0%} | "
          f"{sum(float(s.a[i, j]) >= NOTABLE for j in js)} of {len(js)} | "
          f"{r['own']} of {len(js)}{' (' + keep + ')' if keep else ''} |")

# ---------------------------------------------------------------- S5, S6


def mutual(L, ok=None):
    has = torch.zeros(N, N, dtype=torch.bool).scatter_(1, L, True)
    has &= has.T.clone()
    return has if ok is None else has & ok


def greedy(edge, S, smallest):
    free, out = set(range(N)), []
    adj = [set(edge[i].nonzero().flatten().tolist()) for i in range(N)]
    while True:
        best = None
        for i in sorted(free):
            p = adj[i] & free
            if len(p) + 1 >= smallest:
                key = (len(p), sum(float(S[i, j]) for j in p) / len(p))
                if best is None or key > best[0]:
                    best = (key, i, p)
        if best is None:
            return out
        _, i, p = best
        out.append([i] + sorted(p, key=lambda j: -float(S[i, j])))
        free -= p | {i}


hdr("S5. CLUSTERS IN THE FULL EMBEDDING")
edge = mutual(s.La)
print(f"mutual relations: {int(edge.sum()) // 2} pairs")
clusters = greedy(edge, s.a, 4)
print(f"clusters with at least 4 members: {len(clusters)}, holding {sum(map(len, clusters))} of {N} characters")
labels = [label(list(combinations(c, 2))) for c in clusters]
for scope, ls in ((f"first {min(20, len(clusters))}", labels[:20]), (f"all {len(clusters)}", labels)):
    print(f"  {scope}: " + ", ".join(f"{k} {sum(r['kind'] == k for r in ls)}" for k in ("given", "mixed", "own"))
          + "; held by " + ", ".join(f"{k} {sum(r['held'] == k for r in ls)}"
                                     for k in ("tags", "continuous rows", "both")))
for n_, (c, r) in enumerate(zip(clusters, labels), 1):
    print(f"C{n_:<3d} {''.join(CH[i] for i in c):<8s} {r['kind']:<6s} mean cosine {r['mean']:.2f} "
          f"(lowest {r['low']:.2f}); descriptor share {r['share']:.0%}; own pairs {r['own']} of {r['n']}; "
          f"held by {r['held']} (tags {r['t']:.0%}, continuous {r['c']:.0%})")
    rows = [k for k in range(96) if int(ON[c, k].sum()) >= 0.75 * len(c)]
    print("       " + "; ".join(f"{GLOSS[CH[i]]}" for i in c))
    if rows:
        print("       tags on for 3/4 of them: "
              + "  ".join(f"row {k} ({int(ON[:, k].sum())})" for k in rows))
    on = [(i, j) for i, j in combinations(c, 2) if s.b[i, j] >= s.cut_b]
    if on:
        print("       own pairs: " + "  ".join(f"{CH[i]}-{CH[j]} {s.b[i, j]:.2f}" for i, j in on))

hdr("S6. CLUSTERS IN HER OWN VECTORS ALONE")
own_edge = mutual(s.Lb, s.b >= t_fw)
print(f"edges (mutual six nearest, own cosine >= {t_fw:.3f}): {int(own_edge.sum()) // 2}")
own_clusters = greedy(own_edge, s.b, 3)
print(f"clusters with at least 3 members: {len(own_clusters)}")
for n_, c in enumerate(own_clusters, 1):
    ps = list(combinations(c, 2))
    i, j = torch.tensor(ps).T
    f = float((s.c[i, j] >= s.cut_c).double().mean())
    print(f"O{n_:<3d} {''.join(CH[k] for k in c):<8s} mean own cosine {float(s.b[i, j].mean()):.2f}, "
          f"full {float(s.a[i, j].mean()):+.2f}, descriptor part {float(s.c[i, j].mean()):+.2f}; "
          f"pairs at the cut of (c) {f:.0%} → {'own-only' if f < .25 else 'also given'}")
    print("       " + "; ".join(GLOSS[CH[k]] for k in c))
print("clusters as the brief shows them:")
for tag, cs in (("C", clusters[:20]), ("O", own_clusters)):
    for n_, c in enumerate(cs, 1):
        r, members = label(list(combinations(c, 2))), "".join(CH[i] for i in c)
        kind = r["kind"] if tag == "C" else "own"
        # a share of a cosine near zero means nothing (prereg: below 0.10 is unclear)
        print(f"| {tag}{n_} | {members} | {NAMES[members]} | {kind} | {r['mean']:.2f} | "
              f"{format(r['share'], '.0%') if r['mean'] >= .10 else '-'} | {r['own']} of {r['n']} |")
print(f"the other {len(clusters) - 20}: " + " · ".join(f"{''.join(CH[i] for i in c)} ({NAMES[''.join(CH[i] for i in c)]})"
                                for c in clusters[20:]))

# ---------------------------------------------------------------- S7
hdr("S7. HUBS, LONERS, TIGHTEST PAIRS")
deg = torch.bincount(s.La.flatten(), minlength=N)
hubs = [i for i in deg.argsort(descending=True).tolist() if int(deg[i]) > 18]
print(f"hubs (in more than 18 lists): {len(hubs)}   "
      + " · ".join(f"{CH[i]} {int(deg[i])}" for i in hubs))
print(f"  most listed: " + " · ".join(f"{CH[i]} {int(deg[i])}" for i in deg.argsort(descending=True)[:10].tolist()))
print(f"  in nobody's list: {int((deg == 0).sum())}   " + "".join(CH[i] for i in range(N) if deg[i] == 0))
alone = [i for i in range(N) if not bool(big[i].any())]
print(f"characters without a notable neighbour: {len(alone)} of {N}")
print("  " + " ".join(CH[i] for i in alone))
print(f"notable neighbours per character among its six: "
      + ", ".join(f"{k}: {int((big.sum(1) == k).sum())}" for k in range(7)))
v, o = pairs(s.a).sort(descending=True)
print("tightest pairs:")
for r in range(20):
    i, j = int(UP[0][o[r]]), int(UP[1][o[r]])
    print(f"  {CH[i]}-{CH[j]} {s.a[i, j]:.2f}   descriptor part alone {s.c[i, j]:.2f}, "
          f"raw table {raw[i, j]:.2f}, own {s.b[i, j]:+.2f}")

# ---------------------------------------------------------------- S8
hdr("S8. ROBUSTNESS OF P1 AND P2")
sc = Split(OWN - OWN.mean(0), DESC - DESC.mean(0))
for name, sp, rule, bands in (
        ("as preregistered", s, "cut", BANDS),
        ("survival by rank", s, "rank", BANDS),
        ("centred vectors", sc, "cut", BANDS),
        ("shuffle without frequency matching", s, "cut", [torch.arange(N)])):
    l_, v_ = sp.classes(rule)
    nl, ag = (null, agree_null) if name == "as preregistered" else sp.shuffles(rule, bands)
    share_, n_ = float((l_ & ~v_).double().mean()), int(v_.sum())
    print(f"  {name:<36s} given {share_:.1%} {'pass' if share_ >= .8 else 'fail'} | survivors {n_}, "
          f"shuffle mean {float(nl.mean()):.1f}, 95th percentile {q(nl, .95):.0f} "
          f"{'pass' if n_ > q(nl, .95) else 'fail'}")

# ---------------------------------------------------------------- verdict
hdr("PREDICTION CHECK (rules from PREREG.md)")
n_big = float(big.any(1).double().mean())
verdict = ("NO STRUCTURE" if n_big < .10 else
           {2: "SUPPORTED", 1: "PARTIALLY SUPPORTED", 0: "REFUTED"}[int(p1 >= .8) + int(p2)])
print(f"P1 {'PASS' if p1 >= .8 else 'FAIL'}, P2 {'PASS' if p2 else 'FAIL'}")
print(f"VERDICT: {verdict}")

# ---------------------------------------------------------------- X, post hoc
hdr("X. POST HOC (added after the first run, rules in PREREG deviations; verdict unaffected)")
print("X1. P2 without the mechanical part: own cosines over the lists of the descriptor part")
bc, floor = s.b.gather(1, s.Lc), q(pairs(s.b), 0.01)
up_n, down_n = [], []
for k in range(1000):
    p = shuffle(k)
    t = s.b[p][:, p].gather(1, s.Lc)
    up_n.append(float((t >= s.cut_b).sum()))
    down_n.append(float((t <= floor).sum()))
up_n, down_n = (torch.tensor(x, dtype=torch.float64) for x in (up_n, down_n))
for name, n_, nl in ((f"close in own (>= {s.cut_b:.3f}, the top 1%)", int((bc >= s.cut_b).sum()), up_n),
                     (f"far in own (<= {floor:.3f}, the bottom 1%)", int((bc <= floor).sum()), down_n)):
    print(f"    {name:<42s} {n_} of {N * K}; shuffles mean {float(nl.mean()):.1f}, "
          f"95th percentile {q(nl, .95):.0f} -> {'above' if n_ > q(nl, .95) else 'not above'}")
pc, pb = pairs(s.c), pairs(s.b)
print("    mean own cosine by closeness in the descriptor part (number of pairs):")
edges = [.9, .8, .7, .6, .4, .2, 0]
for hi_, lo_ in zip([1.01] + edges, edges + [-1.01]):
    hit = (pc >= lo_) & (pc < hi_)
    name = f"{lo_:.1f} and up" if hi_ > 1 else f"{lo_:.1f} to {hi_:.1f}" if lo_ > -1 else "below 0"
    print(f"      {name:<12s} {float(pb[hit].mean()):+.3f} ({int(hit.sum())})")

gi = torch.arange(N).repeat_interleave(K).view(N, K)
seen, ends = set(), []
for r in bc.flatten().argsort().tolist():
    i, j = sorted((r // K, int(s.Lc[r // K, r % K])))
    if (i, j) not in seen:
        seen.add((i, j))
        ends.append((float(bc.flatten()[r]), i, j))
for name, part in (("pushed furthest apart", ends[:12]), ("pulled closest together", ends[::-1][:12])):
    print(f"    given neighbours {name}: " + "  ".join(f"{CH[i]}-{CH[j]} {v:+.2f}" for v, i, j in part))
near = {(min(i, j), max(i, j)) for i in range(N) for j in s.La[i].tolist()}
top_own = [(int(UP[0][r]), int(UP[1][r])) for r in (pb >= t_fw).nonzero().flatten().tolist()]
print(f"    of the {len(top_own)} pairs above t_fw in her own vectors, "
      f"{sum(x in near for x in top_own)} are in the atlas")

print("X2. What do her own vectors hold? Next-character expectations, averaged over 24 openings")
FULLCH = [{"\n": "⏎", " ": "␣"}.get(c, c) for c in m.vocab]
g = torch.Generator().manual_seed(20261224)
openings = [m.encode(poem(m, seed))[:int(torch.randint(8, 61, (1,), generator=g))] for seed in range(1, 25)]


LAYERS, HEADS, HALF = range(m.c["layers"]), range(m.c["heads"]), m.c["width"] // 2


def mlp(x, l):
    return (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T


def opening_states(o):
    """What every layer, and then the pointer, reads from an opening."""
    x, out = m.embed[torch.tensor(o)][None], []
    for l in LAYERS:
        h, add = rms_norm(x), 0
        out.append(h[0])
        for i in HEADS:
            n_ = f"layers.{l}.heads.{i}"
            add = add + m._scores(h, n_, i).softmax(-1) @ (h @ W[n_ + ".v"].T) @ W[n_ + ".o"].T
        x = x + add
        x = x + mlp(x, l)
    return out + [rms_norm(x)[0]]


def last_scores(hp, h, name, index):
    """daughter.py's _scores for one final character per row of h, after the opening hp."""
    L = len(hp)
    qq, kp, kn = h @ W[name + ".q"].T, hp @ W[name + ".k"].T, h @ W[name + ".k"].T
    before = torch.cat([torch.zeros(1, HALF, dtype=h.dtype), kp[:, :HALF]])     # key half from the character before
    sc = qq[:, :HALF] @ before.T
    sc[:, :L] += qq[:, HALF:] @ kp[:, HALF:].T
    sc[:, L] += (qq[:, HALF:] * kn[:, HALF:]).sum(1)
    return sc / m.c["width"] ** 0.5 + W[f"position.{index}"][L, :L + 1]


STATES = [opening_states(o) for o in openings]
LAST = torch.arange(2, 384)[:, None]


def expect(vec):
    """Mean next-character probabilities when vec[i] is the input vector of a final character i."""
    total = 0
    for o, st in zip(openings, STATES):
        L, x = len(o), vec
        for l in LAYERS:
            h, add = rms_norm(x), 0
            for i in HEADS:
                n_ = f"layers.{l}.heads.{i}"
                a_ = last_scores(st[l], h, n_, i).softmax(-1)
                add = add + (a_[:, :L] @ (st[l] @ W[n_ + ".v"].T) + a_[:, L:] * (h @ W[n_ + ".v"].T)) @ W[n_ + ".o"].T
            x = x + add
            x = x + mlp(x, l)
        x = rms_norm(x)
        both = torch.cat([x @ m.unembed.T + W["bias"][L], last_scores(st[-1], x, "pointer", len(HEADS))], -1).softmax(-1)
        ids = torch.cat([torch.tensor(o).expand(N, -1), LAST], 1)
        total = total + both[:, :384].scatter_add(1, ids, both[:, 384:])
    return total / len(openings)


P = expect(s.A)
stock = sum(m.forward(torch.cat([torch.tensor(o).expand(N, -1), LAST], 1))[:, -1].exp() for o in openings) / len(openings)
gap = float((P - stock).abs().max())
print(f"    check against the stock forward: max probability difference {gap:.1e}")
assert gap < 1e-9
print(f"    openings: {len(openings)}, lengths {min(map(len, openings))} to {max(map(len, openings))}")
P_noown, P_nodesc = expect(DESC), expect(OWN)
fav, base = P.argmax(1), P.mean(0)
top_p = P.gather(1, fav[:, None])[:, 0]
print(f"    a character's favourite next character: probability {float(top_p.mean()):.3f} on average; "
      f"own vector removed {float(P_noown.gather(1, fav[:, None]).mean()):.3f}, "
      f"descriptor part removed {float(P_nodesc.gather(1, fav[:, None]).mean()):.3f}")
print(f"    favourite unchanged: own vector removed {float((P_noown.argmax(1) == fav).double().mean()):.0%}, "
      f"descriptor part removed {float((P_nodesc.argmax(1) == fav).double().mean()):.0%}")
print("    (a) own clusters")
explained = 0
for n_, c in enumerate(own_clusters, 1):
    M = P[c].mean(0)
    y = int(torch.where(M >= 3 * base, M, torch.zeros_like(M)).argmax())
    tops = P[c].topk(3, dim=1).indices
    hits = int((tops == y).any(1).sum())
    a_, b_ = float(P[c, y].mean()), float(P_noown[c, y].mean())
    ok = hits >= 0.75 * len(c) and b_ <= a_ / 2
    explained += ok
    print(f"      O{n_} {''.join(CH[i] for i in c)} + {FULLCH[y]}: in the top 3 of {hits} of {len(c)}; mean probability "
          f"{a_:.3f}, own vectors removed {b_:.3f}, all characters {float(base[y]):.3f} -> "
          f"{'explained' if ok else 'not explained'}")
    print("          " + "; ".join(f"{CH[i]} " + " ".join(f"{FULLCH[t]}{float(P[i, t]):.2f}" for t in tt_)
                                    for i, tt_ in zip(c, tops.tolist())))
print(f"      explained: {explained} of {len(own_clusters)}")
i = AT["愛"]
print("    愛 and the six neighbours it was given: "
      + "; ".join(f"{CH[j]} " + " ".join(f"{FULLCH[t]}{float(P[j, t]):.2f}" for t in P[j].topk(3).indices.tolist())
                  for j in [i] + s.Lc[i].tolist()))
you = m.id["你"]
print("    probability of 你 next, with and without the own vector: "
      + "; ".join(f"{CH[j]} {float(P[j, you]):.2f} / {float(P_noown[j, you]):.2f}" for j in [i] + s.Lc[i].tolist())
      + f"; all characters {float(P[:, you].mean()):.2f} / {float(P_noown[:, you].mean()):.2f}")
print("    as the brief shows it (own cosine with 愛; rank in 愛's list; 你 next from the descriptor part alone, "
      "and from the full vector):")
for j in [i] + sorted(s.Lc[i].tolist(), key=lambda j: -float(s.b[i, j])):
    mine = ["-", "-"] if j == i else [f"{float(s.b[i, j]):+.2f}", str(int(RA[i, j]))]
    print(f"| {CH[j]} {GLOSS[CH[j]]} | {mine[0]} | {mine[1]} | {float(P_noown[j, you]):.2f} | {float(P[j, you]):.2f} |")
print("    (b) transplant: a donor's own vector, or a donor's descriptor part, put into another character")
rows = {k: [[] for _ in range(N)] for k in ("own", "desc", "none", "donor", "own_takes", "desc_takes")}
for k in range(5):
    d = shuffle(k)
    H_own, H_desc = expect(OWN[d] + DESC), expect(OWN + DESC[d])
    for x in (fav[d] != fav).nonzero().flatten().tolist():
        y = int(fav[d[x]])
        for key, val in (("own", H_own[x, y]), ("desc", H_desc[x, y]), ("none", P[x, y]),
                         ("donor", P[d[x], y]), ("own_takes", H_own[x].argmax() == y),
                         ("desc_takes", H_desc[x].argmax() == y)):
            rows[key][x].append(float(val))
use = [x for x in range(N) if rows["own"][x]]
mean_of = {k: torch.tensor([sum(v[x]) / len(v[x]) for x in use], dtype=torch.float64) for k, v in rows.items()}
g = torch.Generator().manual_seed(20261224)
boot = torch.randint(len(use), (2000, len(use)), generator=g)
diff = mean_of["own"] - mean_of["desc"]
bd = diff[boot].mean(1)
print(f"      cases {sum(len(v) for v in rows['own'])}, characters {len(use)}")
print(f"      probability of the donor's favourite: in the donor itself {float(mean_of['donor'].mean()):.3f}; "
      f"after a character with nothing swapped {float(mean_of['none'].mean()):.3f}; "
      f"with the donor's own vector {float(mean_of['own'].mean()):.3f}; "
      f"with the donor's descriptor part {float(mean_of['desc'].mean()):.3f}")
print(f"      own minus descriptor {float(diff.mean()):+.3f}, 95% interval {q(bd, .025):+.3f} to {q(bd, .975):+.3f} -> "
      + ("the habit travels with the own vector" if q(bd, .025) > 0 else
         "the habit travels with the descriptor part" if q(bd, .975) < 0 else "no clear winner"))
print(f"      the donor's favourite becomes the favourite: own vector {float(mean_of['own_takes'].mean()):.0%}, "
      f"descriptor part {float(mean_of['desc_takes'].mean()):.0%}")
print("    (c) pairs with the same favourite next character, and overlap of their expectations")
FI, FJ = UP
n_top = len(top_own)


def habits(P_):
    """Per pair: same favourite next character, and overlap of the two expectations."""
    f_ = P_.argmax(1)
    return ((f_[FI] == f_[FJ]).double(),
            torch.cat([torch.minimum(P_[i][None], P_[i + 1:]).sum(1) for i in range(N - 1)]))


def fates(own_cos, hi_, lo_):
    """Given neighbours (unordered pairs from the lists of (c)) by what the own vectors do to them."""
    v_ = own_cos[given_pairs]
    return {"pulled together": given_pairs[v_ >= hi_], "pushed apart": given_pairs[v_ <= lo_],
            "neither": given_pairs[(v_ < hi_) & (v_ > lo_)]}


where = torch.full((N, N), -1)
where[FI, FJ] = where[FJ, FI] = torch.arange(len(pb))
given_pairs = where[gi.flatten(), s.Lc.flatten()].unique()
same, ov = habits(P)
sets = {f"{n_top} closest own pairs": pb.topk(n_top).indices,
        f"{n_top} closest pairs of the descriptor part": pc.topk(n_top).indices,
        "all pairs": torch.arange(len(pb))}
sets |= {f"given neighbours, {k}": v for k, v in fates(pb, s.cut_b, floor).items()}
rnd = {k: [] for k in sets}
for seed in range(1000, 1020):
    X = torch.randn(N, 128, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    X = X / X.norm(dim=1, keepdim=True) * own_len
    rb, (rs, ro_) = pairs(cosine(X)), habits(expect(X + DESC))
    r_sets = [rb.topk(n_top).indices, pc.topk(n_top).indices, torch.arange(len(rb))]
    r_sets += fates(rb, q(rb, .99), q(rb, .01)).values()
    for k, idx_ in zip(sets, r_sets):
        rnd[k].append((float(rs[idx_].mean()), float(ro_[idx_].mean())))
print("      random = the same with her own vectors replaced by random directions of the same lengths, 20 draws")
for k, idx_ in sets.items():
    r_ = torch.tensor(rnd[k], dtype=torch.float64).mean(0)
    print(f"      {k:<44s} {int(same[idx_].sum())} of {len(idx_)} = {float(same[idx_].mean()):.0%}, "
          f"overlap {float(ov[idx_].mean()):.2f}   (random {float(r_[0]):.0%}, {float(r_[1]):.2f})")
print("      the closest own pairs and their favourites:")
v, o = pb.sort(descending=True)
print("      " + "  ".join(f"{CH[FI[r]]}→{FULLCH[fav[FI[r]]]} {CH[FJ[r]]}→{FULLCH[fav[FJ[r]]]};"
                           for r in o[:n_top].tolist()))
print("      relations of the atlas that survive in own, as pairs (own cosine, full cosine, favourites; ° = own class):")
hers = {}
for i in range(N):
    for k in range(K):
        if surv[i, k]:
            j = int(s.La[i, k])
            key = (min(i, j), max(i, j))
            hers[key] = hers.get(key, False) or not bool(led[i, k])
print(f"      {len(hers)} pairs: " + "  ".join(
    f"{CH[i]}-{CH[j]}{'°' if h_ else ''} {s.b[i, j]:.2f} {s.a[i, j]:.2f} →{FULLCH[fav[i]]}{FULLCH[fav[j]]};"
    for (i, j), h_ in sorted(hers.items(), key=lambda t_: -float(s.b[t_[0]]))))

print("X3. How given is given?")
ro = [overlap(Lraw, lists(cosine(RAW @ torch.randn(128, 128, dtype=torch.float64,
      generator=torch.Generator().manual_seed(k))))) for k in range(3000, 3020)]
print(f"    raw table's six nearest that stay after her projection: {overlap(Lraw, s.Lc):.2f}; "
      f"after 20 random projections: mean {sum(ro) / 20:.2f}, {min(ro):.2f} to {max(ro):.2f}")
dd_sum = float(s.dd.gather(1, s.La).sum())
raw2 = W["descriptors"][:, 2:].pow(2)
print(f"    descriptor·descriptor closeness over all relations: rows 0-95 {float(tt.gather(1, s.La).sum()) / dd_sum:.0%}, "
      f"rows 96-127 {float(cc.gather(1, s.La).sum()) / dd_sum:.0%}")
print(f"    rows 96-127 hold {float(raw2[96:].sum() / raw2.sum()):.0%} of the raw table's squared length and "
      f"{float(CC.pow(2).sum() / (CC.pow(2).sum() + CT.pow(2).sum())):.0%} after her projection")

# ---------------------------------------------------------------- the atlas
hdr("ATLAS")


def cell(i, k):
    """Plain = given, bold = survives in own (° = own class), ? = unclear."""
    t = f"{CH[s.La[i, k]]}{cosA[i, k]:.2f}".replace("0.", ".")
    if surv[i, k]:
        return f"**{t}**" if led[i, k] else f"**{t}°**"
    return t if led[i, k] else t + "?"


print("| character | notable (.48 and up) | ordinary |")
print("|---|---|---|")
for i in range(N):
    near = [k for k in range(K) if big[i, k]]
    far = [k for k in range(K) if not big[i, k]]
    print(f"| {CH[i]} {GLOSS[CH[i]]} | {' '.join(cell(i, k) for k in near)} | "
          f"{' '.join(cell(i, k) for k in far)} |")

name_of = {(bool(a), bool(b)): k for k, a, b in
           (("given", 1, 0), ("shared", 1, 1), ("own", 0, 1), ("unclear", 0, 0))}
with open(os.path.join(RUN, "atlas.tsv"), "w", encoding="utf8") as f:
    f.write("character\trank\tneighbour\tcos_full\tcos_own\tcos_descriptor_part\tcos_raw_table\t"
            "own_own\tdescriptor_descriptor\tcross\trank_own\trank_descriptor_part\trank_raw_table\tclass\n")
    for i in range(N):
        for k in range(K):
            j = int(s.La[i, k])
            f.write("\t".join([CH[i], str(k + 1), CH[j]] + [f"{float(x[i, j]):.4f}" for x in
                              (s.a, s.b, s.c, raw, s.oo, s.dd, s.cr)]
                              + [str(int(RB[i, j])), str(int(RC[i, j])), str(int(RR[i, j])),
                                 name_of[bool(led[i, k]), bool(surv[i, k])]]) + "\n")
with open(os.path.join(RUN, "lists.tsv"), "w", encoding="utf8") as f:
    f.write("id\tcharacter\tgloss\tfull\town\tdescriptor_part\traw_table\tunembed\tfavourite_next\n")
    for i in range(N):
        f.write("\t".join([str(i + 2), CH[i], GLOSS[CH[i]]]
                          + [" ".join(f"{CH[j]}{float(S[i, j]):.2f}" for j in L_[i].tolist()) for S, L_ in
                             ((s.a, s.La), (s.b, s.Lb), (s.c, s.Lc), (raw, Lraw), (une, Lune))]
                          + [f"{FULLCH[fav[i]]}{float(top_p[i]):.2f}"]) + "\n")
print(f"\nruntime {time.time() - T0:.0f} s")
print("END OF OUTPUT")
