"""D08 — 愛-centrality (run 20261224-wave2-D08).

Preregistered in PREREG.md beside this file. Every number the brief quotes is
printed here. Deterministic: same weights and seeds give the same output.
"""
import gzip
import hashlib
import json
import os
import sys
import time
from math import comb

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

T0 = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
POEMS, TOP, WIN, MIN_N, SEED = 1000, 50, 3, 20, 20261224
FIVE, SIX = "疼思夢念情", "疼思夢待念情"
PUNCT = "。，？！\n "

m = load(threads=1)
V, N, ID = m.vocab, len(m.vocab), m.id
A, YOU = ID["愛"], ID["你"]
CAND = [i for i in range(2, N) if i != A]  # ~ and ＊ are never candidates
POOL = torch.arange(2, N)
D = m.W["descriptors"]
OWN, TAB = m.W["input.word"].T, (m.W["input.meaning"] @ D).T
five, six = [ID[c] for c in FIVE], [ID[c] for c in SIX]


def fmt(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def chars(ids_):
    return "".join(fmt(int(i)) for i in ids_)


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


# ---------- statistics ----------
def ranks(x):
    """Average ranks (1 = smallest), ties shared."""
    x = torch.as_tensor(x, dtype=torch.float64)
    _, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def partial(a, b, z):
    ab, az, bz = spearman(a, b), spearman(a, z), spearman(b, z)
    return (ab - az * bz) / ((1 - az ** 2) * (1 - bz ** 2)) ** 0.5


def tail(k, a, b, n):
    """P(overlap >= k) for a random a-subset and a fixed b-subset of n."""
    return sum(comb(b, i) * comb(n - b, a - i) for i in range(k, min(a, b) + 1)) / comb(n, a)


def chance_band(a, b, n):
    """Smallest central range holding at least 95% of the overlap under chance."""
    pmf = [comb(b, i) * comb(n - b, a - i) / comb(n, a) for i in range(min(a, b) + 1)]
    lo, hi, below, above = 0, len(pmf) - 1, 0.0, 0.0
    while below + pmf[lo] <= 0.025:
        below += pmf[lo]
        lo += 1
    while above + pmf[hi] <= 0.025:
        above += pmf[hi]
        hi -= 1
    return lo, hi


class Space:
    """Cosine table plus 1-based neighbour ranks (self and ids 0, 1 pushed last)."""

    def __init__(self, name, X):
        self.name, self.X = name, X
        Y = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
        self.sim = Y @ Y.T
        s = self.sim.clone()
        s[:, :2] = -torch.inf
        s.fill_diagonal_(-torch.inf)
        self.order = s.argsort(dim=1, descending=True)
        self.rank = torch.empty_like(self.order)
        self.rank.scatter_(1, self.order, torch.arange(1, N + 1).repeat(N, 1))

    def top(self, i, n=TOP):
        return self.order[i, :n].tolist()

    def show(self, i, js):
        return " · ".join(f"{fmt(j)} {self.sim[i, j]:.2f}" for j in js)


F = Space("full", m.embed)
T = Space("table part", TAB)
O = Space("own part", OWN)
R = Space("raw table", D.T)
SPACES = [F, T, O, R]

# ---------- gates and corpus ----------
hdr("0. GATES, SPACES, CORPUS")
sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
if sha != SHA:
    blocked("weights sha256 mismatch")
print(f"gate: weights sha256 {sha[:8]}...{sha[-5:]} OK")
gap = float((OWN + TAB - m.embed).abs().max())
if gap > 1e-12:
    blocked(f"own part + table part differs from embed by {gap:.1e}")
print("gate: full = own part + table part (exact to 1e-12) OK")
PRIOR = {"full": "疼 0.64 · 思 0.48 · 夢 0.42 · 待 0.40 · 念 0.40 · 情 0.40",
         "raw table": "夢 0.55 · 親 0.47 · 戀 0.46 · 忘 0.37 · 意 0.37 · 情 0.36"}
for S in (F, R):
    if S.show(A, S.top(A, 6)) != PRIOR[S.name]:
        blocked(f"D04's {S.name} top-6 does not reproduce: {S.show(A, S.top(A, 6))}")
print("gate: D04's 愛 top-6 in embed and in the raw table reproduce in order at 2 decimals OK")

texts = [poem(m, s) for s in range(1, POEMS + 1)]
with open(os.path.join(RUN, "corpus.jsonl"), "w", encoding="utf8") as f:
    for s, t in enumerate(texts, 1):
        f.write(json.dumps({"seed": s, "text": t}, ensure_ascii=False) + "\n")
ids = torch.tensor([m.encode(t) for t in texts])
assert ids.shape == (POEMS, 81) and not bool((ids == 1).any())
for lo, hi, want in ((1, 20, "0.950"), (21, 200, "1.483")):
    got = sum(t.count("愛你") for t in texts[lo - 1:hi]) / (hi - lo + 1)
    if f"{got:.3f}" != want:
        blocked(f"愛你 per poem over seeds {lo}..{hi} is {got:.3f}, D06 has {want}")
print("gate: 愛你 per poem 0.950 (seeds 1..20) and 1.483 (seeds 21..200), as in D06 OK")

wrote = ids[:, 1:]  # the prompt ~ is not something she wrote


def near(a, w, M=ids):
    """True where some a sits 1..w positions away in the same poem."""
    hit = M == a
    out = torch.zeros_like(hit)
    for k in range(1, w + 1):
        out[:, k:] |= hit[:, :-k]
        out[:, :-k] |= hit[:, k:]
    return out[:, 1:]


def tally(a, w=WIN, rows=slice(None), M=ids):
    """Per character: times written, and times written with an a within w positions."""
    M = M[rows]
    n = torch.bincount(M[:, 1:].flatten(), minlength=N).double()
    k = torch.bincount(M[:, 1:][near(a, w, M)], minlength=N).double()
    return n, k


count, close = tally(A)
rate = close / count.clamp_min(1)
ELIG = [c for c in CAND if count[c] >= MIN_N]
el = torch.tensor(ELIG)
n_love = int(count[A])
more = sum(int(count[c] > count[A]) for c in range(N) if c != A)
print(f"spaces: full = m.embed; table part = projected descriptors; own part = input.word; "
      f"raw table = descriptors, no projection")
print(f"candidates: {len(CAND)} (ids 2..383 without 愛)")
print(f"corpus: {POEMS} poems, seeds 1..{POEMS}, temp 0.85, {wrote.numel()} written characters; "
      f"愛 written {n_love} times ({n_love / POEMS:.2f} per poem), {more} characters are more common")
others = [i for i in range(2, N) if i != A]
base = float(close[others].sum() / count[others].sum())
print(f"characters written at least once: {int((count[CAND] > 0).sum())} of {len(CAND)}; "
      f"eligible (at least {MIN_N} times): {len(ELIG)}")
print(f"base rate: {base:.1%} of all written characters other than 愛 and ~ have a 愛 within {WIN}")

# ---------- exact split of every cosine ----------
nn = m.embed.norm(dim=1)
Z = nn[:, None] * nn[None]
OO, DD = OWN @ OWN.T / Z, TAB @ TAB.T / Z
CR = F.sim - OO - DD
PULL = OO + CR  # everything in the cosine that involves input.word


def share(i, js):
    """Summed cosine of i with js, and the shares own·own, table·table, cross."""
    tot = float(F.sim[i, js].sum())
    return [tot] + [float(M[i, js].sum()) / tot for M in (OO, DD, CR)]


def overlap(S, i=A, n=TOP):
    return len(set(F.top(i, n)) & set(S.top(i, n)))


# ---------- primary ----------
hdr("1. PRIMARY — P1, P2, P3 AND THE VERDICT")
top50 = F.top(A)
tot, so, sd, sc = share(A, top50)
ov_t, ov_o = overlap(T), overlap(O)
p1 = sd >= 0.50 and ov_t > ov_o
print(f"P1 mostly given: over 愛's full top-{TOP} the cosine is {sd:.1%} descriptor·descriptor, "
      f"{so:.1%} own·own, {sc:.1%} cross")
print(f"   the table part alone recovers {ov_t} of the {TOP}, the own part alone {ov_o} "
      f"(chance {TOP * TOP / len(CAND):.1f})")
print(f"   needs >= 50% and table > own -> {'HOLDS' if p1 else 'FAILS'}")

surv = [c for c in five if int(O.rank[A, c]) <= TOP]
p2 = len(surv) <= 2
print(f"P2 survivors in the own part's top-{TOP}: {len(surv)} of 5 [{chars(surv) or 'none'}]   ranks: "
      + ", ".join(f"{fmt(c)} {int(O.rank[A, c])}" for c in five))
print(f"   chance: {5 * TOP / len(CAND):.2f} of 5 on average, 3 or more with probability "
      f"{tail(3, 5, TOP, len(CAND)):.3f}")
print(f"   needs <= 2 -> {'HOLDS' if p2 else 'FAILS'}")

rho = {S.name: spearman(S.sim[A, el], rate[el]) for S in SPACES}
odd, even = slice(0, None, 2), slice(1, None, 2)  # row 0 is seed 1
n1, k1 = tally(A, rows=odd)
n2, k2 = tally(A, rows=even)
both = torch.tensor([c for c in ELIG if n1[c] >= 5 and n2[c] >= 5])
half = spearman(k1[both] / n1[both], k2[both] / n2[both])
rel = 2 * half / (1 + half)
p3 = rel >= 0.60 and rho["full"] < 0.30
print(f"P3 neighbours are not company: Spearman(full cosine, rate within {WIN}) = {rho['full']:.3f} "
      f"over {len(ELIG)} characters")
print(f"   company ranking, odd against even seeds: Spearman {half:.3f} over {len(both)} characters, "
      f"Spearman-Brown {rel:.3f} (needs >= 0.60)")
print(f"   corrected for that noise the link would be {rho['full'] / rel ** 0.5:.3f}")
print(f"   needs < 0.30 with a reproducible ranking -> "
      f"{'HOLDS' if p3 else 'UNDECIDED (counts as not held)' if rel < 0.60 else 'FAILS'}")
held = sum((p1, p2, p3))
verdict = {3: "SUPPORTED", 0: "REFUTED"}.get(held, "PARTIALLY SUPPORTED")
print(f"VERDICT: {verdict} ({held} of 3 predictions hold)")

# ---------- S1 ----------
hdr("S1. THE LISTS — 愛's top-50 in each space")
for S in SPACES:
    js = S.top(A)
    print(f"{S.name}: {chars(js)}")
    print(f"   {S.show(A, js)}")
print(f"ranks of evening 1's five and 待 (of {len(CAND)}):")
for c in six:
    print(f"   {fmt(c)}  " + "   ".join(
        f"{S.name} {int(S.rank[A, c])} ({S.sim[A, c]:.2f})" for S in SPACES))
print("in the top-50 of each space, out of the five: " + ", ".join(
    f"{S.name} {sum(int(S.rank[A, c]) <= TOP for c in five)}" for S in SPACES))
print("each space's own top-1% mark (all pairs of different characters), and 愛's cosines above it:")
off = ~torch.eye(len(POOL), dtype=torch.bool)
for S in SPACES:
    mark = float(S.sim[POOL][:, POOL][off].quantile(0.99))
    above = [c for c in S.top(A) if S.sim[A, c] > mark]
    print(f"   {S.name:<10s} mark {mark:.2f}; {len(above)} above it [{chars(above) or 'none'}] "
          f"({len(CAND) / 100:.1f} expected)")

# ---------- S2 ----------
hdr("S2. HOW MUCH IS GIVEN")
print("split of 愛's summed cosine (full space):")
for lab, js in (("top-6", F.top(A, 6)), ("evening 1's five", five), (f"top-{TOP}", top50)):
    t_, a_, b_, c_ = share(A, js)
    print(f"   {lab:<17s} descriptor·descriptor {b_:.1%}, own·own {a_:.1%}, cross {c_:.1%} "
          f"(mean cosine {t_ / len(js):.2f})")
print("per character:")
for c in six:
    print(f"   愛-{fmt(c)}  cosine {F.sim[A, c]:.2f} = descriptor·descriptor {DD[A, c]:+.3f}  "
          f"own·own {OO[A, c]:+.3f}  cross {CR[A, c]:+.3f}   (descriptor share {DD[A, c] / F.sim[A, c]:.0%})")
print(f"overlap@{TOP} of the full list with: " + ", ".join(
    f"{S.name} {overlap(S)}" for S in (T, O, R)) + f"   (chance {TOP * TOP / len(CAND):.1f})")
pool = POOL.tolist()
sh = {i: share(i, F.top(i))[2] for i in pool}
ovs = {S.name: {i: overlap(S, i) for i in pool} for S in (T, O, R)}


def med(xs):
    return float(torch.tensor(list(xs), dtype=torch.float64).quantile(0.5))


lower = sum(sh[i] < sh[A] for i in pool if i != A)
print(f"base rate over all {len(pool)} characters, each with its own top-{TOP}:")
print(f"   descriptor share: median {med(sh.values()):.1%}, lowest {min(sh.values()):.1%}, "
      f"highest {max(sh.values()):.1%}; 愛 {sh[A]:.1%}, {lower} characters are lower "
      f"({lower / len(CAND):.1%})")
print(f"   reading: 愛 is {'less given than usual' if lower + 1 <= 0.10 * len(pool) else 'ordinary'}"
      f" (rule: among the lowest 10%)")
for S in (T, O, R):
    o_ = ovs[S.name]
    print(f"   overlap@{TOP} of full with {S.name}: median {med(o_.values()):.0f}, 愛 {o_[A]}, "
          f"{sum(o_[i] < o_[A] for i in pool if i != A)} characters are lower")
peers = sorted((c for c in CAND if count[c] > 0),
               key=lambda c: (abs(float((count[c] / count[A]).log())), c))[:20]
print(f"   the 20 characters closest to 愛 in corpus count ({chars(peers)}): median share "
      f"{med(sh[c] for c in peers):.1%}, {sum(sh[c] < sh[A] for c in peers)} of 20 lower than 愛")
ls = torch.tensor([sh[c] for c in ELIG], dtype=torch.float64)
print(f"   Spearman(descriptor share, corpus count) over the {len(ELIG)} eligible characters: "
      f"{spearman(ls, count[el]):.3f}")
print(f"   vector lengths: 愛 own part {OWN[A].norm():.2f}, table part {TAB[A].norm():.2f}; "
      f"medians {med(OWN[POOL].norm(dim=1).tolist()):.2f} and {med(TAB[POOL].norm(dim=1).tolist()):.2f}")
by_pull = sorted(CAND, key=lambda c: -float(PULL[A, c]))
near10, far10 = by_pull[:10], by_pull[-10:][::-1]
print("what input.word does to 愛's distances (own·own + cross):")
print("   pulled closest:   " + " · ".join(f"{fmt(c)} {PULL[A, c]:+.2f}" for c in near10))
print("   pushed furthest:  " + " · ".join(f"{fmt(c)} {PULL[A, c]:+.2f}" for c in far10))
print("   rank in the table part -> rank in full, for the raw table's top-6: " + ", ".join(
    f"{fmt(c)} {int(T.rank[A, c])}->{int(F.rank[A, c])}" for c in R.top(A, 6)))
print("   rank in the table part -> rank in full, for full's top-10: " + ", ".join(
    f"{fmt(c)} {int(T.rank[A, c])}->{int(F.rank[A, c])}" for c in F.top(A, 10)))

# ---------- S3 ----------
hdr("S3. WHAT THE TABLE SAYS ABOUT 愛")
tags = D[:96] > 0.3
print("tags 愛 carries (rows 0-95; all members, strongest first):")
for r in range(96):
    if bool(tags[r, A]):
        mem = [i for i in D[r].argsort(descending=True).tolist() if bool(tags[r, i])]
        print(f"   row {r} ({len(mem)} characters): {chars(mem)}")
dn = D.norm(dim=0)
sound = D[96:, A] @ D[96:] / (dn[A] * dn)
tagp = D[:96, A] @ D[:96] / (dn[A] * dn)
Mt, Ms = m.W["input.meaning"][:, :96] @ D[:96], m.W["input.meaning"][:, 96:] @ D[96:]
TT, SS = (Mt.T @ Mt)[A] / Z[A], (Ms.T @ Ms)[A] / Z[A]
MX = DD[A] - TT - SS
print("raw-table cosine = tag rows 0-95 + continuous rows 96-127; then the same split of the "
      "descriptor·descriptor term in full (mixed = tags against continuous):")
seen = []
for c in R.top(A, 10) + six:
    if c in seen:
        continue
    seen.append(c)
    shared = [r for r in range(96) if bool(tags[r, A] & tags[r, c])]
    print(f"   {fmt(c)}  raw {R.sim[A, c]:+.2f} = tags {tagp[c]:+.2f} + continuous {sound[c]:+.2f}   "
          f"full {DD[A, c]:+.3f} = tags {TT[c]:+.3f} + continuous {SS[c]:+.3f} + mixed {MX[c]:+.3f}   "
          f"shared tags: {','.join(map(str, shared)) or 'none'}")
wait = ID["待"]
print(f"待 prediction: continuous rows give {float(sound[wait] / R.sim[A, wait]):.0%} of its raw-table "
      f"cosine (needs > 50%) -> {'HOLDS' if sound[wait] / R.sim[A, wait] > 0.5 else 'FAILS'}")

# ---------- S4 ----------
hdr("S4. COMPANY IN DETAIL")
rk = sorted(ELIG, key=lambda c: (-float(rate[c]), -float(count[c]), c))
print("highest rate (share of the character's occurrences with a 愛 within 3; n = times written):")
print("   " + " · ".join(f"{fmt(c)} {rate[c]:.0%} (n {int(count[c])})" for c in rk[:15]))
print("the five and 待: " + " · ".join(
    f"{fmt(c)} {float(rate[c]):.0%} (n {int(count[c])}{'' if c in ELIG else ', not eligible'})" for c in six))
g = torch.Generator().manual_seed(SEED)
perm = torch.rand(10000, len(ELIG), generator=g, dtype=torch.float64).argsort(1)
ry = ranks(rate[el])
ry = (ry - ry.mean()) / (ry - ry.mean()).norm()
Np = torch.zeros(POEMS, N, dtype=torch.float64).scatter_add_(1, wrote, torch.ones_like(wrote).double())
Kp = torch.zeros(POEMS, N, dtype=torch.float64).scatter_add_(1, wrote, near(A, WIN).double())
draw = torch.randint(POEMS, (1000, POEMS), generator=g)
wt = torch.zeros(1000, POEMS, dtype=torch.float64).scatter_add_(1, draw, torch.ones(1000, POEMS, dtype=torch.float64))
Nb, Kb = (wt @ Np)[:, el], (wt @ Kp)[:, el]
company50 = set(rk[:TOP])
lo_, hi_ = chance_band(TOP, TOP, len(ELIG))
print(f"Spearman and overlap@{TOP} with the company ranking, {len(ELIG)} eligible characters "
      f"(overlap by chance {TOP * TOP / len(ELIG):.1f}, 95% range {lo_} to {hi_}):")
inside = []
for S in SPACES:
    x = S.sim[A, el]
    rx = ranks(x)
    rx = (rx - rx.mean()) / (rx - rx.mean()).norm()
    null = ry[perm] @ rx
    band = [float(null.quantile(q)) for q in (0.025, 0.975)]
    p = float((1 + (null.abs() >= abs(rho[S.name])).sum()) / 10001)
    boot = []
    for b in range(1000):
        ok = Nb[b] > 0
        boot.append(spearman(x[ok], Kb[b][ok] / Nb[b][ok]))
    boot = torch.tensor(boot, dtype=torch.float64)
    mine = [c for c in S.order[A].tolist() if c in set(ELIG)][:TOP]
    ov = len(set(mine) & company50)
    inside.append(band[0] <= rho[S.name] <= band[1] and lo_ <= ov <= hi_)
    print(f"   {S.name:<10s} Spearman {rho[S.name]:+.3f}, poem bootstrap [{boot.quantile(0.025):+.3f}, "
          f"{boot.quantile(0.975):+.3f}], shuffles [{band[0]:+.3f}, {band[1]:+.3f}] p {p:.4f}; "
          f"overlap@{TOP} {ov} (p {tail(ov, TOP, TOP, len(ELIG)):.3f})")
print(f"   'no structure' rule (all four inside both chance ranges): {'MET' if all(inside) else 'not met'}")
elig_near = [c for c in F.order[A].tolist() if c in set(ELIG)]
for lab, js in ((f"the {TOP} eligible characters nearest 愛 in full", elig_near[:TOP]),
                ("all other eligible characters", elig_near[TOP:])):
    print(f"   {lab}: 愛 within 3 in {float(close[js].sum() / count[js].sum()):.1%} of "
          f"{int(count[js].sum())} occurrences; median rate {med(rate[js].tolist()):.1%}")
both50 = [c for c in elig_near[:TOP] if c in company50]
print(f"   in both top-{TOP}s (full and company): {chars(both50)}")

print("robustness, Spearman(full cosine, company):")
x = F.sim[A]
print(f"   given corpus count (partial): {partial(x[el], rate[el], count[el]):+.3f}")
np_ = torch.tensor([c for c in ELIG if V[c] not in PUNCT])
print(f"   without punctuation: {spearman(x[np_], rate[np_]):+.3f} ({len(np_)} characters)")
line = []
for w in (1, 2, 5, 10):
    n_, k_ = tally(A, w)
    line.append(f"±{w} {spearman(x[el], (k_ / n_.clamp_min(1))[el]):+.3f}")
print("   other windows: " + ", ".join(line))
for q in (10, 50):
    e_ = torch.tensor([c for c in CAND if count[c] >= q])
    print(f"   at least {q} occurrences: {spearman(x[e_], rate[e_]):+.3f} ({len(e_)} characters)")
pos = (ids == A).nonzero()
W = torch.zeros(len(pos), N, dtype=torch.bool)
for k in range(-WIN, WIN + 1):
    t = pos[:, 1] + k
    ok = (t >= 0) & (t < ids.shape[1])
    if k:
        W[ok.nonzero()[:, 0], ids[pos[ok, 0], t[ok]]] = True
inwin = W.double().mean(0)
cd = torch.tensor(CAND)
raw50 = sorted(CAND, key=lambda c: (-float(inwin[c]), c))
print("   other reading, share of 愛's windows that contain the character: "
      + " · ".join(f"{fmt(c)} {inwin[c]:.0%}" for c in raw50[:10]))
print(f"      Spearman(full cosine, that share) {spearman(x[cd], inwin[cd]):+.3f} over {len(CAND)} "
      f"characters, partial given corpus count {partial(x[cd], inwin[cd], count[cd]):+.3f}; "
      f"overlap@{TOP} {len(set(raw50[:TOP]) & set(top50))} (chance {TOP * TOP / len(CAND):.1f})")
n40, k40 = tally(A, rows=slice(0, 40))
e40 = torch.tensor([c for c in CAND if n40[c] >= 5])
r40 = k40 / n40.clamp_min(1)
c40 = sorted(e40.tolist(), key=lambda c: (-float(r40[c]), -float(n40[c]), c))[:TOP]
f40 = [c for c in F.order[A].tolist() if c in set(e40.tolist())][:TOP]
print(f"   seeds 1..40 alone (愛 {int(n40[A])} times, at least 5 occurrences): "
      f"{spearman(x[e40], r40[e40]):+.3f} ({len(e40)} characters), overlap@{TOP} "
      f"{len(set(c40) & set(f40))} (chance {TOP * TOP / len(e40):.1f})")

strangers = []
for p_ in pool:
    if p_ != A:
        e_ = torch.tensor([c for c in ELIG if c != p_])
        strangers.append((spearman(F.sim[p_, e_], rate[e_]), p_))
sv = torch.tensor([s for s, _ in strangers], dtype=torch.float64)
print(f"specificity: other characters' cosine lists against 愛's company: mean {sv.mean():+.3f}, "
      f"sd {sv.std():.3f}; 愛's own list beats {int((sv < rho['full']).sum())} of {len(sv)} = "
      f"{float((sv < rho['full']).double().mean()):.1%}")
print("   best strangers: " + " · ".join(f"{fmt(c)} {s:+.2f}" for s, c in sorted(strangers, reverse=True)[:8]))
gen = {}
for a in [i for i in pool if count[i] >= 200]:
    n_, k_ = tally(a)
    e_ = torch.tensor([c for c in pool if c != a and n_[c] >= MIN_N])
    gen[a] = spearman(F.sim[a, e_], (k_ / n_.clamp_min(1))[e_])
gv = torch.tensor(list(gen.values()), dtype=torch.float64)
print(f"generality: {len(gen)} characters written at least 200 times, own list against own company: "
      f"median {gv.quantile(0.5):+.3f}, range {gv.min():+.3f} to {gv.max():+.3f}; "
      f"{int((gv >= 0.30).sum())} reach 0.30; 愛 {gen[A]:+.3f}, "
      f"{sum(v < gen[A] for k, v in gen.items() if k != A)} of {len(gen) - 1} others are lower")

# ---------- S5 ----------
hdr("S5. STAND-INS — the swap test")
ctx = [(int(p_), int(t)) for p_, t in (ids[:40] == A).nonzero()]
opts = torch.tensor([A] + CAND)
js_sum = torch.zeros(len(opts), dtype=torch.float64)
you = torch.zeros(len(opts), dtype=torch.float64)
worst = 0.0
for q, (p_, t) in enumerate(ctx):
    batch = ids[p_, :t + 1].repeat(len(opts), 1)
    batch[:, -1] = opts
    lp = m.forward(batch)[:, -1]
    if q < 5:  # gate: batched rows against single forwards
        for r in (0, 1, 200, 381):
            worst = max(worst, float((m.forward(batch[r:r + 1])[0, -1] - lp[r]).abs().max()))
        if worst > 1e-9:
            blocked(f"batched swap forward differs from single forwards by {worst:.1e}")
    P = lp.exp()
    M = (P + P[:1]) / 2
    js_sum += ((P * (P / M).log2()).sum(1) + (P[:1] * (P[:1] / M).log2()).sum(1)) / 2
    you += P[:, YOU]
print(f"gate: batched swap forward = single forwards (within 1e-9) OK")
JS = torch.zeros(N, dtype=torch.float64)
YP = torch.zeros(N, dtype=torch.float64)
JS[opts], YP[opts] = js_sum / len(ctx), you / len(ctx)
stand = sorted(CAND, key=lambda c: float(JS[c]))
print(f"{len(ctx)} contexts (every 愛 in seeds 1..40); divergence in bits, 愛 itself {JS[A]:.3f}")
print("   best stand-ins:  " + " · ".join(f"{fmt(c)} {JS[c]:.2f}" for c in stand[:15]))
print("   worst stand-ins: " + " · ".join(f"{fmt(c)} {JS[c]:.2f}" for c in stand[-8:]))
print(f"   median character {med(JS[cd].tolist()):.2f}; the five and 待: " + " · ".join(
    f"{fmt(c)} {JS[c]:.2f} (rank {stand.index(c) + 1})" for c in six))
sr = {S.name: spearman(S.sim[A, cd], -JS[cd]) for S in SPACES}
print("Spearman of closeness to 愛 with being a good stand-in, all 381 candidates "
      "(next to company, eligible characters):")
for S in SPACES:
    print(f"   {S.name:<22s} stand-in {sr[S.name]:+.3f}   company {rho[S.name]:+.3f}   "
          f"overlap@{TOP} with the best stand-ins {len(set(S.top(A)) & set(stand[:TOP]))}")
for lab, v in (("descriptor·descriptor", DD[A]), ("pull (own·own + cross)", PULL[A])):
    print(f"   {lab:<22s} stand-in {spearman(v[cd], -JS[cd]):+.3f}   "
          f"company {spearman(v[el], rate[el]):+.3f}")
print(f"   on the {len(ELIG)} eligible characters alone: full with stand-in "
      f"{spearman(F.sim[A, el], -JS[el]):+.3f}; stand-in with company {spearman(-JS[el], rate[el]):+.3f}")
gapr = sr["full"] - rho["full"]
print(f"reading: full with stand-in {sr['full']:+.3f} (needs >= 0.40), {gapr:+.3f} above company "
      f"(needs >= 0.20) -> {'neighbours are stand-ins, not company' if sr['full'] >= 0.40 and gapr >= 0.20 else 'rule not met'}")
yn, yf = float(YP[near10].mean()), float(YP[far10].mean())
print(f"takes 你: P(你 next) after 愛 {YP[A]:.1%}, median character {med(YP[cd].tolist()):.1%}")
print("   after the ten pulled closest:  " + " · ".join(f"{fmt(c)} {YP[c]:.0%}" for c in near10))
print("   after the ten pushed furthest: " + " · ".join(f"{fmt(c)} {YP[c]:.0%}" for c in far10))
print(f"   means {yn:.1%} and {yf:.1%}, ratio {yn / yf:.1f} (needs >= 2) -> "
      f"{'HOLDS' if yn >= 2 * yf else 'FAILS'}")
byyou = sorted(CAND, key=lambda c: -float(YP[c]))
print("   most followed by 你 when swapped in: " + " · ".join(f"{fmt(c)} {YP[c]:.0%}" for c in byyou[:15]))
print("   Spearman(P(你), closeness to 愛): " + ", ".join(
    f"{S.name} {spearman(S.sim[A, cd], YP[cd]):+.3f}" for S in SPACES)
    + f", pull {spearman(PULL[A, cd], YP[cd]):+.3f}")

# ---------- S6 ----------
hdr("S6. IS 愛 CENTRAL?")
for S in SPACES:
    deg = {j: int((S.rank[POOL, j] <= TOP).sum()) - int(S.rank[j, j] <= TOP) for j in pool}
    ahead = sum(deg[j] > deg[A] for j in pool)
    print(f"   {S.name:<10s} 愛 is in the top-{TOP} of {deg[A]} characters (50 on average); "
          f"{ahead} of {len(CAND)} characters are in more")

# ---------- S7 ----------
hdr("S7. CENTERED COSINE — subtract each space's mean vector (ids 2..383)")
oc, tc = OWN - OWN[POOL].mean(0), TAB - TAB[POOL].mean(0)
Fc, Tc, Oc = Space("full", oc + tc), Space("table part", tc), Space("own part", oc)
ct = Fc.top(A)
zc = Fc.X[A].norm() * Fc.X[ct].norm(dim=1)
sdc = float((tc[A] @ tc[ct].T / zc).sum() / Fc.sim[A, ct].sum())
otc, ooc = len(set(ct) & set(Tc.top(A))), len(set(ct) & set(Oc.top(A)))
sc5 = [c for c in five if int(Oc.rank[A, c]) <= TOP]
rc = spearman(Fc.sim[A, el], rate[el])
flips = [n for n, a, b in (("P1", p1, sdc >= 0.50 and otc > ooc), ("P2", p2, len(sc5) <= 2),
                           ("P3", p3, rel >= 0.60 and rc < 0.30)) if a != b]
print(f"P1 descriptor share {sdc:.1%}, table recovers {otc}, own {ooc}; P2 survivors {len(sc5)} of 5 "
      f"[{chars(sc5) or 'none'}]; P3 Spearman {rc:.3f}")
print(f"fragile predictions: {', '.join(flips) or 'none'}")

# ---------- X: exploratory, added after the first run (see PREREG.md, Deviations) ----------
hdr("X. EXPLORATORY — added after the first run; cannot move the verdict")
HALF, SCALE = m.c["width"] // 2, m.c["width"] ** 0.5
HEADS = [f"layers.{l}.heads.{h}" for l in range(m.c["layers"]) for h in range(m.c["heads"])]


@torch.no_grad()
def fast_poems(seeds, n=80, temp=0.85):
    """generate("~", n, temp, seed) for many seeds at once, keeping keys and values.
    Same arithmetic as daughter.py, one position at a time; valid while n < 128."""
    B, W_ = len(seeds), m.W
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    out = torch.zeros(B, n + 1, dtype=torch.long)
    keys = {k: torch.zeros(B, n, 2 * HALF, dtype=torch.float64) for k in HEADS + ["pointer"]}
    vals = {k: torch.zeros(B, n, 2 * HALF, dtype=torch.float64) for k in HEADS}
    before = {k: torch.zeros(B, HALF, dtype=torch.float64) for k in keys}

    def score(h, name, index, t):
        k = h @ W_[name + ".k"].T
        keys[name][:, t, :HALF], keys[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = h @ W_[name + ".q"].T
        return (keys[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / SCALE + W_[f"position.{index}"][t, :t + 1]

    for t in range(n):
        x = m.embed[out[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(m.c["heads"]):
                name = f"layers.{l}.heads.{i}"
                a = score(h, name, i, t).softmax(-1)
                vals[name][:, t] = h @ W_[name + ".v"].T
                add = add + (a[:, None] @ vals[name][:, :t + 1])[:, 0] @ W_[name + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W_[f"layers.{l}.first"].T).relu() @ W_[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ m.unembed.T + W_["bias"][t], score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
        lp = both[:, :N].scatter_add(1, out[:, :t + 1], both[:, N:]).log()
        lp[:, 1] = -torch.inf
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            out[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return out


FIRST, LAST, STEP = POEMS + 1, 20000, 250
same = sum(int((fast_poems(list(range(s, s + STEP))) == ids[s - 1:s - 1 + STEP]).all(1).sum())
           for s in range(1, POEMS + 1, STEP))
if same != POEMS:
    blocked(f"the cached generator reproduces only {same} of {POEMS} stock poems")
store = os.path.join(RUN, "corpus-fresh.jsonl.gz")
if not os.path.exists(store):
    made = torch.cat([fast_poems(list(range(s, s + STEP))) for s in range(FIRST, LAST + 1, STEP)])
    with open(store, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        for r in made.tolist():
            f.write((json.dumps(m.decode(r), ensure_ascii=False) + "\n").encode("utf8"))
with gzip.open(store, "rt", encoding="utf8") as f:
    big = torch.tensor([m.encode(json.loads(line)) for line in f])
assert big.shape == (LAST - FIRST + 1, 81)
probe = [FIRST + (k * 997) % len(big) for k in range(20)]
hits = sum(poem(m, s) == m.decode(big[s - FIRST].tolist()) for s in probe)
if hits != 20:
    blocked(f"only {hits} of 20 fresh poems match the stock generator")
print(f"X1. MORE POEMS: {len(big)} fresh ones, seeds {FIRST}..{LAST} "
      f"(cached generator reproduces {same} of {POEMS} stock poems, and 20 of 20 fresh ones checked)")
bn, bk = tally(A, M=big)
brate = bk / bn.clamp_min(1)
bbase = float(bk[others].sum() / bn[others].sum())
print(f"   {(LAST - FIRST + 1) * 80} characters, 愛 {int(bn[A])} times ({bn[A] / len(big):.2f} per poem); "
      f"base rate {bbase:.1%}")


def reliability(e, w=WIN):
    a_, b_ = tally(A, w, slice(0, None, 2), big), tally(A, w, slice(1, None, 2), big)
    e = torch.tensor([c for c in e.tolist() if a_[0][c] >= 5 and b_[0][c] >= 5])
    r = spearman(a_[1][e] / a_[0][e], b_[1][e] / b_[0][e])
    return 2 * r / (1 + r)


wide = torch.tensor([c for c in CAND if bn[c] >= 100])
blocks = len(big) // 100
blk = (torch.arange(len(big)) // 100)[:, None] * N + big[:, 1:]
Nq = torch.bincount(blk.flatten(), minlength=blocks * N).view(blocks, N).double()
Kq = torch.bincount(blk[near(A, WIN, big)], minlength=blocks * N).view(blocks, N).double()
draw = torch.randint(blocks, (1000, blocks), generator=torch.Generator().manual_seed(SEED))
wt = torch.zeros(1000, blocks, dtype=torch.float64).scatter_add_(1, draw, torch.ones(1000, blocks, dtype=torch.float64))
Nb, Kb = wt @ Nq, wt @ Kq
xrel = reliability(el)
xrho = {}
print(f"   same {len(ELIG)} characters, within {WIN}: Spearman-Brown {xrel:.3f} (needs >= 0.60)")
for S in SPACES:
    v = S.sim[A]
    xrho[S.name] = spearman(v[el], brate[el])
    boot = torch.tensor([spearman(v[el], Kb[b][el] / Nb[b][el].clamp_min(1)) for b in range(1000)], dtype=torch.float64)
    band = (ranks(brate[el]) - (len(ELIG) + 1) / 2)[perm] @ (ranks(v[el]) - (len(ELIG) + 1) / 2)
    band = band / ((ranks(brate[el]) - (len(ELIG) + 1) / 2).norm() * (ranks(v[el]) - (len(ELIG) + 1) / 2).norm())
    p = float((1 + (band.abs() >= abs(xrho[S.name])).sum()) / 10001)
    mine = [c for c in S.order[A].tolist() if c in set(ELIG)][:TOP]
    theirs = sorted(ELIG, key=lambda c: (-float(brate[c]), -float(bn[c]), c))[:TOP]
    ov = len(set(mine) & set(theirs))
    print(f"      {S.name:<10s} Spearman {xrho[S.name]:+.3f}, bootstrap [{boot.quantile(0.025):+.3f}, "
          f"{boot.quantile(0.975):+.3f}], shuffles [{band.quantile(0.025):+.3f}, {band.quantile(0.975):+.3f}] "
          f"p {p:.4f}; overlap@{TOP} {ov} (chance {TOP * TOP / len(ELIG):.1f}, p {tail(ov, TOP, TOP, len(ELIG)):.3f}); "
          f"all {len(wide)} characters written 100+ times {spearman(v[wide], brate[wide]):+.3f}")
print(f"   P3 on the fresh poems: {'decided' if xrel >= 0.60 else 'still undecided'}, Spearman "
      f"{xrho['full']:+.3f} is {'below' if xrho['full'] < 0.30 else 'at or above'} 0.30 "
      f"(after the fact, the verdict stays as printed above)")
print(f"   pull with company {spearman(PULL[A, el], brate[el]):+.3f}, descriptor·descriptor with company "
      f"{spearman(DD[A, el], brate[el]):+.3f}")
line = []
for w in (1, 2, 3, 5, 10):
    n_, k_ = tally(A, w, M=big)
    line.append(f"±{w} {spearman(F.sim[A, el], (k_ / n_.clamp_min(1))[el]):+.3f} (S-B {reliability(el, w):.2f})")
print("   full with company at other windows: " + ", ".join(line))
for w in (1, 10):
    n_, k_ = tally(A, w, M=big)
    r_ = k_ / n_.clamp_min(1)
    mine_ = spearman(F.sim[A, el], r_[el])
    st_ = []
    for p_ in pool:
        if p_ != A:
            e_ = torch.tensor([c for c in ELIG if c != p_])
            st_.append(spearman(F.sim[p_, e_], r_[e_]))
    st_ = torch.tensor(st_, dtype=torch.float64)
    print(f"      ±{w}: given corpus count {partial(F.sim[A, el], r_[el], bn[el]):+.3f}; strangers' lists mean "
          f"{st_.mean():+.3f}, sd {st_.std():.3f}, 愛's own list is above {float((st_ < mine_).double().mean()):.1%} of them; "
          f"table part {spearman(T.sim[A, el], r_[el]):+.3f}, own part {spearman(O.sim[A, el], r_[el]):+.3f}")
nb_ = torch.tensor([c for c in ELIG if V[c] not in PUNCT])
print(f"   within {WIN}, given corpus count {partial(F.sim[A, el], brate[el], bn[el]):+.3f}, "
      f"without punctuation {spearman(F.sim[A, nb_], brate[nb_]):+.3f}")
near_e, rest_e = elig_near[:TOP], elig_near[TOP:]
print(f"   median rate: the {TOP} nearest {med(brate[near_e].tolist()):.1%}, all other "
      f"{len(rest_e)} {med(brate[rest_e].tolist()):.1%}")
sv = []
for p_ in pool:
    if p_ != A:
        e_ = torch.tensor([c for c in ELIG if c != p_])
        sv.append(spearman(F.sim[p_, e_], brate[e_]))
sv = torch.tensor(sv, dtype=torch.float64)
print(f"   strangers' lists: mean {sv.mean():+.3f}, sd {sv.std():.3f}; 愛's own list beats "
      f"{int((sv < xrho['full']).sum())} of {len(sv)} = {float((sv < xrho['full']).double().mean()):.1%}")
g2 = {}
for a in gen:
    n_, k_ = tally(a, M=big)
    e_ = torch.tensor([c for c in ELIG + [A] if c != a])
    g2[a] = spearman(F.sim[a, e_], (k_ / n_.clamp_min(1))[e_])
gv = torch.tensor(list(g2.values()), dtype=torch.float64)
top_g = sorted(g2, key=lambda a: -g2[a])
print(f"   the same {len(g2)} characters, own list against own company: median {gv.quantile(0.5):+.3f}, "
      f"range {gv.min():+.3f} ({fmt(top_g[-1])}) to {gv.max():+.3f} ({fmt(top_g[0])}); "
      f"{int((gv >= 0.30).sum())} reach 0.30")
print("   the five and 待, 愛 within 3 (n = times written): " + " · ".join(
    f"{fmt(c)} {float(brate[c]):.1%} (n {int(bn[c])})" for c in six))
comp = sorted(wide.tolist(), key=lambda c: (-float(brate[c]), -float(bn[c]), c))[:12]
print("   top companions by rate (rank in full, of 381): " + " · ".join(
    f"{fmt(c)} {brate[c]:.0%} (n {int(bn[c])}, rank {int(F.rank[A, c])})" for c in comp))
where = (big == A).nonzero()
Wb = torch.zeros(len(where), N, dtype=torch.bool)
for k in range(-WIN, WIN + 1):
    t = where[:, 1] + k
    ok = (t >= 0) & (t < big.shape[1])
    if k:
        Wb[ok.nonzero()[:, 0], big[where[ok, 0], t[ok]]] = True
inb = Wb.double().mean(0)
rawb = sorted(CAND, key=lambda c: (-float(inb[c]), c))
print("   top companions by share of 愛's windows (rank in full): " + " · ".join(
    f"{fmt(c)} {inb[c]:.0%} ({int(F.rank[A, c])})" for c in rawb[:8]))
print(f"      Spearman(full, that share) {spearman(F.sim[A, cd], inb[cd]):+.3f} over {len(CAND)}, given "
      f"corpus count {partial(F.sim[A, cd], inb[cd], bn[cd]):+.3f}")
QIN = ID["親"]
qn = big[:, 1:80] == QIN
print(f"   親 is written {int(bn[QIN])} times; the next character is 愛 in "
      f"{float((big[:, 2:][qn] == A).double().mean()):.0%} of them")

print("X2. STAND-INS IN HER OWN RUNNING TEXT (fresh poems, nothing swapped)")
CH = 150


def profile(c, side):
    """Characters right after (side +1) or right before (side -1) each c she wrote."""
    return big[:, 2:][big[:, 1:80] == c] if side > 0 else big[:, :80][big[:, 1:] == c]


def freq(x):
    return torch.bincount(x, minlength=N).double() / len(x)


def js(P, Q):
    M_ = (P + Q) / 2
    f_ = lambda Z_: torch.where(Z_ > 0, Z_ * (Z_ / M_.clamp_min(1e-300)).clamp_min(1e-300).log2(), torch.zeros_like(Z_)).sum(-1)
    return (f_(P) + f_(Q)) / 2


def gap_to_love(c, side):
    x_ = profile(c, side)
    parts_ = [x_[i:i + CH] for i in range(0, min(len(x_), 40 * CH) - CH + 1, CH)]
    ref = freq(profile(A, side))
    return sum(float(js(freq(p_), ref)) for p_ in parts_) / len(parts_)


ok2 = [c for c in CAND if len(profile(c, 1)) >= CH and len(profile(c, -1)) >= CH]
e2 = torch.tensor(ok2)
after = torch.tensor([gap_to_love(c, 1) for c in ok2], dtype=torch.float64)
prior = torch.tensor([gap_to_love(c, -1) for c in ok2], dtype=torch.float64)
print(f"   {len(ok2)} characters with at least {CH} occurrences; divergence of 愛 from itself in such "
      f"chunks: after {gap_to_love(A, 1):.3f}, before {gap_to_love(A, -1):.3f}")
for lab, v in ((("what follows"), after), (("what comes before"), prior)):
    o_ = v.argsort().tolist()
    print(f"   closest to 愛 by {lab}: " + " · ".join(f"{fmt(ok2[i])} {v[i]:.2f}" for i in o_[:12])
          + f"   (median {med(v.tolist()):.2f})")
print("   Spearman with closeness to 愛 (follows / before / company, same characters):")
rows2 = [(S.name, S.sim[A]) for S in SPACES] + [("descriptor·descriptor", DD[A]), ("pull", PULL[A])]
got = {}
for lab, v in rows2:
    got[lab] = (spearman(v[e2], -after), spearman(v[e2], -prior), spearman(v[e2], brate[e2]))
    print(f"      {lab:<22s} {got[lab][0]:+.3f} / {got[lab][1]:+.3f} / {got[lab][2]:+.3f}")
g0, _, g2_ = got["full"]
print(f"   reading: follows {g0:+.3f} (needs >= 0.40), {g0 - g2_:+.3f} above company (needs >= 0.20) -> "
      f"{'confirmed in running text' if g0 >= 0.40 and g0 - g2_ >= 0.20 else 'not confirmed'}")
print(f"   swap test against running text: Spearman {spearman(JS[e2], after):+.3f}")
yshare = {c: float((profile(c, 1) == YOU).double().mean()) for c in ok2 + [A]}
print(f"   followed by 你 in her own text: 愛 {yshare[A]:.0%}; " + " · ".join(
    f"{fmt(c)} {yshare[c]:.0%}" for c in sorted(ok2, key=lambda c: -yshare[c])[:12])
    + f"; median {med(yshare[c] for c in ok2):.1%}; 夢 {yshare[ID['夢']]:.1%}, "
    + ", ".join(f"{ch} {yshare[ID[ch]]:.1%}" for ch in "情親戀意" if ID[ch] in yshare))
ys = torch.tensor([yshare[c] for c in ok2], dtype=torch.float64)
print("   Spearman(share followed by 你, closeness): " + ", ".join(
    f"{lab} {spearman(v[e2], ys):+.3f}" for lab, v in rows2))

print("X3. WHO DOES THE PULLING")
s_ = -JS[cd]
print(f"   stand-in score with pull given descriptor·descriptor {partial(PULL[A, cd], s_, DD[A, cd]):+.3f}; "
      f"with descriptor·descriptor given pull {partial(DD[A, cd], s_, PULL[A, cd]):+.3f}")
mineX, theirsX = (TAB @ OWN[A]) / Z[A], (OWN @ TAB[A]) / Z[A]
assert float((mineX + theirsX - CR[A]).abs().max()) < 1e-9
full50 = float(F.sim[A, top50].sum())
print(f"   top-{TOP} cross term {float(CR[A, top50].sum()) / full50:.1%} = 愛's own vector against their table part "
      f"{float(mineX[top50].sum()) / full50:.1%} + their own vectors against 愛's table part "
      f"{float(theirsX[top50].sum()) / full50:.1%}")
print("   for the ten pulled closest: " + " · ".join(
    f"{fmt(c)} {mineX[c]:+.2f}/{theirsX[c]:+.2f}/{OO[A, c]:+.2f}" for c in near10)
    + "   (愛's own vector / their own vector / own·own)")

print("X4. IS input.word NOISE?")
iu, ju = torch.triu_indices(len(POOL), len(POOL), offset=1)
osub, rsub = O.sim[POOL][:, POOL], R.sim[POOL][:, POOL]
rv = rsub[iu, ju]
obs = pearson(osub[iu, ju], rv)
g4 = torch.Generator().manual_seed(SEED)
nul = []
for _ in range(1000):
    q_ = torch.randperm(len(POOL), generator=g4)
    nul.append(pearson(osub[q_][:, q_][iu, ju], rv))
nul = torch.tensor(nul, dtype=torch.float64)
print(f"   correlation of own-part cosine with raw-table cosine over {len(rv)} pairs: {obs:+.4f}; 1000 shuffles: "
      f"mean {nul.mean():+.4f}, sd {nul.std():.4f}, furthest from zero {nul.abs().max():.4f} -> "
      f"{'not noise' if abs(obs) > float(nul.abs().max()) else 'not distinguishable from noise'} "
      f"({(obs - float(nul.mean())) / float(nul.std()):+.1f} sd; two-sided)")
ov_ = osub[iu, ju]
for lab, sel in (("the 1% of pairs closest in the raw table", rv >= rv.quantile(0.99)),
                 ("all other pairs", rv < rv.quantile(0.99))):
    print(f"      {lab}: mean own-part cosine {ov_[sel].mean():+.3f} ({int(sel.sum())} pairs)")
own50 = set(O.top(A))
en = []
for r in range(96):
    mem = [c for c in CAND if bool(tags[r, c])]
    h_ = len(own50 & set(mem))
    en.append((tail(h_, TOP, len(mem), len(CAND)), r, h_, len(mem)))
print("   table tags over-represented in 愛's own-part top-50 (best 4 of 96 rows, p uncorrected):")
for p_, r, h_, k_ in sorted(en)[:4]:
    mem = [i for i in D[r].argsort(descending=True).tolist() if bool(tags[r, i])]
    print(f"      row {r}: {h_} of 50, expected {TOP * k_ / len(CAND):.1f}, p {p_:.1e}, 愛 "
          f"{'has' if bool(tags[r, A]) else 'lacks'} it   [{chars(mem)}]")

print("X5. BOOKKEEPING")
for S in (R, T):
    miss = [c for c in top50 if c not in set(S.top(A))]
    print(f"   in full's top-50 but not in the {S.name}'s: {len(miss)} [{chars(miss)}]")
print(f"   in full's top-50 but in neither: {chars(c for c in top50 if c not in set(R.top(A)) | set(T.top(A)))}")
print(f"   夢 for scale: descriptor·descriptor {DD[A, ID['夢']]:.2f}, pull {PULL[A, ID['夢']]:+.2f}; "
      f"親: {DD[A, QIN]:.2f}, {PULL[A, QIN]:+.2f}; 忘: {DD[A, ID['忘']]:.2f}, {PULL[A, ID['忘']]:+.2f}")
deg = {j: int((R.rank[POOL, j] <= TOP).sum()) for j in pool}
print("   most central in the raw table (in how many top-50s): " + " · ".join(
    f"{fmt(j)} {deg[j]}" for j in sorted(pool, key=lambda j: -deg[j])[:6]))
nt = tags.sum(0)
print(f"   tags per character: 愛 {int(nt[A])}, median {med(nt[POOL].double().tolist()):.0f}, "
      f"{int((nt[POOL] > nt[A]).sum())} characters have more")
print(f"   with 待 counted, {sum(int(O.rank[A, c]) <= TOP for c in six)} of 6 are in the own part's top-{TOP} "
      f"(chance of 4 or more {tail(4, 6, TOP, len(CAND)):.4f})")
print("   per character: rank in full / table part / own part / raw table; descriptor share; divergence in the swap "
      "test (rank); 你 next when swapped in; followed by 你 in her own text; 愛 within 3 (fresh poems)")
for c in six + [QIN, ID["戀"], ID["喚"], ID["給"], ID["等"]]:
    own_ = profile(c, 1)
    print(f"      {fmt(c)}  {int(F.rank[A, c])} / {int(T.rank[A, c])} / {int(O.rank[A, c])} / {int(R.rank[A, c])}   "
          f"share {DD[A, c] / F.sim[A, c]:.0%}   swap {JS[c]:.2f} ({stand.index(c) + 1})   你 next {YP[c]:.0%}   "
          f"own text 你 {float((own_ == YOU).double().mean()):.0%}   愛 near {brate[c]:.1%} (n {int(bn[c])})")
pos_ = sum(m.W[f"position.{i}"].numel() for i in range(3))
print("   tensor sizes: " + ", ".join(f"{k} {m.W[k].numel()}" for k in ("descriptors", "input.word", "output.word", "bias"))
      + f", the three position tables together {pos_}; all {sum(v.numel() for v in m.W.values())}")

print("X6. HOW SPECIAL IS 愛-疼? (all pairs of different characters)")
pv = PULL[POOL][:, POOL][iu, ju]
x0, y0 = sorted((A - 2, ID["疼"] - 2))
at = int(((iu == x0) & (ju == y0)).nonzero())
print(f"   pull {pv[at]:+.2f}: {int((pv > pv[at]).sum())} of {len(pv)} pairs have more "
      f"({float((pv > pv[at]).double().mean()):.2%}); sd of the pull over all pairs {pv.std():.3f}")
print(f"   own-part cosine {ov_[at]:+.2f}: {int((ov_ > ov_[at]).sum())} pairs have more; among the "
      f"{int((rv >= rv[at]).sum())} pairs the raw table puts at least as close ({rv[at]:.2f}), "
      f"{int(((rv >= rv[at]) & (ov_ > ov_[at])).sum())} do")
bestp = pv.argsort(descending=True)[:20].tolist()
print("   the 20 pairs with the largest pull: " + " · ".join(
    f"{fmt(int(iu[i]) + 2)}{fmt(int(ju[i]) + 2)} {pv[i]:+.2f}" for i in bestp))

print("\nEND OF OUTPUT")
print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
