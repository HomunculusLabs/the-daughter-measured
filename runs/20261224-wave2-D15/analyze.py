"""D15 — the descriptor table (run 20261224-wave2-D15).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
"""
import hashlib
import os
import resource
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True  # leave no files outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
sys.path.insert(0, RUN)
from tools.common import WDIR, load, poem  # noqa: E402
from sounds import SPECIAL, load_table  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

T0 = time.time()
SEED = 20261224
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
CUT = 0.3
CARD_TRAINABLE = 491520
D01_POEM = ("~月流亮一個，月色，曲，曲色也好了。這一年。你來了呀。我的唱著。我再愛。我知道你知道呢。"
            "你更愛呢。我更忘呢。你還要。還愛。我唱。你唱我。我唱聽。我唱。我唱。我唱。")
PARTICLES = set("了呢啊呀嗎吧啦嘛也兮的著過麼")

m = load(threads=1)
V, ID, W = m.vocab, m.id, m.W


# ---------- small helpers (no numpy in this venv) ----------
def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def hdr(s):
    print("\n" + "=" * 88 + f"\n{s}\n" + "=" * 88)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def ranks(x):
    """Average ranks, ties shared."""
    x = torch.as_tensor(x, dtype=torch.float64)
    _, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    return (cnt.cumsum(0) - (cnt - 1) / 2)[inv]


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def q(x, p):
    return float(torch.quantile(x, p))


def gen(extra=0):
    return torch.Generator().manual_seed(SEED + extra)


# ---------- gates ----------
print("D15 — the descriptor table (run 20261224-wave2-D15)")
with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()
if sha != SHA:
    print("BLOCKED: weights sha256 mismatch")
    sys.exit(1)
print(f"gate: weights sha256 {sha[:12]}... OK")

D = W["descriptors"]
TAGS, SND = D[:96], D[96:]
ON = TAGS > CUT


def members(r):
    return "".join(V[i] for i in torch.argsort(TAGS[r], descending=True).tolist() if bool(ON[r, i]))


top103 = "".join(V[i] for i in torch.argsort(D[103], descending=True)[:12].tolist())
ok = set(members(2)) == set("自吾我") and set(members(3)) == set("汝你君妳") \
    and set(top103) == set("愛待戴帶再在債太來才還百")
if not ok or poem(m, 1) != D01_POEM:
    print("BLOCKED: a wave-1 anchor does not reproduce", members(2), members(3), top103)
    sys.exit(1)
print("gate: D03's rows 2, 3 and 103 and D01's poem for seed 1 reproduce: OK")

# ======================================================================================
hdr("PART 1 — rows 0-95, the on/off tags")
# ======================================================================================
themes = {}
tp = os.path.join(RUN, "themes.tsv")
if os.path.exists(tp):
    for line in open(tp, encoding="utf8"):
        if line.strip() and not line.startswith("#"):
            k, name = line.rstrip("\n").split("\t")[:2]
            themes[int(k)] = name
for lab, block in (("rows 0-95", TAGS), ("rows 96-127", SND)):
    a = block.abs()
    print(f"{lab}: entries within 0.05 of zero {float((a < 0.05).double().mean()):.3f}, "
          f"within 0.10 {float((a < 0.10).double().mean()):.3f}, above {CUT} "
          f"{float((block > CUT).double().mean()):.3f}; largest row mean {float(block.mean(1).abs().max()):.1e}")
assert bool(ON.any(1).all()), "a tag row without members"
lo_on = torch.stack([TAGS[r][ON[r]].min() for r in range(96)])
hi_off = torch.stack([TAGS[r][~ON[r]].max() for r in range(96)])
lo_off = torch.stack([TAGS[r][~ON[r]].min() for r in range(96)])
gap = lo_on - hi_off
n_on = ON.sum(1)
print(f"cut {CUT}: smallest gap between lowest on and highest off value in a row {float(gap.min()):.2f}; "
      f"clean on/off rows (gap >= 0.30) {int((gap >= 0.30).sum())} of 96")
print(f"off values within a row differ by at most {float((hi_off - lo_off).max()):.1e}")
print(f"characters on per row: min {int(n_on.min())}, median {int(n_on.double().median())}, "
      f"max {int(n_on.max())}; on entries in all {int(n_on.sum())}")
per_char = ON.sum(0)
hist = Counter(per_char.tolist())
print("tags per character: " + "  ".join(f"{k}: {hist[k]}" for k in sorted(hist)))
print("characters without a tag: " + show("".join(V[i] for i in range(384) if per_char[i] == 0)))
print("\nrow  on  lowest on  highest off  members (strongest first)" + ("  | theme (my reading)" if themes else ""))
for r in range(96):
    print(f"{r:3d} {int(n_on[r]):3d}   {float(lo_on[r]):6.2f}     {float(hi_off[r]):6.2f}     {show(members(r))}"
          + (f"  | {themes[r]}" if r in themes else ""))

print("\nC1. Can the rows be rebuilt from the on/off pattern alone?")
n_c = per_char.clamp_min(1).double()
off_r = hi_off[:, None]
scaled = ((TAGS - off_r) * n_c.sqrt())[ON]
s_fit = float(scaled.median())
rebuilt = s_fit * ON.double() / n_c.sqrt()
rebuilt = rebuilt - rebuilt.mean(1, keepdim=True)
err1 = float((rebuilt - TAGS).abs().max())
print(f"  value = s * on / sqrt(tags of the character) - row mean: s = {s_fit:.6f} (spread of s over the "
      f"on entries {float(scaled.min()):.6f} to {float(scaled.max()):.6f}); largest error {err1:.1e}; "
      f"C1 {'holds' if err1 < 1e-5 else 'fails'}")
lifted = TAGS - off_r
print("  on value above the row's off value, by number of tags the character carries: " + "  ".join(
    f"{k}: {float(lifted[:, per_char == k][ON[:, per_char == k]].min()):.3f}-"
    f"{float(lifted[:, per_char == k][ON[:, per_char == k]].max()):.3f}" for k in sorted(hist) if k))
nt, ns = TAGS.norm(dim=0), SND.norm(dim=0)
CH = [i for i, c in enumerate(V) if c not in SPECIAL]
SP = [i for i, c in enumerate(V) if c in SPECIAL]
print(f"  length of the tag part over the 376 Chinese characters {float(nt[CH].min()):.3f} to "
      f"{float(nt[CH].max()):.3f}, of the sound part {float(ns[CH].min()):.3f} to {float(ns[CH].max()):.3f}")
print("  special tokens (tag part, sound part): " + "  ".join(
    f"{show(V[i])} {float(nt[i]):.3f}, {float(ns[i]):.3f}" for i in SP))

# ======================================================================================
hdr("PART 2 — rows 96-127 against pinyin (376 Chinese characters)")
# ======================================================================================
PY = load_table()
assert [V[i] for i in CH] == list(PY)
N = len(CH)
X = SND[:, CH].T
S = unit(X) @ unit(X).T


def codes(key):
    names = sorted({PY[V[i]][key] for i in CH}, key=str)
    return torch.tensor([names.index(PY[V[i]][key]) for i in CH]), names


R18, R18N = codes("r18")
R13, _ = codes("r13")
FIN, FINN = codes("fin")
INI, _ = codes("ini")
TONE, _ = codes("tone")
SYL, _ = codes("syl")
PYC, _ = codes("py")
I, J = torch.triu_indices(N, N, offset=1)
keep = SYL[I] != SYL[J]
I2, J2 = I[keep], J[keep]
rk = ranks(S[I2, J2])


def auc(lab):
    pos = lab[I2] == lab[J2]
    n1 = int(pos.sum())
    n0 = len(rk) - n1
    return float((rk[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), n1


# brute-force check of the AUC routine: 200,000 random (same-rhyme pair, other pair) draws
g = gen(1)
pos = (R18[I2] == R18[J2]).nonzero().flatten()
neg = (R18[I2] != R18[J2]).nonzero().flatten()
pa = S[I2, J2][pos[torch.randint(len(pos), (200000,), generator=g)]]
na = S[I2, J2][neg[torch.randint(len(neg), (200000,), generator=g)]]
brute = float((pa > na).double().mean() + 0.5 * (pa == na).double().mean())

print(f"pairs {len(I)}, of which same syllable (left out of the AUCs) {int((~keep).sum())}")
AUCS = {}
for lab, name in ((R18, "same rhyme class (18)"), (FIN, "same strict final (35)"),
                  (R13, "same song rhyme (13)"), (INI, "same initial (22)"), (TONE, "same tone (5)")):
    AUCS[name], n1 = auc(lab)
    print(f"  AUC {name:24s} {AUCS[name]:.3f}   ({n1} pairs)")
print(f"  check, rhyme-class AUC by 200,000 random draws: {brute:.3f}")
g = gen(2)
perm_auc = torch.tensor([auc(R18[torch.randperm(N, generator=g)])[0] for _ in range(1000)])
print(f"  1,000 shuffles of the rhyme labels: mean {float(perm_auc.mean()):.3f}, largest {float(perm_auc.max()):.3f}")
a18 = AUCS["same rhyme class (18)"]
h1 = [a18 >= 0.80, a18 > float(perm_auc.max()),
      a18 > AUCS["same initial (22)"] and a18 > AUCS["same tone (5)"]]
H1 = all(h1)
print(f"H1: (i) >= 0.80 {h1[0]}; (ii) above every shuffle {h1[1]}; (iii) above initial and tone {h1[2]} "
      f"-> {'PASS' if H1 else 'FAIL'}")

print("\nB2. mean similarity by how two characters are related")
same = lambda lab: lab[I] == lab[J]  # noqa: E731
rel = [("same syllable and tone", same(PYC)),
       ("same syllable, other tone", same(SYL) & ~same(PYC)),
       ("same strict final, other initial", same(FIN) & ~same(SYL)),
       ("same rhyme class, other medial", same(R18) & ~same(FIN)),
       ("different rhyme, same initial", ~same(R18) & same(INI)),
       ("different rhyme, same tone", ~same(R18) & same(TONE)),
       ("different rhyme", ~same(R18))]
sv = S[I, J]
for name, mask in rel:
    v = sv[mask]
    print(f"  {name:34s} n {len(v):6d}  mean {float(v.mean()):+.3f}  sd {float(v.std()):.3f}  "
          f"min {float(v.min()):+.3f}  max {float(v.max()):+.3f}")

print("\nB3. share of the variance of rows 96-127 explained (shuffled labels in brackets)")
Xc = X - X.mean(0)
tss = float(Xc.pow(2).sum())


def eta(lab, Y=Xc, total=tss):
    k = int(lab.max()) + 1
    cnt = torch.zeros(k, dtype=torch.float64).index_add_(0, lab, torch.ones(len(lab), dtype=torch.float64))
    sums = torch.zeros(k, Y.shape[1], dtype=torch.float64).index_add_(0, lab, Y)
    return float((sums.pow(2).sum(1) / cnt.clamp_min(1)).sum()) / total


g = gen(3)
for lab, name in ((R18, "rhyme class"), (FIN, "strict final"), (INI, "initial"), (TONE, "tone"),
                  (SYL, "syllable"), (PYC, "syllable + tone")):
    sh = sum(eta(lab[torch.randperm(N, generator=g)]) for _ in range(50)) / 50
    print(f"  {name:16s} {eta(lab):.3f} ({sh:.3f})")

print("\nB1. row by row: the 12 highest and 12 lowest characters")
g = gen(4)
draws = torch.stack([torch.randperm(N, generator=g)[:12] for _ in range(10000)])
iu, ju = torch.triu_indices(12, 12, offset=1)
null12 = (R18[draws][:, iu] == R18[draws][:, ju]).sum(1)
print(f"  same-rhyme pairs among 12 random characters (of 66): mean {float(null12.double().mean()):.1f}, "
      f"99th percentile {q(null12.double(), 0.99):.0f}, largest of 10,000 {int(null12.max())}")
read_top = read_bot = 0
for r in range(32):
    order = torch.argsort(X[:, r], descending=True)
    line = f"  {96 + r:3d}"
    for idx, lab in ((order[:12], "high"), (order.flip(0)[:12], "low")):
        n = int((R18[idx][iu] == R18[idx][ju]).sum())
        p = (1 + int((null12 >= n).sum())) / 10001
        good = p < 0.05 / 32
        cls, k = Counter(R18N[int(c)] for c in R18[idx]).most_common(1)[0]
        line += (f"  {lab} {''.join(V[CH[int(c)]] for c in idx)} {n:2d} pairs, {k:2d} {cls}"
                 f"{' *' if good else '  '}")
        if lab == "high":
            read_top += good
        else:
            read_bot += good
    print(line)
print(f"  * = p < 0.05/32. Rows readable as a rhyme: high end {read_top} of 32, low end {read_bot} of 32")

print("\nB4. characters with identical columns in rows 96-127 (largest difference < 1e-6)")
dist = (X[:, None] - X[None]).abs().amax(-1)
ident = dist[I, J] < 1e-6
hom, syl = same(PYC), same(SYL)
print(f"  identical pairs {int(ident.sum())}; my homophones (syllable + tone) {int(hom.sum())}; both "
      f"{int((ident & hom).sum())}; same syllable, tone ignored {int(syl.sum())}, of these identical "
      f"{int((ident & syl).sum())}")
nm = lambda k: f"{V[CH[int(I[k])]]}{V[CH[int(J[k])]]}"  # noqa: E731
print("  my homophones that are not identical: " + " ".join(nm(k) for k in (hom & ~ident).nonzero().flatten()))
print("  identical but not my homophones: " + " ".join(nm(k) for k in (ident & ~hom).nonzero().flatten()))
print(f"  tag similarity against sound similarity over all pairs: Pearson "
      f"{pearson((unit(TAGS[:, CH].T) @ unit(TAGS[:, CH].T).T)[I, J], sv):.3f}")

# ======================================================================================
hdr("PART 3 — do her stanzas rhyme? (400 poems, seeds 1..400, temp 0.85)")
# ======================================================================================
cp = os.path.join(RUN, "corpus.txt")
if os.path.exists(cp):
    poems = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(cp, encoding="utf8")]
    assert len(poems) == 400 and all(poems[s - 1] == poem(m, s) for s in (1, 2, 200, 400)), "stale corpus.txt"
else:
    poems = [poem(m, s) for s in range(1, 401)]
    with open(cp, "w", encoding="utf8") as f:
        f.writelines(p.replace("\n", "⏎") + "\n" for p in poems)
CI = {V[i]: k for k, i in enumerate(CH)}          # character -> index 0..375
FULL = set("。？！\n~")


def stanzas(text, breaks, closed_only=False):
    """Stanzas as lists of lines; a line is a list of (position in the text, character).
    closed_only leaves out a last stanza that no ~ closes."""
    out, st, cur = [], [], []
    for p, ch in enumerate(text):
        if ch in breaks:
            if cur:
                st.append(cur)
            cur = []
            if ch == "~":
                if st:
                    out.append(st)
                st = []
        elif ch in CI:
            cur.append((p, ch))
    if st and not closed_only:                      # `cur` at this point was cut off at 80: dropped
        out.append(st)
    return out


def build(seqs_of, lag=1, far=False, drop=frozenset()):
    """seqs_of(text) -> lists of characters. Returns per poem the pairs, and the same-character count."""
    pairs, n_all, n_same = [], 0, 0
    for text in poems:
        seen, here = set(), []
        for sq in seqs_of(text):
            idx = [(i, i + lag) for i in range(len(sq) - lag)] if not far else \
                [(i, j) for i in range(len(sq)) for j in range(i + 3, len(sq))]
            for i, j in idx:
                a, b = sq[i], sq[j]
                if a is None or b is None or a in drop or b in drop:
                    continue
                n_all += 1
                if a == b:
                    n_same += 1
                elif frozenset((a, b)) not in seen:
                    seen.add(frozenset((a, b)))
                    here.append((CI[a], CI[b]))
        pairs.append(here)
    return pairs, n_all, n_same


ends = lambda t: [[ln[-1][1] for ln in st] for st in stanzas(t, FULL)]  # noqa: E731
offdiag = 1 - torch.eye(N, dtype=torch.float64)
SAME18 = (R18[:, None] == R18[None]).double()


S_OFF, R_OFF = S * offdiag, SAME18 * offdiag


def expected(ca, cb, M_off):
    """Mean over all re-pairings of first and second members, same character left out."""
    return float(ca @ M_off @ cb) / float(ca.sum() * cb.sum() - ca @ cb)


def test(pairs, n_shuf=2000, boot=2000, salt=0):
    a = torch.tensor([x for ps in pairs for x, _ in ps])
    b = torch.tensor([y for ps in pairs for _, y in ps])
    out = dict(n=len(a), T=float(S[a, b].mean()), R=float(SAME18[a, b].mean()))
    g = gen(100 + salt)
    nt_, nr_ = [], []
    for _ in range(n_shuf):
        b2 = b[torch.randperm(len(b), generator=g)]
        k = a != b2
        nt_.append(S[a, b2][k].mean())
        nr_.append(SAME18[a, b2][k].mean())
    nt_, nr_ = torch.stack(nt_), torch.stack(nr_)
    out.update(T0=float(nt_.mean()), T95=q(nt_, 0.95), Tp=100 * float((nt_ < out["T"]).double().mean()),
               R0=float(nr_.mean()), R95=q(nr_, 0.95), Rp=100 * float((nr_ < out["R"]).double().mean()))
    ps = [k for k, p in enumerate(pairs) if p]
    CA = torch.zeros(len(ps), N, dtype=torch.float64)
    CB = torch.zeros(len(ps), N, dtype=torch.float64)
    sm, rm, cn = (torch.zeros(len(ps), dtype=torch.float64) for _ in range(3))
    for k, pi in enumerate(ps):
        for x, y in pairs[pi]:
            CA[k, x] += 1
            CB[k, y] += 1
            sm[k] += S[x, y]
            rm[k] += SAME18[x, y]
            cn[k] += 1
    ex, er = [], []
    for _ in range(boot):
        w = torch.bincount(torch.randint(len(ps), (len(ps),), generator=g), minlength=len(ps)).double()
        ca, cb, n = w @ CA, w @ CB, float(w @ cn)
        ex.append(float(w @ sm) / n - expected(ca, cb, S_OFF))
        er.append(float(w @ rm) / n - expected(ca, cb, R_OFF))
    ex, er = torch.tensor(ex), torch.tensor(er)
    out.update(dT=out["T"] - expected(CA.sum(0), CB.sum(0), S_OFF), dTlo=q(ex, 0.025), dThi=q(ex, 0.975),
               dR=out["R"] - expected(CA.sum(0), CB.sum(0), R_OFF), dRlo=q(er, 0.025), dRhi=q(er, 0.975))
    return out, a, b


prim, n_all, n_same = build(ends)
n_lines = sum(len(s) for t in poems for s in ends(t))
le = Counter(c for t in poems for s in ends(t) for c in s)
print(f"complete lines {n_lines} ({n_lines / 400:.1f} per poem); neighbouring lines in the same stanza {n_all}")
print("most common line-ends: " + "  ".join(f"{c} {k}" for c, k in le.most_common(15)))
top_share = sum(k for _, k in le.most_common(15)) / n_lines
print(f"  these 15 end {top_share:.3f} of all lines; {len(le)} different characters end a line")
aa = [CI[s[i]] for t in poems for s in ends(t) for i in range(len(s) - 1)]
bb = [CI[s[i + 1]] for t in poems for s in ends(t) for i in range(len(s) - 1)]
ca = torch.bincount(torch.tensor(aa), minlength=N).double()
cb = torch.bincount(torch.tensor(bb), minlength=N).double()
exp_same = float((ca * cb).sum() / (ca.sum() * cb.sum()))
print(f"same character at both ends: {n_same} of {n_all} = {n_same / n_all:.3f} (random pairing {exp_same:.3f}, "
      f"ratio {n_same / n_all / exp_same:.2f})")

res, A1, B1 = test(prim)
print(f"\nprimary test: {res['n']} pairs of different characters (each once per poem) from "
      f"{sum(bool(p) for p in prim)} poems")
print(f"  mean similarity T {res['T']:.4f}; shuffles: mean {res['T0']:.4f}, 95th percentile {res['T95']:.4f}; "
      f"T is above {res['Tp']:.1f}% of them")
print(f"  T minus its expected value {res['dT']:+.4f}  [95% {res['dTlo']:+.4f}, {res['dThi']:+.4f}]")
print(f"  pairs in the same rhyme class {res['R']:.4f}; shuffles: mean {res['R0']:.4f}, 95th percentile "
      f"{res['R95']:.4f}; above {res['Rp']:.1f}% of them")
print(f"  that share minus its expected value {res['dR']:+.4f}  [95% {res['dRlo']:+.4f}, {res['dRhi']:+.4f}]")
H2 = res["T"] > res["T95"]
print(f"H2: T above the 95th percentile of the shuffles -> {'PASS' if H2 else 'FAIL'}")

print("\nsensitivity: how much rhyme would the rule notice?")
cbw = torch.bincount(B1, minlength=N).double()
smallest = None
base_rate = res["R"]
for qq in (0.02, 0.05, 0.10, 0.20):
    g = gen(int(1000 * qq))
    hits, rates = 0, []
    for _ in range(200):
        b2 = B1.clone()
        for k in (torch.rand(len(B1), generator=g, dtype=torch.float64) < qq).nonzero().flatten().tolist():
            w = cbw * SAME18[A1[k]] * offdiag[A1[k]]
            if float(w.sum()) > 0:
                b2[k] = int(torch.multinomial(w, 1, generator=g))
        t = float(S[A1, b2].mean())
        rates.append(float(SAME18[A1, b2].mean()))
        nul = []
        for _ in range(200):
            b3 = b2[torch.randperm(len(b2), generator=g)]
            k = A1 != b3
            nul.append(S[A1, b3][k].mean())
        hits += t > q(torch.stack(nul), 0.95)
    print(f"  forced rhyme in {qq:.2f} of the pairs (same-rhyme share {sum(rates) / 200:.4f}): "
          f"noticed in {hits / 200:.3f} of 200 repeats")
    if smallest is None and hits / 200 >= 0.80:
        smallest = qq
print(f"  smallest share noticed at least 80% of the time: {smallest}")

print("\nsecondary versions of the same test")
SOFT = FULL | set("， ")


def with_poems(sub, fn):
    global poems
    old, poems = poems, sub
    try:
        return fn()
    finally:
        poems = old


VARS = [
    ("primary", lambda: build(ends)),
    ("V1 seeds 1..40 only", lambda: with_poems(poems[:40], lambda: build(ends))),
    ("V2 commas and spaces end lines too", lambda: build(
        lambda t: [[ln[-1][1] for ln in st] for st in stanzas(t, SOFT)])),
    ("V3 only ~ ends a line", lambda: build(
        lambda t: [[st[-1][-1][1] for st in stanzas(t, FULL, closed_only=True)]])),
    ("V4 lines two apart", lambda: build(ends, lag=2)),
    ("V5 particles left out", lambda: build(ends, drop=PARTICLES)),
    ("V6 same poem, three or more lines apart", lambda: build(
        lambda t: [[c for s in ends(t) for c in s]], far=True)),
    ("V7a first character of the line", lambda: build(
        lambda t: [[ln[0][1] for ln in st] for st in stanzas(t, FULL)])),
    ("V7b last but one character", lambda: build(
        lambda t: [[ln[-2][1] if len(ln) > 1 else None for ln in st] for st in stanzas(t, FULL)])),
]
print(f"  {'version':40s} {'pairs':>6s} {'T':>8s} {'shuffled':>8s} {'95th':>8s} {'above %':>8s}   "
      f"{'T - expected [95%]':26s} {'rhyme':>6s} {'shuffled':>8s} {'above %':>8s}")
VR = {}
for k, (name, fn) in enumerate(VARS):
    ps, na_, ns_ = fn()
    r = res if k == 0 else test(ps, salt=k)[0]
    VR[name] = r
    print(f"  {name:40s} {r['n']:6d} {r['T']:+8.4f} {r['T0']:+8.4f} {r['T95']:+8.4f} {r['Tp']:8.1f}   "
          f"{r['dT']:+.4f} [{r['dTlo']:+.4f}, {r['dThi']:+.4f}]  {r['R']:6.4f} {r['R0']:8.4f} {r['Rp']:8.1f}")

# ======================================================================================
hdr("VERDICT (rules from PREREG.md)")
# ======================================================================================
other = max(AUCS["same initial (22)"], AUCS["same tone (5)"])
verdict = ("SUPPORTED" if H1 and H2 else "PARTIALLY SUPPORTED" if H1 or H2 else
           "REFUTED" if other >= 0.80 else "NO STRUCTURE")
print(f"H1 (rows 96-127 group characters by rhyme): {'PASS' if H1 else 'FAIL'}")
print(f"H2 (neighbouring lines of her stanzas rhyme): {'PASS' if H2 else 'FAIL'}")
print(f"verdict: {verdict}")

# ======================================================================================
hdr("PART 4 — which tensors were frozen?")
# ======================================================================================
RAW = load_file(os.path.join(WDIR, "model.safetensors"))
total = sum(v.numel() for v in RAW.values())
frozen_n = total - CARD_TRAINABLE
print(f"numbers in the file {total:,}; the card counts {CARD_TRAINABLE:,} as trainable; left over {frozen_n:,}")
ways = {0: 1}
for v in RAW.values():
    new = dict(ways)
    for s0, c in ways.items():
        if s0 + v.numel() <= frozen_n:
            new[s0 + v.numel()] = new.get(s0 + v.numel(), 0) + c
    ways = new
print(f"ways to pick tensors that add up to {frozen_n:,}: {ways[frozen_n]:,}")
print(f"{'tensor':26s} {'shape':>12s} {'numbers':>8s} {'distinct':>9s} {'repeat share':>13s}")
rep = {}
for name in sorted(RAW, key=lambda n: (-RAW[n].numel(), n)):
    v = RAW[name].flatten()
    _, cnt = torch.unique(v, return_counts=True)
    rep[name] = float(cnt[cnt > 1].sum()) / len(v)
    print(f"{name:26s} {str(tuple(RAW[name].shape)):>12s} {len(v):8,d} {len(cnt):9,d} {rep[name]:13.4f}")
marked = [n for n in rep if rep[n] >= 0.50]
size = sum(RAW[n].numel() for n in marked)
rest = max(rep[n] for n in rep if n not in marked)
print(f"repeat share >= 0.50: {', '.join(sorted(marked))}; together {size:,} "
      f"({'exactly' if size == frozen_n else 'not'} the left-over number)")
print(f"highest repeat share among the other {len(rep) - len(marked)} tensors: {rest:.4f}")

print("\nwould training have kept the repeats? gradient of her loss on 8 x 128 characters of her own text")
texts = [m.encode(m.generate("~", 128, temperature=0.85, seed=1000 + k)) for k in range(1, 9)]
ids = torch.tensor(texts)
FZ = ["descriptors", "bias", "position.0", "position.1", "position.2"]
gm = object.__new__(type(m))
gm.W = dict(m.W)
for n in FZ:
    gm.W[n] = m.W[n].clone().requires_grad_(True)
gm.c, gm.vocab, gm.id = m.c, m.vocab, m.id
gm.embed = (gm.W["input.word"] + gm.W["input.meaning"] @ gm.W["descriptors"]).T
gm.unembed = (gm.W["output.word"] + gm.W["output.meaning"] @ gm.W["descriptors"]).T
lp = gm.forward(ids[:, :-1])
loss = -lp.gather(2, ids[:, 1:, None]).mean()
loss.backward()
print(f"  loss {float(loss.detach()):.3f} nats per character")


def split_share(groups):
    """groups: list of (values, gradients). Tied entries whose gradient no other tied entry shares."""
    tied = moved = 0
    for val, grad in groups:
        _, inv, cnt = torch.unique(val, return_inverse=True, return_counts=True)
        for k in (cnt > 1).nonzero().flatten():
            gk = grad[inv == k]
            _, c2 = torch.unique(gk, return_counts=True)
            tied += len(gk)
            moved += int((c2 == 1).sum())
    return tied, moved


offs = torch.arange(128)[:, None] - torch.arange(128)[None]
splits = {}
for n in FZ:
    G, Rv = gm.W[n].grad, RAW[n]
    if n == "descriptors":
        grp = [(Rv[r], G[r]) for r in range(128)]
        what = "same value in the same row"
    elif n == "bias":
        grp = [(Rv[:, c], G[:, c]) for c in range(384)]
        what = "same character, 128 positions"
    else:
        grp = [(Rv[offs == k], G[offs == k]) for k in range(127)]
        what = "same offset, cells in use"
    tied, moved = split_share(grp)
    splits[n] = moved / tied
    print(f"  {n:12s} {what:30s} tied entries {tied:6,d}; gradients would split {moved / tied:.4f}")

print("\nstructure of the marked tensors")
bias = RAW["bias"]
print(f"  bias: the 128 position rows are identical: {bool((bias == bias[:1]).all())}")
for n in FZ[2:]:
    y = W[n]
    x = torch.log1p((offs - 1).abs().double())
    low = offs >= 0
    sl = -float(((x[low] - x[low].mean()) @ (y[low] - y[low].mean())) / (x[low] - x[low].mean()).pow(2).sum())
    ic = float(y[low].mean() + sl * x[low].mean())
    print(f"  {n}: {abs(ic):.2f} - {sl:.2f} * ln(1 + |k - 1|), largest error {float((y - ic + sl * x)[low].abs().max()):.1e}"
          f" in the cells in use, {float((y - ic + sl * x)[~low].abs().max()):.1e} in the masked ones")

print("\nC2. what is the bias?")
b0 = W["bias"][0]
print(f"  sum of exp(bias) over the 384 characters {float(b0.exp().sum()):.6f}")
drops = (b0[1:] <= b0[:-1] + 1e-9)
print(f"  falls or stays level from one vocabulary rank to the next in {int(drops.sum())} of 383 steps; "
      f"distinct values {len(torch.unique(RAW['bias'][0]))}")
print("  first and last: " + "  ".join(f"{show(V[i])} {float(b0[i]):.3f}" for i in list(range(8)) + list(range(378, 384))))
own = Counter("".join(p[1:] for p in poems))
cnts = torch.tensor([float(own[c]) for c in V], dtype=torch.float64)
print(f"  Spearman with her own counts in the 400 poems, 376 Chinese characters: {spearman(b0[CH], cnts[CH]):.3f}")

print("\ninput.word and output.word")
rank_v = torch.tensor([float(i) for i in CH], dtype=torch.float64)
for n in ("input.word", "output.word"):
    ln_ = W[n].norm(dim=0)
    print(f"  {n:12s} repeat share {rep[n]:.4f}; Spearman of column length with vocabulary rank "
          f"{spearman(ln_[CH], rank_v):+.3f}; column length {float(ln_.min()):.3f} to {float(ln_.max()):.3f}")
cond = [size == frozen_n, min(splits.values()) >= 0.99, rest < 0.05]
settled = "SETTLED" if all(cond) else "NARROWED" if cond[0] else "OPEN"
print(f"\nfrozen question: (i) sizes add up {cond[0]}; (ii) ties would split >= 0.99 in each {cond[1]}; "
      f"(iii) all others below 0.05 {cond[2]} -> {settled}")

# ======================================================================================
hdr("SECONDARY — does she use the sound rows?")
# ======================================================================================
ids40 = torch.tensor([m.encode(p) for p in poems[:40]])


def nll(Dx, own_in=1.0, own_out=1.0):
    e, u = m.embed, m.unembed
    m.embed = (own_in * W["input.word"] + W["input.meaning"] @ Dx).T
    m.unembed = (own_out * W["output.word"] + W["output.meaning"] @ Dx).T
    with torch.no_grad():
        out = float(-m.forward(ids40[:, :-1]).gather(2, ids40[:, 1:, None]).mean())
    m.embed, m.unembed = e, u
    return out


def without(rows):
    D2 = D.clone()
    D2[rows] = 0
    return D2


base = nll(D)
print("U1. loss on her own 40 poems (nats per character)")
print(f"  intact {base:.3f}")
print(f"  sound rows 96-127 zeroed {nll(without(list(range(96, 128)))):.3f}  "
      f"(+{nll(without(list(range(96, 128)))) - base:.3f})")
g = gen(7)
third = [nll(without(torch.randperm(96, generator=g)[:32].tolist())) - base for _ in range(10)]
print(f"  32 random tag rows zeroed, 10 draws: mean +{sum(third) / 10:.3f}, from +{min(third):.3f} to +{max(third):.3f}")
print(f"  all 96 tag rows zeroed +{nll(without(list(range(96)))) - base:.3f}")
print(f"  own vectors (input.word, output.word) zeroed +{nll(D, 0.0, 0.0) - base:.3f}")
for side, M in (("input.meaning", W["input.meaning"]), ("output.meaning", W["output.meaning"])):
    part = lambda rows: float((M[:, rows] @ D[rows]).pow(2).sum())  # noqa: E731
    s_, t_ = part(slice(96, 128)), part(slice(0, 96))
    raw = float(SND.pow(2).sum() / D.pow(2).sum())
    print(f"  {side}: sound rows carry {s_ / (s_ + t_):.3f} of the projected descriptor's size "
          f"(in the raw table {raw:.3f})")

print("\nU2. swap the end of the previous line, watch the end of the next one")
pool = [CI[c] for c, k in le.items() if k >= 5]
slots = []
for text in poems:
    for st in stanzas(text, FULL):
        if len(st) >= 2:
            slots.append((text, st[0][-1][0], st[1][-1][0]))
            break
g = gen(8)
Q, SUBS = [], []
with torch.no_grad():
    for text, pa_, pb_ in slots:
        orig = CI[text[pa_]]
        cand = [c for c in pool if c != orig]
        subs = [cand[k] for k in torch.randperm(len(cand), generator=g)[:8].tolist()]
        row = m.encode(text[:pb_])
        batch = []
        for c in subs:
            r2 = list(row)
            r2[pa_] = CH[c]
            batch.append(r2)
        Q.append(m.forward(torch.tensor(batch))[:, -1].exp()[:, CH])
        SUBS.append(subs)
Q = torch.stack(Q)                                  # slots x 8 x 376
SUBS = torch.tensor(SUBS)
print(f"  {len(slots)} slots, 8 replacements each from {len(pool)} characters")


def boost(M):
    """M[x, c] = 1 if c counts as a partner of x. Partners exclude x itself."""
    Mx = (M * offdiag)[SUBS]                        # slots x 8 x 376: partners of replacement k
    num = (Q * Mx).sum(-1)                          # their probability after replacement k
    cross = torch.einsum("slc,skc->skl", Q, Mx)     # ... after replacement l
    part_kl = torch.gather(Mx, 2, SUBS[:, None, :].expand(-1, 8, -1))   # is l a partner of k?
    okl = (1 - part_kl) * (1 - torch.eye(8, dtype=torch.float64))
    den = (cross * okl).sum(-1) / okl.sum(-1).clamp_min(1)
    use = (okl.sum(-1) > 0).double()
    return float((num * use).sum() / (den * use).sum())


b_r = boost(SAME18)
g = gen(9)
nullb = []
for _ in range(200):
    lab = R18[torch.randperm(N, generator=g)]
    nullb.append(boost((lab[:, None] == lab[None]).double()))
nullb = torch.tensor(nullb)
own_num = torch.gather(Q, 2, SUBS[..., None]).squeeze(-1)
own_all = torch.gather(Q, 2, SUBS[:, None, :].expand(-1, 8, -1))    # [s, l, k]: prob of sub k after l
own_den = (own_all.sum(1) - own_num) / 7
CT = unit(TAGS[:, CH].T) @ unit(TAGS[:, CH].T).T
print(f"  boost for characters that rhyme with the replacement: {b_r:.3f} (label shuffles: mean "
      f"{float(nullb.mean()):.3f}, 2.5th to 97.5th percentile {q(nullb, 0.025):.3f} to {q(nullb, 0.975):.3f}, "
      f"largest {float(nullb.max()):.3f})")
print(f"  boost for the replacement itself: {float(own_num.sum() / own_den.sum()):.3f}")
print(f"  boost for characters close to it in tags: {boost((CT > 0.5).double()):.3f}")


# =====================================================================================
# EXPLORATORY — added after the preregistered results above had been seen (PREREG.md,
# Deviations). Nothing below feeds the verdict; the code above is unchanged.
# =====================================================================================
hdr("EXPLORATORY — added after the results above were seen, no effect on the verdict")

print("E1. rows 96-127 read as a pronunciation sheet")
A = torch.cat([2 * SND.T, torch.ones(384, 1, dtype=torch.float64)], 1)
y = -(SND ** 2).sum(0)
rho = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:32, 0]
B = SND + rho[:, None]                              # undo the last step, the row-mean subtraction
nb = B.norm(dim=0)
print(f"  before the last centring every column has length 0.5: min {float(nb.min()):.7f}, max {float(nb.max()):.7f}")
# column = 0.5 * unit(f - mean of f), the mean taken over 377 entries: the 376 characters and one
# entry shared by the 8 signs, which is 1 in row 127 and 0 elsewhere. So row 127 gives the scale.
z = B[:, CH] / (-B[31, CH] * 377)
F = z + z.sum(1, keepdim=True)
F[31] = 0
SHEET = torch.zeros(32, 384, dtype=torch.float64)
SHEET[:, CH] = (F * 100).round() / 100
SHEET[31, SP] = 1
print(f"  the values behind it are two-decimal numbers: largest distance from one {float((F - SHEET[:, CH]).abs().max()):.1e}; "
      f"different non-zero weights {len(torch.unique(SHEET[SHEET != 0]))}: "
      + " ".join(f"{float(v):.2f}" for v in torch.unique(SHEET[SHEET != 0])))


def rebuild_sound(sheet):
    mu = (sheet[:, CH].sum(1, keepdim=True) + sheet[:, [0]]) / 377
    c = sheet - mu
    c = 0.5 * c / c.norm(dim=0)
    return c - c.mean(1, keepdim=True)


err2 = float((rebuild_sound(SHEET) - SND).abs().max())
print(f"  rows 96-127 rebuilt from the sheet: largest error {err2:.1e}")
RH = SHEET[:19, CH]
pat = [tuple((96 + r, round(float(RH[r, k]), 2)) for r in range(19) if float(RH[r, k]) != 0) for k in range(N)]
groups = {}
for k in range(N):
    groups.setdefault(pat[k], Counter())[PY[V[CH[k]]]["fin"]] += 1
major = {}
for f in FINN:
    major[f] = Counter(pat[k] for k in range(N) if PY[V[CH[k]]]["fin"] == f).most_common(1)[0][0]
agree = sum(pat[k] == major[PY[V[CH[k]]]["fin"]] for k in range(N))
own_row = {p: max(p, key=lambda t: t[1]) for p in groups}
print(f"  rhyme rows 96-114: {len({r for r, w_ in own_row.values() if w_ == 1.0})} rows are the full-weight row of a rhyme; "
      f"characters whose rhyme agrees with my reading {agree} of {N}")
for p in sorted(groups, key=lambda p: own_row[p][0] + (0.5 if own_row[p][1] < 1 else 0)):
    fins = sorted(groups[p], key=lambda f: -groups[p][f])
    print(f"    {' '.join(fins):14s} {sum(groups[p].values()):3d} characters  "
          + "  ".join(f"row {r}: {w_:.2f}" for r, w_ in sorted(p, key=lambda t: -t[1])))
NAMES = {115: "lips (+) against back of the mouth (-)", 116: "starts with a full closure", 117: "hissing",
         118: "tongue curled back", 119: "nasal, or l and r", 120: "puff of air", 121: "i or ü in the final",
         122: "rounded lips, u or ü"}
for r in range(115, 123):
    d_ = {}
    for k in range(N):
        v = round(float(SHEET[r - 96, CH[k]]), 2)
        if v:
            d_.setdefault(v, Counter())[PY[V[CH[k]]]["ini" if r < 121 else "fin"]] += 1
    print(f"    row {r}, {NAMES[r]}: " + "; ".join(
        f"{v:+.2f} for " + " ".join(f"{x}" + (f" (only {n})" if n <= 1 else "") for x, n in c.most_common())
        for v, c in sorted(d_.items(), reverse=True)))
code = {}
for k in range(N):
    code[k] = tuple(int(float(SHEET[r - 96, CH[k]]) != 0) for r in (123, 124, 125, 126))
TN = {(1, 1, 1, 0): 1, (1, 0, 0, 0): 2, (0, 0, 1, 0): 3, (0, 1, 0, 0): 4, (0, 0, 0, 1): 5}
print("    tone rows: 123 is on for tones 1 and 2, 124 for 1 and 4, 125 for 1 and 3, 126 for toneless; characters per "
      "tone 1/2/3/4/none: " + "/".join(str(sum(TN[c] == t for c in code.values())) for t in (1, 2, 3, 4, 5)))
diff = [(V[CH[k]], PY[V[CH[k]]]["py"], TN[code[k]]) for k in range(N) if TN[code[k]] != PY[V[CH[k]]]["tone"]]
print(f"    tones agree with my reading for {N - len(diff)} of {N}; the sheet differs on: "
      + "  ".join(f"{c} (mine {p}, sheet tone {t})" for c, p, t in diff))
print("    toneless: " + "".join(V[CH[k]] for k in range(N) if TN[code[k]] == 5)
      + "; row 127 marks only " + show("".join(V[i] for i in range(384) if float(SHEET[31, i]) == 1)))
own_len = SHEET[:19, CH].pow(2).sum() / SHEET[:31, CH].pow(2).sum()
print(f"    share of the sheet's squared size in the rhyme rows {float(own_len):.3f}")

print("\nE2. can all 147,456 left-over numbers be rebuilt?")
unit_ = float(b0.exp().min())
cn = b0.exp() / unit_
u2 = float((b0.exp().sum()) / cn.round().sum())
cn = b0.exp() / u2
count = cn.round()
print(f"  bias = log(384 * count / total): counts are whole numbers to within {float((cn - count).abs().max()):.4f}; "
      f"total {int(count.sum()):,}; largest error of the rebuilt bias "
      f"{float((torch.log(384 * count / count.sum()) - b0).abs().max()):.1e}")
masked = torch.cat([W[n][offs < 0] for n in FZ[2:]])
print(f"  position tables: formula where they are used (errors above); hidden cells all equal "
      f"{float(masked.min()):.0f} ({len(torch.unique(masked))} distinct value)")
print(f"  largest error: tags {err1:.1e}, sound {err2:.1e}")

print("\nE3. what the bias says about her training text")
od = torch.argsort(count, descending=True).tolist()
print("  most common: " + "  ".join(f"{show(V[i])} {int(count[i]):,}" for i in od[:14]))
print("  rarest: " + "  ".join(f"{show(V[i])} {int(count[i])}" for i in od[-6:]))
print(f"  ~ occurs {int(count[ID['~']]):,} times: one every {float(count.sum() / count[ID['~']]):.0f} characters; "
      f"unknown characters (＊) are {float(count[1] / count.sum()):.3f} of it")

print("\nE4. the rhyme tests again on 1,600 fresh poems, seeds 401..2000")
cp2 = os.path.join(RUN, "corpus-fresh.txt")
if os.path.exists(cp2):
    fresh = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(cp2, encoding="utf8")]
    assert len(fresh) == 1600 and all(fresh[s - 401] == poem(m, s) for s in (401, 1200, 2000)), "stale corpus-fresh.txt"
else:
    fresh = [poem(m, s) for s in range(401, 2001)]
    with open(cp2, "w", encoding="utf8") as f:
        f.writelines(p.replace("\n", "⏎") + "\n" for p in fresh)
print(f"  {'version':40s} {'pairs':>6s} {'T':>8s} {'shuffled':>8s} {'95th':>8s} {'above %':>8s}   "
      f"{'T - expected [95%]':26s} {'rhyme':>6s} {'shuffled':>8s} {'above %':>8s}")
FR = {}
for k, (name, fn) in enumerate(VARS):
    if name.startswith("V1"):
        continue
    r = FR[name] = test(with_poems(fresh, fn)[0], salt=50 + k)[0]
    print(f"  {name:40s} {r['n']:6d} {r['T']:+8.4f} {r['T0']:+8.4f} {r['T95']:+8.4f} {r['Tp']:8.1f}   "
          f"{r['dT']:+.4f} [{r['dTlo']:+.4f}, {r['dThi']:+.4f}]  {r['R']:6.4f} {r['R0']:8.4f} {r['Rp']:8.1f}")
ps = with_poems(fresh, dict(VARS)["primary"])[0]
fa, fb = Counter(x for p in ps for x, _ in p), Counter(y for p in ps for _, y in p)
n_pairs = sum(len(p) for p in ps)
norm = sum(fa.values()) * sum(fb.values()) - sum(fa[x] * fb[x] for x in fa)
seen_ = Counter(frozenset(t) for p in ps for t in p)
kinds = {"two particles": [0, 0.0], "one particle": [0, 0.0], "no particle": [0, 0.0]}
allk = {k: [0, 0.0] for k in kinds}
ends_f = sorted(set(fa) | set(fb))
for i_, x in enumerate(ends_f):
    for y_ in ends_f[i_ + 1:]:
        e_ = n_pairs * (fa[x] * fb[y_] + fa[y_] * fb[x]) / norm
        o_ = seen_[frozenset((x, y_))]
        kd = list(kinds)[2 - (V[CH[x]] in PARTICLES) - (V[CH[y_]] in PARTICLES)]
        allk[kd][0] += o_
        allk[kd][1] += e_
        if int(R18[x]) == int(R18[y_]):
            kinds[kd][0] += o_
            kinds[kd][1] += e_
ob, ee = sum(v[0] for v in kinds.values()), sum(v[1] for v in kinds.values())
print(f"  main test, pairs that rhyme: {ob} seen, {ee:.0f} expected, {ob - ee:+.0f}. By kind: " + "; ".join(
    f"{k} {v[0]} against {v[1]:.0f} ({v[0] - v[1]:+.0f})" for k, v in kinds.items()))
print("  all pairs, rhyming or not: " + "; ".join(f"{k} {v[0]} against {v[1]:.0f}" for k, v in allk.items()))
dl = [frozenset((CI["的"], CI["了"]))][0]
print(f"  的 next to 了 alone: {seen_[dl]} against "
      f"{n_pairs * (fa[CI['的']] * fb[CI['了']] + fa[CI['了']] * fb[CI['的']]) / norm:.0f}")

print("\nE5. is the small effect of the sound rows just their small size?")
sz = TAGS.pow(2).sum(1)
goal = float(SND.pow(2).sum())
g = gen(11)
inc, rows_n = [], []
for _ in range(30):
    order = torch.randperm(96, generator=g)
    cs = sz[order].cumsum(0)
    k = int((cs - goal).abs().argmin()) + 1
    rows_n.append(k)
    inc.append(nll(without(order[:k].tolist())) - base)
inc = torch.tensor(inc)
print(f"  random tag rows of the same total size zeroed (30 draws, {min(rows_n)} to {max(rows_n)} rows): "
      f"+{float(inc.mean()):.3f} on average, middle 90% +{q(inc, 0.05):.3f} to +{q(inc, 0.95):.3f}; sound rows "
      f"+{nll(without(list(range(96, 128)))) - base:.3f}")

print("\nE6. does rhyme show in what she learned? AUC for same rhyme class, same pairs as H1")


def auc_of(M):
    s_ = (unit(M) @ unit(M).T)[I2, J2]
    r_ = ranks(s_)
    pos_ = R18[I2] == R18[J2]
    n1_ = int(pos_.sum())
    return float((r_[pos_].sum() - n1_ * (n1_ + 1) / 2) / (n1_ * (len(r_) - n1_)))


g = gen(12)
lab_null = []
s_iw = ranks((unit(W["input.word"].T[CH]) @ unit(W["input.word"].T[CH]).T)[I2, J2])
for _ in range(200):
    lab = R18[torch.randperm(N, generator=g)]
    pos_ = lab[I2] == lab[J2]
    n1_ = int(pos_.sum())
    lab_null.append(float((s_iw[pos_].sum() - n1_ * (n1_ + 1) / 2) / (n1_ * (len(s_iw) - n1_))))
lab_null = torch.tensor(lab_null)
for name, M in (("input.word (learned)", W["input.word"].T[CH]), ("output.word (learned)", W["output.word"].T[CH]),
                ("embed", m.embed[CH]), ("unembed", m.unembed[CH]), ("tag rows 0-95", TAGS[:, CH].T)):
    print(f"  {name:24s} {auc_of(M):.3f}")
print(f"  (label shuffles on input.word: 2.5th to 97.5th percentile {q(lab_null, 0.025):.3f} to {q(lab_null, 0.975):.3f})")

print("\nE7. is row 83 really 'words that open a line'? share of a character's uses that open a line, seeds 1..400")
first, other_ = Counter(), Counter()
for t in poems:
    for st in stanzas(t, FULL):
        for ln in st:
            first[ln[0][1]] += 1
            for _, ch in ln[1:]:
                other_[ch] += 1
used = [c for c in CI if first[c] + other_[c] >= 5]
shr = torch.tensor([first[c] / (first[c] + other_[c]) for c in used], dtype=torch.float64)
in83 = torch.tensor([bool(ON[83, ID[c]]) for c in used])
g = gen(13)
rnd = torch.stack([shr[torch.randperm(len(used), generator=g)[:int(in83.sum())]].mean() for _ in range(10000)])
print(f"  the {int(in83.sum())} members she uses at least 5 times: {float(shr[in83].mean()):.3f}; all {len(used)} characters "
      f"{float(shr.mean()):.3f}; random sets of the same size reach it in {float((rnd >= shr[in83].mean()).double().mean()):.4f} of draws")

with open(os.path.join(RUN, "sheet.tsv"), "w", encoding="utf8") as f:
    f.write("# recovered descriptor sheet: character, count behind the bias, tag rows that are on, sound values by row\n")
    for i in range(384):
        f.write("\t".join([show(V[i]), str(int(count[i])), ",".join(str(r) for r in range(96) if bool(ON[r, i])),
                           " ".join(f"{96 + r}:{float(SHEET[r, i]):g}" for r in range(32) if float(SHEET[r, i]) != 0)]) + "\n")

print("\nE8. the 唱-喚 link in the tags")
both = [r for r in range(96) if bool(ON[r, ID["唱"]]) and bool(ON[r, ID["喚"]])]
print("  shared: " + ", ".join(f"{r} {themes.get(r, '')}" for r in both))
print("  most tagged: " + "  ".join(f"{V[i]} {int(per_char[i])}" for i in torch.argsort(per_char, descending=True)[:6].tolist()))

print("\nE9. numbers above, rounded for the brief")
f0 = FR["primary"]
print(f"  400 poems: {100 * res['R']:.1f}% of the pairs rhyme, {100 * res['R0']:.1f}% of shuffled pairs; similarity "
      f"{res['T']:.3f}, shuffled {res['T0']:.3f}, bar {res['T95']:.3f}")
print(f"  1,600 fresh poems: {100 * f0['R']:.1f}% against {100 * f0['R0']:.1f}%; without particles "
      f"{100 * FR['V5 particles left out']['R']:.1f}% against {100 * FR['V5 particles left out']['R0']:.1f}%")
print(f"  same character at both ends: {100 * n_same / n_all:.1f}% against {100 * exp_same:.1f}%")
print(f"  a line-end swapped in makes its rhymes {100 * (b_r - 1):+.1f}% likelier (label shuffles {100 * (q(nullb, 0.025) - 1):+.1f}% to "
      f"{100 * (q(nullb, 0.975) - 1):+.1f}%) and itself {float(own_num.sum() / own_den.sum()):.1f} times as likely")
print(f"  length of the tag part {s_fit:.1f}, of the sound part {float(nb.max()):.1f}; characters with a tag {int((per_char > 0).sum())}; "
      f"marks {int(n_on.sum()):,}")

print("\nE10. set against OpenAI's report and stdlogits' row names (both as saved by run 20261224-wave2-D13)")
from math import comb  # noqa: E402
# section 4.3 of https://openai.com/index/surprising-agent-behavior-in-eim1/ : session name -> Chinese name
NAMES17 = {"Lead": "聲", "Averroes": "影", "Beauvoir": "梨", "Bohr": "枝", "Copernicus": "衣", "Darwin": "紙",
           "Faraday": "歌", "Fermat": "答", "Hilbert": "返", "Hooke": "月", "Hume": "暖", "Laplace": "樂",
           "Linnaeus": "等", "Popper": "盈", "Russell": "聽", "Turing": "玉", "Volta": "點"}
r48 = members(48)
hit = [c for c in NAMES17.values() if c in r48]
others = sorted(((sum(c in members(r) for c in NAMES17.values()), r) for r in range(96) if r != 48), reverse=True)
chance = sum(comb(17, k) * comb(N - 17, len(r48) - k) for k in range(len(hit), 18)) / comb(N, len(r48))
print(f"  row 48 marks {len(r48)} characters; of the 17 agents' Chinese names {len(hit)} are among them ({''.join(hit)}), not "
      f"{''.join(c for c in NAMES17.values() if c not in r48)}; chance of that many for {len(r48)} random characters {chance:.0e}")
print(f"  next best row holds {others[0][0]} of the 17 (row {others[0][1]}); second names in the report that row 48 marks too: "
      + "".join(c for c in "藍候花" if c in r48) + f"; 名 (name) itself {'名' in r48}")
print(f"  the report counts 1,689 training passages; ~ occurs {int(count[ID['~']]):,} times in the counts behind the bias")
print("  OpenAI's sampler page itself says: 491,520 trainable parameters / 1,689 excerpts")
print(f"  loss with all 128 descriptor rows zeroed +{nll(torch.zeros_like(D)) - base:.3f}, with her own learned vectors zeroed "
      f"+{nll(D, 0.0, 0.0) - base:.3f} (intact {base:.3f}, her own 40 poems)")
print("  even lines of the 8-line poem by an agent quoted in the report end on 時 絲 詩 時; their value in row 100: "
      + " ".join(f"{float(SHEET[4, ID[c]]):.2f}" for c in "時絲詩時"))
print("  stdlogits' names against mine, rows where I see a clear difference: 83 'temporal & recurring words', 84 'spatial & "
      "pronominal core'; on 48 'motif & imagery nouns', close to my first reading 'favourite images'")

print(f"\nruntime {time.time() - T0:.0f} s, peak RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
