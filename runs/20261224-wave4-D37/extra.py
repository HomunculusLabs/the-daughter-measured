"""D37 extras, added after the first full run (PREREG.md, Deviations, E1 to E5). Nothing here touches the verdict.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python extra.py <scratch file written by crosscheck.py> | tee -a output.txt

--places prints only two rows of the E1 table, added after the last full run and put into output.txt that way.
The scratch file holds her chance of 月 at each of the 320,000 places, intact and with one part removed, computed
through stock forward. E1 and E4 only group those numbers; E2 and E5 add a few passes of their own.
"""
import gzip
import os
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
import torch  # noqa: E402
from tools.common import load  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_grad_enabled(False)
F64, BOOT = torch.float64, 2000
m = load(threads=1)
W, V, ID = m.W, m.vocab, m.id
MOON, SUI, NIAN = ID["月"], ID["歲"], ID["年"]
with gzip.open(os.path.join(RUN, "corpus-intact.txt.gz"), "rt", encoding="utf8") as f:
    TEXT = [ln.rstrip("\n").replace("⏎", "\n") for ln in f]
FULL = torch.tensor([m.encode(t) for t in TEXT])
X, NEXT = FULL[:, :80], FULL[:, 1:]
C = torch.load(sys.argv[1])
P0, N = C["intact"], len(X)
g = torch.Generator().manual_seed(20261224)
DRAWS = torch.zeros(BOOT, N, dtype=F64).scatter_add_(1, torch.randint(0, N, (BOOT, N), generator=g), torch.ones(BOOT, N, dtype=F64))
FOUR = {"table": "table", "m0": "layer-0 MLP", "m1": "layer-1 MLP", "ptr": "pointer"}


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def loss(k, mask):
    """1 - (average chance without the part / average chance with everything) at the masked places, with interval"""
    a, b = ((q * mask).sum(1) for q in (C[k], P0))
    d = 1 - (DRAWS @ a) / (DRAWS @ b)
    d = d[~d.isnan()]
    lo, hi = d.quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist()
    return 1 - float(a.sum() / b.sum()), lo, hi


def pct(t):
    return f"{100 * t[0]:+.1f}% [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"


hdr("E1 [exploratory]. HER REAL MOON PLACES (characters read at least 100 times)")
cur = torch.bincount(X.reshape(-1), minlength=384).double()
by = torch.zeros(384, dtype=F64).index_add_(0, X.reshape(-1), P0.reshape(-1))
mean = torch.where(cur >= 100, by / cur.clamp_min(1), torch.zeros(384, dtype=F64))
strong = [i for i in mean.argsort(descending=True).tolist() if float(mean[i]) >= 0.05]
places = mean.argsort(descending=True)[:12].tolist()
places += [i for i in (ID[c] for c in "。\n，的一年") if i not in places]
prv = torch.cat([torch.full_like(X[:, :1], -1), X[:, :-1]], 1)


def place(name, k):
    ls = {q: loss(q, k)[0] for q in (*FOUR, "own", "a0")}
    print(f"   {name}   {int(k.sum()):7,d}   {100 * float(P0[k].mean()):6.1f}%       {100 * float(P0[k].sum() / P0.sum()):5.1f}%            "
          + "      ".join(f"{100 * ls[q]:+6.1f}%" for q in FOUR) + f"   |   {100 * ls['own']:+6.1f}%              {100 * ls['a0']:+6.1f}%       | {FOUR[max(FOUR, key=ls.get)]}")


HEAD = "after     read   chance of 月   share of all   loss without: table   layer-0 MLP   layer-1 MLP   pointer | learned input vectors   layer-0 attention | first of the four"
QUEUE2 = [("夜", X == ID["夜"]), ("我是", (X == ID["是"]) & (prv == ID["我"]))]
if "--places" in sys.argv:                              # added last (PREREG.md); a full run prints these two inside E1
    print("the queue's other two places:\n" + HEAD)
    for name, k in QUEUE2:
        place(name, k)
    sys.exit()
print(HEAD)
for b in places:
    place(show(b), X == b)
for name, k in QUEUE2:
    place(name, k)
pool = torch.stack([X == b for b in strong]).any(0)
print(f"the {len(strong)} places with a chance of 5% or more, pooled ({' '.join(show(b) for b in strong)}; {int(pool.sum()):,} places, chance {100 * float(P0[pool].mean()):.1f}%):")
for q, name in {**FOUR, "own": "learned input vectors", "a0": "layer-0 attention"}.items():
    print(f"   without the {name:22s} loss {pct(loss(q, pool))}")
above = [b for b in range(384) if cur[b] >= 100 and float(mean[b]) > float(P0.mean())]
tops = [max(FOUR, key=lambda q: loss(q, X == b)[0]) for b in above]
print(f"characters after which 月 is likelier than on average ({100 * float(P0.mean()):.2f}%): {len(above)}; first of the four parts there: "
      + ", ".join(f"{n} {tops.count(q)}" for q, n in FOUR.items()))

hdr("E2 [exploratory]. NO LAYERS AT ALL (input vector of the character just read, straight to the output vectors and the count)")
E_T, E_O = (W["input.meaning"] @ W["descriptors"]).T, W["input.word"].T
U_T, U_O = (W["output.meaning"] @ W["descriptors"]).T, W["output.word"].T


def direct(E):
    return (rms_norm(E) @ m.unembed.T + W["bias"][0]).softmax(-1)


Q, QT, QO = direct(m.embed), direct(E_T), direct(E_O)
SUM = torch.zeros(384, 384, dtype=F64)
for k in range(0, N, 100):
    SUM.index_add_(0, X[k:k + 100].reshape(-1), m.forward(X[k:k + 100]).exp().reshape(-1, 384))
R = SUM / cur.clamp_min(1)[:, None]
print("after   her chance of 月   no layers   no layers, input vector's table part only   learned part only")
for c in "冬歲明日玉年夜是~":
    b = ID[c]
    print(f"   {c}       {100 * float(R[b, MOON]):6.2f}%       {100 * float(Q[b, MOON]):6.2f}%                {100 * float(QT[b, MOON]):6.2f}%                         {100 * float(QO[b, MOON]):6.2f}%")


def ranks(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), dtype=v.dtype)
    return r


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / a.norm() / b.norm())


ok = cur >= 100
print(f"over the {int(ok.sum())} characters she reads at least 100 times, her chance of 月 against the one without layers: rank correlation "
      f"{corr(ranks(R[ok, MOON]), ranks(Q[ok, MOON])):+.3f}")
marks = [ID[c] for c in "~。，？！\n ＊"]
pairs = []
for c in range(384):
    if c not in marks and c != MOON:
        col = torch.where(cur >= 200, R[:, c], torch.zeros(384, dtype=F64))
        if float(col.max()) >= 0.10:
            pairs.append((int(col.argmax()), c))
kept = torch.tensor([float(Q[b, c] / R[b, c]) for b, c in pairs], dtype=F64)
mine = float(Q[SUI, MOON] / R[SUI, MOON])
q = kept.quantile(torch.tensor([0.1, 0.5, 0.9], dtype=F64)).tolist()
print(f"no layers against her own chance, after 歲: {mine:.2f} of it; the {len(pairs)} other characters after their best context: 10% point {q[0]:.2f}, median {q[1]:.2f}, 90% point {q[2]:.2f}; "
      f"{int((kept < mine).sum())} of them keep less than 月 does")

hdr("E3 [exploratory]. THE DIRECT PUSH TOWARD 月, SPLIT INTO GIVEN AND LEARNED ON BOTH SIDES")
du_t, du_o = U_T[MOON] - U_T.mean(0), U_O[MOON] - U_O.mean(0)
print("after   table to table   table to learned   learned to table   learned to learned   together (nats, no layers in between)")
for c in "冬歲明日年夜~":
    b = ID[c]
    s = (m.embed[b].pow(2).mean() + 1e-6).sqrt()
    t = [float(a @ d / s) for a in (E_T[b], E_O[b]) for d in (du_t, du_o)]
    print(f"   {c}        {t[0]:+6.2f}            {t[1]:+6.2f}             {t[2]:+6.2f}              {t[3]:+6.2f}               {sum(t):+6.2f}")

hdr("E4 [exploratory]. WHY LAYER-0 ATTENTION HOLDS 月 BACK AFTER 歲 (by the character before the 歲)")
at = X == SUI
print("before 歲        places   chance of 月   without layer-0 attention    what she wrote next: 月, 歲")
for name, k in (("歲", at & (prv == SUI)), ("年", at & (prv == NIAN)), ("anything else", at & (prv != SUI) & (prv != NIAN)), ("all", at)):
    nx = NEXT[k]
    print(f"   {name:12s} {int(k.sum()):6,d}      {100 * float(P0[k].mean()):6.2f}%          {100 * float(C['a0'][k].mean()):6.2f}%                       "
          f"{100 * float((nx == MOON).double().mean()):5.1f}%, {100 * float((nx == SUI).double().mean()):5.1f}%")

hdr("E5 [exploratory]. STRAIGHT TO THE OUTPUT, OR THROUGH THE LAYERS? (one half of every input vector cut on one of the two ways)")
E = m.embed


def two_ways(layers_read, goes_straight):
    """Chance of 月 at every place when the layers read one set of input vectors and another goes straight to the output."""
    out = []
    for k in range(0, N, 100):
        ids = X[k:k + 100]
        x = start = layers_read[ids]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(m.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms_norm(x - start + goes_straight[ids])
        both = torch.cat([x @ m.unembed.T + W["bias"][:80], m._scores(x, "pointer", m.c["heads"])], -1).softmax(-1)
        out.append(both[..., MOON] + (both[..., 384:] * (ids == MOON)[:, None, :]).sum(-1))
    return torch.cat(out)


WAYS = {"table": E_O, "learned": E_T}
for half, rest in WAYS.items():
    C[half + ", straight way only"], C[half + ", what the layers read only"] = two_ways(E, rest), two_ways(rest, E)
gap = max(float((two_ways(E, E) - P0).abs().max()), float((two_ways(E_O, E_O) - C["table"]).abs().max()))
print(f"check: cutting neither way gives her own chance, cutting both gives the table's removal: largest gap {gap:.1e}")
GROUPS = {"the four": (X == SUI) | (X == ID["夜"]) | (X == NIAN) | ((X == ID["是"]) & (prv == ID["我"])), "歲": X == SUI,
          "冬": X == ID["冬"], "明": X == ID["明"], "日": X == ID["日"], f"the {len(strong)} strongest": pool, "~": X == ID["~"]}
print("loss of 月 when it is cut          " + "".join(f"{c:28s}" for c in GROUPS))
for half, whole in (("table", "table"), ("learned", "own")):
    for name, key in ((f"{half} half, both ways", whole), (f"{half} half, straight way only", half + ", straight way only"),
                      (f"{half} half, layers only", half + ", what the layers read only")):
        print(f"   {name:32s}" + "".join(f"{pct(loss(key, k)):28s}" for k in GROUPS.values()))
