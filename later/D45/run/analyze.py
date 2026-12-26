"""D45 — why is the census loud at stanza openings? (run 20261224-wave6-D45)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

--smoke runs the same code on 60 other poems, only to catch crashes. Progress goes to progress.log. The poems are kept in
corpus.txt.gz and the pairs in pairs.tsv, for crosscheck.py.
"""
import gzip
import hashlib
import math
import os
import sys
import time

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402  (also puts daughter.py on sys.path)
from daughter import Daughter, rms_norm  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SMOKE = "--smoke" in sys.argv
F64, INF = torch.float64, torch.inf
SEEDS = list(range(9101, 9161)) if SMOKE else list(range(4500001, 4502001))
N, LEN, TEMP, BOOT, SEED, CHUNK = len(SEEDS), 80, 0.85, 2000, 20261224, 50
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
WEIGHTS = os.path.join(WDIR, "model.safetensors")
D39 = os.path.join(LANE, "runs", "20261224-wave5-D39", "corpus-intact.txt.gz")
SHEET = os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv")
PROGRESS = os.path.join(RUN, "progress-smoke.log" if SMOKE else "progress.log")

m = load(threads=1)
W, V, ID = m.W, m.vocab, m.id
CONFIG = {"config": m.c, "vocab": m.vocab}
WIDTH, HALF, HEADS, NV = m.c["width"], m.c["width"] // 2, m.c["heads"], m.c["vocab"]
TILDE, STAR, STOP, BREAK = 0, 1, ID["。"], ID["\n"]
assert ID["~"] == TILDE and ID["＊"] == STAR
SIGNS = [ID[c] for c in "~。\n ，？！"]
IS_SIGN = torch.zeros(NV, dtype=torch.bool)
IS_SIGN[SIGNS] = True
WORDS = torch.tensor([i for i in range(NV) if i not in SIGNS and i != STAR])
KEPT = torch.tensor([i for i in range(NV) if i != STAR])              # what generate() can write
gate = {}


# ---------- small tools ----------
def log(s):
    with open(PROGRESS, "a", encoding="utf8") as f:
        f.write(f"[{time.time() - T0:6.0f}s] {s}\n")


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def sha256():
    with open(WEIGHTS, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rng(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


def ranks(x):
    _, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    return (cnt.cumsum(0) - (cnt - 1) / 2)[inv]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / a.norm() / b.norm())


class Est:
    """A number and its value in every bootstrap resample; arithmetic works on both."""

    def __init__(self, v, b):
        self.v, self.b = float(v), b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __mul__(self, o): return self._do(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b if not isinstance(b, float) or b else math.nan)

    def ci(self):
        b = self.b[~self.b.isnan() & ~self.b.isinf()]
        return b.quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist() if len(b) else (math.nan, math.nan)

    def pct(self, d=1, sign=""):
        lo, hi = self.ci()
        return f"{100 * self.v:{sign}.{d}f}% [{100 * lo:{sign}.{d}f}, {100 * hi:{sign}.{d}f}]"

    def pts(self, d=1, sign="+"):
        lo, hi = self.ci()
        return f"{100 * self.v:{sign}.{d}f} points [{100 * lo:{sign}.{d}f}, {100 * hi:{sign}.{d}f}]"

    def s(self, d=3, sign="+"):
        lo, hi = self.ci()
        return f"{self.v:{sign}.{d}f} [{lo:{sign}.{d}f}, {hi:{sign}.{d}f}]"


def draws(n, salt):
    return torch.zeros(BOOT, n, dtype=F64).scatter_add_(
        1, torch.randint(0, n, (BOOT, n), generator=rng(salt)), torch.ones(BOOT, n, dtype=F64))


DRAWS = draws(N, 0)


def ratio(num, den, D=None):
    """sum of num over sum of den, both given per poem (or per pair)"""
    D = DRAWS if D is None else D
    num, den = num.double(), den.double()
    return Est(num.sum() / den.sum(), (D @ num) / (D @ den))


def mean_at(x, where):
    return ratio((x * where).sum(1), where.sum(1))


# ---------- the models ----------
PARTS = ("table", "census", "own")
TENSORS = {"table": ("descriptors",), "census": ("bias",), "own": ("input.word", "output.word")}


def edited(change):
    """A fresh Daughter from an in-memory copy of the weights. change: tensor name -> function of the old tensor."""
    w = {k: v.clone() for k, v in W.items()}
    for name, f in change.items():
        w[name] = f(w[name])
    return Daughter(w, CONFIG)


def without(p):
    return edited({t: torch.zeros_like for t in TENSORS[p]})


def average(t):
    return t.mean(1, keepdim=True).expand_as(t).clone()


FOUR = {"intact": m, **{p: without(p) for p in PARTS}}
MORE = {"census average": edited({"bias": average}), "own average": edited({t: average for t in TENSORS["own"]})}
FAR_ROW = {"bias": lambda b: b[-1:].expand_as(b).clone()}              # every step gets the last row of the bias


def read(d, ids):
    """Stock forward: ln P of every next character, and the copied part of P."""
    cache = {}
    lp = d.forward(ids, cache)
    return lp, torch.zeros_like(lp).scatter_add_(2, ids[:, None].expand(-1, ids.shape[1], -1), cache["copy"])


def last(seqs, models):
    """The odds after the last character of each text: name -> (ln P [n, 384], copied part [n, 384])."""
    n, lens = len(seqs), torch.tensor([len(s) for s in seqs])
    out = {k: (torch.zeros(n, NV, dtype=F64), torch.zeros(n, NV, dtype=F64)) for k in models}
    order = lens.argsort(stable=True)
    for k in range(0, n, 100):
        at = order[k:k + 100]
        ids = torch.zeros(len(at), int(lens[at].max()), dtype=torch.long)
        for r, i in enumerate(at.tolist()):
            ids[r, :lens[i]] = seqs[i]                                # padding on the right is never seen by row lens-1
        for name, d in models.items():
            lp, cp = read(d, ids)
            row = torch.arange(len(at)), lens[at] - 1
            out[name][0][at], out[name][1][at] = lp[row], cp[row]
    return out


# ---------- voices ----------
KIND = ("dictionary", "census", "self", "nobody", "tie")
CENSUS = 1


def label(h):
    """largest hurt wins; k = nobody if none is above 0; k + 1 = tie if the two largest are within 1e-9"""
    v, i = h.topk(2, -1)
    k = h.shape[-1]
    lab = torch.where(v[..., 0] - v[..., 1] <= 1e-9, torch.full_like(i[..., 0], k + 1), i[..., 0])
    return torch.where(v[..., 0] <= 0, torch.full_like(lab, k), lab)


def sampling(lp):
    """the odds she samples from: temperature 0.85, ＊ blocked"""
    lp = lp.clone()
    lp[..., STAR] = -INF
    return (lp / TEMP).softmax(-1)


def hurts(R, names=PARTS):
    return torch.stack([R["intact"][0] - R[p][0] for p in names], -1)


def vocab_only(R):
    """the same odds with the pointer muted"""
    voc = (R[0].exp() - R[1]).clamp_min(1e-300)
    return (voc / voc.sum(-1, keepdim=True)).log()


LC = W["bias"][0].log_softmax(-1)                                     # the census alone, as odds


def carried(lp, lp0, lc=LC, cols=None, temp=1.0):
    """D(u) and the census-driven part of it (nats): the average of what the census brings first and what it brings last."""
    a, b, c = (x if cols is None else x[..., cols] for x in (lp, lp0, lc.expand_as(lp)))
    if cols is not None or temp != 1.0:
        a, b, c = ((x / temp).log_softmax(-1) for x in (a, b, c))
    p = a.exp()
    du, dc, d0 = (p * (a + math.log(a.shape[-1]))).sum(-1), (p * (a - c)).sum(-1), (p * (a - b)).sum(-1)
    return du, (du - dc + d0) / 2, dc, d0


def measure(R):
    """Everything that needs no written character, for each text: expected voices and hurts, how much the census carries."""
    lp, cp = R["intact"]
    q, H = sampling(lp), hurts(R)
    lab, out = label(H), {}
    for k, name in enumerate(KIND):
        out["v " + name] = (q * (lab == k)).sum(-1)
    for j, p in enumerate(PARTS):
        out["h " + p] = (q * H[..., j]).sum(-1)
    out["D(u)"], out["driven"], out["D(c)"], out["D(p0)"] = carried(lp, R["census"][0])
    p = lp.exp()
    out["moved"] = (p - R["census"][0].exp()).abs().sum(-1) / 2
    out["entropy"] = -(p * lp).sum(-1)
    out["copied"] = cp.sum(-1)
    lv = {k: vocab_only(R[k]) for k in FOUR}
    qv, Hv = sampling(lv["intact"]), torch.stack([lv["intact"] - lv[p] for p in PARTS], -1)
    out["muted"] = (qv * (label(Hv) == CENSUS)).sum(-1)               # census share with the pointer muted in all four
    return out, q, H, lab, lv["intact"]


# ---------- a fast writer; the only thing here that is not stock code (gate 3) ----------
def write(d, seeds):
    """The text of d.generate("~", 80, 0.85, seed) for each seed (D39's writer: key/value cache, one character at a time)."""
    w, B, gens = d.W, len(seeds), [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((B, LEN + 1), TILDE)
    K, U, before = {}, {}, {}

    def score(name, index, h, t):
        if t == 0:
            K[name], before[name] = torch.zeros(B, LEN, WIDTH, dtype=F64), torch.zeros(B, HALF, dtype=F64)
        k = h @ w[name + ".k"].T
        K[name][:, t, :HALF], K[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        return (K[name][:, :t + 1] @ (h @ w[name + ".q"].T)[:, :, None])[..., 0] / WIDTH ** 0.5 + w[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        x = d.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(HEADS):
                n = f"layers.{l}.heads.{i}"
                a = score(n, i, h, t).softmax(-1)
                if t == 0:
                    U[n] = torch.zeros(B, LEN, WIDTH, dtype=F64)
                U[n][:, t] = h @ w[n + ".v"].T
                add = add + (a[:, None] @ U[n][:, :t + 1])[:, 0] @ w[n + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ w[f"layers.{l}.first"].T).relu() @ w[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ d.unembed.T + w["bias"][t], score("pointer", HEADS, x, t)], -1).softmax(-1)
        lp = both[:, :NV].clone().scatter_add_(1, ids[:, :t + 1], both[:, NV:]).log()
        lp[:, STAR] = -INF
        q = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


def places(ids):
    """Place in the stanza of each written character: 1 = right after a `~`. Column t = the character written at step t."""
    at = torch.arange(ids.shape[1])
    prev = torch.where(ids == TILDE, at, torch.full_like(at, -1)).cummax(1).values
    return at[1:] - prev[:, :-1]


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f])


# =====================================================================================================
hdr("GATES")
# =====================================================================================================
sha_start = sha256()
gate[1] = sha_start == SHA
print(f"gate 1  weights sha256 {sha_start}, as recorded: {gate[1]}")
disk = Daughter.load(WDIR).W
touched = {p: sorted(k for k in disk if not torch.equal(disk[k], FOUR[p].W[k])) for p in PARTS}
gate[2] = all(touched[p] == sorted(TENSORS[p]) for p in PARTS) and all(torch.equal(disk[k], W[k]) for k in disk)
print("gate 2  tensors that differ from the file: " + "; ".join(f"no {p}: {', '.join(touched[p])}" for p in PARTS)
      + f"; intact model equals the file: {all(torch.equal(disk[k], W[k]) for k in disk)}")

X = torch.cat([write(m, SEEDS[i:i + 500]) for i in range(0, N, 500)])  # [N, 81], position 0 is the prompt's `~`
log(f"{N} poems written")
if not SMOKE:
    with open(os.path.join(RUN, "corpus.txt.gz"), "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        for r in X.tolist():
            f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
probe = [round(i * (N - 1) / 19) for i in range(20)]
same = sum(m.decode(X[k].tolist()) == poem(m, SEEDS[k]) for k in probe)
twice = sum(poem(FOUR["census"], s) == poem(without("census"), s) for s in SEEDS[:2])
gate[3] = same == 20 and twice == 2
print(f"gate 3  my writer gives the text of stock generate(): {same} of 20; no census, same seed twice, second time from a new instance: {twice} of 2 the same")

OLD = load_gz(D39)[:100 if SMOKE else None]
assert all(m.decode(OLD[k].tolist()) == poem(m, 3900001 + k) for k in (0, 57, len(OLD) - 1)), "D39's poems do not reproduce"
old_place, old_h = places(OLD), torch.zeros(len(OLD), LEN, 3, dtype=F64)
for k in range(0, len(OLD), 100):
    a, b = OLD[k:k + 100, :-1], OLD[k:k + 100, 1:, None]
    base = m.forward(a).gather(2, b)[..., 0]
    old_h[k:k + 100] = torch.stack([base - FOUR[p].forward(a).gather(2, b)[..., 0] for p in PARTS], -1)
old_lab = label(old_h)
ZONES = (("place 1", lambda p: p == 1), ("places 2-5", lambda p: (p >= 2) & (p <= 5)), ("place 6 and later", lambda p: p >= 6))
got = [f"{100 * float((old_lab == CENSUS).double().mean()):.1f}"]
for _, z in ZONES:
    got += [f"{100 * float((old_lab[z(old_place)] == CENSUS).double().mean()):.1f}"] + [f"{float(old_h[z(old_place)][:, j].mean()):+.3f}" for j in range(3)]
want = ["34.2", "57.0", "+0.746", "+1.129", "+0.172", "39.6", "+1.162", "+0.975", "+0.523", "30.7", "+1.024", "+0.689", "+0.546"]
c24, first24 = {}, torch.tensor([m.encode(poem(m, s)) for s in range(1, 25)])
m.forward(first24[:, :-1], c24)
s24, p24 = c24["copy"].sum(-1), places(first24)
d01 = (int((p24 == 1).sum()), f"{float(s24[p24 == 1].mean()):.3f}", f"{float(s24.mean()):.3f}")
gate[4] = (got == want and int((old_place == 1).sum()) == 9187 and d01 == (117, "0.113", "0.261")) or SMOKE
print(f"gate 4  D39's poems, scored again: {int((old_place == 1).sum()):,} openings; census-voice {got[0]}% overall, {got[1]}% at place 1, {got[5]}% at 2-5, {got[9]}% from 6 on")
print(f"        hurt at place 1 / 2-5 / 6 and later: census {got[3]} / {got[7]} / {got[11]}, table {got[2]} / {got[6]} / {got[10]}, own vectors {got[4]} / {got[8]} / {got[12]}; all as D39 printed: {got == want}")
print(f"        D01's poems: {d01[0]} openings, copied share there {d01[1]}, everywhere {d01[2]}")
log("D39 and D01 reproduced")

# ---------- one pass over the fresh poems ----------
S = {}
READ, WROTE, PLACE = X[:, :-1], X[:, 1:], places(X)
STEP = torch.arange(LEN).expand(N, LEN)
BIAS = W["bias"][0]


def put(name, k, v):
    S.setdefault(name, torch.zeros(N, LEN, dtype=F64))[k:k + len(v)] = v


hand = 0.0
for k in range(0, N, CHUNK):
    ids = X[k:k + CHUNK]
    w = ids[:, 1:, None]
    R = {name: read(d, ids[:, :-1]) for name, d in {**FOUR, **MORE}.items()}
    M, q, H, lab, lv = measure(R)
    for name, v in M.items():
        put(name, k, v)
    lp, cp = R["intact"]
    put("wrote label", k, lab.gather(2, w)[..., 0])
    for j, p in enumerate(PARTS):
        put("wrote h " + p, k, H[..., j].gather(2, w)[..., 0])
    # the no-census odds by hand: vocabulary part divided by exp(bias), copies as they are
    voc = (lp.exp() - cp).clamp_min(0)
    even = voc * (-BIAS).exp()
    lnZ = -(even.sum(-1) + cp.sum(-1)).log()                          # ln Z of the PREREG's identity
    gain = ((voc + cp) / (even + cp)).log()
    hand = max(hand, float((gain - lnZ[..., None] - H[..., CENSUS]).abs().max()))
    put("lnZ", k, lnZ)
    put("gain", k, gain.gather(2, w)[..., 0])
    # other ways of asking (S9), expected census share
    held = (even / even.sum(-1, keepdim=True) * (1 - cp.sum(-1, keepdim=True)) + cp).log()
    ask = lambda h, weight=q: (weight * (label(h) == CENSUS)).sum(-1)  # noqa: E731
    put("averages", k, ask(torch.stack([H[..., 0], lp - R["census average"][0], lp - R["own average"][0]], -1)))
    put("copies held", k, ask(torch.stack([H[..., 0], lp - held, H[..., 2]], -1)))
    put("page as fourth", k, ask(torch.cat([H, (lp - lv)[..., None]], -1)))
    put("most likely", k, (lab.gather(2, q.argmax(-1, keepdim=True))[..., 0] == CENSUS).double())
    for name, kw in (("no ＊", {"cols": KEPT}), ("sampling odds", {"cols": KEPT, "temp": TEMP}), ("words only", {"cols": WORDS})):
        du, dr, _, _ = carried(lp, R["census"][0], **kw)
        put("D(u) " + name, k, du)
        put("driven " + name, k, dr)
    # how far her odds are from the census, split: sign or word, which word, which sign (＊ left out)
    a, c = lp[..., KEPT].log_softmax(-1), LC[KEPT].log_softmax(-1)
    sg = IS_SIGN[KEPT]
    ps, cs = a[..., sg].exp().sum(-1), c[sg].exp().sum()
    put("P(sign)", k, ps)
    put("KL split", k, ps * (ps / cs).log() + (1 - ps) * ((1 - ps) / (1 - cs)).log())
    for name, z in (("KL words", ~sg), ("KL signs", sg)):
        aa, cc = a[..., z].log_softmax(-1), c[z].log_softmax(-1)
        part = (1 - ps) if name == "KL words" else ps
        put(name, k, part * (aa.exp() * (aa - cc)).sum(-1))
    put("KL all", k, (a.exp() * (a - c)).sum(-1))
    if (k // CHUNK) % 10 == 9:
        log(f"   scored {k + CHUNK} of {N} poems")
gate[5] = hand < 1e-6
print(f"gate 5  no-census odds worked out by hand from the intact ones against the edited model, all 384 characters at all {N * LEN:,} steps: largest gap in ln P {hand:.1e}")

raw = load_file(WEIGHTS)["bias"]
rel = raw[0].double().exp()
count = (rel / rel.min()).round().long() - 1                          # D17: count = entry - 1
gate[6] = int(count.sum()) == 57330 and int(count[TILDE]) == 1689 and float((rel / rel.min() - (count + 1)).abs().max()) < 0.01
print(f"gate 6  the table behind the bias: {int(count.sum()):,} training characters, `~` {int(count[TILDE]):,} (D17: 57,330 and 1,689); "
      f"furthest from a whole number {float((rel / rel.min() - (count + 1)).abs().max()):.4f}")

LAB = S["wrote label"].long()
ONE, LATER, ALL = PLACE == 1, PLACE >= 6, torch.ones(N, LEN, dtype=torch.bool)
counted = {n: mean_at((LAB == CENSUS).double(), z) for n, z in (("openings", ONE), ("later", LATER), ("everywhere", ALL))}
expected = {n: mean_at(S["v census"], z) for n, z in (("openings", ONE), ("later", LATER), ("everywhere", ALL))}
gate[7] = all(abs(counted[n].v - expected[n].v) < 0.02 for n in ("openings", "later")) or SMOKE
print("gate 7  census share counted on what she wrote / expected from her odds: "
      + ", ".join(f"{n} {100 * counted[n].v:.1f}% / {100 * expected[n].v:.1f}%" for n in counted))
if not all(gate.values()):
    print(f"VERDICT: BLOCKED (gates {gate})")
    sys.exit(1)
print(f"\n{N:,} fresh poems, seeds {SEEDS[0]}..{SEEDS[-1]}, {N * LEN:,} characters; openings {int(ONE.sum()):,} ({N:,} of them open the poem), "
      f"place 6 and later {int(LATER.sum()):,}")
log("gates done, corpus scored")

# ---------- the pairs ----------
g = rng(1)
pairs, unused = [], torch.ones(N, dtype=torch.bool)
chosen = []
for k in range(N):
    at = (X[k, 5:LEN] == TILDE).nonzero()[:, 0] + 5
    if len(at):
        chosen.append((k, int(at[torch.randint(len(at), (1,), generator=g)])))
again = 0
for i in torch.randperm(len(chosen), generator=g).tolist():
    k, t = chosen[i]
    ok = PLACE[:, t] >= 6
    ok[k] = False
    free = (ok & unused).nonzero()[:, 0]
    if not len(free):
        free, again = ok.nonzero()[:, 0], again + 1
    k2 = int(free[torch.randint(len(free), (1,), generator=g)])
    unused[k2] = False
    pairs.append((k, t, k2))
pairs.sort()
if not SMOKE:
    with open(os.path.join(RUN, "pairs.tsv"), "w", encoding="utf8") as f:
        f.write("poem\tstep\tpartner\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in pairs))
NP, DP = len(pairs), draws(len(pairs), 2)
PK, PT, P2 = (torch.tensor(x) for x in zip(*pairs))


def swap(seq, c):
    seq = seq.clone()
    seq[-1] = c
    return seq


OPEN = [X[k, :t + 1] for k, t, _ in pairs]
RUNN = [X[k2, :t + 1] for _, t, k2 in pairs]
ARMS = {"OPEN": OPEN, "OPEN⏎": [swap(s, BREAK) for s in OPEN], "RUN": RUNN, "RUN~": [swap(s, TILDE) for s in RUNN],
        "RUN⏎": [swap(s, BREAK) for s in RUNN], "RUN。": [swap(s, STOP) for s in RUNN], "BARE": [torch.tensor([TILDE])]}
assert all(int(s[-1]) == TILDE for s in OPEN)
A, ODDS = {}, {}
for name, seqs in ARMS.items():
    R = last(seqs, FOUR)
    A[name], _, _, _, _ = measure(R)
    ODDS[name] = {k: R[k][0].exp() for k in ("intact", "census")}
    log(f"   arm {name} done")


def arm(name, what="v census"):
    return ratio(A[name][what], torch.ones(NP), DP)


SH = {n: arm(n) for n in ARMS if n != "BARE"}
GAP = SH["OPEN"] - SH["RUN"]

# =====================================================================================================
hdr("TESTS T1-T3")
# =====================================================================================================
drive = {n: ratio((S["driven"] * z).sum(1), (S["D(u)"] * z).sum(1)) for n, z in (("openings", ONE), ("later", LATER), ("everywhere", ALL))}
more = drive["openings"] - drive["later"]
T1 = drive["openings"].v >= 0.5 and more.v >= 0.10
print(f"T1  census-driven share of her odds: openings {drive['openings'].pct()}, later {drive['later'].pct()}, everywhere {drive['everywhere'].pct()}")
print(f"    openings minus later {more.pts()}; bars 50.0% and 10 points -> {'PASS' if T1 else 'FAIL'}")
print(f"\n{NP:,} pairs, same step in both poems (median step {int(PT.median())}); partners used twice {again}; place of the next character in RUN: median {int(PLACE[P2, PT].median())}")
print("expected census share after the last character read:")
for n in ("OPEN", "OPEN⏎", "RUN", "RUN~", "RUN⏎", "RUN。"):
    print(f"   {n:6s} {SH[n].pct()}")
print(f"   BARE   {100 * float(A['BARE']['v census'][0]):.1f}% (a single text, no interval)")
print(f"gap, OPEN minus RUN: {GAP.pts()}")
R2, R3 = (SH["RUN~"] - SH["RUN"]) / GAP, (SH["OPEN"] - SH["OPEN⏎"]) / GAP
T2, T3 = R2.v >= 0.80, R3.v >= 0.50
print(f"T2  a `~` put into running text brings {R2.s(2, '')} of the gap; bar 0.80 -> {'PASS' if T2 else 'FAIL'}")
print(f"T3  a line break instead of her `~` takes away {R3.s(2, '')} of the gap; bar 0.50 -> {'PASS' if T3 else 'FAIL'}")
before = torch.tensor([int(s[-2]) for s in RUNN])
own_before = torch.tensor([int(s[-2]) for s in OPEN])
for name, z in (("after a 。", before == STOP), ("after a word", ~IS_SIGN[before] & (before != STAR))):
    x = ratio(A["RUN~"]["v census"] * z, z, DP)
    print(f"    the forced `~` stands {name:12s} ({int(z.sum()):,}): census share {x.pct()}")
print(f"    her own `~` stands after a 。 in {100 * float((own_before == STOP).double().mean()):.1f}% of the pairs")

# =====================================================================================================
hdr("S1. THE MAP: ONE ROW PER POSITION?")
# =====================================================================================================
sheet = {}
with open(SHEET, encoding="utf8") as f:
    for line in f:
        if not line.startswith("#"):
            c, n = line.rstrip("\n").split("\t")[:2]
            sheet[{"⏎": "\n", "␣": " "}.get(c, c)] = int(n) - 1       # D17: sheet.tsv is one high per character
sheet = torch.tensor([sheet[c] for c in V])
print(f"D15's sheet.tsv minus 1 equals the counts read from the bias for {int((sheet == count).sum())} of {NV} characters")
print(f"bias: {raw.shape[0]} rows of {raw.shape[1]}, {raw.numel():,} numbers, {len(torch.unique(raw))} different ones; "
      f"rows equal to row 0 bit for bit: {int((raw == raw[:1]).all(1).sum())} of {len(raw)}; largest difference between any two rows {float((raw.amax(0) - raw.amin(0)).max()):.1e}")
top_census = sheet.argsort(descending=True, stable=True)[:5].tolist()
print("the five commonest in the census: " + " ".join(f"{show(i)} {int(sheet[i]):,}" for i in top_census))
print("row   ten highest                                              three lowest        rank correlation with the counts")
for t in list(range(21)) + [64, 127]:
    o = raw[t].argsort(descending=True, stable=True).tolist()
    print(f"{t:3d}   " + " ".join(f"{show(i)}{float(raw[t, i]):+.2f}" for i in o[:10]) + "   " + " ".join(f"{show(i)}{float(raw[t, i]):+.2f}" for i in o[-3:])
          + f"   {spearman(raw[t].double(), sheet.double()):.3f}")
print(f"rows whose five highest are the census's five: {sum(raw[t].argsort(descending=True, stable=True)[:5].tolist() == top_census for t in range(len(raw)))} of {len(raw)}")
R = last(OPEN, {k: edited({**{t: torch.zeros_like for t in TENSORS.get(k, ())}, **({} if k == "census" else FAR_ROW)}) for k in FOUR})
far, _, _, _, _ = measure(R)
moved_lp = max(float((R[k][0].exp() - v).abs().max()) for k, v in (("intact", ODDS["OPEN"]["intact"]), ("census", ODDS["OPEN"]["census"])))
ROWS = ratio(far["v census"], torch.ones(NP), DP) - SH["OPEN"]
print(f"every step given row 127: largest change in her odds at {NP:,} openings {moved_lp:.1e}, change in the census share {100 * ROWS.v:+.1f} points")
steps1 = STEP[ONE]
print(f"openings stand at {len(torch.unique(steps1))} different steps of {LEN}; {100 * float((steps1 == 0).double().mean()):.1f}% at step 0, no other step has more than "
      f"{100 * float(torch.bincount(steps1)[1:].max() / len(steps1)):.1f}%")
print("census share by step:       openings, counted / expected (n)                          place 6 and later, counted / expected (n)")
for name, lo, hi in (("step 0", 0, 0), ("1-20", 1, 20), ("21-40", 21, 40), ("41-60", 41, 60), ("61-79", 61, 79)):
    z = (STEP >= lo) & (STEP <= hi)
    cells = []
    for zone in (ONE, LATER):
        w = z & zone
        cells.append(f"{mean_at((LAB == CENSUS).double(), w).pct()} / {100 * mean_at(S['v census'], w).v:.1f}% ({int(w.sum()):,})" if bool(w.any()) else "-")
    print(f"   {name:8s}                 {cells[0]:50s}      {cells[1]}")
log("tests and S1 done")

# =====================================================================================================
hdr("S2. PLACE BY PLACE")
# =====================================================================================================
print("place     characters   census-voice: counted         expected   hurt on what she wrote: census / table / own     moved odds   D(p0)   census-driven share   entropy   copied   D(u)   D(c)")
ROW = [(str(k), PLACE == k) for k in range(1, 6)] + [("6+", LATER), ("6-20", (PLACE >= 6) & (PLACE <= 20)), ("21-40", (PLACE >= 21) & (PLACE <= 40)), ("41-80", PLACE >= 41), ("all", ALL)]
for name, z in ROW:
    e = lambda x, z=z: mean_at(S[x], z)  # noqa: E731
    print(f"   {name:6s} {int(z.sum()):8,d}   {mean_at((LAB == CENSUS).double(), z).pct():22s} {100 * e('v census').v:9.1f}%   {e('wrote h census').v:+.3f} / {e('wrote h table').v:+.3f} / {e('wrote h own').v:+.3f}"
          f"               {e('moved').v:.3f}        {e('D(p0)').v:.3f}   {ratio((S['driven'] * z).sum(1), (S['D(u)'] * z).sum(1)).pct():22s} {e('entropy').v:.3f}     {e('copied').v:.3f}    {e('D(u)').v:.3f}  {e('D(c)').v:.3f}")
print("full mix, expected (dictionary / census / self / nobody):")
for name, z in (("place 1", ONE), ("6 and later", LATER)):
    print(f"   {name:12s} " + " / ".join(mean_at(S["v " + v], z).pct() for v in KIND[:4]))
print("moved odds, openings against later: " + mean_at(S["moved"], ONE).pct() + " against " + mean_at(S["moved"], LATER).pct())

# =====================================================================================================
hdr("S3. WORDS OR PLACE? (counted)")
# =====================================================================================================


def tally(z):
    n = torch.zeros(N, NV, dtype=F64).scatter_add_(1, WROTE, z.double())
    c = torch.zeros(N, NV, dtype=F64).scatter_add_(1, WROTE, (z & (LAB == CENSUS)).double())
    return [torch.cat([x.sum(0, keepdim=True), DRAWS @ x]) for x in (n, c)]


(n1, c1), (n6, c6) = tally(ONE), tally(LATER)
r1, r6 = c1 / n1.clamp_min(1), c6 / n6.clamp_min(1)
r1, r6 = torch.where(n1 > 0, r1, r6), torch.where(n6 > 0, r6, r1)
f1, f6 = n1 / n1.sum(1, keepdim=True), n6 / n6.sum(1, keepdim=True)
cut = lambda x: Est(x[0], x[1:])  # noqa: E731
comp, rate = cut(((f1 - f6) * (r1 + r6) / 2).sum(1)), cut(((f1 + f6) / 2 * (r1 - r6)).sum(1))
G13 = counted["openings"] - counted["later"]
assert abs((comp + rate).v - G13.v) < 1e-9
print(f"counted gap, openings minus later: {G13.pts()}")
print(f"   she opens on other characters:                      {comp.pts()}")
print(f"   the same characters are census-voice more often:    {rate.pts()}")
same_ = cut((f1 * r6).sum(1))
print(f"   the opening characters, in the same proportions, at places 6 and later: {same_.pct()} against {counted['openings'].pct()} as openers")
wordz = ~IS_SIGN[WROTE]
cw = {n: mean_at(count.double()[WROTE].log1p(), z & wordz) for n, z in (("openings", ONE), ("later", LATER))}
print(f"   how common are the words she writes? mean ln(count + 1): openers {cw['openings'].s(2, '')}, words at places 6 and later {cw['later'].s(2, '')}")
top10 = [i for i in sheet.argsort(descending=True, stable=True).tolist() if not IS_SIGN[i] and i != STAR][:10]
is10 = torch.zeros(NV, dtype=torch.bool)
is10[top10] = True
t10 = {n: ratio((is10[WROTE] & z).sum(1), (wordz & z).sum(1)) for n, z in (("openings", ONE), ("later", LATER))}
print(f"   the census's ten commonest words ({''.join(show(i) for i in top10)}) are {t10['openings'].pct()} of the openers and {t10['later'].pct()} of the words at places 6 and later")
REFUTE_WORDS = comp.v / G13.v
print(f"   share of the gap from other characters: {REFUTE_WORDS:+.2f}")
print("   commonest openers, census-voice as opener / at places 6 and later: " + ", ".join(
    f"{show(i)} ({int(n1[0, i])}) {100 * float(r1[0, i]):.1f}% / {100 * float(r6[0, i]):.1f}%" for i in n1[0].argsort(descending=True)[:12].tolist()))

# =====================================================================================================
hdr("S4. LOUDER CENSUS OR QUIETER RIVALS? (counted)")
# =====================================================================================================
hc = S["wrote h census"]
rival = torch.maximum(S["wrote h table"], S["wrote h own"]).clamp_min(0)


def matched(x, ref):
    """each value of x moved to the same quantile of ref"""
    r = (ranks(x) - 0.5) / len(x)
    return ref.sort().values[(r * len(ref)).long().clamp_max(len(ref) - 1)]


def louder(idx):
    a, b = ONE[idx], LATER[idx]
    c1_, m1_, c6_, m6_ = hc[idx][a], rival[idx][a], hc[idx][b], rival[idx][b]
    ct, mt = matched(c1_, c6_), matched(m1_, m6_)
    f = lambda x, y: float((x > y).double().mean())  # noqa: E731
    s = f(c1_, m1_), f(ct, m1_), f(c1_, mt), f(ct, mt), f(c6_, m6_)
    return [((s[0] - s[1]) + (s[2] - s[3])) / 2, ((s[0] - s[2]) + (s[1] - s[3])) / 2, s[3] - s[4], s[0] - s[4]]


assert abs(louder(torch.arange(N))[3] - G13.v) < 2e-3
gb = rng(4)
reps = torch.tensor([louder(torch.randint(0, N, (N,), generator=gb)) for _ in range(20 if SMOKE else 200)], dtype=F64)
point = louder(torch.arange(N))
for j, name in enumerate(("the census hurts more", "its rivals hurt less", "how the two go together", "whole gap")):
    print(f"   {name:26s} {Est(point[j], reps[:, j]).pts()}")
for name, x in (("census hurt", hc), ("best rival", rival)):
    print(f"   {name}: median at openings {float(x[ONE].median()):.3f}, later {float(x[LATER].median()):.3f}; mean {float(x[ONE].mean()):.3f} and {float(x[LATER].mean()):.3f}")
log("S2-S4 done")

# =====================================================================================================
hdr("S5. WHY DOES THE CENSUS HURT MORE AT AN OPENING?")
# =====================================================================================================
print("hurt = what the bias adds to the character she wrote (thinned by copying) - ln Z; ln Z = how common, on average, the characters are that she would write without it")
for name, z in (("openings", ONE), ("later", LATER), ("later, words only", LATER & wordz), ("later, signs only", LATER & ~wordz)):
    print(f"   {name:18s} hurt {mean_at(hc, z).s()}   bias adds {mean_at(S['gain'], z).s()}   ln Z {mean_at(S['lnZ'], z).s()}")
dg, dz = mean_at(S["gain"], ONE) - mean_at(S["gain"], LATER), mean_at(S["lnZ"], ONE) - mean_at(S["lnZ"], LATER)
print(f"   openings minus later: hurt {(mean_at(hc, ONE) - mean_at(hc, LATER)).s()} = bias adds {dg.s()}, minus ln Z {dz.s()}")
bare, bare0 = ODDS["BARE"]["intact"][0], ODDS["BARE"]["census"][0]
odds_line = lambda p, k=14: " ".join(f"{show(i)} {100 * float(p[i]):.1f}%" for i in p.argsort(descending=True)[:k].tolist())  # noqa: E731
print("\nafter a bare `~`, raw odds (＊ included):")
print("   as she is:            " + odds_line(bare))
print("   without the census:   " + odds_line(bare0))
print("   the census alone:     " + odds_line(LC.exp()))
r_ = lambda p: sheet[p.argsort(descending=True)[:20]].double().median()  # noqa: E731
print(f"   training count of her twenty likeliest openers, median: as she is {int(r_(bare)):,}, without the census {int(r_(bare0)):,}")
print(f"   rank correlation with the census over the 376 words: her odds {spearman(bare[WORDS], sheet[WORDS].double()):.3f}, without the census {spearman(bare0[WORDS], sheet[WORDS].double()):.3f}")
print("how far her odds are from the census (nats, ＊ left out), split into: sign or word, which word, which sign; and her odds of a sign")
for name, z in (("openings", ONE), ("later", LATER)):
    print(f"   {name:10s} {mean_at(S['KL all'], z).s(3, '')} = {mean_at(S['KL split'], z).v:.3f} + {mean_at(S['KL words'], z).v:.3f} + {mean_at(S['KL signs'], z).v:.3f}; "
          f"P(sign) {mean_at(S['P(sign)'], z).pct()} (census {100 * float(LC[KEPT].softmax(-1)[IS_SIGN[KEPT]].sum()):.1f}%)")
pw, cwd = bare[WORDS] / bare[WORDS].sum(), LC.exp()[WORDS] / LC.exp()[WORDS].sum()
d_ = (pw - cwd).argsort(descending=True).tolist()
say = lambda j: f"{show(int(WORDS[j]))} {100 * float(cwd[j]):.1f}->{100 * float(pw[j]):.1f}%"  # noqa: E731
print("what the rest of her changes at a bare `~`, among words, census -> her odds:")
print("   up:   " + ", ".join(say(j) for j in d_[:14]))
print("   down: " + ", ".join(say(j) for j in d_[::-1][:14]))
print(f"   moved in all {100 * float((pw - cwd).abs().sum() / 2):.1f}% of the odds among words")

# =====================================================================================================
hdr("S6. THE POINTER (muted in all four models, same texts)")
# =====================================================================================================
mu = {n: mean_at(S["muted"], z) for n, z in (("openings", ONE), ("later", LATER))}
EG = expected["openings"] - expected["later"]
print(f"expected census share with the pointer: openings {expected['openings'].pct()}, later {expected['later'].pct()}, gap {EG.pts()}")
print(f"pointer muted:                          openings {mu['openings'].pct()}, later {mu['later'].pct()}, gap {(mu['openings'] - mu['later']).pts()}")
print(f"share of the gap left without the pointer {((mu['openings'] - mu['later']) / EG).s(2, '')}; in the pairs "
      f"{((arm('OPEN', 'muted') - arm('RUN', 'muted')) / GAP).s(2, '')}")

# =====================================================================================================
hdr("S7. OTHER BREAKS: CENSUS SHARE BY THE CHARACTER JUST READ (counted)")
# =====================================================================================================
print("just read      characters   census-voice                 of these words: number, census-voice    hurt census / table / own, words")
for name, z in ([(show(c), READ == c) for c in (TILDE, BREAK, STOP, ID[" "], ID["，"], ID["？"])] + [("a word", ~IS_SIGN[READ])]):
    w = z & wordz
    print(f"   {name:8s} {int(z.sum()):10,d}   {mean_at((LAB == CENSUS).double(), z).pct():26s}   {int(w.sum()):8,d}   {mean_at((LAB == CENSUS).double(), w).pct():24s}   "
          + " / ".join(f"{mean_at(S['wrote h ' + p], w).v:+.3f}" for p in ("census", "table", "own")))
log("S5-S7 done")

# =====================================================================================================
hdr("S8. DOES THE POEM SO FAR MATTER AT AN OPENING?")
# =====================================================================================================
idx = PT[:, None] + torch.arange(5)                                   # steps t .. t+4 give places 1 .. 5
inside = idx < LEN
idx = idx.clamp_max(LEN - 1)
valid = inside & (PLACE[PK[:, None], idx] == torch.arange(1, 6))
cutr, cutw = READ[PK[:, None], idx], WROTE[PK[:, None], idx]
base = read(m, cutr)[0]
Hcut = torch.stack([base - read(FOUR[p], cutr)[0] for p in PARTS], -1)
hcut = Hcut.gather(2, cutw[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
lcut = label(hcut)
lin = LAB[PK[:, None], idx]
print("place   pairs   census-voice in the poem    text before the `~` cut away     census hurt in the poem / cut   same voice")
for j in range(5):
    z = valid[:, j]
    a, b = ratio((lin[:, j] == CENSUS) & z, z, DP), ratio((lcut[:, j] == CENSUS) & z, z, DP)
    h0, h1 = ratio(hc[PK, idx[:, j]] * z, z, DP), ratio(hcut[:, j, CENSUS] * z, z, DP)
    print(f"   {j + 1}   {int(z.sum()):6,d}   {a.pct():24s}   {b.pct():24s}         {h0.v:+.3f} / {h1.v:+.3f}              {ratio((lin[:, j] == lcut[:, j]) & z, z, DP).pct()}")
tv = lambda a, b: (a - b).abs().sum(-1) / 2  # noqa: E731
one_ = torch.ones(NP)
po, pr, pf = (ODDS[n]["intact"] for n in ("OPEN", "RUN", "RUN~"))
print("how far apart are her odds (half the summed absolute difference)?")
print(f"   an opening in its poem and a bare `~`:            {ratio(tv(po, bare), one_, DP).pct()}")
print(f"   two openings in different poems:                  {ratio(tv(po, po.roll(1, 0)), one_, DP).pct()}")
print(f"   two running texts from different poems:           {ratio(tv(pr, pr.roll(1, 0)), one_, DP).pct()}")
print(f"   a forced `~` in running text and a bare `~`:      {ratio(tv(pf, bare), one_, DP).pct()}")
po0, pr0 = ODDS["OPEN"]["census"], ODDS["RUN"]["census"]
print(f"   her openings and the census without signs and ＊:  {ratio(tv(po[:, WORDS] / po[:, WORDS].sum(1, keepdim=True), cwd), one_, DP).pct()} (words only); "
      f"running text the same way {ratio(tv(pr[:, WORDS] / pr[:, WORDS].sum(1, keepdim=True), cwd), one_, DP).pct()}")

# =====================================================================================================
hdr("S9. OTHER WAYS OF ASKING")
# =====================================================================================================
print("expected census share                         openings                 later                    gap")
for name, key in (("as preregistered", "v census"), ("averages instead of zeros", "averages"), ("copied share held fixed", "copies held"), ("pointer as a fourth voice", "page as fourth"),
                  ("pointer muted", "muted"), ("her most likely character", "most likely")):
    a, b = mean_at(S[key], ONE), mean_at(S[key], LATER)
    print(f"   {name:38s} {a.pct():24s} {b.pct():24s} {(a - b).pts()}")
print("census-driven share                           openings                 later                    difference")
for name, tag in (("as preregistered", ""), ("without ＊", " no ＊"), ("at sampling odds", " sampling odds"), ("among words only", " words only")):
    a, b = (ratio((S["driven" + tag] * z).sum(1), (S["D(u)" + tag] * z).sum(1)) for z in (ONE, LATER))
    print(f"   {name:38s} {a.pct():24s} {b.pct():24s} {(a - b).pts()}")
fw = ratio(((S["D(u)"] - S["D(c)"]) * ONE).sum(1), (S["D(u)"] * ONE).sum(1)), ratio((S["D(p0)"] * ONE).sum(1), (S["D(u)"] * ONE).sum(1))
fl = ratio(((S["D(u)"] - S["D(c)"]) * LATER).sum(1), (S["D(u)"] * LATER).sum(1)), ratio((S["D(p0)"] * LATER).sum(1), (S["D(u)"] * LATER).sum(1))
print(f"   the two orders behind it: census first {fw[0].pct()} at openings, {fl[0].pct()} later; census last {fw[1].pct()} and {fl[1].pct()}")
log("S8, S9 done")

# =====================================================================================================
hdr("VERDICT (rules from PREREG.md)")
# =====================================================================================================
print("gates: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in sorted(gate.items())))
print(f"rows of the bias: {100 * ROWS.v:+.1f} of the {100 * GAP.v:.1f} points; choice of characters: {REFUTE_WORDS:+.2f} of the counted gap")
print(f"T1 {T1}, T2 {T2}, T3 {T3}: {T1 + T2 + T3} of 3")
if GAP.v < 0.05 or GAP.ci()[0] <= 0 <= GAP.ci()[1]:
    verdict = "NO STRUCTURE"
elif ROWS.v <= -0.5 * GAP.v or REFUTE_WORDS >= 0.5 or R2.v < 0.5:
    verdict = "REFUTED"
elif T1 and T2 and T3:
    verdict = "SUPPORTED"
else:
    verdict = "PARTIALLY SUPPORTED"
print(f"VERDICT: {verdict}")
print("guessed before the run: T1 58% against 30%; T2 0.95; T3 0.55; other characters -2 points; louder census 10 points, quieter rivals 15")
sha_end = sha256()
print(f"\nweights sha256 at the end {sha_end}, unchanged: {sha_end == sha_start}")
print(f"runtime {time.time() - T0:.0f} s, {torch.get_num_threads()} thread")
