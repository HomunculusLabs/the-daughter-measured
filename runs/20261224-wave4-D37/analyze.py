"""D37 — what carries 月? (run 20261224-wave4-D37)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>progress.log | tee output.txt

--smoke runs the same code on 60 other poems, only to catch crashes. The poems of every condition are kept as
corpus-*.txt.gz, so a second run does not have to write them again.
"""
import gzip
import hashlib
import itertools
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

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SMOKE = "--smoke" in sys.argv
F64 = torch.float64
SEEDS = list(range(9001, 9061)) if SMOKE else list(range(3700001, 3704001))
N, LEN, TEMP, BOOT, SEED, CHUNK = len(SEEDS), 80, 0.85, 2000, 20261224, 100
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
WEIGHTS = os.path.join(WDIR, "model.safetensors")

m = load(threads=1)
W, V, ID = m.W, m.vocab, m.id
CONFIG = {"config": m.c, "vocab": m.vocab}
WIDTH, HALF, HEADS, NV = m.c["width"], m.c["width"] // 2, m.c["heads"], m.c["vocab"]
D, BIAS = W["descriptors"], W["bias"]
E_TAB, E_OWN = (W["input.meaning"] @ D).T, W["input.word"].T          # input vector = table part + learned part
U_TAB, U_OWN = (W["output.meaning"] @ D).T, W["output.word"].T        # the same split on the output side
MOON, SUI, NIAN, YE, WO, SHI, TILDE, AI = (ID[c] for c in "月歲年夜我是~愛")
MARKS = [ID[c] for c in "~。，？！\n ＊"]
PARTS = ("table", "m0", "m1", "ptr")                                  # in the order I expect
NAME = {"table": "table", "m0": "layer-0 MLP", "m1": "layer-1 MLP", "ptr": "pointer", "own": "learned input vectors"}
INTACT = (1, 1, 1, 1)
LOO = {p: tuple(int(q != p) for q in PARTS) for p in PARTS}
gate = {}


# ---------- small tools ----------
def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", file=sys.stderr, flush=True)


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def sha256():
    with open(WEIGHTS, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rng(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


class Est:
    """A number and its value in every bootstrap resample; arithmetic works on both."""

    def __init__(self, v, b):
        self.v, self.b = float(v), b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __mul__(self, o): return self._do(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b)

    def ci(self):
        b = self.b[~self.b.isnan()]
        return b.quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist() if len(b) else (math.nan, math.nan)

    def pct(self, d=1, sign=""):
        lo, hi = self.ci()
        return f"{100 * self.v:{sign}.{d}f}% [{100 * lo:{sign}.{d}f}, {100 * hi:{sign}.{d}f}]"

    def s(self, d=2, sign="+"):
        lo, hi = self.ci()
        return f"{self.v:{sign}.{d}f} [{lo:{sign}.{d}f}, {hi:{sign}.{d}f}]"


DRAWS = torch.zeros(BOOT, N, dtype=F64).scatter_add_(
    1, torch.randint(0, N, (BOOT, N), generator=rng()), torch.ones(BOOT, N, dtype=F64))


def ratio(num, den):
    """sum of num over sum of den, both given per poem"""
    num, den = num.double(), den.double()
    return Est(num.sum() / den.sum(), (DRAWS @ num) / (DRAWS @ den))


def mean_at(P, mask):
    """average of P over the chosen places"""
    return ratio(torch.where(mask, P, torch.zeros_like(P)).sum(1), mask.sum(1))


def lost(P, mask):
    """1 - (average without the part / average with everything)"""
    return Est(1, torch.ones(BOOT, dtype=F64)) - mean_at(P, mask) / mean_at(P0, mask)


def logit(p):
    return math.log(p / (1 - p))


# ---------- the model, with a switch for every part ----------
FREQ = BIAS[0].softmax(-1)                                            # her training text's shares, from the bias
TAB_MEAN = (FREQ @ E_TAB)[None].expand_as(E_TAB)


def vectors(table=True, own=True):
    """Her 384 input vectors; a part can be left out, the table part also replaced by its average ("mean")."""
    t = E_TAB if table is True or table == 1 else TAB_MEAN if table == "mean" else torch.zeros_like(E_TAB)
    return t + (E_OWN if own else torch.zeros_like(E_OWN))


def trunk(x, a0=True, m0=True, a1=True):
    """Input vectors [B, T, 128] -> state before the layer-1 MLP writes, and its 128 activations.
    m0: True, False, or a fixed vector written instead."""
    for l, attend in enumerate((a0, a1)):
        if attend:
            h, add = rms_norm(x), 0
            for i in range(HEADS):
                n = f"layers.{l}.heads.{i}"
                add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
        act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
        if l == 0:
            if isinstance(m0, torch.Tensor):
                x = x + m0
            elif m0:
                x = x + act @ W["layers.0.second"].T
    return x, act


def final(x, act, m1=True):
    """-> last state (normalised), vocabulary scores, pointer scores"""
    if isinstance(m1, torch.Tensor):
        x = x + m1
    elif m1:
        x = x + act @ W["layers.1.second"].T
    x = rms_norm(x)
    return x, x @ m.unembed.T + BIAS[:x.shape[1]], m._scores(x, "pointer", HEADS)


def chance(logits, s, ids, c=MOON):
    """Chance of c as the next character: vocabulary part, copied part, and the chance with the pointer muted."""
    lv = logits.logsumexp(-1)
    z = torch.logaddexp(lv, s.logsumexp(-1))
    voc = (logits[..., c] - z).exp()
    cop = (s.masked_fill((ids != c)[:, None, :], -torch.inf).logsumexp(-1) - z).exp()
    return voc, cop, (logits[..., c] - lv).exp()


def whole(logits, s, ids, ptr=True):
    """The full next-character distribution, and its vocabulary part."""
    if not ptr:
        p = logits.softmax(-1)
        return p, p
    both = torch.cat([logits, s], -1).softmax(-1)
    v = both[..., :NV]
    return v.clone().scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), both[..., NV:]), v


def write(seeds, table=True, own=True, m0=True, m1=True, ptr=True):
    """Same text as common.poem for each seed when nothing is removed (key/value cache, one character at a time)."""
    E, B, gens = vectors(table, own), len(seeds), [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, LEN + 1, dtype=torch.long)                   # position 0 is `~`
    K, U, before = {}, {}, {}

    def score(name, index, h, t):
        if t == 0:
            K[name], before[name] = torch.zeros(B, LEN, WIDTH, dtype=F64), torch.zeros(B, HALF, dtype=F64)
        k = h @ W[name + ".k"].T
        K[name][:, t, :HALF], K[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = h @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[..., 0] / WIDTH ** 0.5 + W[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        x = E[ids[:, t]]
        for l, mlp in enumerate((m0, m1)):
            h, add = rms_norm(x), 0
            for i in range(HEADS):
                n = f"layers.{l}.heads.{i}"
                a = score(n, i, h, t).softmax(-1)
                if t == 0:
                    U[n] = torch.zeros(B, LEN, WIDTH, dtype=F64)
                U[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None] @ U[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            if mlp:
                x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ m.unembed.T + BIAS[t]
        if ptr:
            both = torch.cat([logits, score("pointer", HEADS, x, t)], -1).softmax(-1)
            p = both[:, :NV].clone().scatter_add_(1, ids[:, :t + 1], both[:, NV:])
        else:
            p = logits.softmax(-1)
        lp = p.log()
        lp[:, 1] = -torch.inf
        q = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


def many(seeds, size=500, **kw):
    return torch.cat([write(seeds[i:i + size], **kw) for i in range(0, len(seeds), size)])


def corpus(name, **kw):
    """The poems of one condition, kept in the run dir."""
    if SMOKE:
        return many(SEEDS, **kw)
    path = os.path.join(RUN, f"corpus-{name}.txt.gz")
    if not os.path.exists(path):
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in many(SEEDS, **kw).tolist():
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f])
    probe = [0, N // 2, N - 1]
    assert ids.shape == (N, LEN + 1) and torch.equal(write([SEEDS[i] for i in probe], **kw), ids[probe]), f"{path} is stale"
    return ids


# ---------- the same removals through stock code, for the gates ----------
def edited(*zero):
    """A second Daughter with some tensors of an in-memory copy set to zero."""
    w = {k: v.clone() for k, v in W.items()}
    for name in zero:
        w[name].zero_()
    return Daughter(w, CONFIG)


def muted():
    """Stock forward with the copied part taken out and the rest scaled up to 1."""
    d = edited()
    stock = d.forward

    def forward(ids, cache=None):
        c = {}
        p = stock(ids, c).exp()
        rest = (p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), c["copy"])).clamp_min(0)
        return (rest / rest.sum(-1, keepdim=True)).log()

    d.forward = forward
    return d


STOCK = {"table": lambda: edited("input.meaning"), "own": lambda: edited("input.word"),
         "m0": lambda: edited("layers.0.second"), "m1": lambda: edited("layers.1.second"), "ptr": muted,
         "a0": lambda: edited("layers.0.heads.0.o", "layers.0.heads.1.o"),
         "a1": lambda: edited("layers.1.heads.0.o", "layers.1.heads.1.o")}


def mine(ids, cut=None):
    """My reader with one part removed: the full distribution."""
    x, act = trunk(vectors(cut != "table", cut != "own")[ids], a0=cut != "a0", m0=cut != "m0", a1=cut != "a1")
    _, lg, s = final(x, act, m1=cut != "m1")
    return whole(lg, s, ids, ptr=cut != "ptr")[0]


# =====================================================================================================
hdr("GATES")
# =====================================================================================================
sha_start = sha256()
gate[1] = sha_start == SHA
print(f"gate 1  weights sha256 {sha_start}, as recorded: {gate[1]}")
main = corpus("intact")
X = main[:, :-1]                                                      # the 80 characters she reads
log(f"{N} intact poems ready")
gap = max(float((mine(X[k:k + CHUNK]).log() - m.forward(X[k:k + CHUNK])).abs().max()) for k in range(0, min(200, N), CHUNK))
gate[2] = gap < 1e-9
print(f"gate 2  my reader, nothing removed, against stock on {min(200, N)} poems: largest log-probability gap {gap:.1e}")
gaps = {}
for cut, build in STOCK.items():
    a, b = mine(X[:50], cut), build().forward(X[:50]).exp()
    gaps[cut] = float((a - b).abs().max())
gate[3] = max(gaps.values()) < 1e-9
print("gate 3  each removal against stock on edited weights, largest probability gap: " + ", ".join(f"{k} {v:.1e}" for k, v in gaps.items()))
same = {"intact": sum(m.decode(main[k].tolist()) == poem(m, SEEDS[k], n=LEN, temperature=TEMP) for k in range(5 if SMOKE else 20))}
few = SEEDS[:2 if SMOKE else 5]
for cut in ("table", "own", "m0", "m1", "ptr"):
    d, got = STOCK[cut](), write(few, **{cut: False})
    same[cut] = sum(m.decode(got[k].tolist()) == poem(d, s, n=LEN, temperature=TEMP) for k, s in enumerate(few))
gate[4] = all(v == (len(few) if k != "intact" else (5 if SMOKE else 20)) for k, v in same.items())
print("gate 4  my writer gives the text of stock generate(): " + ", ".join(f"{k} {v}" for k, v in same.items())
      + f" (of 20 intact, {len(few)} per removal)")
old = many(list(range(180001, 180001 + (60 if SMOKE else 1000))))[:, :-1]
a18 = float(torch.cat([mine(old[k:k + CHUNK])[..., MOON] for k in range(0, len(old), CHUNK)]).mean())
p40 = many(list(range(1, 41)))
tgt = p40[:, 1:, None]
l40 = {cut: float(-mine(p40[:, :-1], cut).gather(2, tgt).log().mean()) for cut in (None, "table", "own")}
p200 = many(list(range(1, 201)))[:, :-1]
ai = [float(mine(p200, cut)[..., AI].mean()) for cut in (None, "ptr")]
got = (f"{100 * a18:.4f}%", f"{l40['table'] - l40[None]:+.3f}", f"{l40['own'] - l40[None]:+.3f}", f"{100 * ai[0]:.2f}%", f"{100 * ai[1]:.2f}%")
want = ("1.4069%", "+0.802", "+0.239", "2.61%", "2.97%")
gate[5] = got == want or SMOKE
print(f"gate 5  anchors: average chance of 月 on D18's poems {got[0]} (D18: {want[0]}); loss without the table {got[1]}, without the learned")
print(f"        input vectors {got[2]} (D18: {want[1]}, {want[2]}); chance of 愛 {got[3]}, with the pointer muted {got[4]} (D06: {want[3]}, {want[4]})")
print(f"        the bias is the same at every place: largest difference {float((BIAS - BIAS[0]).abs().max()):.1e}")
log("gates done")
if not all(gate.values()):
    print(f"VERDICT: BLOCKED (gates {gate})")
    sys.exit(1)

# ---------- one pass over the intact poems, every condition ----------
prv = torch.cat([torch.full_like(X[:, :1], -1), X[:, :-1]], 1)
AT = {"歲": X == SUI, "夜": X == YE, "年": X == NIAN, "我是": (X == SHI) & (prv == WO)}
AT["the four"] = AT["歲"] | AT["夜"] | AT["年"] | AT["我是"]
AT["~"] = X == TILDE
AT["other marks"] = torch.stack([X == i for i in MARKS if i != TILDE]).any(0)
AT["all other words"] = ~(AT["the four"] | AT["~"] | AT["other marks"])
AT["everywhere"] = torch.ones_like(X, dtype=torch.bool)

mean0, mean1, cnt_ = 0, 0, 0                                          # average output of the two MLPs, first 1,000 poems
for k in range(0, min(1000, N), CHUNK):
    e = vectors()[X[k:k + CHUNK]]
    x, act = trunk(e)
    x0, _ = trunk(e, m0=torch.zeros(WIDTH, dtype=F64), a1=False)      # state before the layer-0 MLP writes
    a0_ = (rms_norm(x0) @ W["layers.0.first"].T).relu()
    mean0, mean1, cnt_ = mean0 + a0_.sum((0, 1)), mean1 + act.sum((0, 1)), cnt_ + act.shape[0] * act.shape[1]
MEAN0, MEAN1 = (mean0 / cnt_) @ W["layers.0.second"].T, (mean1 / cnt_) @ W["layers.1.second"].T

# trunk settings -> (name, what the layer-1 MLP does); each gives a chance with the pointer and one with it muted
JOBS = [(dict(table=t), dict(m0=bool(z)), [((t, z, o), bool(o)) for o in (1, 0)]) for t in (1, 0) for z in (1, 0)]
JOBS[0][2].append(("m1 mean", MEAN1))
JOBS += [(dict(own=False), {}, [("own", True)]), ({}, dict(a0=False), [("a0", True)]), ({}, dict(a1=False), [("a1", True), ("L1", False)]),
         ({}, dict(a0=False, m0=False), [("L0", True)]), ({}, dict(m0=MEAN0), [("m0 mean", True)]), (dict(table="mean"), {}, [("table mean", True)])]
P = {}
COP = torch.zeros(N, LEN, dtype=F64)                                  # copied part of the intact chance of 月
SUMS = {k: torch.zeros(NV, NV, dtype=F64) for k in ("intact", *PARTS, "own", "out table", "out own")}  # [read, next]
U_T, U_O = U_TAB - U_TAB.mean(0), U_OWN - U_OWN.mean(0)
OUT = {k: torch.zeros(N, LEN, dtype=F64) for k in ("table row", "learned vector", "count")}
TAGS = [r for r in range(96) if float(D[r, MOON]) > float(D[r].min()) + 1e-6]
OFF = D.min(1).values                                                 # a tag row's value for "not marked"
TAGQ = torch.zeros(N, LEN, len(TAGS), dtype=F64)                      # what each tag of 月 adds to its score
VOC = torch.zeros(N, LEN, dtype=F64)
count = (BIAS[0] - BIAS[0].min()).exp()                               # training counts + 1 (D12, D17)
MEAN_COUNT = float((count - 1).mean())
D_COUNT = math.log((MEAN_COUNT + 1) / float(count[MOON]))


def shifted(voc, cop, delta):
    """Chance of a character when only its own vocabulary score moves by delta."""
    e = voc * delta.exp()
    return (e + cop) / (1 - voc + e)


for k in range(0, N, CHUNK):
    ids, r = X[k:k + CHUNK], slice(k, k + CHUNK)
    flat = ids.reshape(-1)
    for vec, tr, outs in JOBS:
        x, act = trunk(vectors(**vec)[ids], **tr)
        for key, m1 in outs:
            xn, lg, s = final(x, act, m1)
            voc, cop, mute = chance(lg, s, ids)
            if isinstance(key, tuple):
                P.setdefault(key + (1,), torch.zeros(N, LEN, dtype=F64))[r] = voc + cop
                P.setdefault(key + (0,), torch.zeros(N, LEN, dtype=F64))[r] = mute
            else:
                P.setdefault(key, torch.zeros(N, LEN, dtype=F64))[r] = voc + cop
            slot = {(1, 1, 1): "intact", (0, 1, 1): "table", (1, 0, 1): "m0", (1, 1, 0): "m1", "own": "own"}.get(key)
            if slot:
                full, v = whole(lg, s, ids)
                SUMS[slot].index_add_(0, flat, full.reshape(-1, NV))
            if slot == "intact":
                SUMS["ptr"].index_add_(0, flat, lg.softmax(-1).reshape(-1, NV))
                COP[r], VOC[r] = cop, voc
                for name, U_ in (("out table", U_T), ("out own", U_O)):
                    SUMS[name].index_add_(0, flat, shifted(v, full - v, -(xn @ U_.T)).reshape(-1, NV))
                OUT["table row"][r] = shifted(voc, cop, -(xn @ U_T[MOON]))
                OUT["learned vector"][r] = shifted(voc, cop, -(xn @ U_O[MOON]))
                OUT["count"][r] = shifted(voc, cop, torch.full_like(voc, D_COUNT))
                TAGQ[r] = (xn @ W["output.meaning"][:, TAGS]) * (D[TAGS, MOON] - OFF[TAGS])
    if (k // CHUNK) % 10 == 9:
        log(f"   read {k + CHUNK} of {N} poems under every condition")
P0 = P[INTACT]
log("reading done")

# =====================================================================================================
hdr("P1-P3. WITHOUT ONE PART, ON THE SAME TEXT (chance of 月 as the next character)")
# =====================================================================================================
four = AT["the four"]
print(f"{N:,} poems, seeds {SEEDS[0]}..{SEEDS[-1]}, {X.numel():,} places; {int(four.sum()):,} of them after 歲, 夜, 年 or 我是")
print(f"with everything in place the chance of 月 there is {mean_at(P0, four).pct(2)}")
LOSS = {p: lost(P[LOO[p]], four) for p in PARTS}
for p in PARTS:
    print(f"   without the {NAME[p]:12s} {mean_at(P[LOO[p]], four).pct(2):28s} loss {LOSS[p].pct(1, '+')}")
order = sorted(PARTS, key=lambda p: -LOSS[p].v)
print("order by loss: " + " > ".join(NAME[p] for p in order))
diffs = {p: LOSS["table"] - LOSS[p] for p in PARTS[1:]}
for p, d_ in diffs.items():
    print(f"   table loss minus {NAME[p]} loss: {100 * d_.v:+.1f} points [{100 * d_.ci()[0]:+.1f}, {100 * d_.ci()[1]:+.1f}]")
stack = torch.stack([LOSS[p].b for p in PARTS])
exact = float((stack.argsort(0, descending=True) == torch.arange(4)[:, None]).all(0).double().mean())
seen = torch.tensor([PARTS.index(p) for p in order])
again = float((stack.argsort(0, descending=True) == seen[:, None]).all(0).double().mean())
print(f"share of {BOOT:,} resamples with my predicted order {exact:.3f}, with the order found {again:.3f}")
P1 = all(d_.ci()[0] > 0 for d_ in diffs.values())
P2 = tuple(order) == PARTS
P3 = LOSS["table"].v >= 0.5
print(f"\nP1 (table first, every interval above 0): {P1}")
print(f"P2 (table > layer-0 MLP > layer-1 MLP > pointer): {P2}")
print(f"P3 (without the table at least half is gone): {100 * LOSS['table'].v:.1f}% -> {P3}")
log("P1-P3 done")

# =====================================================================================================
hdr("P4. FREE WRITING (the same seeds written again with one part removed)")
# =====================================================================================================
FREE = {"intact": main}
for cut in (*PARTS, "own"):
    FREE[cut] = corpus(cut, **{cut: False})
    log(f"   poems without {cut} ready")


def follow(ids):
    """Per poem and context: how often it was read, how often 月 came next."""
    a, b = ids[:, :-1], ids[:, 1:]
    before = torch.cat([torch.full_like(a[:, :1], -1), a[:, :-1]], 1)
    at = {"歲": a == SUI, "夜": a == YE, "年": a == NIAN, "我是": (a == SHI) & (before == WO), "~": a == TILDE}
    return {c: (k.sum(1).double(), (k & (b == MOON)).sum(1).double()) for c, k in at.items()}


FO = {c: follow(ids) for c, ids in FREE.items()}
CTX = ("歲", "夜", "年", "我是")
keep = [c for c in CTX if min(float(FO[f][c][0].sum()) for f in ("intact", *PARTS)) >= (1 if SMOKE else 20)]
print("times each context was written, and 月 right after it:")
for f in FREE:
    print(f"   {'nothing removed' if f == 'intact' else 'no ' + NAME[f]:24s} "
          + "   ".join(f"{c} {int(FO[f][c][0].sum()):5d}, 月 {int(FO[f][c][1].sum()):4d}" for c in (*CTX, "~")))
print(f"contexts kept (at least 20 in every condition): {' '.join(keep)}")
w_n = torch.stack([FO["intact"][c][0] for c in keep], 1)              # [poems, contexts]
w_v, w_b = w_n.sum(0) / w_n.sum(), (DRAWS @ w_n) / (DRAWS @ w_n).sum(1, keepdim=True)


def rate(f):
    r = [ratio(FO[f][c][1], FO[f][c][0]) for c in keep]
    return Est(sum(float(w) * e.v for w, e in zip(w_v, r)), sum(w_b[:, k] * e.b for k, e in enumerate(r)))


RATE = {f: rate(f) for f in FREE}
print("\nhow often 月 follows the four (each weighted as in the intact poems), and 月's share of everything she writes:")
SHARE = {f: ratio((ids[:, 1:] == MOON).sum(1), torch.full((N,), LEN)) for f, ids in FREE.items()}
FALL = {}
for f in FREE:
    line = f"   {'nothing removed' if f == 'intact' else 'no ' + NAME[f]:24s} after the four {RATE[f].pct(2):26s} 月 in all {SHARE[f].pct(2)}"
    if f != "intact":
        FALL[f] = RATE[f] - RATE["intact"]
        rel = Est(1, torch.ones(BOOT, dtype=F64)) - RATE[f] / RATE["intact"]
        line += f"; after the four {FALL[f].pct(2, '+')} points, loss {rel.pct(1, '+')}"
    print(line)
print("after 歲 alone: " + ", ".join(f"{'intact' if f == 'intact' else 'no ' + NAME[f]} {ratio(FO[f]['歲'][1], FO[f]['歲'][0]).pct(1)}" for f in FREE))
print("after ~ alone:  " + ", ".join(f"{'intact' if f == 'intact' else 'no ' + NAME[f]} {ratio(FO[f]['~'][1], FO[f]['~'][0]).pct(1)}" for f in FREE))
f_order = sorted(PARTS, key=lambda p: FALL[p].v)
print("order by fall after the four: " + " > ".join(NAME[p] for p in f_order))
P4 = f_order[0] == "table" and FALL["table"].ci()[1] < 0
print(f"\nP4 (the table brings the largest fall, interval below 0): {P4}")
for f in FREE:
    print(f"   sample, {'intact' if f == 'intact' else 'no ' + NAME[f]}: {''.join(show(int(i)) for i in FREE[f][0])}")
log("P4 done")

# =====================================================================================================
hdr("VERDICT (rules from PREREG.md)")
# =====================================================================================================
verdict = "REFUTED" if not P1 else "SUPPORTED" if P2 and P3 and P4 else "PARTIALLY SUPPORTED"
print("gates: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in sorted(gate.items())))
print(f"P1 {P1}, P2 {P2}, P3 {P3}, P4 {P4}")
print(f"VERDICT: {verdict}")

# =====================================================================================================
hdr("S1. PLACE BY PLACE")
# =====================================================================================================
wrote = main[:, 1:] == MOON
print("place               places   chance of 月   share of   share of her    loss without")
print("                             (intact)       the chance  written 月     table                   layer-0 MLP             layer-1 MLP             pointer")
for name in ("the four", *CTX, "~", "other marks", "all other words", "everywhere"):
    k = AT[name]
    if not int(k.sum()):
        continue
    print(f"{name:16s} {int(k.sum()):9,d}   {100 * mean_at(P0, k).v:6.2f}%       {100 * float(P0[k].sum() / P0.sum()):5.1f}%      {100 * float((wrote & k).sum() / wrote.sum()):5.1f}%         "
          + "  ".join(f"{lost(P[LOO[p]], k).pct(1, '+'):22s}" for p in PARTS))
cur = torch.bincount(X.reshape(-1), minlength=NV).double()
R0 = SUMS["intact"] / cur[:, None]
often = cur >= (5 if SMOKE else 100)
top = torch.where(often, R0[:, MOON], torch.zeros(NV, dtype=F64)).argsort(descending=True)[:12].tolist()
print("\ncharacters she reads at least 100 times, by the chance of 月 after them: "
      + ", ".join(f"{show(b)} {100 * float(R0[b, MOON]):.1f}% ({int(cur[b])})" for b in top))
by = SUMS["intact"][:, MOON].argsort(descending=True)[:12].tolist()
print("where the chance of 月 is, all places together: " + ", ".join(f"{show(b)} {100 * float(SUMS['intact'][b, MOON] / P0.sum()):.1f}%" for b in by))
r_sui, r_nian = (100 * float(R0[b, MOON]) for b in (SUI, NIAN))
print(f"chance of 月 averaged over all places {100 * float(P0.mean()):.2f}%; after 歲 {r_sui:.1f}%, after 年 {r_nian:.1f}%")

# =====================================================================================================
hdr("S2. TOGETHER: all 16 combinations of the four parts, after the four")
# =====================================================================================================
VAL = {k: mean_at(P[k], four) for k in itertools.product((0, 1), repeat=4)}
for k in sorted(VAL, key=lambda k: (-sum(k), k)):
    have = " + ".join(NAME[p] for p, on in zip(PARTS, k) if on) or "none of the four"
    print(f"   {VAL[k].pct(2):26s} {have}")


def shapley(val):
    out = {}
    for i, p in enumerate(PARTS):
        tot = None
        for k in itertools.product((0, 1), repeat=3):
            wgt = math.factorial(sum(k)) * math.factorial(3 - sum(k)) / math.factorial(4)
            step = (val[k[:i] + (1,) + k[i:]] - val[k[:i] + (0,) + k[i:]]) * wgt
            tot = step if tot is None else tot + step
        out[p] = tot
    return out


SH = shapley(VAL)
tot = VAL[INTACT] - VAL[(0, 0, 0, 0)]
print(f"from none of the four to all of them: {tot.pct(2, '+')} points; Shapley values (they add up to it):")
for p in sorted(PARTS, key=lambda p: -SH[p].v):
    print(f"   {NAME[p]:12s} {SH[p].pct(2, '+')} points, {(SH[p] / tot).pct(1)} of the total")
print(f"   sum of the four: {100 * sum(e.v for e in SH.values()):+.2f}")
SHS = shapley({k: mean_at(P[k], AT["歲"]) for k in VAL})
print("after 歲 alone: " + ", ".join(f"{NAME[p]} {SHS[p].pct(2, '+')}" for p in sorted(PARTS, key=lambda p: -SHS[p].v)))

# =====================================================================================================
hdr("S3. AN AVERAGE INSTEAD OF NOTHING, after the four")
# =====================================================================================================
for key, name in (("table mean", "table"), ("m0 mean", "layer-0 MLP"), ("m1 mean", "layer-1 MLP")):
    print(f"   {name:12s} replaced by its average: chance {mean_at(P[key], four).pct(2):26s} loss {lost(P[key], four).pct(1, '+')};  after 歲 alone, loss {lost(P[key], AT['歲']).pct(1, '+')}")

# =====================================================================================================
hdr("S4. THE REST OF HER")
# =====================================================================================================
print("loss when it is removed          after the four           after 歲                 after ~                  everywhere")
for key, name in (("own", "learned input vectors"), ("a0", "layer-0 attention"), ("a1", "layer-1 attention"), ("L0", "all of layer 0"), ("L1", "all of layer 1")):
    print(f"   {name:28s} " + "  ".join(f"{lost(P[key], AT[k]).pct(1, '+'):23s}" for k in ("the four", "歲", "~", "everywhere")))
print(f"output side, 月 alone (its training count is {int(round(float(count[MOON]))) - 1}, the average character's {MEAN_COUNT:.1f}):")
for key, name in (("table row", "table row made average"), ("learned vector", "learned vector made average"), ("count", "count made average")):
    print(f"   {name:28s} " + "  ".join(f"{lost(OUT[key], AT[k]).pct(1, '+'):23s}" for k in ("the four", "歲", "~", "everywhere")))
print("share of the chance of 月 that is copied: " + ", ".join(f"{k} {ratio((COP * AT[k]).sum(1), (P0 * AT[k]).sum(1)).pct(1)}" for k in ("the four", "歲", "夜", "年", "~", "everywhere")))

# =====================================================================================================
hdr("S5. THE CHARACTER JUST READ, OR THE TEXT BEFORE IT? (table left out for one of the two)")
# =====================================================================================================
E, NOTAB = vectors(), vectors(table=False)
g5 = rng(5)


def rows(mask, cap=2000):
    """(poem, place) pairs, short prefixes first."""
    r = mask.nonzero()
    if len(r) > cap:
        r = r[torch.randperm(len(r), generator=g5)[:cap]]
    return r[r[:, 1].argsort(stable=True)]


def at(r, build):
    """Chance of 月 right after each (poem, place) when build(ids, rows, places) makes the input vectors."""
    out = []
    for k in range(0, len(r), 200):
        p, t = r[k:k + 200, 0], r[k:k + 200, 1]
        ids, b = X[p, :int(t.max()) + 1], torch.arange(len(p))
        x, act = trunk(build(ids, b, t))
        _, lg, s = final(x, act)
        voc, cop, _ = chance(lg, s, ids)
        out.append((voc + cop)[b, t])
    return torch.cat(out) if out else torch.zeros(0, dtype=F64)


def now(vec):
    """Only the character just read gets another vector (one vector, or a table of 384)."""
    def build(ids, b, t):
        x = E[ids]
        x[b, t] = vec if vec.dim() == 1 else vec[ids[b, t]]
        return x
    return build


def earlier(ids, b, t):
    x = NOTAB[ids]
    x[b, t] = E[ids[b, t]]
    return x


def row_mean(r, val):
    return ratio(torch.zeros(N, dtype=F64).index_add_(0, r[:, 0], val), torch.bincount(r[:, 0], minlength=N))


ROWS = {c: rows(AT[c]) for c in (*CTX, "~")}
ONE = Est(1, torch.ones(BOOT, dtype=F64))
for c, r in ROWS.items():
    if len(r) < 2:
        continue
    b0, b1, b2 = (row_mean(r, at(r, f)) for f in (lambda ids, b, t: E[ids], now(NOTAB), earlier))
    print(f"   after {c:4s} ({len(r):4d} places): chance {100 * b0.v:5.2f}%; no table for {c[-1]} itself, loss {(ONE - b1 / b0).pct(1, '+')}; "
          f"none for anything before it, loss {(ONE - b2 / b0).pct(1, '+')}")
log("S5 done")

# =====================================================================================================
hdr("S6. 歲 AGAINST 年: which half of the input vector knows the difference?")
# =====================================================================================================
cos = lambda a, b: float(a @ b / a.norm() / b.norm())  # noqa: E731
print(f"cosine between 歲 and 年: raw table {cos(D[:, SUI], D[:, NIAN]):.2f}, table part {cos(E_TAB[SUI], E_TAB[NIAN]):.2f}, "
      f"learned part {cos(E_OWN[SUI], E_OWN[NIAN]):.2f}, whole input vector {cos(E[SUI], E[NIAN]):.2f}")
print(f"length of the two parts: table 歲 {float(E_TAB[SUI].norm()):.2f}, 年 {float(E_TAB[NIAN].norm()):.2f}; learned 歲 {float(E_OWN[SUI].norm()):.2f}, 年 {float(E_OWN[NIAN].norm()):.2f}")
shares = []
for c in ("歲", "年"):
    r = ROWS[c]
    cell = {(a, b): row_mean(r, at(r, now(E_TAB[a] + E_OWN[b]))) for a in (SUI, NIAN) for b in (SUI, NIAN)}
    print(f"at {len(r)} places after {c}, chance of 月 with table part / learned part of:")
    for (a, b), e in cell.items():
        print(f"      {show(a)} / {show(b)}   {e.pct(2)}")

    def lo(e):
        return Est(logit(e.v), (e.b / (1 - e.b)).log())
    L = {k: lo(e) for k, e in cell.items()}
    gap_ = L[SUI, SUI] - L[NIAN, NIAN]
    learned = ((L[SUI, SUI] - L[SUI, NIAN]) + (L[NIAN, SUI] - L[NIAN, NIAN])) * 0.5
    shares.append(learned / gap_)
    print(f"      gap 歲 minus 年 in log-odds {gap_.s()}; the learned half decides {shares[-1].pct(0)} of it, the table half {(ONE - shares[-1]).pct(0)}")
print(f"learned half decides at least two thirds at both kinds of places: {all(e.v >= 2 / 3 for e in shares)}")
log("S6 done")

# =====================================================================================================
hdr("S7. IS 月 SPECIAL? (every other Chinese character after its own best context)")
# =====================================================================================================
floor = 20 if SMOKE else 200
pairs = []
for c in range(NV):
    if c in MARKS or c == MOON:
        continue
    col = torch.where(cur >= floor, R0[:, c], torch.zeros(NV, dtype=F64))
    b = int(col.argmax())
    if float(col[b]) >= 0.10:
        pairs.append((b, c))
print(f"{len(pairs)} other characters have a context read at least {floor} times after which their average chance is 10% or more:")
print("   " + " ".join(f"{show(b)}{show(c)}" for b, c in pairs))
print("part removed                         月 after 歲    others: 10%, 50%, 90% point      others that lose less")
SPECIAL = {}
for key, name in (("table", "table"), ("m0", "layer-0 MLP"), ("m1", "layer-1 MLP"), ("ptr", "pointer"), ("own", "learned input vectors"),
                  ("out table", "own table row, output side"), ("out own", "own learned vector, output side")):
    los = lambda b, c: 1 - float(SUMS[key][b, c] / SUMS["intact"][b, c])  # noqa: E731
    o = torch.tensor([los(b, c) for b, c in pairs], dtype=F64)
    mo = los(SUI, MOON)
    q = o.quantile(torch.tensor([0.1, 0.5, 0.9], dtype=F64)).tolist()
    SPECIAL[key] = (mo, q)
    print(f"   {name:32s} {100 * mo:+6.1f}%       {100 * q[0]:+6.1f}%, {100 * q[1]:+6.1f}%, {100 * q[2]:+6.1f}%          {int((o < mo).sum())} of {len(o)}")
first = [max(PARTS, key=lambda p: 1 - float(SUMS[p][b, c] / SUMS["intact"][b, c])) for b, c in pairs]
print("part with the largest loss of the four, over the other characters: " + ", ".join(f"{NAME[p]} {first.count(p)}" for p in PARTS))
mo, q = SPECIAL["table"]
print(f"the table loss of 月 lies between the 10% and 90% points of the others: {q[0] <= mo <= q[2]}")

# =====================================================================================================
hdr("S8. WHO PUSHES DIRECTLY? (月's score against the average character's, split by who wrote it)")
# =====================================================================================================
SLOTS = ("input, table part", "input, learned part", "L0H0", "L0H1", "layer-0 MLP", "L1H0", "L1H1", "layer-1 MLP")
PUSH = torch.zeros(N, LEN, len(SLOTS), dtype=F64)
dirn, worst = m.unembed[MOON] - m.unembed.mean(0), 0.0
for k in range(0, N, CHUNK):
    ids = X[k:k + CHUNK]
    bits = [E_TAB[ids], E_OWN[ids]]
    x = bits[0] + bits[1]
    for l in range(2):
        h, base = rms_norm(x), x
        for i in range(HEADS):
            n = f"layers.{l}.heads.{i}"
            bits.append(m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T)
            x = x + bits[-1]
        bits.append((rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T)
        x = x + bits[-1]
    scale = (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
    PUSH[k:k + CHUNK] = torch.stack([(b / scale) @ dirn for b in bits], -1)
    if k == 0:
        lg = final(*trunk(E[ids]))[1]
        worst = float(((lg[..., MOON] - lg.mean(-1)) - PUSH[:CHUNK].sum(-1) - (BIAS[0, MOON] - BIAS[0].mean())).abs().max())
print(f"check: the pieces and the count add up to the score, largest gap {worst:.1e}; the count alone gives {float(BIAS[0, MOON] - BIAS[0].mean()):+.2f} everywhere")
print("piece                    after 歲    after 年    after 夜    after ~     everywhere   歲 minus everywhere   歲 minus 年")
G = {c: PUSH[AT[c]].mean(0) for c in ("歲", "年", "夜", "~", "everywhere")}
for j, name in enumerate(SLOTS):
    v = [float(G[c][j]) for c in ("歲", "年", "夜", "~", "everywhere")]
    print(f"   {name:20s} " + "  ".join(f"{a:+9.2f} " for a in v) + f"   {v[0] - v[4]:+9.2f}             {v[0] - v[1]:+9.2f}")
v = [float(G[c].sum()) for c in ("歲", "年", "夜", "~", "everywhere")]
print(f"   {'all pieces':20s} " + "  ".join(f"{a:+9.2f} " for a in v) + f"   {v[0] - v[4]:+9.2f}             {v[0] - v[1]:+9.2f}")
log("S8 done")

# =====================================================================================================
hdr("S9. WHICH TAGS? (one mark taken off at a time)")
# =====================================================================================================
themes = {}
with open(os.path.join(LANE, "runs", "20261224-wave2-D15", "themes.tsv"), encoding="utf8") as f:
    for line in f:
        if not line.startswith("#"):
            a, b = line.rstrip("\n").split("\t")[:2]
            themes[int(a)] = b
S_TAGS = [r for r in range(96) if float(D[r, SUI]) > float(OFF[r]) + 1e-6]
r = ROWS["歲"]
b0 = row_mean(r, at(r, now(E)))
IN = W["input.meaning"]
print(f"on 歲 as she reads it ({len(r)} places, chance of 月 {b0.pct(2)}), tags {S_TAGS}:")
for t_ in S_TAGS:
    b1 = row_mean(r, at(r, now(E[SUI] - IN[:, t_] * (D[t_, SUI] - OFF[t_]))))
    print(f"   without mark {t_:2d}, {themes[t_]:34s} chance {100 * b1.v:5.2f}%, loss {(ONE - b1 / b0).pct(1, '+')}")
b1 = row_mean(r, at(r, now(E[SUI] - IN[:, S_TAGS] @ (D[S_TAGS, SUI] - OFF[S_TAGS]))))
print(f"   without all {len(S_TAGS)} marks {'':31s} chance {100 * b1.v:5.2f}%, loss {(ONE - b1 / b0).pct(1, '+')}")
b1 = row_mean(r, at(r, now(E[SUI] - IN[:, 96:] @ D[96:, SUI])))
print(f"   without its sound (rows 96-127) {'':22s} chance {100 * b1.v:5.2f}%, loss {(ONE - b1 / b0).pct(1, '+')}")
print("on 月 as she writes it: what each mark adds to its score, and the loss without it")
print("   mark                                          after 歲: adds, loss    after 夜: adds, loss    after ~: adds, loss     everywhere: adds, loss")
for j, t_ in enumerate(TAGS):
    Q = shifted(VOC, COP, -TAGQ[..., j])
    print(f"   {t_:2d} {themes[t_]:40s} " + "   ".join(
        f"{float(TAGQ[..., j][AT[c]].mean()):+5.2f}, {100 * lost(Q, AT[c]).v:+6.1f}%    " for c in ("歲", "夜", "~", "everywhere")))
Q = shifted(VOC, COP, -TAGQ.sum(-1))
print(f"   all {len(TAGS)} marks {'':31s} " + "   ".join(f"{float(TAGQ.sum(-1)[AT[c]].mean()):+5.2f}, {100 * lost(Q, AT[c]).v:+6.1f}%    " for c in ("歲", "夜", "~", "everywhere")))
log("S9 done")

sha_end = sha256()
print(f"\nweights sha256 at the end {sha_end}, unchanged: {sha_end == sha_start}")
print(f"runtime {time.time() - T0:.0f} s, {torch.get_num_threads()} thread")
