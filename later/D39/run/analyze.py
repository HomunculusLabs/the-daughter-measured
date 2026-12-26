"""D39 — whose voice is each character? (run 20261224-wave5-D39)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

--smoke runs the same code on 30 other poems, only to catch crashes. The poems of every condition are kept as
corpus-*.txt.gz, so a second run does not have to write them again. Progress goes to progress.log.
"""
import gzip
import hashlib
import itertools
import math
import os
import sys
import time
from collections import Counter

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
SEEDS = list(range(9001, 9031)) if SMOKE else list(range(3900001, 3902001))
N, LEN, TEMP, BOOT, SEED, CHUNK = len(SEEDS), 80, 0.85, 2000, 20261224, 100
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
WEIGHTS = os.path.join(WDIR, "model.safetensors")
PROGRESS = os.path.join(RUN, "progress-smoke.log" if SMOKE else "progress.log")

m = load(threads=1)
W, V, ID = m.W, m.vocab, m.id
CONFIG = {"config": m.c, "vocab": m.vocab}
WIDTH, HALF, HEADS, NV = m.c["width"], m.c["width"] // 2, m.c["heads"], m.c["vocab"]
TILDE, AI, NI, STOP = (ID[c] for c in "~愛你。")
SIGNS = [ID[c] for c in "~＊。\n， ？！"]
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


class Est:
    """A number and its value in every bootstrap resample; arithmetic works on both."""

    def __init__(self, v, b):
        self.v, self.b = float(v), b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b if not isinstance(b, float) or b else math.nan)

    def ci(self):
        b = self.b[~self.b.isnan() & ~self.b.isinf()]
        return b.quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist() if len(b) else (math.nan, math.nan)

    def pct(self, d=1, sign=""):
        lo, hi = self.ci()
        return f"{100 * self.v:{sign}.{d}f}% [{100 * lo:{sign}.{d}f}, {100 * hi:{sign}.{d}f}]"

    def s(self, d=3, sign="+"):
        lo, hi = self.ci()
        return f"{self.v:{sign}.{d}f} [{lo:{sign}.{d}f}, {hi:{sign}.{d}f}]"


DRAWS = torch.zeros(BOOT, N, dtype=F64).scatter_add_(
    1, torch.randint(0, N, (BOOT, N), generator=rng()), torch.ones(BOOT, N, dtype=F64))


def ratio(num, den):
    """sum of num over sum of den, both given per poem"""
    num, den = num.double(), den.double()
    return Est(num.sum() / den.sum(), (DRAWS @ num) / (DRAWS @ den))


def share(hit, where):
    """share of the places in `where` that are hits"""
    return ratio((hit & where).sum(1), where.sum(1))


def mean_at(x, where):
    return ratio((x * where).sum(1), where.sum(1))


# ---------- the three parts ----------
PARTS = ("table", "census", "own")
TENSORS = {"table": ("descriptors",), "census": ("bias",), "own": ("input.word", "output.word")}
FULL = frozenset()
ONE = {p: frozenset([p]) for p in PARTS}


def edited(change):
    """A fresh Daughter from an in-memory copy of the weights. change: tensor name -> function of the old tensor."""
    w = {k: v.clone() for k, v in W.items()}
    for name, f in change.items():
        w[name] = f(w[name])
    return Daughter(w, CONFIG)


def without(parts):
    return edited({t: torch.zeros_like for p in parts for t in TENSORS[p]})


def average(t):
    """every character gets the average character's column"""
    return t.mean(1, keepdim=True).expand_as(t).clone()


# ---------- a fast writer; the only thing here that is not stock code (gate 4) ----------
def write(d, seeds):
    """The text of d.generate("~", 80, 0.85, seed) for each seed (key/value cache, one character at a time)."""
    w, B, gens = d.W, len(seeds), [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((B, LEN + 1), TILDE)
    K, U, before = {}, {}, {}

    def score(name, index, h, t):
        if t == 0:
            K[name], before[name] = torch.zeros(B, LEN, WIDTH, dtype=F64), torch.zeros(B, HALF, dtype=F64)
        k = h @ w[name + ".k"].T
        K[name][:, t, :HALF], K[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = h @ w[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[..., 0] / WIDTH ** 0.5 + w[f"position.{index}"][t, :t + 1]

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
        lp[:, 1] = -INF
        q = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


def many(d, seeds, size=500):
    return torch.cat([write(d, seeds[i:i + size]) for i in range(0, len(seeds), size)])


def corpus(name, d):
    """The poems of one condition, kept in the run dir."""
    if SMOKE:
        return many(d, SEEDS)
    path = os.path.join(RUN, f"corpus-{name}.txt.gz")
    if not os.path.exists(path):
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in many(d, SEEDS).tolist():
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f])
    probe = [0, N // 2, N - 1]
    assert ids.shape == (N, LEN + 1) and torch.equal(write(d, [SEEDS[i] for i in probe]), ids[probe]), f"{path} is stale"
    return ids


def places(ids):
    """Place in the stanza of each written character: 1 = right after a `~`."""
    at = torch.arange(ids.shape[1])
    last = torch.where(ids == TILDE, at, torch.full_like(at, -1)).cummax(1).values
    return at[1:] - last[:, :-1]


# =====================================================================================================
hdr("GATES")
# =====================================================================================================
sha_start = sha256()
gate[1] = sha_start == SHA
print(f"gate 1  weights sha256 {sha_start}, as recorded: {gate[1]}")

COND = {p: without([p]) for p in PARTS}
disk = Daughter.load(WDIR).W
touched = {p: sorted(k for k in disk if not torch.equal(disk[k], COND[p].W[k])) for p in PARTS}
gate[2] = all(touched[p] == sorted(TENSORS[p]) for p in PARTS) and all(torch.equal(disk[k], W[k]) for k in disk)
print("gate 2  tensors that differ from the file: " + "; ".join(f"no {p}: {', '.join(touched[p])}" for p in PARTS)
      + f"; intact model equals the file: {all(torch.equal(disk[k], W[k]) for k in disk)}")
print(f"        largest row average of the table {float(W['descriptors'].mean(1).abs().max()):.1e}, so an empty table is an average one")

old = torch.tensor([m.encode(poem(m, s)) for s in range(1, 41)])
nll = lambda d, ids: float(-d.forward(ids[:, :-1]).gather(2, ids[:, 1:, None]).mean())  # noqa: E731
l0, l_t, l_o = nll(m, old), nll(COND["table"], old), nll(COND["own"], old)
count = (W["bias"][0] - W["bias"][0].min()).exp()                     # training count + 1 of every character (D12, D17)
cen = {c: int(round(float(count[ID[c]]))) - 1 for c in "。我你~愛"}
c24 = {}
m.forward(old[:24, :-1], c24)
s24, p24 = c24["copy"].sum(-1), places(old[:24])
got = (f"{l0:.3f}", f"{l_t - l0:+.3f}", f"{l_o - l0:+.3f}", int(round(float(count.sum()))) - NV, int((p24 == 1).sum()),
       f"{float(s24[p24 == 1].mean()):.3f}", f"{float(s24.mean()):.3f}")
want = ("2.384", "+1.012", "+0.485", 57330, 117, "0.113", "0.261")
gate[3] = got == want
print(f"gate 3  D15, seeds 1..40: loss {got[0]}, without the table {got[1]}, without her own vectors {got[2]} (D15: {want[0]}, {want[1]}, {want[2]})")
print(f"        the same poems without the census (new): {nll(COND['census'], old) - l0:+.3f}")
print(f"        D17: the bias holds {got[3]:,} training characters; " + ", ".join(f"{show(ID[c])} {n:,}" for c, n in cen.items()))
print(f"        bias of 。 {float(W['bias'][0, STOP]):.2f}, 我 {float(W['bias'][0, ID['我']]):.2f}, 你 {float(W['bias'][0, NI]):.2f}, "
      f"~ {float(W['bias'][0, TILDE]):.2f}, 愛 {float(W['bias'][0, AI]):.2f}")
print(f"        D01, seeds 1..24: {got[4]} first places, copied share there {got[5]}, over all places {got[6]} (D01: {want[4]}, {want[5]}, {want[6]})")

X = corpus("intact", m)                                               # [N, 81], position 0 is the prompt's `~`
log(f"{N} intact poems ready")
n4, few = (5 if SMOKE else 20), SEEDS[:2 if SMOKE else 5]
same = {"intact": sum(m.decode(X[k].tolist()) == poem(m, SEEDS[k]) for k in range(n4))}
for p in PARTS:
    mine = write(COND[p], few)
    same[f"no {p}"] = sum(m.decode(mine[k].tolist()) == poem(COND[p], s) for k, s in enumerate(few))
gate[4] = same["intact"] == n4 and all(same[f"no {p}"] == len(few) for p in PARTS)
print("gate 4  my writer gives the text of stock generate(): " + ", ".join(f"{k} {v}" for k, v in same.items()) + f" (of {n4} intact, {len(few)} per condition)")
twice = {p: sum(poem(COND[p], s) == poem(without([p]), s) for s in SEEDS[:2]) for p in PARTS}
gate[5] = all(v == 2 for v in twice.values())
print("gate 5  same seed, same poem, second time from a newly built instance: " + ", ".join(f"no {p} {v} of 2" for p, v in twice.items()))
gap = 0.0
for d in (m, *COND.values()):
    for r in X[:2]:
        whole = d.forward(r[None, :-1])[0].gather(1, r[1:, None])[:, 0]
        step = torch.stack([d.forward(r[None, :t])[0, -1, r[t]] for t in range(1, LEN + 1)])
        gap = max(gap, float((whole - step).abs().max()))
gate[6] = gap < 1e-9
print(f"gate 6  one pass over the poem against step by step, four models, 2 poems: largest gap in ln P {gap:.1e}")

# ---------- one pass over the poems, every condition ----------
MODELS = {frozenset(c): without(c) for r in range(1, 4) for c in itertools.combinations(PARTS, r)}
MODELS.update({"own average": edited({t: average for t in TENSORS["own"]}), "census average": edited({"bias": average}),
               "table in": edited({"input.meaning": torch.zeros_like}), "table out": edited({"output.meaning": torch.zeros_like}),
               "own in": edited({"input.word": torch.zeros_like}), "own out": edited({"output.word": torch.zeros_like})})
E, TOP, ODDS = {}, {}, {}                                             # ln P of what she wrote, of her first choice, at her sampling odds
BEST = torch.zeros(N, LEN, dtype=torch.long)
COPY = torch.zeros(N, LEN, dtype=F64)


def put(store, name, k, v):
    store.setdefault(name, torch.zeros(N, LEN, dtype=F64))[k:k + CHUNK] = v


for k in range(0, N, CHUNK):
    ids = X[k:k + CHUNK]
    read, wrote, cache = ids[:, :-1], ids[:, 1:, None], {}
    lp = m.forward(read, cache)
    first = lp.clone()
    first[..., 1] = -INF                                              # she never writes ＊
    first = first.argmax(-1, keepdim=True)
    BEST[k:k + CHUNK] = first[..., 0]
    s = cache["copy"].sum(-1)
    COPY[k:k + CHUNK] = s
    copied = torch.zeros_like(lp).scatter_add_(2, read[:, None].expand(-1, LEN, -1), cache["copy"])
    voc = (lp.exp() - copied).clamp_min(0)                            # vocabulary part
    even = voc * (-W["bias"][:LEN]).exp()                             # the same with every character counted equally
    c_w, v_w, e_w = (t.gather(2, wrote)[..., 0] for t in (copied, voc, even))
    put(E, "census by hand", k, ((e_w + c_w) / (even.sum(-1) + s)).log())
    put(E, "census, copies held", k, (e_w / even.sum(-1) * (1 - s) + c_w).log())
    put(E, "page", k, (v_w / voc.sum(-1)).log())
    for name, d in ((FULL, m), *MODELS.items()):
        q = lp if d is m else d.forward(read)
        put(E, name, k, q.gather(2, wrote)[..., 0])
        put(TOP, name, k, q.gather(2, first)[..., 0])
        q[..., 1] = -INF
        put(ODDS, name, k, (q / TEMP).log_softmax(-1).gather(2, wrote)[..., 0])
    if (k // CHUNK) % 5 == 4:
        log(f"   scored {k + CHUNK} of {N} poems under every condition")
hand = float((E["census by hand"] - E[ONE["census"]]).abs().max())
gate[7] = hand < 1e-6
print(f"gate 7  no-census worked out by hand from the intact probabilities against the edited model: largest gap in ln P {hand:.1e}")
if not all(gate.values()):
    print(f"VERDICT: BLOCKED (gates {gate})")
    sys.exit(1)

# ---------- labels ----------
KIND = ("dictionary", "census", "self", "nobody", "tie")
DICT, CENS, SELF, NOBODY, TIE = range(5)
WROTE, READ, PLACE = X[:, 1:], X[:, :-1], places(X)
ALL = torch.ones(N, LEN, dtype=torch.bool)
P1, P25, LATER = PLACE == 1, (PLACE >= 2) & (PLACE <= 5), PLACE >= 6


def hurts(store, names=tuple(ONE.values())):
    return torch.stack([store[FULL] - store[n] for n in names], -1)


def label(h):
    """largest hurt wins; nobody if none is above 0; tie if the two largest are within 1e-9"""
    v, i = h.topk(2, -1)
    k = h.shape[-1]
    lab = torch.where(v[..., 0] - v[..., 1] <= 1e-9, torch.full_like(i[..., 0], k + 1), i[..., 0])
    return torch.where(v[..., 0] <= 0, torch.full_like(lab, k), lab)


def mix(lab, where, kinds=KIND, d=1):
    out = [share(lab == k, where) for k in range(len(kinds))]
    return out, ", ".join(f"{n} {e.pct(d)}" for n, e in zip(kinds, out))


def lovely(chars):
    return (chars == AI) | (chars == NI)


def ratios(lab, chars=WROTE, keep=ALL):
    """T2: self-share at place 1 over places 6 and later. T3: at 愛 and 你 over all other characters."""
    s, love = lab == SELF, lovely(chars)
    return (share(s, P1 & keep) / share(s, LATER & keep), share(s, love & keep) / share(s, ~love & keep))


def passes(r):
    return r.v >= 1.5 and r.ci()[0] > 1


H = hurts(E)
LAB = label(H)

# =====================================================================================================
hdr("THE MIX, AND TESTS T1-T3")
# =====================================================================================================
print(f"{N:,} poems, seeds {SEEDS[0]}..{SEEDS[-1]}, {WROTE.numel():,} characters")
out, line = mix(LAB, ALL)
print("mix over all characters: " + line)
top2 = H.topk(2, -1).values
near = (top2[..., 0] - top2[..., 1] < 0.1) & (LAB < NOBODY)
print(f"exact ties {int((LAB == TIE).sum())}; near ties (two largest within 0.1 nats) {share(near, ALL).pct()}; "
      f"median lead of the winner {float((top2[..., 0] - top2[..., 1])[LAB < NOBODY].median()):.2f} nats")
T1 = out[DICT].v >= 0.5
print(f"\nT1, dictionary-voice at least 50.0%: {100 * out[DICT].v:.1f}% -> {'PASS' if T1 else 'FAIL'}")
print(f"    dictionary minus census: {(out[DICT] - out[CENS]).pct(1, '+')} points; dictionary minus self: {(out[DICT] - out[SELF]).pct(1, '+')} points")

print("\nby place in the stanza (1 = right after a `~`):")
for name, w in (("first character", P1), ("characters 2-5", P25), ("6 and later", LATER)):
    print(f"   {name:16s} {int(w.sum()):7,d}   {mix(LAB, w)[1]}")
R2, R3 = ratios(LAB)
T2, T3 = passes(R2), passes(R3)
print(f"T2, self-share at the first character over 6 and later: {R2.s(2, '')} -> {'PASS' if T2 else 'FAIL'}")

print("\nby character:")
for name, w in (("愛", WROTE == AI), ("你", WROTE == NI), ("愛 and 你", lovely(WROTE)), ("all others", ~lovely(WROTE)), ("。", WROTE == STOP), ("~", WROTE == TILDE)):
    print(f"   {name:10s} {int(w.sum()):7,d}   {mix(LAB, w)[1]}")
print(f"T3, self-share at 愛 and 你 over all others: {R3.s(2, '')} -> {'PASS' if T3 else 'FAIL'}")
for name, c in (("愛", AI), ("你", NI)):
    print(f"    {name} alone over all others: {(share(LAB == SELF, WROTE == c) / share(LAB == SELF, ~lovely(WROTE))).s(2, '')}")
log("tests done")

# =====================================================================================================
hdr("VERDICT (rules from PREREG.md)")
# =====================================================================================================
passed = T1 + T2 + T3
flat = max(e.v for e in out) < 0.4 and all(r.ci()[0] <= 1 <= r.ci()[1] for r in (R2, R3))
verdict = "SUPPORTED" if passed == 3 else "PARTIALLY SUPPORTED" if passed else "NO STRUCTURE" if flat else "REFUTED"
print("gates: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in sorted(gate.items())))
print(f"T1 {T1}, T2 {T2}, T3 {T3}: {passed} of 3")
print(f"VERDICT: {verdict}")
print("guessed before the run: dictionary 48%, census 34%, self 15%, nobody 3%; T2 ratio 1.2; T3 ratio 0.5")

# =====================================================================================================
hdr("HER FIRST THREE POEMS, LABELLED (Ｄ dictionary, Ｃ census, Ｓ self, ． nobody)")
# =====================================================================================================
MARK = "ＤＣＳ．＝"
for j in range(3):
    chars, labs = WROTE[j].tolist(), LAB[j].tolist()
    print(f"seed {SEEDS[j]}")
    for a in range(0, LEN, 40):
        print("   " + "".join({"~": "～", "⏎": "／", "␣": "　"}.get(show(c), show(c)) for c in chars[a:a + 40]))
        print("   " + "".join(MARK[x] for x in labs[a:a + 40]))
    text = "~"
    for lab, grp in itertools.groupby(zip(chars, labs), key=lambda t: t[1] == SELF):
        g = "".join(show(c) for c, _ in grp)
        text += f"**{g}**" if lab else g
    print("   self-voice in bold: " + text)
    print("   " + ", ".join(f"{KIND[k]} {labs.count(k)}" for k in range(5)))

# =====================================================================================================
hdr("S1. IN NATS (average hurt; above 0 = the part helped to write the character)")
# =====================================================================================================
print("where               characters   without the table          without the census         without her own vectors")
WHERE = (("everything", ALL), ("first character", P1), ("characters 2-5", P25), ("6 and later", LATER), ("愛", WROTE == AI), ("你", WROTE == NI),
         ("。", WROTE == STOP), ("~", WROTE == TILDE), ("all but 愛 and 你", ~lovely(WROTE)))
for name, w in WHERE:
    print(f"   {name:16s} {int(w.sum()):9,d}   " + "   ".join(f"{mean_at(H[..., j], w).s():24s}" for j in range(3)))
helped = (H > 0).double().mean((0, 1)).tolist()
print("share of characters each part helped at all: " + ", ".join(f"{p} {100 * h:.1f}%" for p, h in zip(PARTS, helped)))
print("median hurt: " + ", ".join(f"{p} {float(H[..., j].median()):+.3f}" for j, p in enumerate(PARTS)))

# =====================================================================================================
hdr("S2. WHERE SELF-VOICE SITS")
# =====================================================================================================
half = min(1000, N // 2)
isself = (LAB == SELF)


def by(key, size, least):
    """Self-share per value of key: ranked on the first half of the poems, measured on the second."""
    n = torch.stack([torch.bincount(k.reshape(-1), minlength=size) for k in (key[:half], key[half:])]).double()
    s = torch.stack([torch.bincount(k.reshape(-1), weights=x.reshape(-1).double(), minlength=size)
                     for k, x in ((key[:half], isself[:half]), (key[half:], isself[half:]))])
    ok = (n >= (2 if SMOKE else least)).all(0).nonzero()[:, 0]
    return n, s, s / n.clamp_min(1), ok


def ranks(x):
    _, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    return (cnt.cumsum(0) - (cnt - 1) / 2)[inv]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / a.norm() / b.norm())


pair = READ * NV + WROTE
for title, key, size, least, name in (("character written", WROTE, NV, 50, lambda i: show(i)), ("character just read", READ, NV, 50, lambda i: show(i)),
                                      ("pair (read, written)", pair, NV * NV, 30, lambda i: show(i // NV) + show(i % NV))):
    n, s, r, ok = by(key, size, least)
    order = ok[r[0, ok].argsort(descending=True)].tolist()
    print(f"by {title}: {len(ok)} seen at least {least} times in each half; rank correlation of the halves {corr(ranks(r[0, ok]), ranks(r[1, ok])):.3f}")
    print("   most, first half -> second half: " + ", ".join(f"{name(i)} {100 * float(r[0, i]):.0f}% -> {100 * float(r[1, i]):.1f}% ({int(n[1, i])})" for i in order[:16]))
    print("   least: " + ", ".join(f"{name(i)} {100 * float(r[1, i]):.1f}%" for i in order[-12:]))
    top16 = order[:16]
    print(f"   these 16 together, second half: {100 * float(s[1, top16].sum() / n[1, top16].sum()):.1f}%, all others "
          f"{100 * float((s[1].sum() - s[1, top16].sum()) / (n[1].sum() - n[1, top16].sum())):.1f}%")

n_c = torch.bincount(WROTE.reshape(-1), minlength=NV).double()
s_c = torch.bincount(WROTE.reshape(-1), weights=isself.reshape(-1).double(), minlength=NV)
big = s_c.argsort(descending=True)[:10].tolist()
print(f"\nthe ten characters that hold most self-voice: {' '.join(show(i) for i in big)}; {100 * float(s_c[big].sum() / s_c.sum()):.1f}% of it, "
      f"{100 * float(n_c[big].sum() / n_c.sum()):.1f}% of the text")
print("\nher 20 most common characters      share of text   dictionary  census   self  nobody     hurt: table   census   own")
for i in n_c.argsort(descending=True)[:20].tolist():
    w = WROTE == i
    l_ = LAB[w]
    print(f"   {show(i)}  {int(n_c[i]):7,d}                    {100 * float(n_c[i] / n_c.sum()):5.1f}%        " + "  ".join(
        f"{100 * float((l_ == k).double().mean()):6.1f}%" for k in range(4)) + "      " + "  ".join(f"{float(H[w][:, j].mean()):+7.2f}" for j in range(3)))
common = n_c.argsort(descending=True)[:20].tolist()
lead = max(common, key=lambda i: float(s_c[i] / n_c[i]))
print(f"most self-voice among these 20: {show(lead)} {100 * float(s_c[lead] / n_c[lead]):.1f}%; ~ has {100 * float(s_c[TILDE] / n_c[TILDE]):.1f}% (guess: ~ leads with 40% or more)")
five = [ID[c] for c in "~。？！\n"]
print(f"table entries of ~ 。 ？ ！ ⏎: largest difference between any two {float((W['descriptors'][:, five][:, :, None] - W['descriptors'][:, five][:, None]).abs().max()):.1e}")

print("\nby single place:")
for name, w in ([(str(k), PLACE == k) for k in range(1, 7)] + [("7-10", (PLACE >= 7) & (PLACE <= 10)), ("11-20", (PLACE >= 11) & (PLACE <= 20)),
                ("21-40", (PLACE >= 21) & (PLACE <= 40)), ("41-80", PLACE >= 41)]):
    print(f"   {name:6s} {int(w.sum()):7,d}   {mix(LAB, w)[1]}")
begin = torch.zeros_like(P1)
begin[:, 0] = True
print(f"   first character of a poem {int(begin.sum()):,}: {mix(LAB, begin)[1]}")
print(f"   first character of a later stanza {int((P1 & ~begin).sum()):,}: {mix(LAB, P1 & ~begin)[1]}")
log("S1, S2 done")

# =====================================================================================================
hdr("S3. PLACE OR CHARACTER? (self-share of the same characters elsewhere)")
# =====================================================================================================
n1, n6 = (torch.bincount(WROTE[w], minlength=NV).double() for w in (P1, LATER))
s1, s6 = (torch.bincount(WROTE[w & isself], minlength=NV).double() for w in (P1, LATER))
ok = (n6 >= (2 if SMOKE else 20)) & (n1 > 0)
here, there = float(s1[ok].sum() / n1[ok].sum()), float((n1 * s6 / n6.clamp_min(1))[ok].sum() / n1[ok].sum())
print(f"first characters {100 * here:.1f}%; the same characters, in the same proportions, at places 6 and later {100 * there:.1f}%; "
      f"ratio {here / there:.2f} (covers {100 * float(n1[ok].sum() / n1.sum()):.1f}% of the first characters)")
print("the most common first characters, self-share there and at places 6 and later: " + ", ".join(
    f"{show(i)} ({int(n1[i])}) {100 * float(s1[i] / n1[i]):.1f}% / {100 * float(s6[i] / n6[i].clamp_min(1)):.1f}%" for i in n1.argsort(descending=True)[:10].tolist()))

# =====================================================================================================
hdr("S4. AROUND 愛 AND 你 (the character right after them)")
# =====================================================================================================
for name, w in (("right after 愛", READ == AI), ("right after 你", READ == NI), ("right after either", lovely(READ)), ("anywhere else", ~lovely(READ))):
    print(f"   {name:20s} {int(w.sum()):7,d}   {mix(LAB, w)[1]}")
print(f"self-share right after either over anywhere else: {(share(isself, lovely(READ)) / share(isself, ~lovely(READ))).s(2, '')}")
print(f"   after 愛 alone {(share(isself, READ == AI) / share(isself, ~lovely(READ))).s(2, '')}, after 你 alone {(share(isself, READ == NI) / share(isself, ~lovely(READ))).s(2, '')}")
w = (READ == AI) & (WROTE == NI)
print(f"   你 written right after 愛, {int(w.sum()):,}: {mix(LAB, w)[1]}")

# =====================================================================================================
hdr("S5. DOES THE ANSWER HANG ON THE METHOD?")
# =====================================================================================================


def shapley(p):
    """Average effect of part p on ln P over all orders in which the three can be removed."""
    rest, tot = [q for q in PARTS if q != p], 0
    for r in range(3):
        for have in itertools.combinations(rest, r):
            gone = frozenset(rest) - frozenset(have)
            tot = tot + math.factorial(r) * math.factorial(2 - r) / 6 * (E[gone] - E[gone | {p}])
    return tot


SH = torch.stack([shapley(p) for p in PARTS], -1)
total = E[FULL] - E[frozenset(PARTS)]
assert float((SH.sum(-1) - total).abs().max()) < 1e-9
words = ~torch.stack([WROTE == i for i in SIGNS]).any(0)
poemno = torch.arange(N)[:, None].expand(N, LEN)
held = torch.stack([H[..., 0], E[FULL] - E["census, copies held"], H[..., 2]], -1)
VARIANTS = [("as preregistered", LAB, WROTE, ALL), ("a. her most likely character", label(hurts(TOP)), BEST, ALL), ("b. at her sampling odds", label(hurts(ODDS)), WROTE, ALL),
            ("c. an average instead of nothing", label(hurts(E, (ONE["table"], "census average", "own average"))), WROTE, ALL),
            ("d. census gone, copied share held", label(held), WROTE, ALL), ("e. Shapley values", label(SH), WROTE, ALL),
            ("f. Chinese characters only", LAB, WROTE, words), ("g. first 40 poems", LAB, WROTE, poemno < 40), ("   poems 1..1000", LAB, WROTE, poemno < half),
            ("   poems 1001..2000", LAB, WROTE, poemno >= half), ("h. near ties left out", LAB, WROTE, ~near)]
print(f"{'':36s} dictionary  census    self  nobody | T1 bar 50.0% | T2 ratio                | T3 ratio                | verdict")
for name, lab, chars, keep in VARIANTS:
    o, _ = mix(lab, keep)
    a, b = ratios(lab, chars, keep)
    t = (o[DICT].v >= 0.5, passes(a), passes(b))
    print(f"   {name:34s} " + " ".join(f"{100 * e.v:7.1f}%" for e in o[:4]) + f" | {'pass' if t[0] else 'fail':12s} | {a.s(2, ''):18s} {'pass' if t[1] else 'fail'} | "
          f"{b.s(2, ''):18s} {'pass' if t[2] else 'fail'} | {'SUPPORTED' if all(t) else 'PARTIALLY' if any(t) else 'none passes'}")
print(f"her most likely character is the one she wrote at {100 * float((BEST == WROTE).double().mean()):.1f}% of the steps")
print("Shapley values, average over all characters (nats): " + ", ".join(f"{p} {mean_at(SH[..., j], ALL).s()}" for j, p in enumerate(PARTS))
      + f"; together {mean_at(total, ALL).s()}")
print("loss on these poems (nats per character) with only some parts left:")
for r in range(3, -1, -1):
    for have in itertools.combinations(PARTS, r):
        gone = frozenset(PARTS) - frozenset(have)
        print(f"   {' + '.join(have) or 'none (pointer and positions only)':36s} {-float(E[gone].mean()):.3f}")
log("S3-S5 done")

# =====================================================================================================
hdr("S6. READING OR WRITING? (a part taken from one side only)")
# =====================================================================================================
for part, k in (("table", DICT), ("own", SELF)):
    a, b = (E[FULL] - E[f"{part} {side}"] for side in ("in", "out"))
    both_, w = E[FULL] - E[ONE[part]], LAB == k
    print(f"{part}: everything: reading side {mean_at(a, ALL).s()}, writing side {mean_at(b, ALL).s()}, both {mean_at(both_, ALL).s()}")
    print(f"   where it is the voice ({KIND[k]}): reading side {mean_at(a, w).s()}, writing side {mean_at(b, w).s()}, both {mean_at(both_, w).s()}; "
          f"writing side hurts more at {share(b > a, w).pct()}")

# =====================================================================================================
hdr("S7. THE PAGE AS A FOURTH VOICE (pointer muted)")
# =====================================================================================================
KIND4 = ("dictionary", "census", "self", "page", "nobody", "tie")
H4 = torch.cat([H, (E[FULL] - E["page"])[..., None]], -1)
LAB4 = label(H4)
print("mix: " + mix(LAB4, ALL, KIND4)[1])
print(f"average hurt without the pointer {mean_at(H4[..., 3], ALL).s()}")
for name, w in (("first character", P1), ("6 and later", LATER), ("愛", WROTE == AI), ("你", WROTE == NI), ("。", WROTE == STOP), ("~", WROTE == TILDE)):
    print(f"   {name:16s} {mix(LAB4, w, KIND4)[1]}")
print("who loses characters to the page: " + ", ".join(f"{KIND[k]} {100 * float(((LAB == k) & (LAB4 == 3)).sum() / (LAB == k).sum()):.1f}%" for k in range(4)))
log("S6, S7 done")

# =====================================================================================================
hdr("S8. IS THE TABLE ONLY BIGGER? (random pieces of the table, cut to the size of her own vectors)")
# =====================================================================================================
D, g8, few8 = W["descriptors"], rng(8), min(300, N)
size = {}
for side in ("input", "output"):
    size[side] = (float((W[side + ".meaning"] @ D).pow(2).sum()), float(W[side + ".word"].pow(2).sum()))
    print(f"{side} side, summed squared length over the 384 characters: table {size[side][0]:.1f}, own vectors {size[side][1]:.1f} ({100 * size[side][1] / size[side][0]:.1f}%)")


def cut(order, side):
    """The first rows of `order` whose removal takes away as much squared length as her own vectors have."""
    M, acc, s_ = W[side + ".meaning"], torch.zeros(WIDTH, NV, dtype=F64), []
    for r in order.tolist():
        acc = acc + M[:, r:r + 1] @ D[r:r + 1]
        s_.append(float(acc.pow(2).sum()))
    return order[:int((torch.tensor(s_) - size[side][1]).abs().argmin()) + 1]


def erase(rows):
    def f(t):
        t = t.clone()
        t[:, rows] = 0
        return t
    return f


base, mine_ = E[FULL][:few8], H[:few8, :, 2]
cost, beats, nrows = [], [], []
for _ in range(3 if SMOKE else 20):
    order = torch.randperm(D.shape[0], generator=g8)
    ri, ro = cut(order, "input"), cut(order, "output")
    d = edited({"input.meaning": erase(ri), "output.meaning": erase(ro)})
    h = base - torch.cat([d.forward(X[k:k + CHUNK][:, :-1]).gather(2, X[k:k + CHUNK][:, 1:, None])[..., 0] for k in range(0, few8, CHUNK)])[:few8]
    cost.append(float(h.mean()))
    beats.append(float((mine_ > h).double().mean()))
    nrows += [len(ri), len(ro)]
cost, beats = torch.tensor(cost), torch.tensor(beats)
print(f"on the first {few8} poems: her own vectors {float(mine_.mean()):+.3f}; {len(cost)} pieces of {min(nrows)} to {max(nrows)} rows: {float(cost.mean()):+.3f} on average, "
      f"from {float(cost.min()):+.3f} to {float(cost.max()):+.3f}; ratio {float(mine_.mean() / cost.mean()):.2f}")
print(f"her own vectors hurt more than the piece at {100 * float(beats.mean()):.1f}% of the characters ({100 * float(beats.min()):.1f}% to {100 * float(beats.max()):.1f}%)")
log("S8 done")

# =====================================================================================================
hdr("S9. DRIFT: THE SAME SEEDS WRITTEN IN EACH CONDITION")
# =====================================================================================================
FREE = {"intact": X}
for p in PARTS:
    FREE[p] = corpus(p, COND[p])
    log(f"   poems without the {p} ready")
CNT = {c: torch.zeros(N, NV, dtype=F64).scatter_add_(1, ids[:, 1:], torch.ones(N, LEN, dtype=F64)) for c, ids in FREE.items()}


def kl(a, b):
    p_, q_ = ((x + 0.5) / (x.sum(-1, keepdim=True) + 0.5 * NV) for x in (a, b))
    return (p_ * (p_ / q_).log()).sum(-1)


g9 = rng(9)
print("condition                same poem   first difference   KL of characters (by chance)   ~ per poem   愛你 per poem   distinct bigrams   copied share   loss of the intact model")
for c, ids in FREE.items():
    model = m if c == "intact" else COND[c]
    cs, ls = [], []
    for k in range(0, N, CHUNK):
        cache = {}
        model.forward(ids[k:k + CHUNK, :-1], cache)
        cs.append(cache["copy"].sum(-1))
        ls.append(-m.forward(ids[k:k + CHUNK, :-1]).gather(2, ids[k:k + CHUNK, 1:, None])[..., 0])
    text = [m.decode(r) for r in ids.tolist()]
    diff = ids[:, 1:] != X[:, 1:]
    if c == "intact":
        a, b = "", ""
        kls = f"{float(kl(CNT[c][:half].sum(0), CNT[c][half:].sum(0))):.4f} (its two halves)"
    else:
        moved = diff.any(1)
        a = f"{int((~moved).sum())} of {N}"
        b = f"step {int((diff[moved].double().argmax(1) + 1).median())}"
        flip = (torch.rand(1000, N, generator=g9) < 0.5).double()
        delta = CNT[c] - CNT["intact"]
        chance = kl(CNT["intact"].sum(0) + flip @ delta, CNT[c].sum(0) - flip @ delta).mean()
        kls = f"{float(kl(CNT['intact'].sum(0), CNT[c].sum(0))):.4f} ({float(chance):.4f})"
    print(f"   {'nothing removed' if c == 'intact' else 'no ' + c:20s} {a:11s} {b:18s} {kls:30s} {float((ids[:, 1:] == TILDE).sum()) / N:10.3f}   "
          f"{sum(t.count('愛你') for t in text) / N:12.3f}   {sum(len({t[i:i + 2] for i in range(LEN)}) for t in text) / N / LEN:15.3f}   "
          f"{float(torch.cat(cs).mean()):12.3f}   {float(torch.cat(ls).mean()):10.3f}")
for c, ids in FREE.items():
    tot = CNT[c].sum(0)
    print(f"   most written, {'nothing removed' if c == 'intact' else 'no ' + c}: " + " ".join(f"{show(i)} {100 * float(tot[i] / tot.sum()):.1f}%" for i in tot.argsort(descending=True)[:12].tolist()))
for c, ids in FREE.items():
    print(f"   seed {SEEDS[0]}, {'nothing removed' if c == 'intact' else 'no ' + c}: {''.join(show(i) for i in ids[0].tolist())}")
log("S9 done")

sha_end = sha256()
print(f"\nweights sha256 at the end {sha_end}, unchanged: {sha_end == sha_start}")
print(f"runtime {time.time() - T0:.0f} s, {torch.get_num_threads()} thread")
