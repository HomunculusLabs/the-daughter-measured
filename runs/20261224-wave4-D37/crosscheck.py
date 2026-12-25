"""D37 cross-check: the main numbers again through stock Daughter.forward, sharing no code with analyze.py.

Parts are removed by editing an in-memory copy of the weights and building a second Daughter from it (the file on
disk is only read). The pointer is muted by taking the copied part out of forward's own cache. A changed vector for
the character just read is given to her as an extra, 385th character that she can read but never write or copy.
Counts in the written poems are made on the saved text with plain string functions.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py <scratch file> | tee crosscheck.txt"""
import gzip
import itertools
import math
import os
import random
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
import torch  # noqa: E402
from tools.common import load, poem  # noqa: E402
from daughter import Daughter  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
m = load(threads=1)
CFG = {"config": m.c, "vocab": m.vocab}
MOON = m.vocab.index("月")
ZERO = {"table": "input.meaning", "m0": "layers.0.second", "m1": "layers.1.second"}
random.seed(37)


def edited(names, unembed_moon=None):
    w = {k: v.clone() for k, v in m.W.items()}
    for n in names:
        w[n].zero_()
    d = Daughter(w, CFG)
    if unembed_moon is not None:
        d.unembed[MOON] = unembed_moon
    return d


def texts(name):
    with gzip.open(os.path.join(RUN, f"corpus-{name}.txt.gz"), "rt", encoding="utf8") as f:
        return [ln.rstrip("\n").replace("⏎", "\n") for ln in f]


def mute(d):
    """generate() with the copied part taken out"""
    stock = d.forward

    def forward(ids, cache=None):
        c = {}
        p = stock(ids, c).exp()
        r = p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), c["copy"])
        return (r.clamp_min(0) / r.clamp_min(0).sum(-1, keepdim=True)).log()
    d.forward = forward
    return d


SAVED = {n: texts(n) for n in ("intact", "table", "m0", "m1", "ptr", "own")}
BUILD = {"intact": lambda: m, "table": lambda: edited(["input.meaning"]), "m0": lambda: edited(["layers.0.second"]),
         "m1": lambda: edited(["layers.1.second"]), "own": lambda: edited(["input.word"]), "ptr": lambda: mute(edited([]))}
print("saved poems against stock generate(), seeds drawn at random: " + ", ".join(
    f"{n} {sum(poem(d, 3700001 + k) == SAVED[n][k] for k in random.sample(range(4000), c))} of {c}"
    for n, c, d in ((n, 20 if n == "intact" else 8, BUILD[n]()) for n in SAVED)))

# ---------- places, found in the text ----------
T = SAVED["intact"]
IDS = torch.tensor([m.encode(t[:80]) for t in T])
PLACES = {c: [(p, t) for p, s in enumerate(T) for t in range(80) if s[t] == c] for c in "歲夜年~"}
PLACES["我是"] = [(p, t) for p, s in enumerate(T) for t in range(1, 80) if s[t - 1:t + 1] == "我是"]
PLACES["the four"] = [x for c in ("歲", "夜", "年", "我是") for x in PLACES[c]]
WHERE = {c: tuple(torch.tensor(v).T) for c, v in PLACES.items()}


def moon(d, muted=True):
    """Chance of 月 at every place, with the pointer and with it muted."""
    a, b = [], []
    for k in range(0, len(IDS), 100):
        ids, c = IDS[k:k + 100], {}
        p = d.forward(ids, c).exp()[..., MOON]
        a.append(p)
        if muted:
            is_moon = (ids == MOON).double()
            b.append((p - (c["copy"] * is_moon[:, None, :]).sum(-1)) / (1 - c["copy"].sum(-1)))
    return torch.cat(a), torch.cat(b) if muted else None


def avg(P, c):
    return float(P[WHERE[c]].mean())


ALL = {}
for on in itertools.product((1, 0), repeat=3):
    ALL[on + (1,)], ALL[on + (0,)] = moon(edited([ZERO[p] for p, o in zip(("table", "m0", "m1"), on) if not o]))
P0 = ALL[1, 1, 1, 1]
print(f"places: " + ", ".join(f"{c} {len(v)}" for c, v in PLACES.items()))
print("chance of 月, nothing removed: " + ", ".join(f"{c} {100 * avg(P0, c):.2f}%" for c in WHERE) + f", everywhere {100 * float(P0.mean()):.2f}%")
ONE = {"table": (0, 1, 1, 1), "layer-0 MLP": (1, 0, 1, 1), "layer-1 MLP": (1, 1, 0, 1), "pointer": (1, 1, 1, 0)}
for n, k in ONE.items():
    print(f"   without the {n}: chance after the four {100 * avg(ALL[k], 'the four'):.2f}%; loss "
          + ", ".join(f"{c} {100 * (1 - avg(ALL[k], c) / avg(P0, c)):+.1f}%" for c in WHERE)
          + f", everywhere {100 * (1 - float(ALL[k].mean() / P0.mean())):+.1f}%")

# an interval by another route: leave out one fortieth of the poems at a time
pl = torch.tensor(PLACES["the four"])
for n, k in ONE.items():
    full = 1 - avg(ALL[k], "the four") / avg(P0, "the four")
    part = []
    for g in range(40):
        keep = pl[:, 0] % 40 != g
        q = (pl[keep, 0], pl[keep, 1])
        part.append(1 - float(ALL[k][q].mean() / P0[q].mean()))
    mu = sum(part) / 40
    se = math.sqrt(39 / 40 * sum((x - mu) ** 2 for x in part))
    print(f"   {n}: loss {100 * full:+.1f}% [{100 * (full - 1.96 * se):+.1f}, {100 * (full + 1.96 * se):+.1f}] by leaving out poems")

# Shapley values the long way: average over all 24 orders of adding the parts
names, val = list(ONE), {k: avg(P, "the four") for k, P in ALL.items()}
sh = dict.fromkeys(names, 0.0)
for order in itertools.permutations(range(4)):
    have = [0, 0, 0, 0]
    for i in order:
        before = val[tuple(have)]
        have[i] = 1
        sh[names[i]] += (val[tuple(have)] - before) / 24
print(f"none of the four {100 * val[0, 0, 0, 0]:.2f}%, only the table {100 * val[1, 0, 0, 0]:.2f}%; Shapley values over 24 orders: "
      + ", ".join(f"{n} {100 * v:+.2f}" for n, v in sh.items()))

# ---------- the rest: learned input vectors, layers, the output side ----------
KEEP = {"intact": P0, "table": ALL[0, 1, 1, 1], "m0": ALL[1, 0, 1, 1], "m1": ALL[1, 1, 0, 1], "ptr": ALL[1, 1, 1, 0]}
for n, z in (("the learned input vectors", ["input.word"]), ("layer-0 attention", ["layers.0.heads.0.o", "layers.0.heads.1.o"]),
             ("layer-1 attention", ["layers.1.heads.0.o", "layers.1.heads.1.o"]),
             ("all of layer 0", ["layers.0.heads.0.o", "layers.0.heads.1.o", "layers.0.second"]),
             ("all of layer 1", ["layers.1.heads.0.o", "layers.1.heads.1.o", "layers.1.second"])):
    q, _ = moon(edited(z), muted=False)
    KEEP[{"the learned input vectors": "own", "layer-0 attention": "a0"}.get(n, n)] = q
    print(f"without {n}: loss " + ", ".join(f"{c} {100 * (1 - avg(q, c) / avg(P0, c)):+.1f}%" for c in ("the four", "歲", "~")))
torch.save({k: KEEP[k] for k in ("intact", "table", "m0", "m1", "ptr", "own", "a0")}, sys.argv[1])  # for extra.py, which only regroups them
tab, lrn = (m.W["output.meaning"] @ m.W["descriptors"]).T, m.W["output.word"].T
for n, v in (("table row", lrn[MOON] + tab.mean(0)), ("learned vector", tab[MOON] + lrn.mean(0))):
    q, _ = moon(edited([], unembed_moon=v), muted=False)
    print(f"output side, {n} of 月 made average: loss " + ", ".join(f"{c} {100 * (1 - avg(q, c) / avg(P0, c)):+.1f}%" for c in ("the four", "歲", "~")))


# ---------- another vector for the character just read ----------
def last_as(vec, places):
    """Average chance of 月 when the last character of each prefix has the input vector `vec`."""
    d = edited([])
    d.c = {**m.c, "vocab": 385}
    d.embed = torch.cat([m.embed, vec[None]])
    d.unembed = torch.cat([m.unembed, torch.zeros(1, 128, dtype=torch.float64)])
    d.W["bias"] = torch.cat([m.W["bias"], torch.full((128, 1), -1e9, dtype=torch.float64)], 1)
    tot = 0.0
    for t, group in itertools.groupby(sorted(places, key=lambda x: x[1]), key=lambda x: x[1]):
        ids = IDS[[p for p, _ in group], :t + 1].clone()
        ids[:, -1] = 384
        tot += float(d.forward(ids)[:, -1, MOON].exp().sum())
    return tot / len(places)


S, Y = m.vocab.index("歲"), m.vocab.index("年")
D, IN, OWN = m.W["descriptors"], m.W["input.meaning"], m.W["input.word"]
cells = {(a, b): last_as(IN @ D[:, i] + OWN[:, j], PLACES["歲"]) for a, i in (("歲", S), ("年", Y)) for b, j in (("歲", S), ("年", Y))}
print("after 歲, table part / learned part: " + ", ".join(f"{a}/{b} {100 * p:.2f}%" for (a, b), p in cells.items()))
lo = {k: math.log(p / (1 - p)) for k, p in cells.items()}
print(f"   share of the log-odds gap decided by the learned half: "
      f"{100 * ((lo['歲', '歲'] - lo['歲', '年']) + (lo['年', '歲'] - lo['年', '年'])) / 2 / (lo['歲', '歲'] - lo['年', '年']):.0f}%")
for r in (15, 17, 59, 90):
    D2 = D[:, S].clone()
    D2[r] = D[r].min()
    print(f"   歲 without mark {r}: loss {100 * (1 - last_as(IN @ D2 + OWN[:, S], PLACES['歲']) / avg(P0, '歲')):+.1f}%")
print(f"   歲 without its table part: loss {100 * (1 - last_as(OWN[:, S], PLACES['歲']) / avg(P0, '歲')):+.1f}%")

# ---------- the written poems, plain string counts ----------
print("written poems, counted on the text:")
base = {c: sum(t[:80].count(c) for t in SAVED["intact"]) for c in "歲夜年"}
base["我是"] = sum(t[:80].count("我是") for t in SAVED["intact"])
for n, ts in SAVED.items():
    num = {c: sum(t.count(c + "月") for t in ts) for c in ("歲", "夜", "年", "我是", "~")}
    den = {c: sum(t[:80].count(c) for t in ts) for c in ("歲", "夜", "年", "我是", "~")}
    r = sum(base[c] * num[c] / max(den[c], 1) for c in base) / sum(base.values())
    print(f"   {n}: " + ", ".join(f"{c} {den[c]}, 月 {num[c]}" for c in num)
          + f"; weighted rate after the four {100 * r:.2f}%; 月 in all {100 * sum(t.count('月') for t in ts) / 320000:.2f}%")
