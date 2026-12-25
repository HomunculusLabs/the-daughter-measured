"""D31 cross-check: the same numbers by another route, sharing no code with kernel.py or analyze.py.

The kernel works poem by poem on stored states. Here every number comes from a plain forward on the text up to
the moment (stock daughter.py code with one added line), batched by position in the poem. The poems are read back
from poems.tsv, the classes are counted with plain Python, and the results are compared with sweep.pt and
own_census.tsv.
"""
import csv
import os
import random
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tools.common import load  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
W, V = m.W, m.vocab
SHOW = {"\n": "⏎", " ": "␣"}
BACK = {v: k for k, v in SHOW.items()}
bad = 0


def say(ok, text):
    global bad
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {text}", flush=True)


class Edited(Daughter):
    """Stock forward; at the last character, neuron (layer, j) is replaced by `power` x `direction`."""
    edit = None

    def forward(self, ids, cache=None):
        W, c, T = self.W, self.c, ids.shape[1]
        x = self.embed[ids]
        for l in range(c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = self._scores(h, n, i).softmax(-1)
                add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            x = x + act @ W[f"layers.{l}.second"].T
            layer, j, power, direction = self.edit
            if l == layer:                                                                  # the added lines
                x = x.clone()
                x[:, -1] += power[:, None] * direction - act[:, -1, j:j + 1] * W[f"layers.{l}.second"][:, j]
        x = rms_norm(x)
        logits = x @ self.unembed.T + W["bias"][:T]
        both = torch.cat([logits, self._scores(x, "pointer", c["heads"])], -1).softmax(-1)
        p, copy = both[..., : c["vocab"]], both[..., c["vocab"]:]
        return (p + torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)).log()


e = Edited(W, {"config": m.c, "vocab": V})


def odds(model, ids):
    """What generate() samples from at the last character."""
    lp = model.forward(ids)[:, -1] / 0.85
    lp[:, 1] = -torch.inf
    return lp.softmax(-1)


rows = [r.rstrip("\n").split("\t") for r in open(os.path.join(RUN, "poems.tsv"), encoding="utf8")]
poems = ["".join(BACK.get(c, c) for c in r[2]) for r in rows]
ids = torch.tensor([m.encode(p) for p in poems])[:, :80]
some = random.Random(31).sample(range(len(rows)), 12)
say(all(m.generate("~", 80, temperature=0.85, seed=int(rows[i][1])) == poems[i] for i in some),
    f"12 poems picked at random from poems.tsv are what generate() writes for their seeds ({len(rows)} poems)")
cache = {}
m.forward(ids, cache)
act = [cache["layers.0.mlp"], cache["layers.1.mlp"]]

old = torch.load(os.path.join(LANE, "runs", "20261224-wave3-D21", "sweep.pt"), weights_only=True)["main"]["reads"]
d02 = [r for r in csv.DictReader(open(os.path.join(LANE, "runs", "20261224-wave1-D02", "census.tsv"), encoding="utf8"),
                                 delimiter="\t", quoting=csv.QUOTE_NONE) if r["corpus"] == "replication"]
top = {(int(r["layer"]), int(r["neuron"])): float(old[int(r["layer"])]["mx"][int(r["neuron"])]) for r in d02}
say(all(abs(top[int(r["layer"]), int(r["neuron"])] - float(r["max"])) < 5.1e-5 for r in d02),
    "the frozen maxima are the ones in D02's census.tsv, all 256, to its 4 decimals")

# the directions again, from the recipe in PREREG.md
g = torch.Generator().manual_seed(31000001)
draws = torch.randn(2, 128, 20, 128, generator=g, dtype=torch.float64)
shift = [[int(x) + 1 for x in torch.randperm(127, generator=g)[:8]] for _ in (0, 1)]


def direction(l, j, kind, k):
    own = W[f"layers.{l}.second"][:, j]
    if kind == "own":
        return own
    v = draws[l, j, k] if kind == "random" else W[f"layers.{l}.second"][:, (j + shift[l][k]) % 128]
    return v * (own.norm() / v.norm())


def label(d):
    """Class by plain counting."""
    add = sorted((float(x) for x in d if x > 0), reverse=True)
    total, run, n = sum(add), 0.0, 0
    while run < 0.90 * total - 1e-12:
        run, n = run + add[n], n + 1
    return "inert" if total < 0.001 else "single" if add[0] / total >= 0.5 else "few" if n <= 10 else "broad"


sweep = torch.load(os.path.join(RUN, "sweep.pt"), weights_only=True)["set"]
tsv = {(int(r["layer"]), int(r["neuron"])): r for r in csv.DictReader(
    open(os.path.join(RUN, "own_census.tsv"), encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)}
for l, j in ((1, 87), (1, 41), (1, 117), (1, 51), (1, 99), (0, 40), (0, 23)):
    on = act[l][..., j] > 0.10 * top[l, j]
    kinds = [("own", 0, 0), ("random", 6, 7), ("borrowed", 2, 23)]          # name, index, row in sweep.pt
    d, n = {k[0]: torch.zeros(384, dtype=torch.float64) for k in kinds}, 0
    for t in range(80):
        who = torch.nonzero(on[:, t]).flatten()
        if len(who) == 0:
            continue
        text, a = ids[who, : t + 1], act[l][who, t, j]
        e.edit = (l, j, torch.zeros_like(a), draws[0, 0, 0])
        off = odds(e, text)
        n += len(who)
        for kind, k, _ in kinds:
            if kind == "own":
                d[kind] += (odds(m, text) - off).sum(0)                  # stock forward, nothing edited
            else:
                e.edit = (l, j, a, direction(l, j, kind, k))
                d[kind] += (odds(e, text) - off).sum(0)
    r, gap = tsv[l, j], 0.0
    for kind, _, row in kinds:
        stored = (sweep["A"]["sum"][l, j, row] + sweep["B"]["sum"][l, j, row]) / (sweep["A"]["n"][l, j, 0] + sweep["B"]["n"][l, j, 0])
        gap = max(gap, float((d[kind] / n - stored).abs().max()))
    first = V[int(d["own"].argmax())]
    ok = gap < 1e-9 and n == int(r["own_moments"]) and label(d["own"] / n) == r["own_class"] and SHOW.get(first, first) == r["top_char"]
    say(ok, f"L{l} n{j}: {n} own moments, {label(d['own'] / n)} on {SHOW.get(first, first)}; own, one random and one borrowed direction "
            f"differ from sweep.pt by at most {gap:.1e}")

# the headline from own_census.tsv, with the standard library only
wide = [r for r in tsv.values() if r["read_class_D02"] == "broad"]
hit = [r["own_class"] in ("single", "few") for r in wide]
rest = [int(r["standins_narrow_of_20"]) / 20 for r in wide]
rng = random.Random(31)
diffs = [h - s for h, s in zip(hit, rest)]
boot = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000))
for name, col in (("pooled", "own_class"), ("set A", "class_set_A"), ("set B", "class_set_B"), ("D21", "class_D21")):
    print(f"     own_census.tsv, {name}: {sum(r[col] in ('single', 'few') for r in wide)} of {len(wide)} broad readers narrow")
print(f"     stand-ins {100 * sum(rest) / len(rest):.1f}%, borrowed {100 * sum(int(r['borrowed_narrow_of_8']) for r in wide) / 8 / len(wide):.1f}%, "
      f"difference to the stand-ins {100 * sum(diffs) / len(diffs):+.1f} points [{100 * boot[250]:+.1f}, {100 * boot[9749]:+.1f}] (Python's own random)")

# n41 silenced: stock forward on a weight copy
w = {k: v.clone() for k, v in W.items()}
w["layers.1.second"][:, 41] = 0
quiet, moon, tot = Daughter(w, {"config": m.c, "vocab": V}), V.index("月"), [0.0, 0.0]
for a in range(0, len(ids), 48):
    for i, model in enumerate((m, quiet)):
        tot[i] += float(model.forward(ids[a:a + 48])[..., moon].exp().sum())
print(f"     n41 silenced through a weight copy: average chance of 月 {100 * tot[0] / ids.numel():.4f}% -> {100 * tot[1] / ids.numel():.4f}%, "
      f"{100 * (tot[1] / tot[0] - 1):+.2f}%")

# n87 in the line: odds of 。 with and without it, one position at a time
stop, brk = V.index("。"), set("。~，？！\n ")
cells = {}
for t in range(80):
    a = act[1][:, t, 87]
    e.edit = (1, 87, torch.zeros_like(a), draws[0, 0, 0])
    yes, no = odds(m, ids[:, : t + 1])[:, stop], odds(e, ids[:, : t + 1])[:, stop]
    for i, text in enumerate(poems):
        k = 0
        while k <= t and text[t - k] not in brk:
            k += 1
        c = cells.setdefault(min(k, 6), [0, 0.0, 0.0, 0, 0.0])
        own = float(a[i]) > 0.10 * top[1, 87]
        c[0] += 1
        c[1] += float(no[i])
        c[2] += float(yes[i])
        c[3] += own
        c[4] += own * float(yes[i] - no[i])
total = [sum(c[i] for c in cells.values()) for i in range(5)]
for k in sorted(cells):
    c = cells[k]
    print(f"     n87, {k} characters into the line: {c[0]} positions, {100 * c[3] / total[3]:.1f}% of its own moments, 。 {100 * c[1] / c[0]:.2f}% "
          f"-> {100 * c[2] / c[0]:.2f}%, {100 * c[4] / total[4]:.1f}% of the 。 it adds")
print("CROSSCHECK:", "all agree" if not bad else f"{bad} MISMATCHES")
sys.exit(bool(bad))
