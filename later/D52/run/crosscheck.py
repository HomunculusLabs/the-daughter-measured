"""D52 crosscheck: the headline numbers again by another route.

analyze.py works from the traced states and edits the card by hand. Here every condition is a fresh stock Daughter from an edited copy of
the weights, read with the stock forward(), and the odds before the pointer are recovered from its output and its copy part. The targets
are read from output.txt.  Run: python crosscheck.py | tee crosscheck.txt
"""
import gzip
import os
import re
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import Daughter, load  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
m = load(threads=1)
V, I = m.vocab, m.id
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
corpus = torch.tensor([m.encode(x.rstrip("\n").replace("⏎", "\n")) for x in gzip.open(os.path.join(RUN, "corpus.txt.gz"), "rt", encoding="utf8")])
cat, luck, de, star = I["貓"], I["幸"], I["的"], 1
entry = (m.W["bias"][0].double().exp() / m.W["bias"][0].double().exp().min()).round().long() - 1      # training counts
rare = [i for i in range(384) if 4 <= int(entry[i]) <= 9]
on = m.W["descriptors"][:96] > 0.3
living = [i for i in range(384) if on[88, i] and i != cat]
house = [i for i in range(384) if on[89, i] and i != cat]
words = [i for i, c in enumerate(V) if c not in "~＊。，？！\n "]
fails = checked = 0


def check(name, got, pattern, tol):
    """got against the numbers that pattern finds in output.txt."""
    global fails, checked
    hit = re.search(pattern, OUT, re.M)
    want = [float(x.replace(",", "")) for x in hit.groups()] if hit else [float("nan")]
    got = [float(x) for x in (got if isinstance(got, (list, tuple)) else [got])]
    ok = len(want) == len(got) and all(abs(a - b) <= tol * max(1, abs(b)) if tol < 1e-2 else abs(a - b) <= tol for a, b in zip(got, want))
    checked += len(want)
    fails += not ok
    print(f"{'agree ' if ok else 'DIFFER'} {name}: here {', '.join(f'{x:.6g}' for x in got)}; output.txt {', '.join(f'{x:.6g}' for x in want)}", flush=True)


def variant(edit=None):
    W = {k: v.clone() for k, v in m.W.items()}
    if edit:
        edit(W)
    return Daughter(W, {"config": m.c, "vocab": V})


def norows(W):
    W["descriptors"][88, cat] = W["descriptors"][89, cat] = 0


def noown(W):
    W["output.word"][:, cat] = 0


def neutral(W):
    W["bias"][:, cat] = 0


def poor_star(W):
    W["bias"][:, star] = W["bias"][:, cat]


def scan(mod, want):
    """One pass over the 4,000 poems; returns the wanted columns per step."""
    got = {k: [] for k in want}
    for b in range(0, len(corpus), 80):
        ids, cache = corpus[b:b + 80, :-1], {}
        lp = mod.forward(ids, cache)
        p = lp.exp()
        copied = torch.zeros_like(p).scatter_add_(2, ids[:, None].expand(-1, 80, -1), cache["copy"])
        v = (p - copied) / (1 - cache["copy"].sum(-1, keepdim=True))            # before the pointer
        lq = lp / 0.85
        lq[..., star] = -torch.inf
        s = lq.softmax(-1)
        f = {"v": lambda: v[..., [cat, luck] + rare], "s": lambda: s[..., cat], "liv": lambda: v[..., living].sum(-1), "hou": lambda: v[..., house].sum(-1),
             "r": lambda: 1 + (lp > lp[..., cat:cat + 1]).sum(-1), "star": lambda: p[..., star]}
        for k in want:
            got[k].append(f[k]())
    return {k: torch.cat(x).flatten(0, 1) for k, x in got.items()}


off = ~torch.stack([(corpus[:, :-1] == c).cummax(1).values for c in [cat, luck] + rare], -1).flatten(0, 1)
prev = corpus[:, :-1].flatten()
base = scan(m, ["v", "s", "liv", "hou", "r", "star"])
s = base["s"][off[:, 0]]
check("C1, chance held by the top 1% of steps", float(s.topk(round(0.01 * len(s))).values.sum() / s.sum()), r"hold (\S+) \[.*of 貓's summed chance", 6e-4)
check("expected 貓 poems, 1 in", 4000 / float(s.sum()), r"= 1 in (\S+) \[1 in .*the lane counted", 1)


def lift(v, inside, ok):
    a, b = inside & ok, ~inside & ok
    return float(v[a].mean() / v[b].mean())


slots = {k: base[k] >= base[k].kthvalue(int(0.9 * len(prev)) + 1).values for k in ("liv", "hou")}
for k, name, tag in (("liv", "living", living), ("hou", "house", house)):
    ls = [lift(base["v"][:, j], slots[k], off[:, j]) for j in range(2 + len(rare))]
    comp = sorted(x for x, c in zip(ls[2:], rare) if c not in tag)
    mid = (comp[(len(comp) - 1) // 2] + comp[len(comp) // 2]) / 2
    check(f"C2 {name}: lift of 貓, rare middle, ratio", (ls[0], mid, ls[0] / mid), rf"^{name} slots: lift of 貓 (\S+) \[.*without that tag (\S+) \(range.*ratio (\S+) \[", 6e-3)
bare = scan(variant(norows), ["v"])
l0, l1 = lift(base["v"][:, 0], slots["hou"], off[:, 0]), lift(bare["v"][:, 0], slots["hou"], off[:, 0])
check("C3(a), share of ln(lift) gone", 1 - float(torch.tensor(l1).log() / torch.tensor(l0).log()), r"rows 88 and 89 at 0 (\S+) \(bar 0\.5\)", 6e-4)
check("lift after 的, with and without the rows", (lift(base["v"][:, 0], prev == de, off[:, 0]), lift(bare["v"][:, 0], prev == de, off[:, 0])),
      r"^after 的 +\S+ +\S+ / +\S+ +(\S+) \[.*?\] +\S+ +\S+ +(\S+) ", 6e-3)
r = base["r"].double()
check("mean rank after 的 and elsewhere", (float(r[(prev == de) & off[:, 0]].mean()), float(r[(prev != de) & off[:, 0]].mean())), r"^after 的 +\S+ +(\S+) / +(\S+) ", 6e-2)
check("best rank anywhere", float(r[off[:, 0]].min()), r"its best rank (\d+)", 0)
check("mean raw odds of ＊", float(base["star"].mean()), r"＊ raw odds (\S+) ", 6e-5)
for name, edit, pat in (("own vector at 0", noown, r"own vector at 0 +(\S+) +="), ("census neutral", neutral, r"census neutral +(\S+) +=")):
    y = scan(variant(edit), ["s"])["s"][off[:, 0]]
    got = float(y.sum()) / 4000
    hit = re.search(pat, OUT)
    check(f"貓 per poem, {name}", got, pat, 6e-4 * got)
    print(f"        relative difference {abs(got / float(hit.group(1)) - 1):.1e}")
y = scan(variant(poor_star), ["star"])["star"]
check("＊ with 貓's bias, mean raw odds", float(y.mean()), r"with 貓's bias (\S+);", 1e-7)
print(f"[{time.time() - T0:.0f} s] writing side done", flush=True)


# ---------- C4, every sequence in full through the stock forward()
def gen(salt):
    return torch.Generator().manual_seed(20261225 + salt)


g, places = gen(5), []
for b in range(300):
    ok = [t for t in range(8, 69) if int(corpus[b, t]) in set(words)]
    places.append((b, ok[int(torch.randint(len(ok), (1,), generator=g))]))
comp = [c for c in words if c not in (cat, luck)]
order = [cat] + comp
ent = lambda p: -(p * p.clamp_min(1e-300).log2()).sum(-1)  # noqa: E731
dist = torch.zeros(len(comp), dtype=torch.float64)
gap = 0.0
for b, t in places:
    seq = corpus[b, :t + 1].repeat(len(order), 1)
    seq[:, t] = torch.tensor(order)
    p = m.forward(seq)[:, -1].exp()
    dist += ent((p[:1] + p[1:]) / 2) - (ent(p[:1]) + ent(p[1:])) / 2
    gap += float(ent(p[:1])[0] - ent(p[1:]).mean()) / 300
dist /= 300


def auc(tags):
    a = [k for k, c in enumerate(comp) if any(on[r_, c] for r_ in tags)]
    b = [k for k in range(len(comp)) if k not in set(a)]
    return float((dist[a][:, None] < dist[b][None]).double().mean())


check("C4, AUC against rows 88 and 89", auc([88, 89]), r"rather than as after the 351 other words: AUC (\S+) \[", 6e-4)
check("   row 88 alone, row 89 alone", (auc([88]), auc([89])), r"of row 88 alone: (\S+) \[.*\n.*of row 89 alone: (\S+) \[", 6e-4)
check("entropy after 貓 against the average word", gap, r"against the average word: 貓 (\S+) \[", 6e-4)
print(f"[{time.time() - T0:.0f} s] reading side done", flush=True)

# ---------- C5
g, gain = gen(7), []
for b in range(300, 500):
    row = corpus[b].tolist()
    ok = [(s_, t) for t in range(3, 80) for s_ in range(max(1, t - 40), t - 2) if row[s_] == row[t] and row[s_] in set(words)]
    if not ok:
        continue
    s_, t = ok[int(torch.randint(len(ok), (1,), generator=g))]
    seq = corpus[b, :t + 1].repeat(1 + 1 + len(rare), 1)
    seq[1:, s_ + 1] = torch.tensor([cat] + rare)
    p = m.forward(seq)[:, -1].exp()
    gain.append(torch.stack([p[k + 1, c] - p[0, c] for k, c in enumerate([cat] + rare)]))
gain = torch.stack(gain).mean(0)
rr = gain[1:].sort().values
check("C5, gain of 貓 and middle of the RARE29", (float(gain[0]), float(rr[14])), r"put behind the first one rise by: 貓 (\S+) \[.*RARE29 middle (\S+) \(", 6e-5)
print(f"{checked - fails if fails else checked} of {checked} numbers agree" if not fails else f"{fails} checks differ", f"; {time.time() - T0:.0f} s")
