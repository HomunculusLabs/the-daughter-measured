"""D34, a second opinion on analyze.py. Shares no code with it, nor with daughter.py.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt

- The model is rebuilt from the raw weights and run one character at a time. The link is cut by another route: the
  weight on the opening ~ is set to 0 after the softmax and the rest is scaled up.
- The poems on the sheets are written again with it, which gives the key; marks, preferences and guesses are recounted
  from the files I wrote.
- Closing rates, lengths and the 愛你。 gap are recounted from the saved poems as plain text.
- C1: the two-page experiment again, on the first of the four draws, with one cache per page.
Every number is compared with the line of output.txt that it belongs to.
"""
import gzip
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
import torch
from safetensors import safe_open

torch.set_num_threads(1)
torch.set_grad_enabled(False)
RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
VOCAB = json.load(open(os.path.join(HOME, "config.json"), encoding="utf8"))["vocab"]
with safe_open(os.path.join(HOME, "model.safetensors"), "pt") as f:
    T = {k: f.get_tensor(k).double() for k in f.keys()}
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
EMB = (T["input.word"] + T["input.meaning"].matmul(T["descriptors"])).t()
UNEMB = (T["output.word"] + T["output.meaning"].matmul(T["descriptors"])).t()
IX = {c: i for i, c in enumerate(VOCAB)}
bad = 0


def check(what, mine, printed, tol):
    global bad
    ok = abs(mine - printed) <= tol
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {mine:.4f}, printed {printed}")


def unit(v):
    return v / math.sqrt(float(v.dot(v)) / 128 + 1e-6)


class Writer:
    """One page, read character by character."""

    def __init__(self, cut=False):
        self.cut, self.t, self.start = cut, 0, 0
        self.K = {h: [] for h in range(5)}
        self.U = {h: [] for h in range(4)}
        self.half = {h: torch.zeros(64, dtype=torch.float64) for h in range(5)}
        self.page = []

    def look(self, h, name, table, x, keep=True, caches=None):
        """Attention weights of head h (4 = the pointer) from the newest character."""
        k = T[name + ".k"].mv(x)
        K = self.K[h] if caches is None else caches[0]
        half = self.half[h] if caches is None else caches[2]
        rows = torch.stack(K + [torch.cat([half, k[64:]])])
        if keep:
            self.K[h].append(rows[-1])
            self.half[h] = k[:64]
        return rows.mv(T[name + ".q"].mv(x)) / math.sqrt(128) + T[f"position.{table}"][self.t, :self.t + 1]

    def read(self, c, view=None, keep=True):
        """Read character c; view[h] = another Writer whose page head h sees instead of this one. -> final state"""
        if c == IX["~"]:
            self.start = self.t
        x = EMB[c]
        for l in (0, 1):
            h_in, add = unit(x), torch.zeros(128, dtype=torch.float64)
            for i in (0, 1):
                h, name = 2 * l + i, f"layers.{l}.heads.{i}"
                w = (view or {}).get(h, self)
                a = self.look(h, name, i, h_in, keep, (w.K[h][:self.t], None, w.half[h])).softmax(0)
                if self.cut and h == 0 and c == IX["。"]:
                    a = a.clone()
                    a[self.start] = 0
                    a = a / a.sum()
                u = T[name + ".v"].mv(h_in)
                values = torch.stack(w.U[h][:self.t] + [u])
                if keep:
                    self.U[h].append(u)
                add += T[name + ".o"].mv(a @ values)
            x = x + add
            x = x + T[f"layers.{l}.second"].mv(T[f"layers.{l}.first"].mv(unit(x)).clamp(min=0))
        x = unit(x)
        if keep:
            self.page.append(c)
        return x

    def next(self, x, pointer=True):
        """What she draws from after this state."""
        logits = UNEMB.mv(x) + T["bias"][self.t]
        if pointer:
            both = torch.cat([logits, self.look(4, "pointer", 2, x)]).softmax(0)
            p = both[:384].clone()
            for j, c in enumerate(self.page):
                p[c] += both[384 + j]
            logits = p.log()
        logits = logits.clone()
        logits[1] = -math.inf
        return (logits / 0.85).softmax(0)


def write(seed, cut):
    w, g, c, out = Writer(cut), torch.Generator().manual_seed(seed), IX["~"], "~"
    for _ in range(80):
        q = w.next(w.read(c))
        w.t += 1
        c = int(torch.multinomial(q, 1, generator=g))
        out += VOCAB[c]
    return out


# ---------------------------------------------------------------- closing and length, from the saved text
def poems(arm):
    with gzip.open(os.path.join(RUN, f"corpus-{arm}.txt.gz"), "rt", encoding="utf8") as f:
        return [x.rstrip("\n").replace("⏎", "\n") for x in f]


def stops(text):
    """(characters since the last ~, is it 愛你。, does a ~ follow) for every 。 with a successor"""
    for p in text:
        for t in range(1, 80):
            if p[t] == "。":
                yield t - p.rindex("~", 0, t), p[t - 2:t] == "愛你" and t >= 3, p[t + 1] == "~"


logit = lambda p: math.log(p / (1 - p))
arms = {a: poems(a) for a in ("ON", "CUT", "CTRL", "OFF", "OFFCUT")}
S = {a: list(stops(p)) for a, p in arms.items()}
mean = lambda v: sum(v) / len(v)
closure = OUT.split("P1, S1. CLOSURE", 1)[1]
for a in arms:
    row = re.search(rf"\n  {a} +(\d.*)\n", closure).group(1)
    printed = [float(x) for x in re.findall(r"([\d.]+)% \[", row)]
    for (lo, hi), p in zip(((1, 5), (6, 10), (11, 20), (21, 40), (41, 79), (1, 79)), printed):
        check(f"{a}, ~ after a 。 at {lo}-{hi}, %", 100 * mean([c for age, _, c in S[a] if lo <= age <= hi]), p, 0.0501)
length = OUT.split("P2, S1. LENGTH", 1)[1]
for a, text in arms.items():
    got = re.search(rf"\n  {a} +([\d.]+) \[.*?\] +([\d.]+) \[.*?\] +(\d+) +([\d.]+)% / ([\d.]+)% / ([\d.]+)%", length).groups()
    first = [999 if p.find("~", 1) < 0 else p.find("~", 1) - 1 for p in text]
    check(f"{a}, ~ per poem", mean([p[1:].count("~") for p in text]), float(got[0]), 0.000501)
    check(f"{a}, first stanza with a cap at 40", mean([min(x, 40) for x in first]), float(got[1]), 0.00501)
    check(f"{a}, first stanza, median", sorted(first)[len(first) // 2], float(got[2]), 0)
    for k, x in zip((5, 10, 20), got[3:]):
        check(f"{a}, first stanza closed within {k}, %", 100 * mean([x_ <= k for x_ in first]), float(x), 0.0501)
bands = ((3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 40), (41, 79))
inside = lambda s, b: b[0] <= s[0] <= b[1]
n = [sum(s[1] and inside(s, b) for s in S["ON"]) for b in bands]
love = OUT.split("P4. DOES", 1)[1]
gaps = {}
for a in arms:
    gaps[a] = sum(w / sum(n) * (logit(mean([s[2] for s in S[a] if s[1] and inside(s, b)])) - logit(mean([s[2] for s in S[a] if not s[1] and inside(s, b)])))
                  for w, b in zip(n, bands))
    check(f"{a}, gap in log odds at equal age", gaps[a], float(re.search(rf"\n  {a} .*?\|.*?%.*?% +([\d.]+) \[", love).group(1)), 0.000501)
check("gap kept, CUT over ON", gaps["CUT"] / gaps["ON"], float(re.search(r"gap, CUT over ON: ([\d.]+)", love).group(1)), 0.00501)

# ---------------------------------------------------------------- the sheets: write the poems again, recount my marks
def plain(text):
    return re.sub(r"/+$", "", re.sub(r"(?<=[。，？！])/|^/", "", re.sub(r"[~\n ]+", "/", text)))


same = total = 0
for k, form in ((1, plain), (2, lambda t: t.replace("\n", "⏎"))):
    blocks = open(os.path.join(RUN, f"sheet{k}.txt"), encoding="utf8").read().strip("\n").split("\n\n")
    seeds = {int(a): int(b) for a, b in re.findall(r"#(\d+) seed (\d+)  preferred", OUT.split(f"SHEET {k} UNBLINDED", 1)[1].split("SHEET 2 UNBLINDED")[0])}
    key = {}
    for block in blocks:
        head, *rows = block.split("\n")
        num = int(head[1:])
        texts = {row.split("  ", 1)[0]: row.split("  ", 1)[1] for row in rows}
        wrote = {"ON": form(write(seeds[num], False)), "CUT": form(write(seeds[num], True))}
        for tag, text in texts.items():
            total += 1
            arm = [a for a, x in wrote.items() if x == text]
            same += len(arm) == 1
            key[num, tag] = arm[0] if arm else None
    marks, pref, right = {"ON": [], "CUT": []}, [], []
    order = {int(b.split("\n")[0][1:]): [r.split("  ")[0] for r in b.split("\n")[1:]] for b in blocks}
    for line in open(os.path.join(RUN, f"ratings{k}.txt"), encoding="utf8"):
        num, tag, x, y, _ = line.split()
        pref.append(key[int(num), tag] == "CUT")
        for t_, v in zip(order[int(num)], (x, y)):
            marks[key[int(num), t_]].append(int(v))
    for line in open(os.path.join(RUN, f"guess{k}.txt"), encoding="utf8"):
        num, tag = line.split()
        right.append(key[int(num), tag] == "CUT")
    part = OUT.split(f"sheet {k}, ", 1)[1]
    check(f"sheet {k}, CUT preferred", sum(pref), int(re.search(r"preferred: CUT (\d+)", part).group(1)), 0)
    for a in ("ON", "CUT"):
        got = re.search(rf"  {a} +reads well \(2\) [\d.]+ \((\d+) of \d+\).*?almost \(1\) (\d+), broken \(0\) (\d+)", part).groups()
        for v, x in zip((2, 1, 0), got):
            check(f"sheet {k}, {a} rated {v}", marks[a].count(v), int(x), 0)
    check(f"sheet {k}, CUT poem picked out", sum(right), int(re.search(r"picked out: [\d.]+ \((\d+) of", part).group(1)), 0)
print(f"{'ok  ' if same == total else 'FAIL'} poems on the sheets written again and matched: {same} of {total}")
bad += same != total

# ---------------------------------------------------------------- C1 on the first draw, one cache per page
g = torch.Generator().manual_seed(20261224 + 1)
ON = arms["ON"]
places = [(p, t) for p, text in enumerate(ON) for t in range(3, 80) if text[t] == "。" and text[t - 2:t] == "愛你"]
others = [(p, t) for p, text in enumerate(ON) for t in range(3, 80) if text[t] == "。" and text[t - 2:t] != "愛你"]
pick = sorted(torch.randperm(len(places), generator=g)[:1000].tolist())
pool = [ON[p][t - 2:t] for p, t in others if not set(ON[p][t - 2:t]) & set("~。，？！\n ＊")]
new = torch.randint(len(pool), (len(pick),), generator=g).tolist()
f = torch.zeros(16, dtype=torch.float64)
use = range(0, len(pick), 4)                                        # every fourth place, to keep it short
for i in use:
    p, t = places[pick[i]]
    pages = []
    for ends in ("愛你", pool[new[i]]):
        w = Writer()
        for c in ON[p][:t - 2] + ends:
            w.read(IX[c])
            w.t += 1
        pages.append(w)
    real, other = pages
    for s in range(16):
        q = real.next(real.read(IX["。"], view={h: real if s >> h & 1 else other for h in range(4)}, keep=False), pointer=False)
        f[s] += logit(float(q[IX["~"]]))
f /= len(use)
whole = float(f[15] - f[0])
part = OUT.split("C1, C2. WHICH HEAD", 1)[1]
check(f"C1, drop in log odds ({len(use)} places, one draw)", whole, float(re.search(r"drop in log odds ([\d.]+)", part).group(1)), 0.12)
for h, name in enumerate(("L0H0", "L0H1", "L1H0", "L1H1")):
    v = sum(math.factorial(bin(s).count("1")) * math.factorial(3 - bin(s).count("1")) / 24 * float(f[s | 1 << h] - f[s]) for s in range(16) if not s >> h & 1)
    check(f"C1, share of {name}", v / whole, float(re.search(rf"\n    {name} +(-?[\d.]+) \[", part).group(1)), 0.04)

# ---------------------------------------------------------------- follow-up: first stanza and later ones, the key of the ~
part = OUT.split("F1 — the first stanza", 1)[1]
for a, text in arms.items():
    if a == "CTRL":
        continue
    got = {(f, young): [] for f in (True, False) for young in (True, False)}
    for p in text:
        for t in range(1, 80):
            if p[t] == "。":
                start = p.rindex("~", 0, t)
                if t - start <= 10:
                    got[start == 0, t - start <= 5].append(p[t + 1] == "~")
    row = [float(x) for x in re.findall(r"([\d.]+)% \[", re.search(rf"\n  {a} +(\d.*)\n", part).group(1))]
    for (f, y), x in zip(((True, True), (False, True), (True, False), (False, False)), row):
        check(f"F1, {a}, {'first' if f else 'later'} stanza, {'1-5' if y else '6-10'}, %", 100 * mean(got[f, y]), x, 0.0501)
name = "layers.0.heads.0"
seen = [unit(EMB[i]) for i in range(384)]
q = T[name + ".q"].mv(seen[IX["。"]])
Kc = torch.stack([T[name + ".k"].mv(v) for v in seen])
adds = Kc[:, :64].mv(q[:64]) / math.sqrt(128)
part = OUT.split("F2 — what L0H0", 1)[1]
check("F2, what a 。 in front adds, nats", float(adds[IX["。"]]), float(re.search(r"。 ([+-][\d.]+), place", part).group(1)), 0.00501)
check("F2, its place among 383", 1 + sum(float(adds[i]) > float(adds[IX["。"]]) for i in range(384) if i != 1), int(re.search(r"place (\d+) of 383", part).group(1)), 0)
with gzip.open(os.path.join(os.path.dirname(RUN), "20261224-wave4-D27", "corpus-new-on.txt.gz"), "rt", encoding="utf8") as f:
    stock = [x.rstrip("\n").replace("⏎", "\n") for x in f][:3000]
look = {True: [], False: []}
for p in stock:
    c = [IX[x] for x in p[:80]]
    itself = Kc[c][:, 64:].mv(q[64:]) / math.sqrt(128)
    front = torch.cat([torch.zeros(1, dtype=torch.float64), adds[c][:-1]])
    for t in range(1, 80):
        if p[t] == "。":
            start = p.rindex("~", 0, t)
            if t - start <= 5:
                w = (itself + front)[:t + 1] + T["position.0"][t, :t + 1]
                look[start == 0].append(float(w.softmax(0)[start]))
for f, label in ((True, "first stanza"), (False, "later stanzas")):
    check(f"F2, L0H0 looks at the ~, {label}, %", 100 * mean(look[f]), float(re.search(rf"\n    {label} +\d+ +([\d.]+)%", part).group(1)), 0.0501)
print(f"\n{bad} disagreements")
