"""D15 cross-check: the headline numbers again, with separately written code.

No torch and no analyze.py code: the weights are read straight from the safetensors bytes, and the
tag table is rebuilt from the member lists as printed in output.txt.
"""
import array
import json
import math
import os
import random
import re
import struct
from collections import Counter

RUN = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
raw = open(os.path.join(WDIR, "model.safetensors"), "rb").read()
hlen = struct.unpack("<Q", raw[:8])[0]
head = json.loads(raw[8:8 + hlen])
head.pop("__metadata__", None)
vocab = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
data = raw[8 + hlen:]
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()


def floats(name):
    a, b = head[name]["data_offsets"]
    return array.array("f", data[a:b])


print("X1. frozen tensors, from the raw bytes")
size, marked = 0, []
for name, h in head.items():
    a, b = h["data_offsets"]
    cells = [data[k:k + 4] for k in range(a, b, 4)]
    c = Counter(cells)
    share = sum(v for v in c.values() if v > 1) / len(cells)
    size += len(cells)
    if share >= 0.5:
        marked.append((name, len(cells), share))
print(f"  numbers {size:,}, left over {size - 491520:,}; repeat share >= 0.5: "
      + ", ".join(f"{n} {k:,} ({s:.4f})" for n, k, s in marked) + f"; together {sum(k for _, k, _ in marked):,}")

print("X2. rows 0-95 rebuilt from the member lists printed in output.txt")
D = floats("descriptors")
val = lambda r, c: D[r * 384 + c]  # noqa: E731
idx = {c: i for i, c in enumerate(vocab)}
idx["⏎"], idx["␣"] = idx["\n"], idx[" "]
on = {}
block = out.split("row  on  lowest on")[1].split("\nC1.")[0]
for r, n, mem in re.findall(r"^\s*(\d+)\s+(\d+)\s+-?[\d.]+\s+-?[\d.]+\s{5}(\S+)", block, re.M):
    ids = [idx[c] for c in mem]
    assert len(ids) == int(n), (r, n, mem)
    on[int(r)] = set(ids)
assert sorted(on) == list(range(96))
ntag = Counter(c for s in on.values() for c in s)
worst = 0.0
for r in range(96):
    row = [2 / math.sqrt(ntag[c]) if c in on[r] else 0.0 for c in range(384)]
    mu = sum(row) / 384
    worst = max(worst, max(abs(row[c] - mu - val(r, c)) for c in range(384)))
print(f"  96 rows, {sum(map(len, on.values()))} marks, largest error {worst:.1e}")

print("X3. rhyme in rows 96-127: all pairs in plain Python")
table = {}
for line in open(os.path.join(RUN, "pinyin.tsv"), encoding="utf8"):
    if not line.startswith("#"):
        ch, py, _ = line.rstrip("\n").split("\t")
        table[ch] = py
# rhyme class written as a set of regular expressions on the spelling, not via sounds.py
RULES = [("-i", r"(zh|ch|sh|r|z|c|s)i"), ("er", r"er"), ("ong", r".*ong"), ("ang", r".*ang"), ("eng", r".*(eng|ing)"),
         ("en", r".*(en|in|un)"), ("an", r".*an"), ("ao", r".*ao"), ("ou", r".*(ou|iu)"), ("ai", r".*ai"),
         ("ei", r".*(ei|ui)"), ("ie", r"(.*ie|.*ue|ye)"), ("ü", r"(yu|ju|qu|xu|.v)"), ("i", r".*i"), ("u", r".*u"),
         ("a", r".*a"), ("o", r".*o"), ("e", r".*e")]


def rhyme(py):
    s = py[:-1]
    return next(k for k, rx in RULES if re.fullmatch(rx, s))


chars = [c for c in vocab if c in table]
vec = {c: [val(r, idx[c]) for r in range(96, 128)] for c in chars}
for c in chars:
    n = math.sqrt(sum(x * x for x in vec[c]))
    vec[c] = [x / n for x in vec[c]]
sim = {}
rows = []
for i, a in enumerate(chars):
    for b in chars[i + 1:]:
        s = sum(x * y for x, y in zip(vec[a], vec[b]))
        sim[a, b] = sim[b, a] = s
        if table[a][:-1] != table[b][:-1]:
            rows.append((round(s, 9), rhyme(table[a]) == rhyme(table[b])))
rows.sort()
i = rank_sum = n1 = 0
while i < len(rows):
    j = i
    while j < len(rows) and rows[j][0] == rows[i][0]:
        j += 1
    k = sum(p for _, p in rows[i:j])
    rank_sum += k * (i + j + 1) / 2
    n1 += k
    i = j
print(f"  pairs {len(rows)}, same rhyme {n1}, AUC {(rank_sum - n1 * (n1 + 1) / 2) / (n1 * (len(rows) - n1)):.3f}")

print("X4. line-ends, split with regular expressions; shuffles from Python's random")
han = set(chars)


def pairs_of(path):
    res, same, allp = [], 0, 0
    for line in open(os.path.join(RUN, path), encoding="utf8"):
        seen = set()
        for st in re.sub(r"[^。？！⏎~]*$", "", line.rstrip("\n")).split("~"):
            e = []
            for ln in re.split(r"[。？！⏎]", st):
                w = [c for c in ln if c in han]
                if w:
                    e.append(w[-1])
            for a, b in zip(e, e[1:]):
                allp += 1
                if a == b:
                    same += 1
                elif frozenset(a + b) not in seen:
                    seen.add(frozenset(a + b))
                    res.append((a, b))
    return res, same, allp


R = {c: rhyme(table[c]) for c in chars}
rng = random.Random(5)
for path, n_sh in (("corpus.txt", 1000), ("corpus-fresh.txt", 1000)):
    ps, same, allp = pairs_of(path)
    A, B = [a for a, _ in ps], [b for _, b in ps]
    T = sum(sim[p] for p in ps) / len(ps)
    rs = sum(R[a] == R[b] for a, b in ps) / len(ps)
    nt, nr = [], []
    for _ in range(n_sh):
        rng.shuffle(B)
        q = [(a, b) for a, b in zip(A, B) if a != b]
        nt.append(sum(sim[p] for p in q) / len(q))
        nr.append(sum(R[a] == R[b] for a, b in q) / len(q))
    nt.sort()
    print(f"  {path:16s} neighbours {allp}, same character {same}; pairs {len(ps)}, T {T:.4f}, shuffled mean "
          f"{sum(nt) / n_sh:.4f}, 95th percentile {nt[int(0.95 * n_sh)]:.4f}, above {100 * sum(x < T for x in nt) / n_sh:.1f}%; "
          f"same rhyme {rs:.4f}, shuffled {sum(nr) / n_sh:.4f}")

print("X5. the counts behind the bias")
b = floats("bias")[:384]
tot = 57714
cnt = [math.exp(x) * tot / 384 for x in b]
print(f"  largest distance from a whole number {max(abs(c - round(c)) for c in cnt):.4f}; sum {sum(round(c) for c in cnt):,}")
