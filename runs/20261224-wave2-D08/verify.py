"""D08 verify (step 8 of the lane protocol).

1. Every number in the brief's body is printed in output.txt as a standalone token.
2. The headline numbers come out the same from a second computation that shares no code
   with analyze.py: plain-Python geometry and counting, its own ranking and Spearman, and
   stock single forwards for the swap test.
"""
import gzip
import json
import math
import os
import re
import sys
from operator import mul

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import WDIR, load  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D08 - love centrality.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
fails = 0


def check(name, good):
    global fails
    fails += not good
    print(("PASS  " if good else "FAIL  ") + name)


print("1. brief numbers against output.txt")
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
ids_ = r"\bD\d\d\b|\b\d{8}-wave\d-D\d\d\b"
print(f"   labels skipped (brief / queue / run ids): {sorted(set(re.findall(ids_, body)))}")
body_n = re.sub(ids_, " ", body)
body_n = re.sub(r"(?<=\d),(?=\d{3}\b)", "", body_n.replace("−", "-"))  # 72,771 -> 72771
tokens = sorted(set(re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%?", body_n)))
missing = []
for t in tokens:
    hit = re.search(r"(?<![\d.])" + re.escape(t) + r"(?!\d|\.\d)", out)
    if not hit:
        missing.append(t)
    check(f"{t:<7s} " + (f"line {out[:hit.start()].count(chr(10)) + 1}" if hit else "missing"), bool(hit))
print(f"   {len(tokens)} distinct numbers, {len(missing)} missing {missing or ''}")
check("output is complete", "END OF OUTPUT" in out)
for lab, name in (("dictionary", "full"), ("table part", "table part"), ("`input.word` part", "own part")):
    lst = re.search(rf"^- {re.escape(lab)}: (\S+)$", body, re.M).group(1)
    check(f"brief's {lab} list is the printed {name} list ({len(lst)} characters)",
          len(lst) == 50 and f"\n{name}: {lst}\n" in out)
print("   the brief's table, cell by cell, against the per-character lines of output.txt")
rows = [[c.strip() for c in ln.strip("|\n").split("|")] for ln in body.splitlines() if ln.startswith("|")]
heads = rows[0][1:]
for col, ch in enumerate(heads, 1):
    f_, t_, o_, r_, y_, l_ = re.search(
        rf"^      {ch}  (\d+) / (\d+) / (\d+) / (\d+)   share .*?own text 你 (\d+%)   愛 near ([\d.]+%)", out, re.M).groups()
    cells = [rows[k][col] for k in range(2, 7)]
    check(f"{ch}: {cells}", cells == [r_, o_, f_, y_, l_])

print("2. independent recomputation")
W = {k: v.double().tolist() for k, v in load_file(os.path.join(WDIR, "model.safetensors")).items()
     if k in ("descriptors", "input.word", "input.meaning")}
V = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(V)}
LOVE = ID["愛"]


def dot(a, b):
    return sum(map(mul, a, b))


def size(a):
    return math.sqrt(dot(a, a))


raw = [list(col) for col in zip(*W["descriptors"])]
own = [list(col) for col in zip(*W["input.word"])]
tab = [[dot(row, d) for row in W["input.meaning"]] for d in raw]
full = [[a + b for a, b in zip(o, t)] for o, t in zip(own, tab)]
spaces = {"full": full, "table part": tab, "own part": own, "raw table": raw}
length = {s: [size(x) for x in X] for s, X in spaces.items()}
cand = [i for i in range(2, len(V)) if i != LOVE]


def cosines(s, i):
    X, L = spaces[s], length[s]
    return {j: dot(X[i], X[j]) / (L[i] * L[j]) for j in range(2, len(V)) if j != i}


show = {"\n": "⏎", " ": "␣"}
near = {}
for s in spaces:
    c = cosines(s, LOVE)
    near[s] = (c, sorted(c, key=lambda j: -c[j]))
    line = "".join(show.get(V[j], V[j]) for j in near[s][1][:50])
    check(f"{s} top-50 in order", f"{s}: {line}\n" in out)
top = near["full"][1][:50]
z = {j: length["full"][LOVE] * length["full"][j] for j in cand}
tot = sum(near["full"][0][j] for j in top)
dd = sum(dot(tab[LOVE], tab[j]) / z[j] for j in top) / tot
oo = sum(dot(own[LOVE], own[j]) / z[j] for j in top) / tot
line = f"{dd:.1%} descriptor·descriptor, {oo:.1%} own·own, {1 - dd - oo:.1%} cross"
check(f"top-50 split: {line}", line in out)
ov = {s: len(set(top) & set(near[s][1][:50])) for s in ("table part", "own part", "raw table")}
line = f"overlap@50 of the full list with: table part {ov['table part']}, own part {ov['own part']}, raw table {ov['raw table']}"
check(line, line in out)
line = ", ".join(f"{c} {near['own part'][1].index(ID[c]) + 1}" for c in "疼思夢念情")
check(f"own-part ranks: {line}", f"ranks: {line}" in out)


def share50(i):
    c = cosines("full", i)
    js = sorted(c, key=lambda j: -c[j])[:50]
    return sum(dot(tab[i], tab[j]) / (length["full"][i] * length["full"][j]) for j in js) / sum(c[j] for j in js)


sh = {i: share50(i) for i in range(2, len(V))}
lower = sum(sh[i] < sh[LOVE] for i in cand)
srt = sorted(sh.values())
med = (srt[190] + srt[191]) / 2
line = f"median {med:.1%}, lowest {srt[0]:.1%}, highest {srt[-1]:.1%}; 愛 {sh[LOVE]:.1%}, {lower} characters are lower"
check(f"descriptor share, all characters: {line}", line in out)


# ---------- counting, on plain strings ----------
def count(texts, w=3):
    n, k = {}, {}
    for t in texts:
        love = [i for i, ch in enumerate(t) if ch == "愛"]
        for j, ch in enumerate(t):
            if j == 0:
                continue
            n[ch] = n.get(ch, 0) + 1
            if any(0 < abs(j - i) <= w for i in love):
                k[ch] = k.get(ch, 0) + 1
    return n, k


def rk(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for q in range(i, j + 1):
            r[order[q]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spear(xs, ys):
    a, b = rk(xs), rk(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    a, b = [x - ma for x in a], [y - mb for y in b]
    return dot(a, b) / (size(a) * size(b))


stock = [json.loads(line)["text"] for line in open(os.path.join(HERE, "corpus.jsonl"), encoding="utf8")]
with gzip.open(os.path.join(HERE, "corpus-fresh.jsonl.gz"), "rt", encoding="utf8") as f:
    fresh = [json.loads(line) for line in f]
n, k = count(stock)
elig = [j for j in cand if n.get(V[j], 0) >= 20]
rate = {j: k.get(V[j], 0) / n[V[j]] for j in elig}
r1 = spear([near["full"][0][j] for j in elig], [rate[j] for j in elig])
line = f"Spearman(full cosine, rate within 3) = {r1:.3f} over {len(elig)} characters"
check(f"1000 poems: {line}", line in out)


def split_half(texts, chars_):
    (na, ka), (nb, kb) = count(texts[0::2]), count(texts[1::2])
    js = [V[j] for j in chars_ if na.get(V[j], 0) >= 5 and nb.get(V[j], 0) >= 5]
    r = spear([ka.get(c, 0) / na[c] for c in js], [kb.get(c, 0) / nb[c] for c in js])
    return 2 * r / (1 + r)


line = f"Spearman-Brown {split_half(stock, elig):.3f}"
check(f"1000 poems: {line}", line in out)
nf, kf = count(fresh)
for s in spaces:
    r = spear([near[s][0][j] for j in elig], [kf.get(V[j], 0) / nf[V[j]] for j in elig])
    check(f"fresh poems: {s} with company {r:+.3f}", f"{s:<10s} Spearman {r:+.3f}, bootstrap" in out)
line = f"Spearman-Brown {split_half(fresh, elig):.3f}"
check(f"fresh poems: {line}", line in out)
line = " · ".join(f"{c} {kf.get(c, 0) / nf[c]:.1%} (n {nf[c]})" for c in "疼思夢待念情")
check(f"fresh poems: {line}", line in out)

flat = []
for t in fresh:
    flat.extend((t[i], t[i + 1]) for i in range(1, len(t) - 1))
seen, you_ = {}, {}
for a, b in flat:
    seen[a] = seen.get(a, 0) + 1
    if b == "你":
        you_[a] = you_.get(a, 0) + 1
line = f"followed by 你 in her own text: 愛 {you_['愛'] / seen['愛']:.0%}; 疼 {you_['疼'] / seen['疼']:.0%}"
check(line, line in out)
for ch in "疼思夢待念情親戀喚給等":
    v = f"own text 你 {you_.get(ch, 0) / seen[ch]:.0%}   愛 near {kf.get(ch, 0) / nf[ch]:.1%} (n {nf[ch]})"
    check(f"{ch} {v}", re.search(rf"^      {ch}  .*{re.escape(v)}$", out, re.M) is not None)

# ---------- all pairs: the pull, and input.word against the table ----------
pull, co, cr = {}, [], []
for i in range(2, len(V)):
    for j in range(i + 1, len(V)):
        zz = length["full"][i] * length["full"][j]
        pull[i, j] = (dot(full[i], full[j]) - dot(tab[i], tab[j])) / zz
        co.append(dot(own[i], own[j]) / (length["own part"][i] * length["own part"][j]))
        cr.append(dot(raw[i], raw[j]) / (length["raw table"][i] * length["raw table"][j]))
mine = pull[tuple(sorted((LOVE, ID["疼"])))]
line = f"pull {mine:+.2f}: {sum(v > mine for v in pull.values())} of {len(pull)} pairs have more"
check(f"愛-疼 {line}", line in out)
ma, mb = sum(co) / len(co), sum(cr) / len(cr)
ca, cb = [x - ma for x in co], [y - mb for y in cr]
line = f"over {len(co)} pairs: {dot(ca, cb) / (size(ca) * size(cb)):+.4f};"
check(f"own-part against raw-table cosine {line}", line in out)

# ---------- the swap test, one stock forward at a time ----------
import torch  # noqa: E402

m = load(threads=1)
ctx = [t[:i + 1] for t in stock[:40] for i, ch in enumerate(t) if ch == "愛"]


def after(text):
    return m.forward(torch.tensor([m.encode(text)]))[0, -1].exp().tolist()


base = [after(t) for t in ctx]
for ch in "疼待念思夢情":
    gap = you = 0.0
    for t, p in zip(ctx, base):
        q = after(t[:-1] + ch)
        gap += sum((a * math.log2(2 * a / (a + b)) + b * math.log2(2 * b / (a + b))) / 2 for a, b in zip(p, q))
        you += q[ID["你"]]
    line = f"{ch} {gap / len(ctx):.2f} (rank "
    check(f"swap 愛 → {ch}: divergence {gap / len(ctx):.2f} bits, P(你) {you / len(ctx):.0%}", line in out)
line = f"P(你 next) after 愛 {sum(p[ID['你']] for p in base) / len(base):.1%}"
check(line, line in out)

print("----")
print("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off")
sys.exit(bool(fails))
