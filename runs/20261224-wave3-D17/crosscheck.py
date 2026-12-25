"""Cross-check for D17: the headline numbers again, from the raw weight bytes, in plain Python.
No torch and nothing from analyze.py. Each line says whether output.txt prints the same number.
The model code below follows OpenAI's JavaScript (one character at a time), not daughter.py."""
import array
import json
import math
import os
import struct
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
raw = open(os.path.join(WDIR, "model.safetensors"), "rb").read()
n = struct.unpack("<Q", raw[:8])[0]
head = json.loads(raw[8:8 + n])
VOC = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
AT = {c: i for i, c in enumerate(VOC)}
bad = 0


def table(name):
    a, z = head[name]["data_offsets"]
    x = array.array("f")
    x.frombytes(raw[8 + n:][a:z])
    r, c = head[name]["shape"]
    return [x[i * c:(i + 1) * c].tolist() for i in range(r)]


def check(name, value, context):
    global bad
    ok = context in OUT
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}   [{context}]")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


# ---------- the table ----------
bias = table("bias")[0]
low = min(bias)
entry = [round(math.exp(b - low)) for b in bias]
miss = max(abs(math.exp(b - low) - k) for b, k in zip(bias, entry))
count = [k - 1 for k in entry]
print(f"      largest distance from a whole number {miss:.4f}; in units of the smallest entry")
check("sum of the entries", f"{sum(entry):,}", f"smallest {sum(entry):,};")
check("total text, PLUS ONE", f"{sum(count):,}", f"PLUS ONE   {sum(count):,}   {count[0]:,}   {count[1]:,}  0 0")
never = [VOC[i] for i in range(384) if count[i] == 0]
check("never in the text", " ".join(never), f"(PAIR = {' '.join(never)})")

# ---------- the size: write the text out and weigh it ----------
for name, cnt in (("PLUS ONE", count), ("RAW", entry)):
    text = "".join(("字" if i == 1 else c) * k for i, (c, k) in enumerate(zip(VOC, cnt)) if i != 0)
    kb = len(text.encode("utf8")) / 1000
    line = next(ln for ln in OUT.split("\n") if ln.strip().startswith(name) and " to " in ln)
    ok = f"{kb:.1f}" in line.split() and f"{len(text):,}" in line.split()
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {len(text):,} characters without `~`, {kb:.1f} KB")

# ---------- own vectors ----------
wi, wo = table("input.word"), table("output.word")
vin = [[row[i] for row in wi] for i in range(384)]
vout = [[row[i] for row in wo] for i in range(384)]
a, b = (AT[c] for c in never)
for lab, vec, pat in (("input", vin, "{c} {l:.4f} (place {p} from the shortest of 384)"), ("output", vout, "{c}  length {l:.3f} (place {p} from the shortest of 384)")):
    ln_ = [math.sqrt(dot(v, v)) for v in vec]
    for i in (a, b):
        p = sum(x < ln_[i] for x in ln_) + 1
        check(f"{lab} length {VOC[i]}", f"{ln_[i]:.4f}, place {p}", pat.format(c=VOC[i], l=ln_[i], p=p))
check("cosine of the two output vectors", f"{cosine(vout[a], vout[b]):+.3f}", f"cosine between the two own output vectors: {cosine(vout[a], vout[b]):+.3f}")
NOTHAN = set("~＊。，？！\n ")
rare = [i for i in range(384) if VOC[i] not in NOTHAN and 5 <= entry[i] <= 20]
unit = {i: [x / math.sqrt(dot(vout[i], vout[i])) for x in vout[i]] for i in rare}
best = max((dot(unit[i], unit[j]), i, j) for x, i in enumerate(rare) for j in rare[x + 1:])
check(f"closest of {len(rare) * (len(rare) - 1) // 2:,} rare pairs ({VOC[best[1]]}{VOC[best[2]]})", f"{best[0]:+.3f}", f"highest {best[0]:+.3f}")

# input side, another statistic for the same claim: weight of the vector in the directions the
# common characters' vectors use, 1.0 for a random direction. No subspace, no gradient.
common = [vin[i] for i in range(384) if entry[i] > 20]
tot = sum(dot(v, v) for v in common) / 128


def lean(v):
    return sum(dot(v, c) ** 2 for c in common) / tot / dot(v, v)


lr = sorted((lean(vin[i]), VOC[i]) for i in rare)
print(f"      lean toward the common characters' vectors (random direction 1.0): {VOC[a]} {lean(vin[a]):.2f}, {VOC[b]} {lean(vin[b]):.2f}; "
      f"rare characters {lr[0][0]:.2f} ({lr[0][1]}) to {lr[-1][0]:.2f}, median {lr[len(lr) // 2][0]:.2f}")

# ---------- the push direction, with a port of the JavaScript ----------
D = table("descriptors")
MI, MO = table("input.meaning"), table("output.meaning")


def mul(M, v):
    return [dot(r, v) for r in M]


def full(own, M, i):
    return [x + y for x, y in zip(own[i], mul(M, [r[i] for r in D]))]


EMB = {}
UN = [full(vout, MO, i) for i in range(384)]
POS = [table("position.0"), table("position.1")]
LAY = [([{k: table(f"layers.{l}.heads.{h}.{k}") for k in "qkvo"} for h in range(2)], table(f"layers.{l}.first"),
        table(f"layers.{l}.second")) for l in range(2)]


def norm(x):
    s = math.sqrt(dot(x, x) / len(x) + 1e-6)
    return [y / s for y in x]


def soft(s):
    m = max(s)
    w = [math.exp(x - m) for x in s]
    t = sum(w)
    return [x / t for x in w]


def states(ids):
    mem, out = [], []
    for now, w in enumerate(ids):
        if w not in EMB:
            EMB[w] = full(vin, MI, w)
        x, note = EMB[w][:], {}
        mem.append(note)
        for l, (heads, first, second) in enumerate(LAY):
            h, add = norm(x), [0.0] * 128
            for i, H in enumerate(heads):
                q, k = mul(H["q"], h), mul(H["k"], h)
                note[l, i, "next"] = k[:64]
                note[l, i, "k"] = (mem[now - 1][l, i, "next"] if now else [0.0] * 64) + k[64:]
                note[l, i, "v"] = mul(H["v"], h)
                at = soft([dot(q, o[l, i, "k"]) / math.sqrt(128) + POS[i][now][t] for t, o in enumerate(mem)])
                v = [0.0] * 128
                for t, o in enumerate(mem):
                    for d, y in enumerate(o[l, i, "v"]):
                        v[d] += at[t] * y
                add = [p + r for p, r in zip(add, mul(H["o"], v))]
            x = [p + r for p, r in zip(x, add)]
            act = [max(0.0, y) for y in mul(first, norm(x))]
            x = [p + r for p, r in zip(x, mul(second, act))]
        out.append(norm(x))
    return out


NP = 8
poems = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(os.path.join(RUN, "..", "20261224-wave2-D15", "corpus.txt"), encoding="utf8")][:NP]
push = {i: [0.0] * 128 for i in (a, b)}
for p in poems:
    for h in states([AT.get(c, 1) for c in p[:80]]):
        pr = soft([dot(u, h) + z for u, z in zip(UN, bias)])
        for i in push:
            for d in range(128):
                push[i][d] -= pr[i] * h[d]
line = next(ln for ln in OUT.split("\n") if ln.strip().startswith("her odds: "))
for i in (a, b):
    c = cosine(vout[i], push[i])
    want = float(line.split(VOC[i])[1].split()[0].rstrip(";"))
    ok = abs(c - want) <= 0.03
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {VOC[i]}: own output vector against a pure push, {NP} poems only: {c:+.2f} (output.txt, 400 poems: {want:+.2f}; within 0.03)")

# ---------- row 48 ----------
NAMES = dict(zip("Lead Averroes Beauvoir Bohr Copernicus Darwin Faraday Fermat Hilbert Hooke Hume Laplace Linnaeus Popper Russell Turing Volta".split(),
                 "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"))
row = D[48]
on = [VOC[i] for i in range(384) if row[i] > min(row) + 0.1]
hit = [k for k, c in NAMES.items() if c in on]
check("row 48", f"{len(on)} on, {len(hit)} of {len(NAMES)} main names", f"{len(on)} characters on, {len(hit)} of {len(NAMES)} main names")
second = [k for k, c in (("Darwin", "藍"), ("Linnaeus", "候")) if c in on and k not in hit]
check("with the second names", f"{len(hit) + len(second)}", f"together {len(hit) + len(second)} of {len(NAMES)}")
print("----")
print("CROSSCHECK: " + ("all pass" if not bad else f"{bad} FAILED"))
sys.exit(bool(bad))
