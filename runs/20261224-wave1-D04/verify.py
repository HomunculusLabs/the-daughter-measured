"""D04 verify (step 8 of the lane protocol).

1. Every number in the brief's body is printed in output.txt as a standalone token.
2. The headline numbers come out the same from a second, plain-Python computation that
   shares no code with analyze.py (no tensor maths, its own sorting).
"""
import json
import math
import os
import re
import sys
from operator import mul

sys.dont_write_bytecode = True
from safetensors.torch import load_file  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D04 - singing is calling robustness.md")
WDIR = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
fails = 0


def check(name, good):
    global fails
    fails += not good
    print(("PASS  " if good else "FAIL  ") + name)


print("1. brief numbers against output.txt")
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
labels = sorted(set(re.findall(r"\bD\d\d\b|\b\d{8}-wave1-D\d\d\b", body)))
body = re.sub(r"\b\d{8}-wave1-D\d\d\b|\bD\d\d\b", " ", body)
print(f"   labels skipped (brief / queue / run ids): {labels}")
tokens = sorted(set(re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%?", body)))
for t in tokens:
    hit = re.search(r"(?<![\d.])" + re.escape(t) + r"(?!\d|\.\d)", out)
    check(f"{t:<7s} " + (f"line {out[:hit.start()].count(chr(10)) + 1}" if hit else "missing"),
          bool(hit))
for phrase in ("165 of 381 = 43.3%", "381 of 381", "379 of 380", "VERDICT: SUPPORTED",
               "median share 83%", "median share 85%", "descriptor share 53%",
               "raw descriptors: cosine 0.29, rank 10 of 381", "叫 20 HUB", "END OF OUTPUT"):
    check(f"phrase: {phrase}", phrase in out)

print("2. independent recomputation")
W = {k: v.double().tolist() for k, v in load_file(os.path.join(WDIR, "model.safetensors")).items()}
V = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(V)}
desc = [list(col) for col in zip(*W["descriptors"])]          # 384 profiles of 128


def dot(a, b):
    return sum(map(mul, a, b))


def build(side):
    own = [list(col) for col in zip(*W[side + ".word"])]
    proj = [[dot(row, d) for row in W[side + ".meaning"]] for d in desc]
    return own, proj, [[a + b for a, b in zip(o, p)] for o, p in zip(own, proj)]


own_e, proj_e, emb = build("input")
own_u, proj_u, une = build("output")
spaces = {"embed": emb, "unembed": une, "descriptors": desc}
size = {s: [math.sqrt(dot(x, x)) for x in X] for s, X in spaces.items()}
near = {s: {} for s in spaces}                                 # full ranked neighbour lists


def cos(s, i, j):
    return dot(spaces[s][i], spaces[s][j]) / (size[s][i] * size[s][j])


for s in spaces:
    for i in range(2, len(V)):
        near[s][i] = sorted((j for j in range(2, len(V)) if j != i), key=lambda j: -cos(s, i, j))
q, call = ID["唱"], [ID[c] for c in "喚叫喊呼"]
for s in spaces:
    line = " · ".join(f"{V[j]} {cos(s, q, j):.2f}" for j in near[s][q][:6])
    check(f"{s} top-6: {line}", f"{s:<12s} {line}" in out and line in body)
    print(f"      call-cluster ranks: {[near[s][q].index(j) + 1 for j in call]}, "
          f"唱 in their lists: {[near[s][j].index(q) + 1 for j in call]}")


def kept(s, c):
    return sum(j in near[s][c][:6] for j in (near["embed"][c][r - 1] for r in (1, 2, 3, 6)))


rest = [c for c in range(2, len(V)) if c != q]
u = {c for c in rest if kept("unembed", c) >= 3}
d = {c for c in rest if kept("descriptors", c) >= 3}
print(f"      base rate: unembed {len(u)}, descriptors {len(d)}, both {len(u & d)} of {len(rest)}")
check("base rate matches output.txt", all(x in out for x in (
    f"{len(u)} of {len(rest)} = {len(u) / len(rest):.1%}",
    f"{len(d)} of {len(rest)} = {len(d) / len(rest):.1%}",
    f"{len(u & d)} of {len(rest)} = {len(u & d) / len(rest):.1%}")))
for s, own, proj in (("embed", own_e, proj_e), ("unembed", own_u, proj_u)):
    tot = sum(cos(s, q, j) for j in call)
    dd = sum(dot(proj[q], proj[j]) / (size[s][q] * size[s][j]) for j in call) / tot
    oo = sum(dot(own[q], own[j]) / (size[s][q] * size[s][j]) for j in call) / tot
    want = f"shares: own·own {oo:.0%}, descriptor·descriptor {dd:.0%}"
    check(f"{s} {want}", want in out)
hub = sum(ID["叫"] in near["unembed"][c][:6] for c in near["unembed"])
check(f"叫 listed by {hub} characters in unembed", f"叫 {hub} HUB" in out)
avg = {s: sum(len(set(near["embed"][c][:6]) & set(near[s][c][:6])) for c in near[s]) / len(near[s])
       for s in ("unembed", "descriptors")}
check(f"average kept: {avg['unembed']:.2f} in unembed, {avg['descriptors']:.2f} in descriptors",
      f"{avg['unembed']:.2f} in unembed, {avg['descriptors']:.2f} in descriptors" in out)

print("----")
print("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off")
sys.exit(bool(fails))
