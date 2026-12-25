"""D29 cross-check: the headline numbers again with separately written code (no torch, nothing from analyze.py).

Different routes on purpose: weights from the raw bytes, blind hits through the printed sheet, tones and first
consonants from ICU's numeric pinyin instead of D15's table, counts from the raw bias, AUC by brute force.
"""
import array
import json
import math
import os
import re
import struct
import subprocess
from itertools import combinations

RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
W = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/")
blob = open(W + "model.safetensors", "rb").read()
n = struct.unpack("<Q", blob[:8])[0]
head = json.loads(blob[8:8 + n])
vocab = json.load(open(W + "config.json", encoding="utf8"))["vocab"]


def tensor(name):
    a, b = head[name]["data_offsets"]
    return array.array("f", blob[8 + n + a:8 + n + b])


D = tensor("descriptors")
card = {}
for ln in open(os.path.join(RUN, "raw", "vgel-README.md"), encoding="utf8"):
    p = [x.strip() for x in ln.split("|")]
    if len(p) > 4 and p[1].isdigit():
        card[int(p[1])] = p[2:-1]
pos = lambda r: {vocab[i] for i in range(384) if D[384 * r + i] > 0}  # noqa: E731
same = sum(pos(r) == set(card[r][3].replace("␠", " ").replace("⏎", "\n")) and int(card[r][2]) == len(pos(r)) for r in range(96))
print(f"X1. member lists and counts equal in {same} of 96 rows")

sheet = dict(ln.rstrip("\n").split("\t") for ln in open(os.path.join(RUN, "blind-sheet.txt"), encoding="utf8") if ln[0] in "VS")
pick = {ln.split("\t")[0]: int(ln.split("\t")[1]) for ln in open(os.path.join(RUN, "blind-matches.tsv"), encoding="utf8") if ln[0] in "VS"}
src = open(os.path.join(RUN, "raw", "stdlogits-daughter_reads-now.py"), encoding="utf8").read()
std = re.findall(r'"([^"\n]*)"', re.sub(r"(?m)^\s*#.*$", "", src.split("DESCRIPTOR_LABELS: list[str] = [")[1].split("\n]")[0]))
assert len(std) == 128
for tag, labels, seen in (("V", [card[r][0] for r in range(96)], {48, 57, 58, 59, 60, 61, 94}), ("S", std[:96], {48, 83, 84})):
    assert len(set(labels)) == 96
    ok = [labels.index(sheet[k]) == v for k, v in pick.items() if k[0] == tag and labels.index(sheet[k]) not in seen]
    print(f"X2. blind, {'Lares Lab' if tag == 'V' else 'stdlogits'}: {sum(ok)} of {len(ok)}")

han = [c for c in vocab if "\u3400" <= c <= "\u9fff"]
out = subprocess.run(["uconv", "-x", "Han-Latin; Latin-NumericPinyin"], input="\n".join(han).encode(), stdout=subprocess.PIPE, check=True)
py = dict(zip(han, out.stdout.decode().split("\n")))
val = lambda r, c: D[384 * r + vocab.index(c)]  # noqa: E731
want = {"1": "+++", "2": "+--", "3": "--+", "4": "-+-"}
sign = {c: "".join("+" if val(r, c) > 0 else "-" for r in (123, 124, 125)) for c in han}
hit = sum(sign[c] == want.get(py[c].strip()[-1], "---") for c in han)
both = [c for c in han if py[c].strip()[-1] in want and sign[c] != "---"]
print(f"X3. tone signs against ICU's numeric pinyin: {hit} of {len(han)}; numbered on both sides "
      f"{sum(sign[c] == want[py[c].strip()[-1]] for c in both)} of {len(both)}; all minus: {sum(s == '---' for s in sign.values())}; "
      f"signs apart {sorted({sum(a != b for a, b in zip(x, y)) for x, y in combinations(want.values(), 2)})}")

ini = {c: (re.match(r"zh|ch|sh|[bpmfdtnlgkhjqxrzcs]", py[c]) or [""])[0] for c in han}
shut = [c for c in han if ini[c] in "b p m d t n g k z c zh ch j q".split()]
rest = [c for c in han if c not in shut]
puff = [c for c in shut if ini[c] in "p t k c ch q".split()]
print(f"X4. row 116 above zero (first consonant from ICU): closure {sum(val(116, c) > 0 for c in shut)} of {len(shut)}, with a puff of air "
      f"{sum(val(116, c) > 0 for c in puff)} of {len(puff)}, others {sum(val(116, c) > 0 for c in rest)} of {len(rest)}")

b = tensor("bias")[:384]
cnt = {c: round(math.exp(b[i] - min(b))) - 1 for i, c in enumerate(vocab)}
text = [ln.rstrip("\n") for f in ("corpus.txt", "corpus-fresh.txt") for ln in open(os.path.join(RUNS, "20261224-wave2-D15", f), encoding="utf8")]
first, uses = dict.fromkeys(han, 0), dict.fromkeys(han, 0)
for t in text:
    for part in re.split("[。？！⏎~]", t)[:-1]:              # the piece after the last break is unfinished
        z = [c for c in part if c in uses]
        for k, c in enumerate(z):
            uses[c] += 1
            first[c] += k == 0


def brute(score, group):
    a, o = [score[c] for c in score if c in group], [score[c] for c in score if c not in group]
    return sum((x > y) + 0.5 * (x == y) for x in a for y in o) / (len(a) * len(o))


g = pos(83)
time_ = set().union(*(pos(r) for r in range(12, 22)))
print(f"X5. row 83, AUC: opens a line {brute({c: first[c] / uses[c] for c in han if uses[c] >= 5}, g):.3f}, frequent "
      f"{brute({c: cnt[c] for c in han}, g):.3f}, time word {brute({c: c in time_ for c in han}, g):.3f}, lines it opens "
      f"{brute(first, g):.3f}")
tally = [ln.split("\t")[1:4] for ln in open(os.path.join(RUN, "rubric.tsv"), encoding="utf8") if ln[0].isdigit()]
print("X6. rubric, rows 0-95: " + "; ".join(f"{nm} " + "/".join(str(sum(t[k] == v for t in tally)) for v in "APD")
                                             for k, nm in enumerate(("ours-LL", "ours-S", "LL-S"))))
