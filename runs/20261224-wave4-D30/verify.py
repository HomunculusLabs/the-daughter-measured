"""D30 verify (step 8 of the lane protocol).

1. Every number in the brief's body is printed in output.txt as a standalone token.
2. The headline numbers come out the same from a second computation that shares no code with analyze.py:
   stock Daughter.forward() and its own cache for the probabilities, plain strings for everything about the page.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py 2>/dev/null | tee verify.txt

--brief stops after part 1.
"""
import gzip
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D30 - ai ni decomposition.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
fails = 0


def check(name, good):
    global fails
    fails += not good
    print(("PASS  " if good else "FAIL  ") + name)


def said(s):
    check(s, s in out)


print("1. numbers in the brief against output.txt")
if os.path.exists(BRIEF):
    body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
    ids_ = r"\bD\d\d\b|\bH\d\b|\bS\d\b|\b\d{8}-wave\d-D\d\d\b"
    print(f"   labels skipped: {sorted(set(re.findall(ids_, body)))}")
    body_n = re.sub(ids_, " ", body)
    body_n = re.sub(r"(?<=\d),(?=\d{3}\b)", "", body_n.replace("−", "-"))
    tokens = sorted(set(re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%?", body_n)))
    plain = re.sub(r"(?<=\d),(?=\d{3}\b)", "", out)
    missing = []
    for tok in tokens:
        hit = re.search(r"(?<![\d.])" + re.escape(tok) + r"(?!\d|\.\d)", plain)
        if not hit and tok[0] not in "+-":  # a size quoted without its sign
            hit = re.search(r"(?<![\d.])[+-]?" + re.escape(tok) + r"(?!\d|\.\d)", plain)
        if not hit:
            missing.append(tok)
        check(f"{tok:<9s} " + (f"line {plain[:hit.start()].count(chr(10)) + 1}" if hit else "missing"), bool(hit))
    print(f"   {len(tokens)} distinct numbers, {len(missing)} missing {missing or ''}")
else:
    check("the brief exists", False)
check("output is complete", "END OF OUTPUT" in out and "END OF FOLLOW-UP" in out)
if "--brief" in sys.argv:
    sys.exit(bool(fails))


def poems(name):
    with gzip.open(os.path.join(HERE, f"corpus-{name}.txt.gz"), "rt", encoding="utf8") as f:
        return [x.rstrip("\n").replace("⏎", "\n") for x in f]


def kind(before):
    """History class of a 愛 from the text in front of it."""
    n = before.count("愛你")
    return 0 if "愛" not in before else 1 if n == 0 else 2 if n == 1 else 3


ON, OFF = poems("on"), poems("off")
pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
mean = lambda xs: sum(xs) / len(xs)  # noqa: E731

print("2. plain strings")
love_on = [(g, t) for g, x in enumerate(ON) for t in range(1, 80) if x[t] == "愛"]
love_off = [(g, t) for g, x in enumerate(OFF) for t in range(1, 80) if x[t] == "愛"]
k_on, k_off = [kind(ON[g][:t]) for g, t in love_on], [kind(OFF[g][:t]) for g, t in love_off]
per_on, per_off = [sum(x[t:t + 2] == "愛你" for g, t in occ for x in [src[g]]) / len(src)
                   for src, occ in ((ON, love_on), (OFF, love_off))]
said(f"written with the pointer {per_on:.3f} [")
said(f"written without {per_off:.3f} [")
said(f"seen in the new poems {per_off / per_on:.3f} [")
said("share of all 愛: " + ", ".join(f"{nm} {100 * k_on.count(k) / len(k_on):.1f}%"
                                    for k, nm in enumerate(("first", "no 愛你", "one", "two+"))))
seen = {k: mean([OFF[g][t + 1] == "你" for (g, t), c in zip(love_off, k_off) if c == k]) for k in range(4)}
for k in range(4):
    check(f"你 after 愛 without the pointer, class {k}: {pc(seen[k])}", re.search(
        r"n +%d / +%d +floor .*written %s \[" % (k_on.count(k), k_off.count(k), re.escape(pc(seen[k]))), out) is not None)

print("3. every 愛 疼 月 again, through stock forward")
m = load(threads=1)
ID = m.id
T = 0.85


def softened(p):
    """Rows of probabilities -> her odds: never ＊, then the power 1 / temperature."""
    q = p.clone()
    q[:, 1] = 0
    q = q ** (1 / T)
    return q / q.sum(-1, keepdim=True)


def look(pages):
    """Stock probabilities, the copied part added up per character, the same step without copies, the budget."""
    x = torch.tensor([m.encode(p)[:80] for p in pages])
    c = {}
    p = m.forward(x, c).exp()
    hot = torch.nn.functional.one_hot(x, 384).double()
    copied = c["copy"] @ hot
    rest = p - copied
    return p, copied, rest / rest.sum(-1, keepdim=True), c["copy"].sum(-1)


got = {"愛": [], "疼": [], "月": []}


def rows(src, chars):
    """Per occurrence: P, copied part, floor, budget, her odds with and without the pointer, w, poem, place, character."""
    for a in range(0, len(src), 100):
        pages = src[a:a + 100]
        where = [(i, t, x[t]) for i, x in enumerate(pages) for t in range(1, 80) if x[t] in chars]
        p, copied, floor, bud = look(pages)
        i, t = (torch.tensor([w[k] for w in where]) for k in (0, 1))
        y = torch.tensor([ID["。" if w[2] == "月" else "你"] for w in where])
        n = torch.arange(len(where))
        hot, cold = softened(p[i, t]), softened(floor[i, t])
        w_ = softened(floor[i, t - 1])[:, ID["愛"]] / softened(p[i, t - 1])[:, ID["愛"]]
        cols = zip(p[i, t, y].tolist(), copied[i, t, y].tolist(), floor[i, t, y].tolist(), bud[i, t].tolist(),
                   hot[n, y].tolist(), cold[n, y].tolist(), w_.tolist(), floor[i, t, ID["我"]].tolist(), floor[i, t].argmax(-1).tolist())
        for (i_, t_, ch), z in zip(where, cols):
            yield ch, [*z[:7], a + i_, t_, *z[7:]]


for ch, r in rows(ON, got):
    got[ch].append(r)
for X, y in (("愛", "你"), ("疼", "你"), ("月", "。")):
    r = got[X]
    P, C, F, B = (mean([q[j] for q in r]) for j in range(4))
    line = next(z for z in out.split("\n") if z.startswith(f"  {X}→{y} ") and f"{len(r):6d}  P" in z)
    want = [f"P {pc(P)} [", f"V {pc(P - C)} [", f"C {pc(C)} [", f"copy share {pc(C / P)} [", f"B {pc(B)} [", f"floor {pc(F)} [",
            f"effect {100 * (P - F):+.1f} ["]
    check(f"{X}→{y}, n {len(r)}: " + " ".join(w[:-2] for w in want), all(w in line for w in want))

R = got["愛"]
share = [q[1] / q[0] for q in R]
said(f"copy share below 1/2 at {pc(mean([s < 0.5 for s in share]))} [")
Fs = sorted(q[2] for q in R)
p10, med = (Fs[math.ceil(z * len(Fs)) - 1] for z in (0.1, 0.5))
check(f"H2a: 10th percentile {pc(p10)}, median {pc(med)}, ratio {p10 / med:.3f}",
      re.search(rf"10th percentile {re.escape(pc(p10))} \[.*median {re.escape(pc(med))} \[.*ratio {p10 / med:.3f} \[", out) is not None)
F_all = mean(Fs)
by = {k: [q for q, c in zip(R, k_on) if c == k] for k in range(4)}
for k, nm in enumerate(("first", "no 愛你", "one", "two+")):
    r = by[k]
    P, C, F, B = (mean([q[j] for q in r]) for j in range(4))
    line = next(z for z in out.split("\n") if z.startswith(f"  {nm} ") and f"{len(r):6d}  P" in z)
    want = [f"P {pc(P)} [", f"V {pc(P - C)} [", f"C {pc(C)} [", f"copy share {pc(C / P)} [", f"B {pc(B)} [", f"floor {pc(F)} [",
            f"effect {100 * (P - F):+.1f} ["]
    check(f"{nm}, n {len(r)}: " + " ".join(w[:-2] for w in want), all(w in line for w in want))
    check(f"   floor minus all {100 * (F - F_all):+.1f}; her odds: floor {pc(mean([q[5] for q in r]))}",
          f"{pc(F)} [" in out and f"floor {pc(mean([q[5] for q in r]))} [" in out)
C0, C3 = (mean([q[1] for q in by[k]]) for k in (0, 3))
said(f"times {C3 / C0:.1f} [")
pred = sum(q[6] * q[5] for q in R) / len(ON)
said(f"predicted without, from pages written with it: {pred:.3f} [")
said(f"ratio predicted {pred / per_on:.3f} [")
two = by[3]
said(f"copies outweigh the vocabulary at {pc(mean([q[1] > q[0] - q[1] for q in two]))} of two+")

print("4. planted refrain, the same pages, edited as strings")
cand = [q for q, c in zip(R, k_on) if c == 0 and q[8] >= 10]
o = torch.randperm(len(cand), generator=torch.Generator().manual_seed(20261224 + 3))[:2000].tolist()
pages = [(ON[cand[i][7]], cand[i][8]) for i in o]
block = out[out.index("S6. PLANTED"):out.index("S7. REFRAIN")]
for lab in (None, "愛你。愛你。", "愛我。愛我。", "唱你。唱你。"):
    tot = [0.0] * 4
    for a in range(0, len(pages), 100):
        part = pages[a:a + 100]
        p, copied, floor, bud = look([x if lab is None else x[:t - 6] + lab + x[t:] for x, t in part])
        for i, (_, t) in enumerate(part):
            for j, z in enumerate((p[i, t, 4], copied[i, t, 4], floor[i, t, 4], bud[i, t])):
                tot[j] += float(z) / len(pages)
    P, C, F, B = tot
    want = f"P {pc(P)} [", f"V {pc(P - C)} [", f"C {pc(C)} [", f"floor {pc(F)} [", f"B {pc(B)} ["
    check(f"{lab or 'as written'}: " + " ".join(w[:-2] for w in want),
          any(z.strip().startswith(lab or "as written") and all(w in z for w in want) for z in block.split("\n")))

print("5. the follow-up: its poems, floor by subject")
NEW = poems("new")
late = out[out.index("EXPLORATORY"):]
who = {"nobody": [], "我": [], "你": [], "someone else": []}
top = []
for _, r in rows(NEW, "愛"):
    clause = re.split("[~。，？！\n ]", NEW[r[7]][:r[8]])[-1]
    last = [c for c in clause if c in "妳我你她他吾汝君誰人"][-1:]
    who["nobody" if not last else last[0] if last[0] in "我你" else "someone else"].append(r)
    top.append(r[10] == ID["你"])
n = len(top)
check(f"你 is the first choice at {pc(mean(top))}", f"first choice at {pc(mean(top))} [" in late)
for nm, rs in who.items():
    want = f"{100 * len(rs) / n:5.1f}% of 愛   floor 你 {pc(mean([r[2] for r in rs]))} [", f"floor 我 {pc(mean([r[9] for r in rs]))} ["
    check(f"subject {nm}: {want[0][:-2].strip()}, {want[1][:-2]}", any(all(w in z for w in want) for z in late.split("\n")))

print("----")
print("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off")
sys.exit(bool(fails))
