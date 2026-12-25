"""D32 — separate recount of the headline numbers (run 20261224-wave4-D32).

Shares nothing with analyze.py but the saved poems. Counts are taken on plain strings. Odds go through stock
Daughter.forward() on copies of the weights with output columns set to zero. Each number is compared with the
one printed in output.txt.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py | tee crosscheck.txt
"""
import gzip
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402
from daughter import Daughter  # noqa: E402

torch.set_grad_enabled(False)
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
stock = load(threads=1)
bad = 0


def poems(name):
    with gzip.open(os.path.join(RUN, f"poems-{name}.txt.gz"), "rt", encoding="utf8") as f:
        return [line[:-1].replace("⏎", "\n") for line in f]


def without(*js):
    w = {k: v.clone() for k, v in stock.W.items()}
    for j in js:
        w["layers.1.second"][:, j] = 0.0
    return Daughter(w, {"config": stock.c, "vocab": stock.vocab})


def check(what, mine, pattern):
    """mine = the recount, already formatted; pattern = regex with one group, searched in output.txt."""
    global bad
    hit = re.search(pattern, out)
    ok = bool(hit) and hit.group(1) == mine
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {what}: recount {mine}, output.txt {hit.group(1) if hit else 'not found'}")


# ---------- counts on plain strings ----------
text = {n: poems(n) for n in ("intact", "n51", "n117", "both", "control")}
share = {}
for n, ps in text.items():
    assert len(ps) == 16000 and all(len(p) == 81 and p[0] == "~" for p in ps)
    ting = sum(p[:-1].count("聽") for p in ps)
    jian = sum(p.count("聽見") for p in ps)
    share[n] = jian / ting
    label = "intact" if n == "intact" else "-" + n
    check(f"{n}: steps on 聽", str(ting), rf"(?m)^{label} +(\d+) +\d+ +0\.\d+ \[")
    check(f"{n}: 聽見 written", str(jian), rf"(?m)^{label} +\d+ +(\d+) +0\.\d+ \[")
    check(f"{n}: share", f"{share[n]:.4f}", rf"(?m)^{label} +\d+ +\d+ +(0\.\d+) \[")
    if n != "intact":
        check(f"{n}: drop", f"{share['intact'] - share[n]:+.4f}",
              rf"(?m)^{label} +\d+ +\d+ +0\.\d+ \[[^\]]*\] +([+-]0\.\d+) \[")
        same = sum(a == b for a, b in zip(ps, text["intact"]))
        check(f"{n}: poems identical to the intact ones", f"{same / 160:.1f}", rf"(?m)^{label} +poems identical[^%]*?([\d.]+)%")
d = {n: share["intact"] - share[n] for n in ("n51", "n117", "both")}
excess = (d["both"] - d["n51"] - d["n117"]) / (d["n51"] + d["n117"])
check("free writing, excess as part of the sum", f"{100 * excess:+.1f}", r"free writing: n51.*?as part of the sum ([+-][\d.]+)%")


# ---------- the follow-up's fresh poems, plain strings ----------
fresh = {}
for n, label in (("intact", "intact"), ("both", "-both"), ("n64", "-n64"), ("three", "-all three")):
    with gzip.open(os.path.join(RUN, f"fresh-{n}.txt.gz"), "rt", encoding="utf8") as f:
        ps = [line[:-1].replace("⏎", "\n") for line in f]
    assert len(ps) == 4800 and all(len(p) == 81 for p in ps)
    ting, jian = sum(p[:-1].count("聽") for p in ps), sum(p.count("聽見") for p in ps)
    fresh[n] = jian / ting
    tail = out[out.index("E2 — the third neuron"):]
    hit = re.search(rf"(?m)^{label} +(\d+) +(0\.\d+) \[[^\]]*\](?: +([+-]0\.\d+))?", tail)
    mine = (str(ting), f"{fresh[n]:.4f}", None if n == "intact" else f"{fresh['intact'] - fresh[n]:+.4f}")
    ok = bool(hit) and hit.groups() == mine
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} fresh seeds, {n}: recount {mine}, output.txt {hit.groups() if hit else 'not found'}")


# ---------- her odds through stock forward ----------
def odds_of_jian(model, ps):
    """Mean odds of 見 (temperature 0.85, ＊ blocked) over all steps on 聽, over the first of each poem, over the rest."""
    s_, n_ = [0.0, 0.0], [0, 0]
    ps = [p for p in ps if "聽" in p[:-1]]
    for a in range(0, len(ps), 50):
        lines = [p[:-1] for p in ps[a:a + 50]]
        lp = model.forward(torch.tensor([model.encode(p) for p in lines])) / 0.85
        lp[..., 1] = -torch.inf
        lp = lp.log_softmax(-1)[..., stock.id["見"]].exp()
        for i, p in enumerate(lines):
            at = [t for t, ch in enumerate(p) if ch == "聽"]
            for k, t in enumerate(at):
                s_[k > 0] += float(lp[i, t])
                n_[k > 0] += 1
    return sum(s_) / sum(n_), s_[0] / n_[0], s_[1] / n_[1]


few = [p for p in text["intact"] if "聽" in p[:-1]][:400]
base = odds_of_jian(stock, few)[0]
check("400 poems, intact odds of 見", f"{base:.4f}", r"intact odds of 見 (0\.\d+)")
for j in (117, 51, 64, 106, 81):
    check(f"400 poems, n{j} silenced", f"{base - odds_of_jian(without(j), few)[0]:+.4f}", rf"   L1 n{j}: ([+-]0\.\d+), rank")
pair = without(51, 117)
check("400 poems, pair silenced", f"{base - odds_of_jian(pair, few)[0]:+.4f}", r"the pair: drop ([+-]0\.\d+) from")

R = {"A": odds_of_jian(stock, text["intact"]), "B": odds_of_jian(pair, text["intact"]),
     "C": odds_of_jian(stock, text["both"]), "D": odds_of_jian(pair, text["both"])}
num = r"(0\.\d+)"
skip = r"0\.\d+ \[[^\]]*\]"
check("written and read with the pair", f"{R['A'][0]:.4f}", rf"written with the pair +{num}")
check("written with, read without", f"{R['B'][0]:.4f}", rf"written with the pair +{skip} +{num}")
check("written without, read with", f"{R['C'][0]:.4f}", rf"written without it +{num}")
check("written and read without", f"{R['D'][0]:.4f}", rf"written without it +{skip} +{num}")
check("the pair's drop on fixed text", f"{R['A'][0] - R['B'][0]:+.5f}", r"both routes ([+-]0\.\d+)")
for g, name in ((1, "first 聽"), (2, "later 聽")):
    a, b, c, d_ = (R[k][g] for k in "ABCD")
    direct = ((a - b) + (c - d_)) / 2
    check(f"{name}: this step", f"{direct:+.4f}", rf"(?s){name}: written/read.*?this step ([+-]0\.\d+)")
    check(f"{name}: the page", f"{a - d_ - direct:+.4f}", rf"(?s){name}: written/read.*?the page ([+-]0\.\d+)")
print("CROSSCHECK:", "all agree" if not bad else f"{bad} MISMATCHES")
sys.exit(bool(bad))
