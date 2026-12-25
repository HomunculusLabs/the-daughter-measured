"""Check brief D06 against output.txt, then re-derive the primary table by a separate route.

1. Every number in the brief's body must appear verbatim, as a whole token, in output.txt.
2. The two head cuts are rebuilt as stock Daughters on weight COPIES (output matrix zeroed) and the
   pointer cut as stock forward minus its copy part. None of analyze.py's model code is used.
"""
import math
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, os.path.join(LANE, "tools"))
import common  # noqa: E402
import torch  # noqa: E402

BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/"
                           "Daughter EIM1/Briefs/D06 - attention and copy ablations.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
body = body.replace("20261224-wave1-D06", "")  # run id: the only exemption

# ---------- 1. verbatim numbers ----------
NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
tokens = re.findall(rf"(?<![A-Za-z0-9.])(?:\d+(?:\.\.|-)\d+|{NUM})(?![A-Za-z0-9])", body)
missing = []
for t in sorted(set(tokens)):
    if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out):
        missing.append(t)
print(f"{len(tokens)} numbers in the brief, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")

# ---------- 2. independent re-derivation ----------
torch.set_grad_enabled(False)


def stock():
    m = common.load()
    torch.set_num_threads(1)
    return m


def without_head(i):
    m = stock()
    W = {k: v.clone() for k, v in m.W.items()}
    W[f"layers.1.heads.{i}.o"].zero_()
    return common.Daughter(W, {"config": m.c, "vocab": m.vocab})


class NoPointer(common.Daughter):
    def forward(self, ids, cache=None):
        cache = {}
        p = super().forward(ids, cache).exp()
        for b in range(ids.shape[0]):
            for j in range(ids.shape[1]):
                p[b, :, ids[b, j]] -= cache["copy"][b, :, j]
        p = p.clamp_min(0)
        return (p / p.sum(-1, keepdim=True)).log()


def without_pointer():
    m = stock()
    return NoPointer({k: v.clone() for k, v in m.W.items()}, {"config": m.c, "vocab": m.vocab})


primary = out.split("PRIMARY RESULT", 1)[1].split("REPLICATION", 1)[0]
ok = not missing
base = {}
for name, make in (("baseline", stock), ("-L1H0", lambda: without_head(0)),
                   ("-pointer", without_pointer), ("-L1H1", lambda: without_head(1))):
    m = make()
    tot = {"distinct": 0.0, "entropy": 0.0, "stanzas": 0.0, "愛你": 0.0}
    for seed in range(1, 21):
        text = m.generate("~", 80, temperature=0.85, seed=seed)
        p = m.forward(torch.tensor([m.encode(text)[:80]]))[0].exp()
        h = -(p * torch.where(p > 0, p, torch.ones_like(p)).log()).sum(-1) / math.log(2)
        tot["distinct"] += len({text[i:i + 2] for i in range(80)}) / 80 / 20
        tot["entropy"] += float(h.mean()) / 20
        tot["stanzas"] += text[1:].count("~") / 20
        tot["愛你"] += text.count("愛你") / 20
    if name == "baseline":
        base = tot
        continue
    block = primary.split(f"\n{name} vs baseline", 1)[1]
    for metric, value in tot.items():
        row = re.search(rf"^  {metric}\s+([\d.]+)\s+([\d.]+)\s+([-+][\d.]+)", block, re.M).groups()
        mine = (f"{base[metric]:.3f}", f"{value:.3f}", f"{value - base[metric]:+.3f}")
        ok &= row == mine
        print(f"  {name:9s} {metric:9s} output.txt {row}  re-derived {mine}  {'OK' if row == mine else 'MISMATCH'}")
print("VERIFY:", "PASS" if ok else "FAIL")
