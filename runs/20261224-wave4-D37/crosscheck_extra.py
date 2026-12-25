"""Cross-check of extra.py (E1 to E5), sharing no code with it: single prompts through stock forward on edited
weights, and plain Python loops over the saved text and the per-place chances that crosscheck.py computed.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck_extra.py <scratch file> | tee -a crosscheck.txt"""
import gzip
import os
import sys
from collections import defaultdict

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
import torch  # noqa: E402
from tools.common import load  # noqa: E402
from daughter import Daughter  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
MOON = m.vocab.index("月")
LAYERS = [f"layers.{l}.heads.{i}.o" for l in (0, 1) for i in (0, 1)] + ["layers.0.second", "layers.1.second"]


def without(*names):
    w = {k: v.clone() for k, v in m.W.items()}
    for n in names:
        w[n].zero_()
    return Daughter(w, {"config": m.c, "vocab": m.vocab})


def alone(d, ch):
    """Chance of 月 after the one-character text ch, the copied part taken out."""
    c = {}
    p = d.forward(torch.tensor([[m.vocab.index(ch)]]), c)[0, 0].exp()
    return float(p[MOON] / (1 - c["copy"].sum()))


bare, tab, own = without(*LAYERS), without(*LAYERS, "input.word"), without(*LAYERS, "input.meaning")
print("\nE2 through stock forward, layers zeroed, chance of 月 (whole vector, table part, learned part): "
      + "; ".join(f"{ch} {100 * alone(bare, ch):.2f}% {100 * alone(tab, ch):.2f}% {100 * alone(own, ch):.2f}%" for ch in "冬歲明日玉年夜是~"))
c = {}
lg = bare.forward(torch.tensor([[m.vocab.index("歲")]]), c)[0, 0].exp()
lg[m.vocab.index("歲")] -= float(c["copy"].sum())
lg = lg.log() - m.W["bias"][0]
print(f"E3, push toward 月 after 歲 with no layers, against the average character: {float(lg[MOON] - lg.mean()):+.2f} nats")

with gzip.open(os.path.join(RUN, "corpus-intact.txt.gz"), "rt", encoding="utf8") as f:
    T = [ln.rstrip("\n").replace("⏎", "\n") for ln in f]
C = {k: v.tolist() for k, v in torch.load(sys.argv[1]).items()}
n, s = defaultdict(int), {k: defaultdict(float) for k in C}
b4 = defaultdict(lambda: [0, 0.0, 0.0, 0, 0])
for p, t in enumerate(T):
    for i in range(80):
        n[t[i]] += 1
        for k in C:
            s[k][t[i]] += C[k][p][i]
        if t[i] == "歲":
            q = b4[t[i - 1] if t[i - 1] in "歲年" else "else"]
            q[0] += 1
            q[1] += C["intact"][p][i]
            q[2] += C["a0"][p][i]
            q[3] += t[i + 1] == "月"
            q[4] += t[i + 1] == "歲"
tot = sum(s["intact"].values())
often = [ch for ch in n if n[ch] >= 100]
chance = {ch: s["intact"][ch] / n[ch] for ch in often}
for ch in "冬歲明日。":
    print(f"E1, after {ch}: read {n[ch]}, chance {100 * chance[ch]:.1f}%, share {100 * s['intact'][ch] / tot:.1f}%; loss "
          + ", ".join(f"{k} {100 * (1 - s[k][ch] / s['intact'][ch]):+.1f}%" for k in C if k != "intact"))
six = [ch for ch in often if chance[ch] >= 0.05]
print(f"E1, {len(six)} places of 5% or more, {sum(n[ch] for ch in six)} times: loss "
      + ", ".join(f"{k} {100 * (1 - sum(s[k][ch] for ch in six) / sum(s['intact'][ch] for ch in six)):+.1f}%" for k in C if k != "intact"))
above = [ch for ch in often if chance[ch] > tot / 320000]
first = [min(("table", "m0", "m1", "ptr"), key=lambda k: s[k][ch]) for ch in above]
print(f"E1, above her average: {len(above)}, first of the four: " + ", ".join(f"{k} {first.count(k)}" for k in ("table", "m0", "m1", "ptr")))
a = sorted(often, key=lambda ch: chance[ch])
b = sorted(often, key=lambda ch: alone(bare, ch) if ch != "月" else 0.0)
# 月 itself copies 月 in a one-character text, so its layerless chance is taken from the scores directly
lg = bare.forward(torch.tensor([[MOON]]), c)[0, 0].exp()
lg[MOON] -= float(c["copy"].sum())
moon_self = float(lg[MOON] / lg.sum())
b = sorted(often, key=lambda ch: alone(bare, ch) if ch != "月" else moon_self)
rb = {ch: i for i, ch in enumerate(b)}
d2 = sum((i - rb[ch]) ** 2 for i, ch in enumerate(a))
k = len(often)
print(f"E2, rank correlation over {k} characters: {1 - 6 * d2 / (k * (k * k - 1)):+.3f}")
for ch, q in b4.items():
    print(f"E4, 歲 after {ch}: {q[0]} places, chance {100 * q[1] / q[0]:.2f}%, without layer-0 attention {100 * q[2] / q[0]:.2f}%; next 月 {100 * q[3] / q[0]:.1f}%, 歲 {100 * q[4] / q[0]:.1f}%")


# E5 after 歲, from the attention patterns and activations that stock forward reports
def written(d, ids):
    """What the heads and MLPs of d add to the input vectors, rebuilt from forward's own cache."""
    c = {}
    d.forward(ids, c)
    x = d.embed[ids]
    total = torch.zeros_like(x)
    for l in (0, 1):
        h = x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        for i in (0, 1):
            a = f"layers.{l}.heads.{i}"
            total = total + torch.einsum("bts,bsv,ov->bto", c[a], h @ d.W[a + ".v"].T, d.W[a + ".o"])
        x = d.embed[ids] + total
        total = total + c[f"layers.{l}.mlp"] @ d.W[f"layers.{l}.second"].T
        x = d.embed[ids] + total
    return total


table_half = (m.W["input.meaning"] @ m.W["descriptors"]).T
blind = without("input.meaning")
has = [p for p, t in enumerate(T) if "歲" in t[:80]]
sums = [0.0, 0.0, 0.0]
for k in range(0, len(has), 100):
    ids = torch.tensor([m.encode(T[p][:80]) for p in has[k:k + 100]])
    at = ids == m.vocab.index("歲")
    for j, x in enumerate((written(m, ids) + m.embed[ids], written(m, ids) + m.embed[ids] - table_half[ids], written(blind, ids) + m.embed[ids])):
        x = x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        p = torch.cat([x @ m.unembed.T + m.W["bias"][:80], m._scores(x, "pointer", 2)], -1).softmax(-1)
        sums[j] += float((p[..., MOON] + (p[..., 384:] * (ids == MOON)[:, None, :]).sum(-1))[at].sum())
print(f"E5, after 歲 ({n['歲']} places): chance {100 * sums[0] / n['歲']:.2f}%; table half cut on the straight way only, loss {100 * (1 - sums[1] / sums[0]):+.1f}%; "
      f"cut in what the layers read only, loss {100 * (1 - sums[2] / sums[0]):+.1f}%")
