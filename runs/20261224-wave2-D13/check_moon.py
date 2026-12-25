"""D13 local check 3 (exploratory, not preregistered): two numbers from posts by @Sauers_ against our copy.
 1. The steering chart: "Steering against neuron L2N125 makes 'moon' more likely after 'I am'"
    (P of 月 after 我是: steered 18%, unsteered 1%; anywhere in a poem: steered 7%, unsteered 1%).
 2. The neuron atlas: the character on each of the 256 tiles against D02's census of the same neurons.
CPU, one thread, weights only read."""
import csv
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tools.common import WDIR, load  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

m = load(threads=1)


class Steered(Daughter):
    """Daughter.forward with one change: `alpha` is subtracted from one neuron of the last layer."""
    neuron, alpha = 125, 0.0

    def forward(self, ids, cache=None):
        W, c = self.W, self.c
        T = ids.shape[1]
        x = self.embed[ids]
        for l in range(c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(c["heads"]):
                n = f"layers.{l}.heads.{i}"
                add = add + self._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            if l == 1:
                act = act.clone()
                act[..., self.neuron] -= self.alpha
            x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ self.unembed.T + W["bias"][:T]
        both = torch.cat([logits, self._scores(x, "pointer", c["heads"])], -1).softmax(-1)
        p, copy = both[..., : c["vocab"]], both[..., c["vocab"]:]
        return (p + torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)).log()


s = Steered.load(WDIR)
MOON = m.id["月"]


def p_moon(model, text):
    with torch.no_grad():
        return model.forward(torch.tensor([model.encode(text)]))[0, -1].exp()[MOON].item()


print("\nN. Steering chart, local check (their L2N125 = our layer 1, neuron 125)")
same = max((m.forward(torch.tensor([m.encode(t)])) - s.forward(torch.tensor([s.encode(t)]))).abs().max().item() for t in ("我是", "~我是"))
print("   steered copy equals the port at strength 0: largest log-probability gap %.1e" % same)
for t in ("我是", "~我是"):
    print("   P(月) after %r, unsteered: %.2f%%" % (t, 100 * p_moon(m, t)))
for t in ("我是", "~我是"):
    row = []
    for a in (1, 2, 3, 4, 6, 8):
        s.alpha = float(a)
        row.append("%d: %.1f%%" % (a, 100 * p_moon(s, t)))
    print("   P(月) after %r by strength subtracted from the neuron: %s" % (t, ", ".join(row)))
# rank among all 128 last-layer neurons at the strength where n125 first reaches their 18%
s.alpha = 0.0
while p_moon(s, "~我是") < 0.18 and s.alpha < 20:
    s.alpha += 0.1
print("   strength at which P(月) after '~我是' reaches 18%%: %.1f" % s.alpha)
alpha, res = s.alpha, []
for n in range(128):
    s.neuron = n
    res.append((p_moon(s, "~我是"), n))
res.sort(reverse=True)
print("   same strength on every last-layer neuron, top 5 (P, neuron): %s" % [("%.1f%%" % (100 * p), n) for p, n in res[:5]])
print("   rank of neuron 125: %d of 128" % (1 + [n for _, n in res].index(125)))
s.neuron, s.alpha = 125, alpha
base = "".join(m.generate("~", 80, temperature=0.85, seed=i)[1:] for i in range(1, 21))
ster = "".join(s.generate("~", 80, temperature=0.85, seed=i)[1:] for i in range(1, 21))
print("   share of 月 among %d written characters (20 poems): unsteered %.1f%%, steered at that strength %.1f%%" % (
    len(base), 100 * base.count("月") / len(base), 100 * ster.count("月") / len(ster)))

print("\nO. Neuron atlas (screenshot, machine-read) against D02's census.tsv, 240-poem corpus")
a = open(os.path.join(RUN, "raw/atlas-transcript.txt"), encoding="utf-8").read()
cen = {}
with open(os.path.join(LANE, "runs/20261224-wave1-D02/census.tsv"), encoding="utf-8") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        cen[(r["corpus"], int(r["layer"]), int(r["neuron"]))] = r["pref_char"].replace("⏎", "↵")
tot = shifted = 0
for L in (1, 2):
    sec = a[a.index("### Layer %d" % L):]
    cells = [c[:-1] for r in re.findall(r"Row \d: (.+)", sec)[:8] for c in r.split()]
    ours = [cen[("replication", L - 1, i)] for i in range(128)]
    hit = sum(x == y for x, y in zip(cells, ours))
    off = sum(x == y for x, y in zip(cells, ours[1:] + ours[:1]))
    tot, shifted = tot + hit, shifted + off
    print("   their layer %d = our layer %d: same strongest character for %d of %d neurons (index shifted by one: %d)" % (L, L - 1, hit, len(cells), off))
print("   both layers: %d of 256 (shifted by one: %d)" % (tot, shifted))
print("   atlas legend:", re.search(r"49 \+ 62 \+ 46 \+ 3 \+ 96 = 256", a).group(0), "(meaning, grammar, phrase, single character, several unrelated triggers)")
print("   the atlas's three 'single character' tiles in D02's census (class, share of firings, recall):")
with open(os.path.join(LANE, "runs/20261224-wave1-D02/census.tsv"), encoding="utf-8") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        if r["corpus"] == "replication" and (int(r["layer"]), int(r["neuron"])) in {(0, 67), (1, 57), (1, 77)}:
            print("     layer %s n%s: strongest %s, class %s, most frequent %s with share %s, recall %s" % (
                r["layer"], r["neuron"], r["pref_char"], r["class"], r["top_char"], r["share"], r["recall"]))
        if r["corpus"] == "replication" and (int(r["layer"]), int(r["neuron"])) == (1, 125):
            print("   neuron 125 left alone, 240 poems: mean activation %s, largest %s, strongest on %s" % (r["mean"], r["max"], r["pref_char"]))
