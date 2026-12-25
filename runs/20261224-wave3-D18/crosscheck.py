"""D18 cross-check: the main numbers again through stock Daughter.forward, sharing no code with analyze.py.

Silencing and ablations are done by editing an in-memory copy of the weights and building a second Daughter
from it (the file on disk is only read). Pushing and clamping need a changed forward, so those use a small
subclass in the style of D13's check_moon.py. Poems are rewritten with common.poem."""
import math
import os
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
import torch  # noqa: E402
from tools.common import WDIR, load, poem  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

m = load(threads=1)
CONFIG = {"config": m.c, "vocab": m.vocab}
MOON = m.vocab.index("月")


def edited(**changes):
    """A second Daughter whose named weights are replaced; m itself stays as loaded."""
    w = {k: v.clone() for k, v in m.W.items()}
    for name, fn in changes.items():
        fn(w[name.replace("__", ".")])
    return Daughter(w, CONFIG)


def mute(n):
    return edited(layers__1__second=lambda t: t[:, n].zero_())


class Dosed(Daughter):
    """Stock forward with neuron 125 of layer 1 clamped, or with a constant subtracted."""
    clamp, push = None, 0.0

    def forward(self, ids, cache=None):
        W, c, T = self.W, self.c, ids.shape[1]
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
                act[..., 125] = self.clamp if self.clamp is not None else act[..., 125] - self.push
            x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ self.unembed.T + W["bias"][:T], self._scores(x, "pointer", c["heads"])], -1).softmax(-1)
        p, copy = both[..., : c["vocab"]], both[..., c["vocab"]:]
        return (p + torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)).log()


@torch.no_grad()
def moon(model, ids, n=250):
    return torch.cat([model.forward(ids[k:k + n])[..., MOON].exp() for k in range(0, len(ids), n)])


main = torch.tensor([m.encode(poem(m, s)) for s in range(180001, 181001)])[:, :-1]
second = torch.tensor([m.encode(poem(m, s)) for s in range(101, 341)])[:, :-1]
off = mute(125)
print("silencing n125 by zeroing its output column, stock forward")
for name, ids in (("1,000 poems", main), ("240 poems", second)):
    p, q = moon(m, ids), moon(off, ids)
    print(f"   {name}: chance of 月 {100 * float(p.mean()):.4f}% -> {100 * float(q.mean()):.4f}%, change {100 * (float(q.mean() / p.mean()) - 1):+.2f}%; "
          f"{int(((q - p).abs() >= 0.01).sum())} positions move by a point or more")

base = moon(m, second)
net = torch.tensor([float((moon(mute(n), second) - base).mean() / base.mean()) for n in range(128)])
order = torch.argsort(net, descending=True).tolist()
print("240 poems, every layer-1 neuron silenced in turn, rise in the chance of 月: "
      + ", ".join(f"n{n} {100 * float(net[n]):+.2f}%" for n in order[:5]) + f"; n125 is {1 + order.index(125)} of 128 ({100 * float(net[125]):+.2f}%)")

act = {}
with torch.no_grad():
    m.forward(main[:500], act)
    a = act["layers.1.mlp"][..., 125]
    m.forward(main[500:], act)
    a = torch.cat([a, act["layers.1.mlp"][..., 125]])
top = float(a.max())
print(f"n125 from forward's own cache: on at {100 * float((a > 0).double().mean()):.1f}%, 99% point {float(a.reshape(-1).quantile(0.99)):.4f}, largest {top:.4f}")
d = Dosed(dict(m.W), CONFIG)
prompt = torch.tensor([m.encode("~我是")])
for label, kw in (("silent", dict(clamp=0.0)), ("held at the largest natural value", dict(clamp=top)),
                  ("pushed down by the largest natural value", dict(push=top)), ("pushed down by 12.3", dict(push=12.3))):
    d.clamp, d.push = kw.get("clamp"), kw.get("push", 0.0)
    print(f"   {label}: after ~我是 {100 * float(moon(d, prompt)[0, -1]):.2f}%, over the 1,000 poems {100 * float(moon(d, main).mean()):.3f}%")

print("table against learned vectors, one passage at a time, no padding")
rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(RUN, "blog_texts.tsv"), encoding="utf-8") if not ln.startswith("#")]
zero = lambda t: t.zero_()  # noqa: E731
models = {"intact": m, "table in": edited(input__meaning=zero), "table out": edited(output__meaning=zero), "table both": edited(descriptors=zero),
          "learned in": edited(input__word=zero), "learned out": edited(output__word=zero), "learned both": edited(input__word=zero, output__word=zero)}


@torch.no_grad()
def loss(model, texts):
    s = c = 0
    for t in texts:
        ids = m.encode(t)
        lp = model.forward(torch.tensor([ids[:-1]]))[0]
        for k, nxt in enumerate(ids[1:]):
            if nxt != 1:
                s, c = s - float(lp[k, nxt]), c + 1
    return s / c


for name, texts in (("ALL", ["~" + r[4].replace("⏎", "\n") for r in rows if r[1] != "code"]),
                    ("VERSE", ["~" + r[4].replace("⏎", "\n") for r in rows if r[1] == "verse"]),
                    ("own 40 poems", [poem(m, s) for s in range(1, 41)])):
    b0 = loss(m, texts)
    print(f"   {name}: intact {b0:.3f}; " + ", ".join(f"{k} {loss(v, texts) - b0:+.3f}" for k, v in models.items() if k != "intact"))
print(f"   (guessing evenly over the vocabulary would cost {math.log(384):.3f})")
