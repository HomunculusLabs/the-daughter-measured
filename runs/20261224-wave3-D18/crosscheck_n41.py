"""D18 cross-check of the post-hoc n41 numbers through stock Daughter.forward and an edited in-memory copy of the
weights. Shares no code with analyze.py. The upward push of 12.3 is emulated by a small subclass."""
import os
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
import torch  # noqa: E402
from tools.common import load, poem  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

m = load(threads=1)
MOON = m.vocab.index("月")
w = {k: v.clone() for k, v in m.W.items()}
w["layers.1.second"][:, 41] = 0
off = Daughter(w, {"config": m.c, "vocab": m.vocab})
second = torch.tensor([m.encode(poem(m, s)) for s in range(101, 341)])[:, :-1]
with torch.no_grad():
    p, q = m.forward(second)[..., MOON].exp(), off.forward(second)[..., MOON].exp()
    one = torch.tensor([m.encode("~我是")])
    cache = {}
    m.forward(one, cache)
    print(f"240 poems, n41 silenced: chance of 月 {100 * (float(q.mean() / p.mean()) - 1):+.2f}%")
    print(f"after ~我是: n41 at {float(cache['layers.1.mlp'][0, -1, 41]):.3f}; 月 {100 * float(m.forward(one)[0, -1, MOON].exp()):.2f}%, "
          f"silenced {100 * float(off.forward(one)[0, -1, MOON].exp()):.2f}%")


class Up(Daughter):
    def forward(self, ids, cache=None):
        W, T = self.W, ids.shape[1]
        x = self.embed[ids]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(2):
                n = f"layers.{l}.heads.{i}"
                add = add + self._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            if l == 1:
                act = act + 12.3 * (torch.arange(128) == 41)
            x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ self.unembed.T + W["bias"][:T], self._scores(x, "pointer", 2)], -1).softmax(-1)
        return (both[..., :384] + torch.zeros_like(both[..., :384]).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), both[..., 384:])).log()


with torch.no_grad():
    print(f"after ~我是, n41 pushed up by 12.3: 月 {100 * float(Up(dict(m.W), {'config': m.c, 'vocab': m.vocab}).forward(one)[0, -1, MOON].exp()):.1f}%")
