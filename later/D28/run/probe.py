# D28 feasibility probe: intact model only, output thrown away. No ablation is run here.
import sys, time, os
sys.dont_write_bytecode = True
LANE = "lab-profile/cron/daughter-lane"
sys.path.insert(0, LANE)
from tools.common import load, poem
import torch
torch.set_grad_enabled(False)
m = load(threads=1)
W, V = m.W, m.vocab
print(torch.__version__, torch.get_num_threads())
for k in ("descriptors", "input.word", "input.meaning", "output.word", "output.meaning", "bias"):
    print(k, tuple(W[k].shape), W[k].dtype)
t = time.time(); [poem(m, s) for s in (9001, 9002, 9003, 9004)]; print("stock s/poem", (time.time() - t) / 4)
F64 = torch.float64
HALF, ROOT = 64, 128 ** 0.5
def norm(x): return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
def write(m, seeds, n=80, temp=0.85):
    W = m.W; B = len(seeds); gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, n + 1, dtype=torch.long)
    heads = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
    K = {k: torch.zeros(B, n, 128, dtype=F64) for k in heads + ["pointer"]}
    U = {k: torch.zeros(B, n, 128, dtype=F64) for k in heads}
    prev = {k: torch.zeros(B, HALF, dtype=F64) for k in K}
    H = torch.zeros(B, n, dtype=F64); C = torch.zeros(B, n, dtype=F64)
    WT = {k: v.T.contiguous() for k, v in W.items() if v.dim() == 2}
    def score(h, name, i, t):
        k = h @ WT[name + ".k"]
        K[name][:, t, :HALF], K[name][:, t, HALF:] = prev[name], k[:, HALF:]
        prev[name] = k[:, :HALF]
        q = h @ WT[name + ".q"]
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W[f"position.{i}"][t, :t + 1]
    for t in range(n):
        x = m.embed[ids[:, t]]
        for l in range(2):
            h, add = norm(x), 0
            for i in range(2):
                k = f"layers.{l}.heads.{i}"
                a = score(h, k, i, t).softmax(-1)
                U[k][:, t] = h @ WT[k + ".v"]
                add = add + (a[:, None] @ U[k][:, :t + 1])[:, 0] @ WT[k + ".o"]
            x = x + add
            x = x + (norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
        x = norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        both = torch.cat([logits, score(x, "pointer", 2, t)], -1).softmax(-1)
        p = both[:, :384].scatter_add(1, ids[:, :t + 1], both[:, 384:])
        C[:, t] = both[:, 384:].sum(-1)
        H[:, t] = torch.special.entr(p).sum(-1)
        lp = p.log(); lp[:, 1] = -torch.inf
        q = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
    return ids, H, C
for B in (125, 250, 500):
    t = time.time(); ids, H, C = write(m, list(range(9001, 9001 + B))); dt = time.time() - t
    ok = all(m.decode(ids[k].tolist()) == poem(m, 9001 + k) for k in range(4))
    print(f"batch {B}: {1000 * dt / B:.1f} ms/poem, equal to stock on 4: {ok}")
# table facts (design only): how many characters share their exact tag set with another one?
T = W["descriptors"][:96].T
d = (T[:, None] - T[None]).abs().amax(-1)
tw = (d < 1e-6).sum(1) - 1
print("characters with at least one exact tag twin:", int((tw > 0).sum()), "of 384")
seen = set()
for i in range(384):
    if tw[i] > 0 and i not in seen:
        g = (d[i] < 1e-6).nonzero().flatten().tolist(); seen.update(g)
        print("  ", "".join(V[j].replace("\n", "⏎").replace(" ", "␣") for j in g), end="")
print()
S = W["descriptors"][96:].T
u = lambda x: x / x.norm(dim=1, keepdim=True)
