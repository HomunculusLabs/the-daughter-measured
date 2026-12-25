"""The pointer dial (D38): write poems with the copied part scaled by alpha.

Stock: next-character probability = p + copied, one softmax over the vocabulary and the characters on the page.
Dial:  (p + alpha * copied) / (1 - s + alpha * s), with s = the pointer's share of the stock softmax.
Same thing: add ln(alpha) to the pointer's scores before the softmax (stock_poem below does it that way).
alpha = 1 is the stock model, alpha = 0 is D06's cut.
"""
import math
import os
import sys

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402,F401

import torch  # noqa: E402

torch.set_grad_enabled(False)
CHARS, TEMP = 80, 0.85


def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def noise(seeds, vocab):
    """The random numbers generate() uses. torch.multinomial with one draw is argmax(p / e), e ~ Exp(1), and takes
    one e per character per step whatever p is, so every dial setting of a seed can share them."""
    e = torch.empty(len(seeds), CHARS, vocab, dtype=torch.float64)
    for row, s in zip(e, seeds):
        g = torch.Generator().manual_seed(s)
        for t in range(CHARS):
            row[t].exponential_(1, generator=g)
    return e


def write_batch(m, seeds, dials, temp=TEMP, raw_scores=False):
    """{dial: [(text, mean entropy in bits, mean copied share)]}, one poem per seed and dial.

    raw_scores=True multiplies the pointer's scores by the dial instead (the other reading of "scale the logits")."""
    W, width, half, V = m.W, m.c["width"], m.c["width"] // 2, m.c["vocab"]
    S, A = len(seeds), len(dials)
    B, root = S * A, math.sqrt(width)
    e = noise(seeds, V)
    a_ = torch.tensor(dials, dtype=torch.float64).repeat_interleave(S)[:, None]
    ids = torch.zeros(B, CHARS + 1, dtype=torch.long)
    ids[:, 0] = m.id["~"]
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads + ["pointer"]}
    val = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=torch.float64) for n in K}
    own, used = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)

    def scores(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = x @ W[name + ".q"].T
        return torch.bmm(K[name][:, :t + 1], q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(CHARS):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = norm(x), 0
            for i in range(m.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                att = scores(h, n, i, t).softmax(-1)
                val[n][:, t] = h @ W[n + ".v"].T
                add = add + torch.bmm(att[:, None, :], val[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = norm(x)
        logits, ptr = x @ m.unembed.T + W["bias"][t], scores(x, "pointer", m.c["heads"], t)
        both = torch.cat([logits, ptr * a_ if raw_scores else ptr], -1).softmax(-1)
        copy = both[:, V:] if raw_scores else both[:, V:] * a_
        total = both[:, :V].sum(-1, keepdim=True) + copy.sum(-1, keepdim=True)
        p = both[:, :V].scatter_add(1, ids[:, :t + 1], copy) / total
        own += torch.special.entr(p).sum(-1) / math.log(2)
        used += copy.sum(-1) / total[:, 0]
        lp = p.log()
        lp[:, 1] = -torch.inf  # generate() never writes the unknown character
        q = (lp / temp).softmax(-1)
        ids[:, t + 1] = (q.view(A, S, V) / e[:, t]).argmax(-1).view(-1)
    out = [(m.decode(r), float(h) / CHARS, float(c) / CHARS) for r, h, c in zip(ids.tolist(), own, used)]
    return {d: out[i * S:(i + 1) * S] for i, d in enumerate(dials)}


def write(m, seeds, dials, size=50, tick=None, **kw):
    seeds, out = list(seeds), {d: [] for d in dials}
    for i in range(0, len(seeds), size):
        for d, rows in write_batch(m, seeds[i:i + size], dials, **kw).items():
            out[d] += rows
        if tick:
            tick(i + size, len(seeds))
    return out


def stock_poem(m, dial, seed, n=CHARS, temperature=TEMP):
    """Stock generate() with ln(dial) added to the pointer's scores. Shares no model code with write_batch."""
    stock = m._scores
    shift = math.log(dial) if dial else -math.inf

    def patched(x, name, index):
        s = stock(x, name, index)
        if name != "pointer":
            return s
        return s + shift if dial else torch.full_like(s, -torch.inf)

    m._scores = patched
    try:
        return poem(m, seed, n=n, temperature=temperature)
    finally:
        del m._scores


if __name__ == "__main__":  # timing probe: the two known ends only, no text and no measure is printed
    import time
    model = load(threads=1)
    for size in (20, 50, 100):
        t0 = time.time()
        got = write_batch(model, range(990001, 990001 + size), [0.0, 1.0])
        print(f"batch of {size} seeds x 2 ends: {1000 * (time.time() - t0) / (2 * size):.1f} ms per poem")
    t0 = time.time()
    same = {d: sum(stock_poem(model, d, s) == got[d][i][0] for i, s in enumerate(range(990001, 990013))) for d in (0.0, 1.0)}
    print(f"identical to stock generate(): {same} of 12 each; stock takes {(time.time() - t0) / 24:.2f} s per poem")
    t0 = time.time()
    noise(range(990001, 990101), 384)
    print(f"noise: {10 * (time.time() - t0):.2f} ms per seed")
