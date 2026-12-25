"""D31 kernel: change one neuron's push at chosen moments only, and read what she would write next.

D21 swept every position and masked afterwards. Here only the asked-for moments are computed, poem by
poem, so there is room for more stand-ins. Same quantity as D21's effect(): at position t the neuron's
contribution is replaced at t alone; everything before t stays as it was. analyze.py checks this file
against D21's stored sweeps and against a plain forward.
"""
import os
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402,F401  (also puts daughter.py on sys.path)
from daughter import rms_norm  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_grad_enabled(False)
TEMP, GEN_N, PROMPT, STAR = 0.85, 80, "~", 1

m = load(threads=1)
W, V, U = m.W, m.vocab, m.unembed
VOC, WIDTH, HALF, ROOT = len(V), m.c["width"], m.c["width"] // 2, m.c["width"] ** 0.5
SECOND = [W[f"layers.{l}.second"] for l in (0, 1)]


def write(seeds):
    """Stock poems, as every lane run writes them."""
    ids = torch.tensor([m.encode(poem(m, s, n=GEN_N, temperature=TEMP, prompt=PROMPT)) for s in seeds])
    assert ids.shape == (len(seeds), GEN_N + 1)
    return ids


def full_key(k):
    """daughter.py line 42: the first half of a key comes from the character before."""
    return torch.cat([F.pad(k[:, :-1, :HALF], (0, 0, 1, 0)), k[:, :, HALF:]], -1)


def sample_dist(both, ids_row):
    """Softmaxed [rows, 384 + T] scores -> what she samples from: copies added in, no ＊, temperature 0.85."""
    p = both[:, :VOC].index_add(1, ids_row, both[:, VOC:])
    lp = p.log_().div_(TEMP)
    lp[:, STAR] = -torch.inf
    return lp.softmax(1)


def states(ids_full, chunk=48):
    """Every intermediate state the moments need, for a block of poems (positions 0..79)."""
    out = {}
    for a in range(0, len(ids_full), chunk):
        ids = ids_full[a:a + chunk, :GEN_N]
        T, x, st = ids.shape[1], m.embed[ids], {"ids": ids}
        for l in (0, 1):
            h, add = rms_norm(x), 0
            if l == 1:
                h1 = h
            for i in (0, 1):
                n = f"layers.{l}.heads.{i}"
                add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            st[f"act{l}"] = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            x = x + st[f"act{l}"] @ SECOND[l].T
            st[f"post{l}"] = x
        xf = rms_norm(x)
        for i in (0, 1):
            n = f"layers.1.heads.{i}"
            st[f"key{i}"], st[f"val{i}"] = full_key(h1 @ W[n + ".k"].T), h1 @ W[n + ".v"].T
        st["key2"] = full_key(xf @ W["pointer.k"].T)
        both = torch.cat([xf @ U.T + W["bias"][:T], m._scores(xf, "pointer", 2)], -1).softmax(-1)
        p = both[..., :VOC].scatter_add(2, ids[:, None, :].expand(-1, T, -1), both[..., VOC:])
        st["raw"] = p
        lp = p.log() / TEMP
        lp[..., STAR] = -torch.inf
        st["P"] = lp.softmax(-1)
        for k, v in st.items():
            out.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in out.items()}


NAMES = ["layers.1.heads.0", "layers.1.heads.1", "pointer"]
QT = [W[n + ".q"].T for n in NAMES]
KT2 = [W[n + ".k"][HALF:].T for n in NAMES]           # second half of a key: the character's own state
VT = [W[n + ".v"].T for n in NAMES[:2]]
OT = [W[n + ".o"].T for n in NAMES[:2]]
POS = [W[f"position.{i}"] for i in range(3)]
W1T, W2T = W["layers.1.first"].T, SECOND[1].T
LATER = ~torch.ones(GEN_N, GEN_N, dtype=torch.bool).tril()


def look(h, i, st, p, t):
    """Attention scores of changed states h [rows, 128] at positions t of poem p: natural keys behind it, its own key on itself."""
    q, key = h @ QT[i], st[f"key{i}"][p]
    s = q @ key.T
    own = (q[:, :HALF] * key[t, :HALF]).sum(1) + (q[:, HALF:] * (h @ KT2[i])).sum(1)
    s[torch.arange(len(t)), t] = own
    s = s.div_(ROOT).add_(POS[i][t, :GEN_N])
    return s.masked_fill_(LATER[t], -torch.inf)


def after_layer1(y, st, p, t):
    """Changed final states y [rows, 128] -> her next-character distribution [rows, 384]."""
    x = rms_norm(y)
    both = torch.cat([x @ U.T + W["bias"][t], look(x, 2, st, p, t)], 1).softmax(1)
    return sample_dist(both, st["ids"][p])


def after_layer0(x, st, p, t):
    """Changed states behind layer 0 -> through layer 1 -> her distribution."""
    h, add = rms_norm(x), 0
    for i in (0, 1):
        a, v = look(h, i, st, p, t).softmax(1), st[f"val{i}"][p]
        z = a @ v + a[torch.arange(len(t)), t][:, None] * (h @ VT[i] - v[t])
        add = add + z @ OT[i]
    y = x + add
    return after_layer1(y + (rms_norm(y) @ W1T).relu() @ W2T, st, p, t)


def odds(l, x, st, p, t):
    return after_layer0(x, st, p, t) if l == 0 else after_layer1(x, st, p, t)


def by_poem(where):
    """where: [poems, 80] bool -> list of (poem, its positions)."""
    out = []
    for p in torch.nonzero(where.any(1)).flatten().tolist():
        out.append((p, torch.nonzero(where[p]).flatten()))
    return out


def pushes(l, j, st, p, t, a, dirs):
    """Neuron (l, j) switched off at positions t of poem p, then each direction in dirs [D, 128] fired there
    with strength a. Returns [1 + D, len(t), 384]: row 0 is 'off'."""
    off = st[f"post{l}"][p, t] - st[f"act{l}"][p, t, j][:, None] * SECOND[l][:, j]
    x = torch.cat([off[None], off + a[None, :, None] * dirs[:, None, :]])
    D, K, _ = x.shape
    return odds(l, x.reshape(D * K, WIDTH), st, p, t.repeat(D)).reshape(D, K, VOC)
