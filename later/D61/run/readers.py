"""D61: my own readers for the two tributes (float64, CPU), written from their configs and code. No code of theirs is imported here.

S = sksq96/Daughter-600K   (whole words, learned positions, RMS norms, GELU)
P = internalstate/poeti-600k (byte-level pieces, rotary positions, RMS norms, SwiGLU)
"""
import json
import math
import os
import re

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

RUN = os.path.dirname(os.path.abspath(__file__))
SDIR = os.path.join(RUN, "tributes", "sksq96")
PDIR = os.path.join(RUN, "tributes", "poeti")


def rms(x, w, eps):
    return x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt() * w


def attend(q, k, v, past):
    """q k v [batch, heads, time, dim]; past = earlier (k, v). Returns the mix and the new past."""
    if past is not None:
        k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
    s = q @ k.transpose(2, 3) / math.sqrt(q.shape[-1])
    T, K = q.shape[2], k.shape[2]
    if T > 1:
        s = s.masked_fill(~torch.ones(T, K, dtype=torch.bool).tril(K - T), -torch.inf)
    return (s.softmax(-1) @ v).transpose(1, 2).flatten(2), (k, v)


class S:
    name, start, stop_rule, blocked, limit = "S", [2, 2], "two line breaks", [0, 1], 60

    def __init__(self, dtype=torch.float64):
        self.W = {k: v.to(dtype) for k, v in load_file(os.path.join(SDIR, "model.safetensors")).items()}
        self.c = json.load(open(os.path.join(SDIR, "config.json")))
        self.vocab = json.load(open(os.path.join(SDIR, "vocab.json"), encoding="utf8"))
        self.id = {w: i for i, w in enumerate(self.vocab)}
        self.table = self.W["token.weight"]

    def forward(self, ids, past=None):
        """ids [batch, time] -> final states [batch, time, 96] (logits = states @ table.T), and the cache."""
        W, P = self.W, 0 if past is None else past[0][0].shape[2]
        x = self.table[ids] + W["pos.weight"][P:P + ids.shape[1]]
        new = []
        for i in range(3):
            n = f"layers.{i}."
            q, k, v = (rms(x, W[n + "norm.weight"], 1e-5) @ W[n + "qkv.weight"].T).split(96, -1)
            q, k, v = (t.unflatten(-1, (4, 24)).transpose(1, 2) for t in (q, k, v))
            mix, kv = attend(q, k, v, None if past is None else past[i])
            new.append(kv)
            x = x + mix @ W[n + "out.weight"].T
            x = x + F.gelu(rms(x, W[n + "norm2.weight"], 1e-5) @ W[n + "ff.0.weight"].T) @ W[n + "ff.2.weight"].T
        return rms(x, W["layers.3.weight"], 1e-5), new

    def done(self, seq):
        return len(seq) >= 2 and seq[-1] == 2 and seq[-2] == 2

    def text(self, seq):
        s = re.sub(" *\n *", "\n", " ".join(self.vocab[j] for j in seq)).split("\n\n")[0]
        return s.strip()

    def encode_line(self, line):
        """Token ids of a line in S's own spelling, or None if a word is unknown to it."""
        ids = [self.id.get(w) for w in re.findall(r"[a-z]+(?:'[a-z]+)*", line.lower().replace("’", "'"))]
        return None if None in ids or not ids else ids


def byte_map():
    """The printable stand-in for each of the 256 bytes that byte-level vocabularies use."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + n)
            n += 1
    return table


class P:
    name, start, stop_rule, blocked, limit = "P", [0, 3], "end mark", [2, 0], 180
    CHUNK = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def __init__(self, dtype=torch.float64):
        self.W = {k: v.to(dtype) for k, v in load_file(os.path.join(PDIR, "poeti.safetensors")).items()}
        self.c = json.load(open(os.path.join(PDIR, "config.json")))
        t = json.load(open(os.path.join(PDIR, "poeti_tokenizer.json"), encoding="utf8"))
        self.bytes = [bytes(b) for b in t["id_to_bytes"]]
        self.merges = [tuple(m) for m in t["merges"]]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.piece = t["vocab"]
        self.b2u = byte_map()
        self.table = self.W["tok_emb.weight"]
        half = torch.arange(0, 24, 2, dtype=dtype) / 24
        angle = torch.outer(torch.arange(256, dtype=dtype), 1.0 / self.c["rope_theta"] ** half)
        self.cos, self.sin = angle.cos(), angle.sin()

    def turn(self, x, start):
        c, s = self.cos[start:start + x.shape[2]], self.sin[start:start + x.shape[2]]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)

    def forward(self, ids, past=None):
        W, start = self.W, 0 if past is None else past[0][0].shape[2]
        x, new = self.table[ids], []
        for i in range(5):
            n = f"blocks.{i}."
            h = rms(x, W[n + "norm1.weight"], 1e-6)
            q, k, v = ((h @ W[n + f"attn.{m}.weight"].T).unflatten(-1, (4, 24)).transpose(1, 2) for m in ("wq", "wk", "wv"))
            mix, kv = attend(self.turn(q, start), self.turn(k, start), v, None if past is None else past[i])
            new.append(kv)
            x = x + mix @ W[n + "attn.wo.weight"].T
            h = rms(x, W[n + "norm2.weight"], 1e-6)
            x = x + (F.silu(h @ W[n + "mlp.w_gate.weight"].T) * (h @ W[n + "mlp.w_up.weight"].T)) @ W[n + "mlp.w_down.weight"].T
        return rms(x, W["norm_f.weight"], 1e-6), new

    def done(self, seq):
        return len(seq) >= 1 and seq[-1] == 1

    def raw(self, seq):
        return b"".join(self.bytes[j] for j in seq)

    def text(self, seq):
        return self.raw(seq).decode("utf-8", errors="replace").strip()

    def encode(self, text):
        out = []
        for chunk in self.CHUNK.findall(text):
            w = [self.b2u[b] for b in chunk.encode("utf-8")]
            while len(w) > 1:
                r, i = min((self.rank.get((w[i], w[i + 1]), 10 ** 9), i) for i in range(len(w) - 1))
                if r == 10 ** 9:
                    break
                pair, new, j = (w[i], w[i + 1]), [], 0
                while j < len(w):
                    if j < len(w) - 1 and (w[j], w[j + 1]) == pair:
                        new.append(w[j] + w[j + 1])
                        j += 2
                    else:
                        new.append(w[j])
                        j += 1
                w = new
            out += [self.piece[u] for u in w]
        return out

    def encode_line(self, line):
        """Token ids of a line in P's own style: capital first letter and I, no closing punctuation."""
        s = re.sub(r"[^A-Za-z]+$", "", line.replace("’", "'").strip())
        s = re.sub(r"\bi\b", "I", s)
        return self.encode(s[0].upper() + s[1:]) if s else None


@torch.no_grad()
def write(m, n, seed, temperature=1.0, batch=1000):
    """n unprompted poems, sampled as the repository does but without top-k, min-p or repetition penalty.
    Returns token lists (stop mark included) and, over all steps: summed odds before blocking, summed final state, number of steps."""
    g = torch.Generator().manual_seed(seed)
    V = m.table.shape[0]
    odds, state, steps, poems = torch.zeros(V, dtype=torch.float64), torch.zeros(96, dtype=torch.float64), 0, []
    for lo in range(0, n, batch):
        B = min(batch, n - lo)
        seqs = [[] for _ in range(B)]
        alive = torch.arange(B)
        h, past = m.forward(torch.tensor([m.start] * B))
        for _ in range(m.limit):
            logits = h[:, -1] @ m.table.T
            p = logits.softmax(-1)
            odds += p.sum(0)
            state += h[:, -1].sum(0)
            steps += len(alive)
            logits[:, m.blocked] = -torch.inf
            nxt = torch.multinomial((logits / temperature).softmax(-1), 1, generator=g)[:, 0]
            keep = []
            for r, (a, t) in enumerate(zip(alive.tolist(), nxt.tolist())):
                seqs[a].append(t)
                if not m.done(seqs[a]):
                    keep.append(r)
            if not keep:
                break
            keep = torch.tensor(keep)
            alive = alive[keep]
            past = [(k[keep], v[keep]) for k, v in past]
            h, past = m.forward(nxt[keep][:, None], past)
        poems += seqs
    return poems, odds, state, steps
