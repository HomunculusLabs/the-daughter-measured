"""D12 crosscheck: the headline numbers again, sharing no code with analyze.py or daughter.py.

The weights are read from the raw file bytes. The model is a second implementation that follows
the sampler page's JavaScript: one character at a time, with a memory of keys and values. Slots
and seeds follow PREREG.md. Divergences are summed in plain Python.
"""
import json
import math
import os
import struct
import sys

sys.dont_write_bytecode = True
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
HERE = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
OUT = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
fails = 0


def check(what, mine, printed):
    """mine: the recomputed value, formatted. printed: the piece of output.txt it must appear in."""
    global fails
    ok = printed in OUT and mine in printed
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {mine}   [{printed}]")


# ---------- weights from raw bytes ----------
blob = open(os.path.join(WDIR, "model.safetensors"), "rb").read()
size = struct.unpack("<Q", blob[:8])[0]
head = json.loads(blob[8:8 + size])
W = {}
for name, info in head.items():
    if name == "__metadata__":
        continue
    a, b = info["data_offsets"]
    flat = struct.unpack(f"<{(b - a) // 4}f", blob[8 + size + a:8 + size + b])
    W[name] = torch.tensor(flat, dtype=torch.float64).reshape(info["shape"])
VOCAB = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
IDX = {c: i for i, c in enumerate(VOCAB)}
INP = (W["input.word"] + W["input.meaning"].mm(W["descriptors"])).t()
OUTP = (W["output.word"] + W["output.meaning"].mm(W["descriptors"])).t()
HEADS = [(f"layers.{l}.heads.{i}", f"position.{i}") for l in range(2) for i in range(2)]


def unit_rms(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) / 128 + 1e-6)


class Memory:
    """Keys, values and characters written so far. A batched step reads it without changing it."""

    def __init__(self):
        self.words, self.store = [], {}

    def look(self, name, table, x):
        now = len(self.words)
        q, k = x.mm(W[name + ".q"].t()), x.mm(W[name + ".k"].t())
        old = self.store.get(name)
        before = old["half"].expand(len(x), 64) if old else torch.zeros(len(x), 64, dtype=torch.float64)
        key = torch.cat([before, k[:, 64:]], 1)
        s = (q * key).sum(1, keepdim=True) / math.sqrt(128) + W[table][now, now]
        if old:
            s = torch.cat([q.mm(old["k"].t()) / math.sqrt(128) + W[table][now, :now], s], 1)
        return s, key, k[:, :64]

    def step(self, words, keep=True):
        """Next-character odds after each of words (alternatives for one place)."""
        x, new, now = INP[words], {}, len(self.words)
        for l in range(2):
            h, total = unit_rms(x), 0
            for name, table in HEADS[2 * l:2 * l + 2]:
                s, key, half = self.look(name, table, h)
                a = torch.softmax(s, 1)
                v = h.mm(W[name + ".v"].t())
                got = a[:, -1:] * v
                if now:
                    got = got + a[:, :-1].mm(self.store[name]["v"])
                total = total + got.mm(W[name + ".o"].t())
                new[name] = (key, half, v)
            x = x + total
            x = x + torch.clamp(unit_rms(x).mm(W[f"layers.{l}.first"].t()), min=0).mm(W[f"layers.{l}.second"].t())
        x = unit_rms(x)
        s, key, half = self.look("pointer", "position.2", x)
        new["pointer"] = (key, half, None)
        both = torch.softmax(torch.cat([x.mm(OUTP.t()) + W["bias"][now], s], 1), 1)
        p = both[:, :384].clone()
        for j, w in enumerate(self.words):
            p[:, w] += both[:, 384 + j]
        p[torch.arange(len(x)), torch.as_tensor(words)] += both[:, 384 + now]
        if keep:
            assert len(words) == 1
            for name, (key, half, v) in new.items():
                old = self.store.get(name)
                self.store[name] = dict(k=torch.cat([old["k"], key]) if old else key, half=half,
                                        v=None if v is None else torch.cat([old["v"], v]) if old else v)
            self.words.append(int(words[0]))
        return p

    def until(self, n):
        """The memory as it was after n characters."""
        cut = Memory()
        cut.words = self.words[:n]
        cut.halves = self.halves
        cut.store = {name: dict(k=s["k"][:n], v=None if s["v"] is None else s["v"][:n], half=self.halves[name][n - 1:n])
                     for name, s in self.store.items()}
        return cut


def read_text(ids):
    mem, rows, halves = Memory(), [], {}
    for w in ids:
        rows.append(mem.step([w])[0])
        for name, s in mem.store.items():
            halves.setdefault(name, []).append(s["half"])
    mem.halves = {k: torch.cat(v) for k, v in halves.items()}
    return mem, rows


def sample(seed, block):
    g = torch.Generator().manual_seed(seed)
    mem, w, ids = Memory(), 0, [0]
    for _ in range(80):
        lp = mem.step([w])[0].log()
        if block:
            lp[1] = -math.inf
        w = int(torch.multinomial(torch.softmax(lp / 0.85, 0), 1, generator=g))
        ids.append(w)
    return ids


# ---------- E1: counts, plain Python ----------
bias = W["bias"][0].tolist()
low = min(bias)
rel = [math.exp(b - low) for b in bias]
counts = [round(r) - 1 for r in rel]
check("tokens counted", f"{sum(counts):,}", f"Read as count + 1: {sum(counts):,} tokens")
check("＊ counted", f"{counts[1]:,}", f"＊ was counted {counts[1]:,} times = {counts[1] / sum(counts):.2%} of the tokens")
check("`~` counted", f"{counts[0]:,}", f"`~` was counted {counts[0]:,} times; the sampler page says 1,689 excerpts")

# D15 reads the same table without the + 1. Which reading fits the page (1,689 excerpts, 163 KB)?
for lab, minus in (("count + 1", 1), ("the count itself", 0)):
    c = [round(r) - minus for r in rel]
    one = c[IDX["\n"]] + c[IDX[" "]]
    print(f"INFO  table read as {lab}: {sum(c):,} tokens, `~` {c[0]:,}, "
          f"{(3 * (sum(c) - c[0] - one) + one) / 1000:.1f} KB without the `~` marks")

# ---------- T2 ----------
poems = [sample(s, True) for s in range(1, 25)]
runs = [read_text(p[:80]) for p in poems]
raw = [float(r[1]) for _, rows in runs for r in rows]
mean_raw = sum(raw) / len(raw)
check("T2, mean raw P(＊)", f"{mean_raw:.4f}", f"mean P(＊) {mean_raw:.4f} [95%")
check("largest raw P(＊)", f"{max(raw):.4f}", f"largest {max(raw):.4f}")
avg = sum(r for _, rows in runs for r in rows) / len(raw)
place = sum(float(a) > float(avg[1]) for a in avg) + 1
check("rank of ＊", str(place), f"rank of ＊ by mean probability: {place} of 384")

# ---------- T1, S1, S2, S3 ----------
BREAK = [IDX[c] for c in "~。，？！\n "]
CHAR = [i for i in range(2, 384) if i not in BREAK]


def cut_star(p):
    p = p.clone()
    p[..., 1] = 0
    return p / p.sum(-1, keepdim=True)


def js(p, q):
    out = 0.0
    for a, b in zip(p.tolist(), q.tolist()):
        mid = (a + b) / 2
        out += (a * math.log2(a / mid) if a > 0 else 0) + (b * math.log2(b / mid) if b > 0 else 0)
    return out / 2


g = torch.Generator().manual_seed(20261224)
dist = {k: [] for k in ("CHARACTER", "BREAK", "NOTHING", "GENERIC")}
empty = {k: [] for k in ("CHARACTER", "BREAK", "NOTHING", "GENERIC", "cost", "to ＊")}
after_star, after_char, cost, closed = [], [], [], []
star_row = INP[1].clone()
for ids, (mem, rows) in zip(poems, runs):
    ok = [s for s in range(8, 69) if ids[s] in CHAR]
    for s in sorted(ok[k] for k in torch.randperm(len(ok), generator=g)[:10].tolist()):
        P = mem.until(s).step(list(range(384)), keep=False)
        Q, prior = cut_star(P), rows[s - 1]
        star = Q[1]
        INP[1] = 0                                                   # E2's empty input
        blank = cut_star(mem.until(s).step([1], keep=False))[0]
        INP[1] = star_row
        refs = {"NOTHING": cut_star(prior), "GENERIC": Q[CHAR].mean(0)}
        for k, members in (("CHARACTER", CHAR), ("BREAK", BREAK)):
            w = prior[members]
            refs[k] = (w[:, None] * Q[members]).sum(0) / w.sum()
        for k, ref in refs.items():
            dist[k].append(js(star, ref))
            empty[k].append(js(blank, ref))
        empty["to ＊"].append(js(blank, star))
        empty["cost"].append(math.log2(float(Q[ids[s], ids[s + 1]]) / float(blank[ids[s + 1]])))
        after_star.append(float(P[1, 1]))
        after_char.append(float(P[CHAR, 1].mean()))
        nxt = ids[s + 1]
        cost.append(math.log2(float(Q[ids[s], nxt]) / float(star[nxt])))
        closed.append(math.log2(float(Q[ids[s], nxt]) / float(cut_star(prior)[nxt])))
d = {k: sum(v) / len(v) for k, v in dist.items()}
line = "".join(f"{d[k]:12.4f}" for k in ("CHARACTER", "BREAK", "NOTHING"))
check("T1, ＊ to CHARACTER / BREAK / NOTHING", line, f"{'＊':<25s}{line}")
check("S1, ＊ to GENERIC", f"{d['GENERIC']:.4f}", f"to GENERIC (unweighted) {d['GENERIC']:.4f}")
n = len(cost)
a, b = sum(after_star) / n, sum(after_char) / n
check("S3", f"{a:.4f}", f"P(＊) right after ＊ {a:.4f}; right after a CHAR in the same slot {b:.4f}")
check("S3, ratio", f"{a / b:.2f}", f"ratio {a / b:.2f} [95%")
check("S2, ＊ at the next character", f"{sum(cost) / n:.3f}", f"{'＊':<33s}{sum(cost) / n:16.3f}")
check("S2, slot closed up", f"{sum(closed) / n:.3f}", f"{'nothing, slot closed up':<34s}{sum(closed) / n:16.3f}")

e = {k: sum(v) / n for k, v in empty.items()}
line = "".join(f"{e[k]:10.4f}" for k in ("CHARACTER", "BREAK", "NOTHING", "GENERIC")) + f"{e['cost']:8.3f}"
check("E2, an empty input", line, f"{'an empty input (all zeros)':<37s}{line}")
check("E2, empty input to ＊", f"{e['to ＊']:.4f}", f"after ＊ and after an empty input {e['to ＊']:.4f}")

# ---------- E9 ----------
out_row = OUTP[1].clone()
OUTP[1] = 0
bare = [float(row[1]) for p in poems for row in read_text(p[:80])[1]]
OUTP[1] = out_row
check("E9, mean P(＊) with an empty row", f"{sum(bare) / len(bare):.4f}", f"with an empty row {sum(bare) / len(bare):.4f}; difference")

# ---------- S4, E4 ----------
free = [sample(s, False) for s in range(1, 25)]
c = [f.count(1) for f in free]
check("S4, ＊ with the block lifted", f"{sum(c)} of 1920", f"＊ written: {sum(c)} of 1920 characters = {sum(c) / 1920:.4f}")
check("S4, counts by seed", " ".join(map(str, c)), "counts by seed: " + " ".join(map(str, c)))
fresh = [sample(s, False).count(1) for s in range(101, 301)]
check("E4, ＊ in 200 fresh free poems", f"{sum(fresh) / 16000:.4f}", f"free: ＊ is {sum(fresh) / 16000:.4f} of the characters")
check("E4, poems with one", f"{sum(x > 0 for x in fresh)} of 200", f"poems with at least one {sum(x > 0 for x in fresh)} of 200")

print("----")
print("CROSSCHECK: all pass" if not fails else f"CROSSCHECK: {fails} FAILURES")
sys.exit(bool(fails))
