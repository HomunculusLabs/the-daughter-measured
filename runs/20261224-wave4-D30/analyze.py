"""D30 — 愛→你, floor and echo, over the corpus (run 20261224-wave4-D30)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

--smoke runs the same code on 300 poems of other seeds, only to find crashes.
--followup prints only the exploratory section, on poems the main run does not touch; it was added after the full
run (PREREG.md, Deviations) and appended to output.txt:  ... analyze.py --followup 2>/dev/null | tee -a output.txt
"""
import gzip
import hashlib
import math
import os
import resource
import sys
import time
import traceback
from collections import Counter

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SMOKE = "--smoke" in sys.argv
F64 = torch.float64
FIRST_SEED = 30900001 if SMOKE else 30000001
N_ON, N_OFF = (300, 300) if SMOKE else (20000, 10000)
LEN, TEMP, SEED = 80, 0.85, 20261224
BOOT = 200 if SMOKE else 2000
PLANT_N = 100 if SMOKE else 2000
COMMON = 30 if SMOKE else 200          # S4: characters she wrote at least this often
SUBSET = 100 if SMOKE else 2000        # recounted by verify.py through stock forward
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
POSTER = "~花兒明年我唱千年，愛你。愛你。愛"  # vgel's line up to the third 愛
CLASSES = ("first", "no 愛你", "one", "two+")

m = load(threads=1)
W, V, WIDTH = m.W, m.c["vocab"], m.c["width"]
TILDE, STAR, STOP, AI, NI, TENG, YUE, WO, GEI, CHANG = (m.id[c] for c in "~＊。愛你疼月我給唱")
TRI = torch.ones(LEN, LEN, dtype=torch.bool).tril()
POS = torch.arange(LEN)


# ---------- small tools ----------
def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def need(ok, why):
    if not ok:
        print(f"GATE FAILED: {why} -> abort, no verdict")
        sys.exit(1)


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(m.vocab[int(i)], m.vocab[int(i)])


def text(row):
    return "".join(show(i) for i in row)


def sha256():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rng(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


# ---------- the model: D06's re-implementation, split at its last softmax ----------
def rms(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


def scores(x, name, index):
    T, half = x.shape[1], WIDTH // 2
    q, k = x @ W[name + ".q"].T, x @ W[name + ".k"].T
    key = torch.zeros_like(k)
    key[:, 1:, :half] = k[:, :-1, :half]  # first half describes the character before
    key[:, :, half:] = k[:, :, half:]     # second half describes the character itself
    s = q @ key.transpose(1, 2) / math.sqrt(WIDTH) + W[f"position.{index}"][:T, :T]
    return s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), -torch.inf)


def parts(ids):
    """ids [B, T] -> vocabulary part [B, T, 384], copied part by position [B, T, T], floor [B, T, 384].
    The first two share one softmax; the floor is the same step computed again without the pointer."""
    x = m.embed[ids]
    for l in range(m.c["layers"]):
        h, written = rms(x), torch.zeros_like(x)
        for i in range(m.c["heads"]):
            name = f"layers.{l}.heads.{i}"
            written = written + scores(h, name, i).softmax(-1) @ (h @ W[name + ".v"].T) @ W[name + ".o"].T
        x = x + written
        x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    x = rms(x)
    logits = x @ m.unembed.T + W["bias"][:ids.shape[1]]
    both = torch.cat([logits, scores(x, "pointer", m.c["heads"])], -1).softmax(-1)
    return both[..., :V], both[..., V:], logits.softmax(-1)


def add_copies(v, copy, ids):
    return v + torch.zeros_like(v).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), copy)


def odds(p):
    """Probabilities -> what she samples from: ＊ removed, temperature 0.85."""
    lp = p.log()
    lp[..., STAR] = -torch.inf
    return (lp / TEMP).softmax(-1)


# ---------- writing ----------
def write(seeds, pointer=True):
    """The batched writer of D11, D24, D26 and D27 (keys and values kept, newest character only)."""
    B, half, root = len(seeds), WIDTH // 2, math.sqrt(WIDTH)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((B, LEN + 1), TILDE)
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, LEN, WIDTH, dtype=F64) for n in heads + ["pointer"]}
    U = {n: torch.zeros(B, LEN, WIDTH, dtype=F64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=F64) for n in K}

    def score(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = x @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms(x), 0
            for i in range(m.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = score(h, n, i, t).softmax(-1)
                U[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None, :] @ U[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
            q = odds(both[:, :V].scatter_add(1, ids[:, :t + 1], both[:, V:]))
        else:
            q = odds(logits.softmax(-1))
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


def many(seeds, pointer=True, size=250):
    return torch.cat([write(seeds[i:i + size], pointer) for i in range(0, len(seeds), size)])


def slow(seed, pointer=True):
    """The same poem through stock generate(); without the pointer, around the stock forward with the
    copied part taken out."""
    if pointer:
        return m.encode(poem(m, seed))
    stock = m.forward

    def cut(ids, cache=None):
        c = {}
        p = stock(ids, c).exp()
        rest = (p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), c["copy"]))
        return (rest.clamp_min(0) / rest.clamp_min(0).sum(-1, keepdim=True)).log()

    m.forward = cut
    try:
        return m.encode(poem(m, seed))
    finally:
        del m.forward


def corpus(name, n, pointer, first=FIRST_SEED):
    """The new poems, kept in the run dir so that a re-run does not write them again."""
    seeds = list(range(first, first + n))
    if SMOKE:
        return many(seeds, pointer)
    path = os.path.join(RUN, f"corpus-{name}.txt.gz")
    if not os.path.exists(path):
        rows = many(seeds, pointer).tolist()
        with open(path + ".part", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in rows:
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
        os.replace(path + ".part", path)
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f])
    need(ids.shape == (n, LEN + 1), f"{path} has the wrong shape")
    probe = [0, n // 2, n - 1]
    need(torch.equal(write([seeds[i] for i in probe], pointer), ids[probe]), f"{path} is stale")
    return ids


# ---------- reading: one row per step ----------
def on_page(copy, x, char):
    """Copied part on every page position that holds `char` (a number, or one per step)."""
    char = char[:, :, None] if torch.is_tensor(char) else char
    return (copy * (x[:, None, :] == char)).sum(-1)


def steps(ids, follow, gap, extra=(), size=100):
    """Everything about every step 0..79: she stands on x[t], Y = follow[x[t]]. Her odds (temperature 0.85) only
    where they are used: on 愛 疼 月, and one step before a 愛. extra: more followers of 月, one table each."""
    col, more = {}, {c: {} for c in extra}

    def put(name, val):
        col.setdefault(name, []).append(val)

    for a in range(0, len(ids), size):
        x = ids[a:a + size, :LEN]
        v, copy, fl = parts(x)
        full = add_copies(v, copy, x)
        c = {}
        stock = m.forward(x, c).exp()
        rest = stock - torch.zeros_like(v).scatter_add_(2, x[:, None, :].expand(-1, LEN, -1), c["copy"])
        gap[0] = max(gap[0], float((stock - full).abs().max()))
        gap[1] = max(gap[1], float((rest / rest.sum(-1, keepdim=True) - fl).abs().max()))
        Y = follow[x]
        here = (x == AI) | (x == TENG) | (x == YUE) | (ids[a:a + size, 1:] == AI)
        on, off = odds(full[here]), odds(fl[here])

        def spread(val):
            z = torch.full(x.shape, torch.nan, dtype=F64)
            z[here] = val
            return z

        put("cur", x)
        put("nxt", ids[a:a + size, 1:])
        put("V", v.gather(2, Y[..., None])[..., 0])
        put("C", on_page(copy, x, Y))
        put("B", copy.sum(-1))
        put("F", fl.gather(2, Y[..., None])[..., 0])
        put("onY", spread(on.gather(1, Y[here][:, None])[:, 0]))
        put("offY", spread(off.gather(1, Y[here][:, None])[:, 0]))
        prv = torch.cat([torch.full_like(x[:, :1], -1), x[:, :-1]], 1)
        put("prv", prv)
        put("Cind", (copy * ((x == NI) & (prv == AI))[:, None, :]).sum(-1))  # 你 of an earlier 愛你
        for name, c_ in (("me", WO), ("stop", STOP)):
            put("V" + name, v[..., c_].clone())  # clone: a view would keep the whole array alive
            put("C" + name, on_page(copy, x, c_))
            put("F" + name, fl[..., c_].clone())
        put("top", fl.argmax(-1))
        is_x = (x[:, :, None] == x[:, None, :]) & TRI                    # same character, up to here
        put("nX", is_x.sum(-1) - 1)                                       # earlier X on the page
        nx = torch.cat([x[:, 1:], torch.full_like(x[:, :1], -1)], 1)      # what followed each position
        put("nXY", (is_x & (nx[:, None, :] == Y[:, :, None]) & (POS[None, None, :] < POS[None, :, None])).sum(-1))
        put("nY", ((x[:, None, :] == Y[:, :, None]) & TRI).sum(-1))       # Y on the page
        d = torch.zeros_like(x)
        for t in range(1, LEN):
            d[:, t] = torch.where(x[:, t] == TILDE, 0, d[:, t - 1] + 1)
        put("depth", d)
        put("t", POS.expand_as(x))
        put("g", torch.arange(a, a + len(x))[:, None].expand_as(x))
        r = spread(off[:, AI] / on[:, AI])
        put("w", torch.cat([torch.full_like(r[:, :1], torch.nan), r[:, :-1]], 1))  # odds of this 愛, without / with
        y, yh = x == YUE, x[here] == YUE
        for c_ in extra:
            for k, val in (("V", v[y][:, c_].clone()), ("C", on_page(copy, x, c_)[y]), ("F", fl[y][:, c_].clone()),
                           ("onY", on[yh][:, c_].clone()), ("offY", off[yh][:, c_].clone())):
                more[c_].setdefault(k, []).append(val)
    flat = {k: torch.cat([z.reshape(-1) for z in v_]) for k, v_ in col.items()}
    return flat, {c_: {k: torch.cat(v_) for k, v_ in d_.items()} for c_, d_ in more.items()}


def pick(S, mask):
    return {k: v_[mask] for k, v_ in S.items()}


# ---------- intervals: poems are resampled ----------
class Boot:
    def __init__(self, n, salt=0):
        self.n, g = n, rng(salt)
        self.w = torch.stack([torch.bincount(torch.randint(n, (n,), generator=g), minlength=n) for _ in range(BOOT)]
                             ).to(torch.uint8)

    def sums(self, g, *cols):
        """Totals of each column, and their value in every resample."""
        s = torch.stack([torch.bincount(g, weights=c.double(), minlength=self.n) for c in cols], 1)
        b = torch.cat([self.w[i:i + 100].double() @ s for i in range(0, BOOT, 100)])
        return [Est(float(s[:, k].sum()), b[:, k]) for k in range(len(cols))]

    def mean(self, g, x):
        a, n = self.sums(g, x, torch.ones_like(x, dtype=F64))
        return a / n

    def quantile(self, g, x, q):
        """Smallest value with at least a share q of the occurrences at or below it."""
        o = x.argsort()
        xs, gs = x[o], g[o]

        def at(w):
            c = w.cumsum(-1)
            return xs[torch.searchsorted(c, q * c[..., -1:]).clamp_max(len(xs) - 1)[..., 0]]

        b = torch.cat([at(self.w[i:i + 50][:, gs].double()) for i in range(0, BOOT, 50)])
        return Est(float(at(torch.ones(1, len(xs), dtype=F64))[0]), b)


class Est:
    """A number and its value in every resample; arithmetic works on both."""

    def __init__(self, v, b):
        self.v, self.b = v, b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __mul__(self, o): return self._do(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b)
    def ln(self): return Est(math.log(self.v), self.b.log())

    def ci(self):
        return self.b[~self.b.isnan()].quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist()

    def s(self, d=3, sign="", k=1.0):
        lo, hi = self.ci()
        return f"{k * self.v:{sign}.{d}f} [{k * lo:{sign}.{d}f}, {k * hi:{sign}.{d}f}]"

    def pct(self):
        lo, hi = self.ci()
        return f"{100 * self.v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"

    def pts(self): return self.s(1, "+", 100)


def straddles(e, *bars):
    lo, hi = e.ci()
    return " (the interval straddles the bar)" if any(lo < b < hi for b in bars) else ""


def summary(bt, S):
    """The preregistered quantities, averaged over a set of occurrences."""
    one = torch.ones_like(S["V"])
    v, c, b, f, n, onY, offY, ci = bt.sums(S["g"], S["V"], S["C"], S["B"], S["F"], one, S["onY"], S["offY"], S["Cind"])
    return {"n": int(n.v), "V": v / n, "C": c / n, "B": b / n, "F": f / n, "P": (v + c) / n, "eff": (v + c - f) / n,
            "share": c / (v + c), "on": onY / n, "off": offY / n, "Cind": ci / n}


def row(label, r, width=26):
    pad = label + " " * max(1, width - len(label) - sum(ord(ch) > 0x2E80 for ch in label))
    print(f"  {pad}{r['n']:6d}  P {r['P'].pct():20s} = V {r['V'].pct():20s} + C {r['C'].pct():20s} copy share "
          f"{r['share'].pct():20s} B {r['B'].pct():20s} floor {r['F'].pct():20s} effect {r['eff'].pts()}")


def share_table(label, S):
    s = S["C"] / (S["V"] + S["C"])
    q = s.quantile(torch.tensor([0.25, 0.5, 0.75, 0.9], dtype=F64)).tolist()
    edges = [("exactly 0", s == 0), ("0 to 0.1", (s > 0) & (s <= 0.1)), ("0.1 to 0.25", (s > 0.1) & (s <= 0.25)),
             ("0.25 to 0.5", (s > 0.25) & (s <= 0.5)), ("0.5 to 0.75", (s > 0.5) & (s <= 0.75)), ("over 0.75", s > 0.75)]
    print(f"  {label}: " + ", ".join(f"{k} {100 * float(z.double().mean()):.1f}%" for k, z in edges))
    print(f"      quartiles {q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}; 90th percentile {q[3]:.3f}; mean {float(s.mean()):.3f}")


def eps2(x, grp):
    """Share of the variance of x that goes with the groups, corrected for their number."""
    _, idx = grp.unique(return_inverse=True)
    k, n = int(idx.max()) + 1, len(x)
    mu = torch.bincount(idx, weights=x) / torch.bincount(idx)
    return 1 - float(((x - mu[idx]) ** 2).sum() / (n - k)) / float(((x - x.mean()) ** 2).sum() / (n - 1))


def bucket(x, edges):
    return torch.bucketize(x, torch.tensor(edges))


def classes(S):
    return torch.where(S["nX"] == 0, 0, torch.where(S["nXY"] == 0, 1, torch.where(S["nXY"] == 1, 2, 3)))


def read_at(pages, at, chars=(NI, WO)):
    """V, C, floor of each char, and the budget, at one position of each page."""
    out = []
    for a in range(0, len(pages), 200):
        x, t = pages[a:a + 200, :LEN], at[a:a + 200]
        v, copy, fl = parts(x)
        r = torch.arange(len(x))
        here = copy[r, t]
        out.append(torch.stack([z for c in chars for z in (v[r, t, c], (here * (x == c)).sum(-1), fl[r, t, c])]
                               + [here.sum(-1)], 1))
    return torch.cat(out)


def paired_table(name, pages_by, at):
    """One row per version of the same pages, then differences between versions, pages resampled."""
    bt, g, got = Boot(len(at), 7), torch.arange(len(at)), {}
    print(f"  {name}: {len(at)} pages")
    for label, pages in pages_by.items():
        z = read_at(pages, at)
        v, c, f, vm, cm, fm, b = z.T
        e = bt.sums(g, v, c, f, b, vm + cm, cm, fm, torch.ones(len(at), dtype=F64))
        n = e[-1]
        got[label] = {"V": e[0] / n, "C": e[1] / n, "F": e[2] / n, "B": e[3] / n, "P": (e[0] + e[1]) / n,
                      "share": e[1] / (e[0] + e[1]), "Pme": e[4] / n, "Fme": e[6] / n, "eff": (e[0] + e[1] - e[2]) / n}
        r = got[label]
        pad = label + " " * (18 - len(label) - sum(ord(ch) > 0x2E80 for ch in label))
        print(f"    {pad} 你: P {r['P'].pct()} = V {r['V'].pct()} + C {r['C'].pct()}, copy share {r['share'].pct()}, "
              f"B {r['B'].pct()}, floor {r['F'].pct()}, effect {r['eff'].pts()}")
        print(f"    {'':18s} 我: P {r['Pme'].pct()}, floor {r['Fme'].pct()}")
    return got


def main():
    print(f"D30 — 愛→你, floor and echo (run 20261224-wave4-D30){'  *** SMOKE ***' if SMOKE else ''}")
    print("V = vocabulary part, C = copied part, P = V + C, copy share = C / P, B = copy budget,")
    print("floor = the step computed again without the pointer = V / (1 - B), effect = P - floor. Temperature 1, ＊ left in.")
    print("[brackets] = 95% interval, poems resampled")

    # ---------------------------------------------------------------- gates
    hdr("GATES")
    need(sha256() == SHA, "weights sha256")
    print(f"1. weights sha256 {SHA}")
    k = 10 if SMOKE else 100
    for name, pointer in (("with", True), ("without", False)):
        seeds = list(range(FIRST_SEED, FIRST_SEED + k))
        same = sum(m.encode(m.decode(r)) == slow(s, pointer) for s, r in zip(seeds, write(seeds, pointer).tolist()))
        print(f"2. writer, {name} the pointer: {same} of {k} poems identical to stock generate()")
        need(same == k, "writer differs from stock")

    x = torch.tensor([m.encode(POSTER)])
    v, copy, fl = parts(x)
    at = [j for j, c in enumerate(POSTER) if c == "你"]
    pv, pc, pb, pf = float(v[0, -1, NI]), [float(copy[0, -1, j]) for j in at], float(copy[0, -1].sum()), float(fl[0, -1, NI])
    poster = {"V": pv, "C": sum(pc), "B": pb, "F": pf, "P": pv + sum(pc), "share": sum(pc) / (pv + sum(pc))}
    print(f"4. vgel's line {POSTER}[你]: V {100 * pv:.2f}%, copies " + " and ".join(f"{100 * c:.2f}%" for c in pc)
          + f", P {100 * poster['P']:.2f}% (published: 26.20%, 13.77% and 40.66%, 80.63%)")
    need([f"{100 * z:.2f}" for z in [pv] + pc + [poster["P"]]] == ["26.20", "13.77", "40.66", "80.63"], "vgel anchor")
    print(f"   new there: B {100 * pb:.2f}%, floor {100 * pf:.2f}%, effect {100 * (poster['P'] - pf):+.2f} points, "
          f"copy share {poster['share']:.3f}")
    top = copy[0, -1].topk(5)
    print("   what the pointer holds there: " + ", ".join(
        f"{show(x[0, j])} (k={len(POSTER) - 1 - int(j)}) {100 * float(p):.2f}%" for p, j in zip(*top)))
    tv = fl[0, -1].topk(4)
    print("   the vocabulary alone would write: " + ", ".join(f"{show(i)} {100 * float(p):.2f}%" for p, i in zip(*tv)))

    g = rng()
    openings = [m.encode(poem(m, s))[:int(torch.randint(8, 61, (1,), generator=g))] for s in range(1, 25)]
    exp14 = {c: sum(m.forward(torch.tensor([o + [c]]))[0, -1].exp() for o in openings) / 24 for c in (AI, TENG, YUE)}
    print(f"4. D14's 24 openings: 愛→你 {exp14[AI][NI]:.2f}, 疼→你 {exp14[TENG][NI]:.2f}, 月→。 {exp14[YUE][STOP]:.2f} "
          "(D14: 0.48, 0.47, 0.29)")
    need([f"{float(z):.2f}" for z in (exp14[AI][NI], exp14[TENG][NI], exp14[YUE][STOP])] == ["0.48", "0.47", "0.29"],
         "D14 anchor")
    need(int(exp14[YUE].argmax()) == STOP, "月's favourite is not 。")
    yue5 = exp14[YUE].topk(5)
    print("   月's top five there: " + ", ".join(f"{show(i)} {float(p):.3f}" for p, i in zip(*yue5)))
    yue_rows = yue5.indices.tolist() + [NI] * (NI not in yue5.indices.tolist())

    old_on, old_off = many(list(range(1, 201))), many(list(range(21, 201)), False)
    pages = old_on[:, :LEN]
    vv, cc, ff = parts(pages)
    full = add_copies(vv, cc, pages)
    a = pages == AI
    got = [f"{100 * float(z):.{d}f}" for z, d in ((full[a][:, NI].mean(), 1), (ff[a][:, NI].mean(), 1),
                                                  (full[..., AI].mean(), 2), (ff[..., AI].mean(), 2))]
    per = [sum(m.decode(r).count("愛你") for r in z.tolist()) / 180 for z in (old_on[20:], old_off)]
    print(f"4. D06, same text: 你 after 愛 {got[0]}% with, {got[1]}% floor; 愛 per step {got[2]}%, {got[3]}% "
          f"(D06: 56.8, 60.7, 2.61, 2.97); 愛你 per poem {per[0]:.3f}, {per[1]:.3f} (D06: 1.483, 1.911)")
    need(got == ["56.8", "60.7", "2.61", "2.97"] and [f"{z:.3f}" for z in per] == ["1.483", "1.911"], "D06 anchor")

    # ---------------------------------------------------------------- corpora
    on_ids, off_ids = corpus("on", N_ON, True), corpus("off", N_OFF, False)
    cur, nxt = on_ids[:, 1:LEN].flatten(), on_ids[:, 2:].flatten()
    pairs = torch.bincount(cur * V + nxt, minlength=V * V).view(V, V)
    wrote = pairs.sum(1)
    follow = pairs.argmax(1)
    print(f"   most common follower in the new poems: 愛 {show(follow[AI])}, 疼 {show(follow[TENG])}, 月 {show(follow[YUE])}")
    follow[AI], follow[TENG], follow[YUE] = NI, NI, STOP
    gap = [0.0, 0.0]
    S, Ymore = steps(on_ids, follow, gap, yue_rows)
    Soff, _ = steps(off_ids, follow, gap)
    print(f"3. reader on {N_ON} + {N_OFF} poems: V + C against stock forward {gap[0]:.1e}; floor against stock with the copies "
          f"taken out {gap[1]:.1e} (limit 1e-9)")
    need(max(gap) < 1e-9, "reader differs from stock")
    print(f"   identity floor = V / (1 - B): largest error {float((S['F'] - S['V'] / (1 - S['B'])).abs().max()):.1e}")
    print(f"corpus on: {N_ON} poems, seeds {FIRST_SEED}..{FIRST_SEED + N_ON - 1}; off: {N_OFF} poems, seeds {FIRST_SEED}.."
          f"{FIRST_SEED + N_OFF - 1}; written in and read by {time.time() - T0:.0f} s")
    bt, bo = Boot(N_ON), Boot(N_OFF, 1)

    wrt = S["t"] >= 1
    A = pick(S, wrt & (S["cur"] == AI))
    Te = pick(S, wrt & (S["cur"] == TENG))
    Y = pick(S, wrt & (S["cur"] == YUE))
    Aoff = pick(Soff, (Soff["t"] >= 1) & (Soff["cur"] == AI))
    cl, cl_off = classes(A), classes(Aoff)

    # ---------------------------------------------------------------- S1
    hdr("S1. THE SPLIT, averaged over every occurrence with a next character")
    R = {"愛→你": summary(bt, A), "疼→你": summary(bt, Te), "月→。": summary(bt, Y)}
    for label, r in R.items():
        row(label, r)
    print("  she wrote it:  " + ", ".join(
        f"{lab} {100 * float((q['nxt'] == c).double().mean()):.1f}%" for lab, q, c in
        (("你 after 愛", A, NI), ("你 after 疼", Te, NI), ("。 after 月", Y, STOP)))
        + "; her odds there: " + ", ".join(f"{100 * r['on'].v:.1f}%" for r in R.values()))
    print("  copy share, how it is spread over the occurrences")
    for label, q in (("愛→你", A), ("疼→你", Te), ("月→。", Y)):
        share_table(label, q)
    print("  the floor, how it is spread over the occurrences")
    cv = {}
    for label, q in (("愛→你", A), ("疼→你", Te), ("月→。", Y)):
        z = q["F"].quantile(torch.tensor([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], dtype=F64)).tolist()
        cv[label] = float(q["F"].std() / q["F"].mean())
        print(f"  {label}: mean {100 * float(q['F'].mean()):.1f}%, standard deviation {100 * float(q['F'].std()):.1f} points, "
              f"over mean {cv[label]:.3f}; percentiles 5 10 25 50 75 90 95: " + " ".join(f"{100 * e:.1f}%" for e in z))
    dF = R["疼→你"]["F"] - R["愛→你"]["F"]
    print(f"  疼's floor minus 愛's: {dF.pts()} points; 疼's copy share minus 愛's {(R['疼→你']['share'] - R['愛→你']['share']).pts()} points; "
          f"月→。 minus 愛→你 {(R['月→。']['share'] - R['愛→你']['share']).pts()} points")
    print("  月 and its followers from D14's test, plus 你 (all 月 she wrote)")
    for c in yue_rows:
        row(f"月→{show(c)}", summary(bt, {**Y, **Ymore[c]}))
    print("  written after 月: " + ", ".join(f"{show(i)} {100 * float(n) / float(wrote[YUE]):.1f}%"
                                           for n, i in zip(*pairs[YUE].topk(8))))

    # ---------------------------------------------------------------- H1
    hdr("H1. SHE MOSTLY KNOWS IT")
    sA = A["C"] / (A["V"] + A["C"])
    pooled, small = R["愛→你"]["share"], bt.mean(A["g"], (sA < 0.5).double())
    h1 = pooled.v < 1 / 3 and small.v >= 0.75
    print(f"  pooled copy share {pooled.pct()} (bar: below 33.3%){straddles(pooled, 1 / 3)}")
    print(f"  copy share below 1/2 at {small.pct()} of all 愛 (bar: 75% or more){straddles(small, 0.75)}")
    print(f"H1 passes: {h1}")

    # ---------------------------------------------------------------- S2
    hdr("S2. BY WHAT IS ON THE PAGE: 愛→你")
    RC = [summary(bt, pick(A, cl == k)) for k in range(4)]
    for k, r in enumerate(RC):
        row(CLASSES[k], r)
    print("  share of all 愛: " + ", ".join(f"{CLASSES[k]} {100 * RC[k]['n'] / len(cl):.1f}%" for k in range(4)))
    print("  by number of 愛你 on the page")
    for k in range(5):
        mask = A["nXY"] == k if k < 4 else A["nXY"] >= 4
        row(f"{k}{'+' if k == 4 else ''} 愛你", summary(bt, pick(A, mask)))
    print("  by whether 你 is on the page at all")
    row("no 你 yet", summary(bt, pick(A, A["nY"] == 0)))
    row("你, but no 愛你", summary(bt, pick(A, (A["nY"] > 0) & (A["nXY"] == 0))))
    print("  what the pointer holds after 愛 (share of the copy budget): 你 of an earlier 愛你, any other 你, 我, 。, the rest")
    for k in range(4):
        q = pick(A, cl == k)
        e = bt.sums(q["g"], q["Cind"], q["C"] - q["Cind"], q["Cme"], q["Cstop"], q["B"])
        rest = e[4] - e[0] - e[1] - e[2] - e[3]
        print(f"    {CLASSES[k]:8s} " + ", ".join((z / e[4]).pct() for z in (*e[:4], rest)))
    print("  疼→你 and 月→。 by the same four classes (first, never followed by Y, once, twice or more)")
    for label, q in (("疼→你", Te), ("月→。", Y)):
        kl = classes(q)
        for k, nm in enumerate(("first", "never", "once", "twice+")):
            if int((kl == k).sum()) >= 20:
                row(f"{label} {nm}", summary(bt, pick(q, kl == k)))

    # ---------------------------------------------------------------- H2
    hdr("H2. IS THE FLOOR STABLE?")
    p10, med = bt.quantile(A["g"], A["F"], 0.1), bt.quantile(A["g"], A["F"], 0.5)
    ra = p10 / med
    h2a = ra.v >= 0.5
    print(f"  (a) floor of 你 after 愛: 10th percentile {p10.pct()}, median {med.pct()}, ratio {ra.s()} (bar: 0.5){straddles(ra, 0.5)} -> {h2a}")
    allF = R["愛→你"]["F"]
    dev = [r["F"] - allF for r in RC]
    h2b = all(abs(d.v) < 0.05 for d in dev)
    print(f"  (b) mean floor over all 愛 {allF.pct()}; by class, minus that:")
    for k, d in enumerate(dev):
        print(f"      {CLASSES[k]:8s} {RC[k]['F'].pct()}  {d.pts()} points{straddles(d, 0.05, -0.05)}")
    print(f"      all within 5 points -> {h2b}")
    h2 = h2a and h2b
    print(f"H2 passes: {h2}")

    # ---------------------------------------------------------------- H3
    hdr("H3. DOES THE FLOOR PREDICT THE CUT? (her odds: temperature 0.85, ＊ removed)")
    print("  (a) mean floor on pages written with the pointer, against how often 你 follows 愛 on pages written without it")
    h3a = True
    for k in range(4):
        q, z = pick(A, cl == k), pick(Aoff, cl_off == k)
        f, seen, foff = bt.mean(q["g"], q["offY"]), bo.mean(z["g"], (z["nxt"] == NI).double()), bo.mean(z["g"], z["offY"])
        d = f - seen
        h3a &= abs(d.v) < 0.05
        print(f"      {CLASSES[k]:8s} n {len(q['g']):6d} / {len(z['g']):6d}   floor {f.pct()}   written {seen.pct()}   difference {d.pts()} points"
              f"{straddles(d, 0.05, -0.05)}   (floor on those pages {foff.pct()})")
    f, seen = bt.mean(A["g"], A["offY"]), bo.mean(Aoff["g"], (Aoff["nxt"] == NI).double())
    print(f"      all      n {len(A['g']):6d} / {len(Aoff['g']):6d}   floor {f.pct()}   written {seen.pct()}   difference {(f - seen).pts()} points")
    print(f"      all four within 5 points -> {h3a}")
    ones = torch.ones_like(A["V"])
    sw, swf, son, sn, cnt = bt.sums(A["g"], A["w"], A["w"] * A["offY"], A["onY"], ones, (A["nxt"] == NI).double())
    offcnt, offn = bo.sums(Aoff["g"], (Aoff["nxt"] == NI).double(), torch.ones_like(Aoff["V"]))
    pred, wrote_on, wrote_off = swf / N_ON, cnt / N_ON, offcnt / N_OFF
    rp, ro = pred / wrote_on, wrote_off / wrote_on
    d06 = 1.911 / 1.483
    print(f"  (b) 愛你 per poem: written with the pointer {wrote_on.s()} (sum of her odds {(son / N_ON).s()}), "
          f"written without {wrote_off.s()}")
    print(f"      predicted without, from pages written with it: {pred.s()}")
    print(f"      ratio predicted {rp.s()}, seen in the new poems {ro.s()}, D06 {d06:.3f} (1.911 / 1.483)")
    q1, q2 = rp / ro, rp / d06
    h3b = abs(q1.v - 1) < 0.1 and abs(q2.v - 1) < 0.1
    print(f"      predicted over seen {q1.s()}, over D06 {q2.s()} (bar: within 10%){straddles(q1, 0.9, 1.1)} -> {h3b}")
    h3 = h3a and h3b
    print(f"H3 passes: {h3}")

    # ---------------------------------------------------------------- H4
    hdr("H4. VGEL'S CASE: two or more 愛你 on the page, against the first 愛")
    cr, fd = RC[3]["C"] / RC[0]["C"], RC[3]["F"] - RC[0]["F"]
    h4a, h4b = cr.v >= 2, abs(fd.v) < 0.05
    print(f"  copied part {RC[0]['C'].pct()} -> {RC[3]['C'].pct()}, times {cr.s(1)} (bar: 2) -> {h4a}")
    print(f"  floor {RC[0]['F'].pct()} -> {RC[3]['F'].pct()}, {fd.pts()} points (bar: within 5){straddles(fd, 0.05, -0.05)} -> {h4b}")
    print(f"  effect of the pointer {RC[0]['eff'].pts()} -> {RC[3]['eff'].pts()} points; P {RC[0]['P'].pct()} -> {RC[3]['P'].pct()}, "
          f"{(RC[3]['P'] - RC[0]['P']).pts()} points; vocabulary part {RC[0]['V'].pct()} -> {RC[3]['V'].pct()}")
    h4 = h4a and h4b
    print(f"H4 passes: {h4}")

    # ---------------------------------------------------------------- verdict
    hdr("VERDICT (rules from PREREG.md)")
    verdict = ("REFUTED" if not h1 or not (h2 or h3) else "SUPPORTED" if h1 and h2 and h3 and h4 else "PARTIALLY SUPPORTED")
    print(f"  H1 she mostly knows it: {h1}\n  H2 the floor is stable: {h2} (spread {h2a}, history {h2b})\n"
          f"  H3 the floor predicts the cut: {h3} (by class {h3a}, in total {h3b})\n"
          f"  H4 vgel's case, the echo changes and the floor does not: {h4} (echo {h4a}, floor {h4b})")
    print(f"  verdict: {verdict}")
    print("  repeat on halves of the poems")
    for name, half in (("poems 1..half", A["g"] < N_ON // 2), ("poems half+1..all", A["g"] >= N_ON // 2)):
        q = pick(A, half)
        k_ = classes(q)
        s_ = q["C"] / (q["V"] + q["C"])
        fk = [float(q["F"][k_ == k].mean()) for k in range(4)]
        ck = [float(q["C"][k_ == k].mean()) for k in (0, 3)]
        r_ = float(q["F"].quantile(0.1) / q["F"].quantile(0.5))
        print(f"    {name:18s} pooled copy share {100 * float(q['C'].sum() / (q['V'] + q['C']).sum()):.1f}%, below 1/2 at "
              f"{100 * float((s_ < 0.5).double().mean()):.1f}%; floor ratio {r_:.3f}; floor by class "
              + " ".join(f"{100 * z:.1f}%" for z in fk) + f" (all {100 * float(q['F'].mean()):.1f}%); copied part times {ck[1] / ck[0]:.1f}")

    # ---------------------------------------------------------------- S3
    hdr("S3. WHAT MOVES THE FLOOR UNDER 你 AFTER 愛?")
    n_before = torch.bincount(A["prv"], minlength=V)
    prev = torch.where(n_before[A["prv"]] >= 50, A["prv"], torch.tensor(-1))
    groups = {"the character before": prev, "history class": cl, "number of 愛你 (0..4+)": A["nXY"].clamp_max(4),
              "place in the poem (tens)": A["t"] // 10, "distance from the last ~": bucket(A["depth"], [2, 5, 10, 20, 40]),
              "character before x history": (prev + 1) * 4 + cl}
    P_ = A["V"] + A["C"]
    print(f"  share of the variance that goes with it      floor    copied part    P")
    for name, grp in groups.items():
        pad = name + " " * (40 - len(name) - sum(ord(ch) > 0x2E80 for ch in name))
        print(f"  {pad} {eps2(A['F'], grp):8.3f} {eps2(A['C'], grp):12.3f} {eps2(P_, grp):8.3f}")
    vF, vE, cov = float(A["F"].var()), float((P_ - A["F"]).var()), float(torch.stack([A["F"], P_ - A["F"]]).cov()[0, 1])
    print(f"  variance of P = floor {vF / float(P_.var()):.2f} + effect of the pointer {vE / float(P_.var()):.2f} + 2 x covariance "
          f"{2 * cov / float(P_.var()):.2f}; standard deviations: floor {100 * vF ** 0.5:.1f}, effect {100 * vE ** 0.5:.1f}, P {100 * float(P_.std()):.1f} points")
    print("  by the character before 愛 (ten most common)")
    for c in n_before.topk(10).indices.tolist():
        q = pick(A, A["prv"] == c)
        r = summary(bt, q)
        alt = Counter(show(i) for i in q["top"].tolist()).most_common(3)
        row(f"{show(c)}愛", r, 8)
        print(f"          floor 10th percentile {100 * float(q['F'].quantile(0.1)):.1f}%, sd {100 * float(q['F'].std()):.1f}; 我 {100 * float(q['Fme'].mean()):.1f}%, 。 "
              f"{100 * float(q['Fstop'].mean()):.1f}%; the vocabulary's first choice: " + ", ".join(f"{a_} {100 * n_ / len(q['g']):.0f}%" for a_, n_ in alt))
    low = A["F"] < med.v / 2
    print(f"  where the floor is under half its median ({100 * float(low.double().mean()):.1f}% of 愛): character before "
          + ", ".join(f"{show(i)} {100 * n_ / int(low.sum()):.1f}%" for i, n_ in Counter(A["prv"][low].tolist()).most_common(6))
          + "; the vocabulary's first choice " + ", ".join(f"{show(i)} {100 * n_ / int(low.sum()):.1f}%" for i, n_ in Counter(A["top"][low].tolist()).most_common(5)))
    # same character before and same ten characters of the poem, two+ against first
    key = prev * 100 + A["t"] // 10
    for lab, hi, lo in (("two+ against first", 3, 0), ("one against first", 2, 0)):
        w_, d_f, d_c, d_p = 0, 0.0, 0.0, 0.0
        for z in key[cl == hi].unique().tolist():
            a_, b_ = (key == z) & (cl == hi), (key == z) & (cl == lo)
            if int(b_.sum()) >= 5:
                n_ = int(a_.sum())
                w_ += n_
                d_f += n_ * float(A["F"][a_].mean() - A["F"][b_].mean())
                d_c += n_ * float(A["C"][a_].mean() - A["C"][b_].mean())
                d_p += n_ * float(P_[a_].mean() - P_[b_].mean())
        w_ = max(w_, 1)
        print(f"  {lab}, same character before and same ten places of the poem: floor {100 * d_f / w_:+.1f} points, copied part "
              f"{100 * d_c / w_:+.1f}, P {100 * d_p / w_:+.1f} ({w_} of {int((cl == hi).sum())} matched)")

    # ---------------------------------------------------------------- S4
    hdr(f"S4. IS THAT STABLE? The same for every character she wrote at least {COMMON} times, with its most common follower")
    rows = []
    for c in range(V):
        mask = wrt & (S["cur"] == c)
        if int(mask.sum()) >= COMMON:
            q = pick(S, mask)
            rows.append((c, int(mask.sum()), float(q["F"].mean()), float(q["F"].std() / q["F"].mean()),
                         float(q["F"].quantile(0.1) / q["F"].quantile(0.5)), float(q["C"].sum() / (q["V"] + q["C"]).sum()),
                         float((q["V"] + q["C"] - q["F"]).mean())))
    K_ = len(rows)
    by = lambda j, rev=False: [r[0] for r in sorted(rows, key=lambda r: r[j], reverse=rev)]  # noqa: E731
    rk = {name: by(j, rev) for name, j, rev in (("sd/mean", 3, False), ("p10/median", 4, True), ("copy share", 5, False), ("floor", 2, True))}
    for name, order in rk.items():
        print(f"  {name}: of {K_} characters, 愛 has rank {order.index(AI) + 1}" + (f", 疼 {order.index(TENG) + 1}" if TENG in order else "")
              + (f", 月 {order.index(YUE) + 1}" if YUE in order else "") + "; first eight "
              + " ".join(f"{show(c)}{show(follow[c])}" for c in order[:8]))
    st = torch.tensor([r[2:] for r in rows], dtype=F64)
    print(f"  the middle character: floor {100 * float(st[:, 0].median()):.1f}%, sd/mean {float(st[:, 1].median()):.3f}, 10th percentile/median "
          f"{float(st[:, 2].median()):.3f}, pooled copy share {100 * float(st[:, 3].median()):.1f}%, effect {100 * float(st[:, 4].median()):+.1f} points")
    big = [r for r in rows if r[2] >= 0.4]
    print(f"  among the {len(big)} with a mean floor of 40% or more: 愛 rank {[r[0] for r in sorted(big, key=lambda r: r[3])].index(AI) + 1 if AI in [r[0] for r in big] else '-'} by sd/mean")
    print("     " + "  ".join(f"{show(r[0])}{show(follow[r[0]])} {100 * r[2]:.0f}% {r[3]:.2f}" for r in sorted(big, key=lambda r: r[3])))
    print(f"  pointer raises the follower on average in {sum(r[6] > 0 for r in rows)} of {K_} characters")

    # ---------------------------------------------------------------- S5
    hdr("S5. HOW SPECIAL IS THE POSTER?")
    two = pick(A, cl == 3)
    start2 = []
    for g_, t_ in zip(two["g"].tolist(), two["t"].tolist()):
        r_ = on_ids[g_, :t_].tolist()
        st_ = [j for j in range(t_ - 1) if r_[j] == AI and r_[j + 1] == NI]
        start2.append(t_ - st_[-2])
    start2 = torch.tensor(start2)
    tight = pick(two, start2 <= 10)
    exact = pick(two, torch.tensor([text(on_ids[g_, max(0, t_ - 6):t_]) == "愛你。愛你。" for g_, t_ in zip(two["g"].tolist(), two["t"].tolist())]))
    row("tight refrain (last 10)", summary(bt, tight))
    row("looser", summary(bt, pick(two, start2 > 10)))
    if len(exact["g"]) >= 5:
        row("愛你。愛你。愛, as on it", summary(bt, exact))
    for name, q in (("two+", two), ("tight refrain", tight)):
        s_ = q["C"] / (q["V"] + q["C"])
        pr = {"P": q["V"] + q["C"], "V": q["V"], "C": q["C"], "copy share": s_, "B": q["B"], "floor": q["F"]}
        vals = {"P": poster["P"], "V": poster["V"], "C": poster["C"], "copy share": poster["share"], "B": poster["B"], "floor": poster["F"]}
        print(f"  the poster among {len(s_)} {name}: " + ", ".join(
            f"{k_} {100 * vals[k_]:.1f}% is above {100 * float((z < vals[k_]).double().mean()):.1f}%" for k_, z in pr.items()))
    print(f"  copies outweigh the vocabulary at {100 * float((two['C'] > two['V']).double().mean()):.1f}% of two+, "
          f"{100 * float((tight['C'] > tight['V']).double().mean()):.1f}% of tight refrains, "
          f"{100 * float((A['C'] > A['V']).double().mean()):.1f}% of all 愛")
    share_table("two+", two)

    # ---------------------------------------------------------------- S6, S7
    hdr("S6. PLANTED REFRAIN: the six characters before a first 愛 overwritten")
    cand = pick(A, (cl == 0) & (A["t"] >= 10))
    o = torch.randperm(len(cand["g"]), generator=rng(3))[:PLANT_N]
    gs, ts = cand["g"][o], cand["t"][o]
    base = on_ids[gs].clone()
    ver = {"as written": base}
    for lab in ("愛你。愛你。", "愛我。愛我。", "唱你。唱你。"):
        p_ = base.clone()
        for j, ch in enumerate(m.encode(lab)):
            p_[torch.arange(len(gs)), ts - 6 + j] = ch
        ver[lab] = p_
    G6 = paired_table("first 愛 at place 10 or later, one per poem", ver, ts)
    a_, b_, c_ = (G6[k_] for k_ in ("愛你。愛你。", "愛我。愛我。", "唱你。唱你。"))
    print(f"  floor of 你 with 愛你。愛你。 minus with 愛我。愛我。: {(a_['F'] - b_['F']).pts()} points; minus with 唱你。唱你。: {(a_['F'] - c_['F']).pts()} points")
    print(f"  P of 你 with 愛你。愛你。 minus with 愛我。愛我。: {(a_['P'] - b_['P']).pts()} points; minus with 唱你。唱你。: {(a_['P'] - c_['P']).pts()} points")

    hdr("S7. REFRAIN REWRITTEN: every earlier 愛你 on a two+ page turned into something else")
    o = torch.randperm(len(two["g"]), generator=rng(4))
    seen_, keep = set(), []
    for i in o.tolist():
        if int(two["g"][i]) not in seen_:
            seen_.add(int(two["g"][i]))
            keep.append(i)
    keep = torch.tensor(keep)
    gs, ts = two["g"][keep], two["t"][keep]
    base = on_ids[gs].clone()
    is_pair = torch.zeros_like(base, dtype=torch.bool)
    is_pair[:, :-1] = (base[:, :-1] == AI) & (base[:, 1:] == NI)
    is_pair &= torch.arange(LEN + 1)[None] < ts[:, None]                # the 愛 of every earlier 愛你
    to_me, to_give = base.clone(), base.clone()
    to_give[is_pair] = GEI
    to_me[:, 1:][is_pair[:, :-1]] = WO
    G7 = paired_table("one two+ 愛 per poem", {"as written": base, "愛你 -> 愛我": to_me, "愛你 -> 給你": to_give}, ts)
    for lab in ("愛你 -> 愛我", "愛你 -> 給你"):
        z = G7[lab]
        cut = Est(1.0, torch.ones(BOOT, dtype=F64)) - z["C"] / G7["as written"]["C"]
        print(f"  {lab}: copied part of 你 falls by {cut.pct()}; floor moves {(z['F'] - G7['as written']['F']).pts()} points; "
              f"P moves {(z['P'] - G7['as written']['P']).pts()} points")

    # ---------------------------------------------------------------- S8
    hdr("S8. WHERE D06'S RISE COMES FROM (her odds)")
    tot_on = bt.mean(A["g"], A["onY"])
    print(f"  你 after 愛 on pages written with the pointer: {tot_on.pct()} with it, {f.pct()} floor")
    for k in range(4):
        q = pick(A, cl == k)
        e = bt.mean(q["g"], q["offY"] - q["onY"])
        num, den = bt.sums(A["g"], (A["offY"] - A["onY"]) * (cl == k), ones)
        print(f"      {CLASSES[k]:8s} {100 * len(q['g']) / len(cl):5.1f}% of 愛, floor minus odds with the pointer {e.pts()} points, adds {(num / den).pts()}")
    lp = rp.ln()
    more_ai = (sw / sn).ln()
    more_ni = lp - more_ai
    print(f"  predicted rise, ln {lp.s(3, '+')} = more 愛 {more_ai.s(3, '+')} + more 你 after it {more_ni.s(3, '+')}; share of 你 {(more_ni / lp).s(2)}")
    print(f"  the floor under 你 alone predicts a ratio of {(swf / sw * sn / cnt).s()}, the floor under 愛 alone {(sw / sn).s()}, both {rp.s()}")
    per_on, per_off = sn / N_ON, offn / N_OFF
    obs_ai, obs_ni = (per_off / per_on).ln(), ((offcnt / offn) / (cnt / sn)).ln()
    print(f"  as written: 愛 per poem {per_on.s()} with, {per_off.s()} without; rise ln {ro.ln().s(3, '+')} = more 愛 {obs_ai.s(3, '+')} + more 你 after it "
          f"{obs_ni.s(3, '+')}; share of 你 {(obs_ni / ro.ln()).s(2)}")
    print("  who gets the pages without the pointer: share of 愛 by class with / without: "
          + ", ".join(f"{CLASSES[k]} {100 * float((cl == k).double().mean()):.1f}% / {100 * float((cl_off == k).double().mean()):.1f}%" for k in range(4)))

    # ---------------------------------------------------------------- for verify.py
    hdr(f"SUBSET for verify.py: the first {SUBSET} poems")
    for lab, q in (("愛→你", A), ("疼→你", Te), ("月→。", Y)):
        q = pick(q, q["g"] < SUBSET)
        print(f"  {lab} n {len(q['g'])} V {float(q['V'].mean()):.6f} C {float(q['C'].mean()):.6f} B {float(q['B'].mean()):.6f} F {float(q['F'].mean()):.6f}")
    q = pick(A, A["g"] < SUBSET)
    for k in range(4):
        z = pick(q, classes(q) == k)
        print(f"  愛→你 {CLASSES[k]} n {len(z['g'])} V {float(z['V'].mean()):.6f} C {float(z['C'].mean()):.6f} F {float(z['F'].mean()):.6f}")

    need(sha256() == SHA, "weights changed")
    print(f"\nweights sha256 at the end: {sha256()} (unchanged)")
    print(f"runtime {time.time() - T0:.0f} s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    print("END OF OUTPUT")


def followup():
    """EXPLORATORY, added after the full run. Its own poems, no weight in the verdict."""
    t1 = time.time()
    hdr("EXPLORATORY — added after the full run (PREREG.md, Deviations); no effect on the verdict")
    need(sha256() == SHA, "weights sha256")
    n, first = (300, FIRST_SEED) if SMOKE else (4000, FIRST_SEED + N_ON)
    ids = corpus("new", n, True, first)
    follow = torch.full((V,), NI)
    follow[YUE] = STOP
    gap = [0.0, 0.0]
    S, _ = steps(ids, follow, gap)
    need(max(gap) < 1e-9, "reader differs from stock")
    print(f"{n} new poems written with the pointer, seeds {first}..{first + n - 1}; reader against stock {max(gap):.1e}")
    bt = Boot(n, 11)
    A = pick(S, (S["t"] >= 1) & (S["cur"] == AI))
    cl = classes(A)

    print("\nE4. the main numbers again, on the new poems")
    r = summary(bt, A)
    row("愛→你", r)
    for k in range(4):
        q = pick(A, cl == k)
        r = summary(bt, q)
        row(CLASSES[k], r)
        cost = r["F"] - r["V"]
        print(f"      copies bring {(r['C']).pts()} points and cost {cost.pts()}; share of the copies that is 你 {(r['C'] / r['B']).pct()}")
    ra = bt.quantile(A["g"], A["F"], 0.1) / bt.quantile(A["g"], A["F"], 0.5)
    print(f"  floor, 10th percentile over median {ra.s()}")
    print(f"  你 is the vocabulary's first choice at {bt.mean(A['g'], (A['top'] == NI).double()).pct()} of all 愛, "
          f"我 at {bt.mean(A['g'], (A['top'] == WO).double()).pct()}, 。 at {bt.mean(A['g'], (A['top'] == STOP).double()).pct()}")

    print("\nE2. what sets the floor of 你 after 愛?")
    g_, t_ = A["g"].tolist(), A["t"].tolist()
    rows = ids.tolist()
    ends, people = set(m.encode("~。，？！\n ")), set(m.encode("妳我你她他吾汝君誰人"))
    subj, two = [], []
    for a_, b_ in zip(g_, t_):
        r_ = rows[a_]
        two.append((r_[b_ - 2] if b_ >= 2 else 0) * V + r_[b_ - 1])
        j, who = b_ - 1, 0
        while j >= 0 and r_[j] not in ends:
            if r_[j] in people:
                who = 1 if r_[j] == WO else 2 if r_[j] == NI else 3
                break
            j -= 1
        subj.append(who)
    subj, two = torch.tensor(subj), torch.tensor(two)
    least = 5 if SMOKE else 20
    one_ = torch.where(torch.bincount(A["prv"], minlength=V)[A["prv"]] >= least, A["prv"], torch.tensor(-1))
    n_two = torch.bincount(two, minlength=V * V)[two]
    two_ = torch.where(n_two >= least, two, -2 - one_)   # rare pairs fall back on the character before alone
    P_ = A["V"] + A["C"]
    print("  share of the variance that goes with it      floor    copied part    P")
    for name, grp in (("the character before", one_), ("the two characters before", two_), ("the subject", subj),
                      ("subject and character before", (one_ + 1) * 4 + subj), ("history class", cl),
                      ("two characters before x history", (two_ + 400) * 4 + cl)):
        print(f"  {name:40s} {eps2(A['F'], grp):8.3f} {eps2(A['C'], grp):12.3f} {eps2(P_, grp):8.3f}")
    print("  by the subject in the same clause: floor of 你, floor of 我, 你 as the vocabulary's first choice, P of 你")
    for k, nm in enumerate(("nobody", "我", "你", "someone else")):
        q = pick(A, subj == k)
        if len(q["g"]) >= 10:
            print(f"    {nm:12s} {100 * len(q['g']) / len(subj):5.1f}% of 愛   floor 你 {bt.mean(q['g'], q['F']).pct()} (sd {100 * float(q['F'].std()):.1f})   "
                  f"floor 我 {bt.mean(q['g'], q['Fme']).pct()}   first choice 你 {100 * float((q['top'] == NI).double().mean()):.1f}%   "
                  f"P {bt.mean(q['g'], q['V'] + q['C']).pct()}")
    for ch in "也還":
        c_ = m.id[ch]
        print(f"    {ch}愛: " + "; ".join(
            f"subject {nm} n {int(((subj == k) & (A['prv'] == c_)).sum())} floor 你 {100 * float(A['F'][(subj == k) & (A['prv'] == c_)].mean()):.1f}%"
            for k, nm in enumerate(("nobody", "我", "你", "someone else")) if int(((subj == k) & (A['prv'] == c_)).sum()) >= 10))

    print("\nE1. does the vocabulary lean away from what was just said? 愛X。愛X。 planted before a first 愛")
    cand = pick(A, (cl == 0) & (A["t"] >= 10))
    k_ = 60 if SMOKE else 500
    o = torch.randperm(len(cand["g"]), generator=rng(5))[:k_]
    gs, ts = cand["g"][o], cand["t"][o]
    xs = "你我妳她他君誰人花春"
    cs = m.encode(xs)
    fl, full = [], []
    for ch in xs:
        p_ = ids[gs].clone()
        for j, c_ in enumerate(m.encode(f"愛{ch}。愛{ch}。")):
            p_[torch.arange(len(gs)), ts - 6 + j] = c_
        z = read_at(p_, ts, cs)
        full.append(torch.stack([z[:, 3 * i] + z[:, 3 * i + 1] for i in range(len(cs))], 1))
        fl.append(torch.stack([z[:, 3 * i + 2] for i in range(len(cs))], 1))
    fl, full = torch.stack(fl), torch.stack(full)         # [refrain X, page, follower Y]
    b5, pg = Boot(len(gs), 13), torch.arange(len(gs))
    print(f"  {len(gs)} new pages; floor (vocabulary alone) and P (with the pointer) of X after its own refrain, over the mean after the other nine")
    below = 0
    for i, ch in enumerate(xs):
        res = []
        for M in (fl, full):
            own, oth = M[i, :, i], (M[:, :, i].sum(0) - M[i, :, i]) / (len(xs) - 1)
            a_, b_ = b5.sums(pg, own, oth)
            res.append((a_ / len(gs), b_ / len(gs), a_ / b_))
        below += res[0][2].v < 1
        print(f"    {ch}  floor {100 * res[0][0].v:5.2f}% against {100 * res[0][1].v:5.2f}%, ratio {res[0][2].s(2)}     "
              f"P {100 * res[1][0].v:5.2f}% against {100 * res[1][1].v:5.2f}%, ratio {res[1][2].s(2)}")
    print(f"  floor ratio below 1 for {below} of {len(xs)}")

    print("\nE3. how firm is D06's ratio? Its 180 poems each way (seeds 21..200), poems resampled")
    s_ = list(range(21, 41 if SMOKE else 201))
    a_, b_ = (torch.tensor([float(m.decode(r).count("愛你")) for r in many(s_, pt).tolist()]) for pt in (True, False))
    b6 = Boot(len(s_), 17)
    x_, y_ = b6.sums(torch.arange(len(s_)), a_, b_)
    print(f"  愛你 per poem {(x_ / len(s_)).s()} and {(y_ / len(s_)).s()}, ratio {(y_ / x_).s()}")

    need(sha256() == SHA, "weights changed")
    print(f"\nweights sha256 after the follow-up: unchanged; runtime {time.time() - t1:.0f} s, peak memory "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    print("END OF FOLLOW-UP")


if __name__ == "__main__":
    try:
        followup() if "--followup" in sys.argv else main()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the run command
        sys.exit(1)
