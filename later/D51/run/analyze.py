"""D51 — line-end sound geometry, conditional (run 20261225-wave7-D51). Rules: PREREG.md beside this file.

    python analyze.py --probe      timing of the generator; prints no text and no measure
    python analyze.py --smoke      the whole script on throwaway poems, for debugging
    python analyze.py              the run
    python analyze.py --explore    only the EXPLORATORY part, on the saved poems (added after the verdict)
    python analyze.py --explore2   only its second round, E5
    python analyze.py --explore3   only its third round, E6
    python analyze.py --explore4   only E7, numbers for the brief
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time
import traceback
import warnings
from collections import Counter

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D12, D15, D28, D42 = (os.path.join(LANE, "runs", x) for x in (
    "20261224-wave2-D12", "20261224-wave2-D15", "20261224-wave4-D28", "20261224-wave5-D42"))
sys.path[:0] = [LANE, D15]
from tools.common import WDIR, load, poem  # noqa: E402
from sounds import SPECIAL, load_table  # noqa: E402  (D15's pinyin, read only)

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
SMOKE, PROBE, EXPLORE, EXPLORE2, EXPLORE3, EXPLORE4 = (x in sys.argv for x in ("--smoke", "--probe", "--explore", "--explore2", "--explore3", "--explore4"))
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEED, F64 = 20261225, torch.float64
FIRST, FRESH_N = (9_800_001, 300) if SMOKE else (5_100_001, 10_000)
BOOT, SHUF, SWAPSHUF, PLANT = (60, 100, 20, 5) if SMOKE else (1000, 2000, 200, 100)
MIN_N = 20 if SMOKE else 200
BAR = 1.5
FULL = set("。？！\n~")
PARTICLES = "了呢啊呀嗎吧啦嘛也兮的著過麼"

m = load(threads=1)
V, W = m.vocab, m.W
CH = [i for i, c in enumerate(V) if c not in SPECIAL]       # the 376 Chinese characters
CI = {V[i]: k for k, i in enumerate(CH)}
K = len(CH)
CHT = torch.tensor(CH)


def hdr(s):
    print("\n" + "=" * 110 + f"\n{s}\n" + "=" * 110, flush=True)


def note(s):
    """progress goes to a file, the lane's run command throws stderr away"""
    if not SMOKE:
        with open(os.path.join(RUN, "progress.log"), "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {time.time() - T0:5.0f} s  {s}\n")


def gate(name, ok, more=""):
    print(f"{name}: {'OK' if ok else 'FAILED'}{'  ' + more if more else ''}", flush=True)
    if not ok:
        print(f"PREREGISTERED VERDICT: BLOCKED ({name})")
        sys.exit(1)


def gen(salt):
    return torch.Generator().manual_seed(SEED + salt)


def sha():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def show(s):
    return s.replace("\n", "⏎").replace(" ", "␣")


# ====================================================================== the two ways to count a rhyme
PY = load_table()
CLASSES = sorted({PY[V[i]]["r18"] for i in CH})
CLS = torch.tensor([CLASSES.index(PY[V[i]]["r18"]) for i in CH])
SHEET = torch.zeros(K, 32, dtype=F64)                       # the sheet D15 recovered: character x rows 96-127
for line in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
    cell = line.rstrip("\n").split("\t")
    if not line.startswith("# ") and cell[0] in CI:
        for part in cell[3].split():
            r, v = part.split(":")
            SHEET[CI[cell[0]], int(r) - 96] = float(v)
HAS_ROW = (SHEET[:, :19] == 1).any(1)
ROW = torch.where(HAS_ROW, SHEET[:, :19].argmax(1), torch.tensor(19))   # 19 = 兒 而 耳 二, no row of their own
COUNTS = {"classes": CLS, "rows": ROW}
ISPART = torch.tensor([V[i] in PARTICLES for i in CH])
_u = W["descriptors"][96:][:, CH].T
_u = _u / _u.norm(dim=1, keepdim=True)
SIM = _u @ _u.T                                             # D15's graded measure
_s = SHEET[:, :31].clamp_min(0)
_shared = torch.minimum(_s[:, None], _s[None])              # smaller of the two weights, row by row
NEAR = (_shared[..., :19].amax(-1) >= _shared[..., 19:].amax(-1)) & (_shared[..., :19].amax(-1) > 0)
del _u, _s, _shared


# ====================================================================== writing poems
def batch(seeds, n=80, temp=0.85, pointer=True):
    """generate("~", n, temp, seed) for many seeds at once, keeping keys and values (after D08's fast_poems)."""
    B, width, half, nv = len(seeds), m.c["width"], m.c["width"] // 2, m.c["vocab"]
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, n + 1, dtype=torch.long)
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    keys = {k: torch.zeros(B, n, width, dtype=F64) for k in heads + ["pointer"]}
    vals = {k: torch.zeros(B, n, width, dtype=F64) for k in heads}
    before = {k: torch.zeros(B, half, dtype=F64) for k in keys}

    def score(h, name, index, t):
        k = h @ W[name + ".k"].T
        keys[name][:, t, :half], keys[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = h @ W[name + ".q"].T
        return (keys[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / width ** 0.5 + W[f"position.{index}"][t, :t + 1]

    for t in range(n):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(m.c["heads"]):
                name = f"layers.{l}.heads.{i}"
                a = score(h, name, i, t).softmax(-1)
                vals[name][:, t] = h @ W[name + ".v"].T
                add = add + (a[:, None] @ vals[name][:, :t + 1])[:, 0] @ W[name + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
            p = both[:, :nv].scatter_add(1, ids[:, :t + 1], both[:, nv:])
        else:
            p = logits.softmax(-1)
        lp = p.log()
        lp[:, 1] = -torch.inf                               # generate() never writes the unknown character
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return [m.decode(r) for r in ids.tolist()]


def many(first, n, size=250, **kw):
    return sum((batch(list(range(s, min(s + size, first + n))), **kw) for s in range(first, first + n, size)), [])


def saved(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(x) for x in f]


def fresh():
    path = os.path.join(RUN, "poems-fresh.jsonl.gz")
    if not SMOKE and os.path.exists(path):
        texts = saved(path)
        if len(texts) == FRESH_N:
            note("fresh poems read back")
            return texts
    texts = many(FIRST, FRESH_N)
    if not SMOKE:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts).encode("utf8"))
    note(f"{FRESH_N} fresh poems written")
    return texts


# ====================================================================== reading poems
PLACES = {"first": 1, "middle": 2, "final": 3, "tail": 4}


class Corpus:
    """Lines and stanzas by D15's rule, as flat tensors in reading order. commas=True: a comma ends a line too."""

    def __init__(self, texts, commas=False):
        breaks = FULL | set("，") if commas else FULL
        L, S = [], []                                       # stanza: poem, closed, number of lines, first line
        for p, t in enumerate(texts):
            cur, comma, inner, st, g = [], False, False, None, 0
            for pos, ch in enumerate(t):
                if ch in breaks:
                    if cur:
                        if st is None:
                            st = len(S)
                            S.append([p, 0, 0, len(L)])
                        L.append([p, st, S[st][2], g, cur[-1][1], cur[-1][0], len(cur), ch == "\n", inner,
                                  cur[0][1], cur[-2][1] if len(cur) > 1 else -1])
                        S[st][2] += 1
                        g += 1
                    elif ch == "\n" and st is not None:       # a break after 。 still sets the line off
                        L[-1][7] = True
                    cur, comma, inner = [], False, False
                    if ch == "~":
                        if st is not None:
                            S[st][1] = 1
                        st = None
                elif ch in CI:
                    inner = inner or comma                  # a comma with characters on both sides
                    cur.append((pos, CI[ch]))
                elif ch == "，" and cur:
                    comma = True
        self.P, self.texts = len(texts), texts
        L = torch.tensor(L)
        self.poem, self.st, self.j, self.g, self.c, self.pos, self.n, self.brk, self.comma, self.first, self.but1 = L.T.contiguous()
        self.brk, self.comma = self.brk.bool(), self.comma.bool()
        self.s_poem, self.s_closed, self.s_n, self.s_line = torch.tensor(S).T.contiguous()
        closed = torch.bincount(self.s_poem, weights=self.s_closed.double(), minlength=self.P).long()
        place, seen, last = [], 0, -1
        for p, c in zip(self.s_poem.tolist(), self.s_closed.tolist()):
            seen = seen if p == last else 0
            last = p
            seen += c
            k = int(closed[p])
            place.append(4 if not c else 0 if k < 2 else 1 if seen == 1 else 3 if seen == k else 2)
        self.s_place = torch.tensor(place)
        width = int(self.g.max()) + 1                       # all line-ends of a poem side by side, -1 where there is none
        self.ends = torch.full((self.P, width), -1)
        self.ends[self.poem, self.g] = self.c
        N = len(self.c)
        i = torch.arange(N)
        near = lambda d: i[:-d][self.st[:-d] == self.st[d:]]  # noqa: E731
        self.nx = near(1)                                   # neighbouring lines of one stanza: first line of the pair
        self.up = torch.where(self.j[self.nx] > 0, self.nx - 1, torch.tensor(-1))
        two = near(2)
        self.two = two[self.j[two] % 2 == 1]                # line 2 of 2 and 4, line 4 of 4 and 6, ...
        s = torch.arange(len(self.s_poem) - 1)
        s = s[(self.s_poem[:-1] == self.s_poem[1:]) & (self.s_closed[:-1] == 1)]
        end = self.s_line + self.s_n - 1
        c = s[self.s_closed[s + 1] == 1]
        self.closers = (end[c], end[c + 1])
        self.across = (end[s], self.s_line[s + 1])


def once(poem_, x, y, p=None):
    """first occurrence of every unordered pair in a poem (and per character two lines up, if given)"""
    key = (poem_ * K + torch.minimum(x, y)) * K + torch.maximum(x, y)
    if p is not None:
        key = key * K + p
    order = torch.argsort(key, stable=True)
    k = key[order]
    keep = torch.ones(len(k), dtype=torch.bool)
    keep[1:] = k[1:] != k[:-1]
    return order[keep].sort().values


class Cell:
    """The pairs of one pocket. hist: None, or True / False = the end above rhymed / did not rhyme with the one before it, which
    depends on the labels and is therefore decided when they are known. up: line two up, for the pockets of cut (b)."""

    def __init__(self, C, ix, iy, up=None, hist=None, chars=None, drop=None):
        c = C.c if chars is None else chars
        x, y = c[ix], c[iy]
        keep = (x != y) & (x >= 0) & (y >= 0)
        if drop is not None:
            keep &= ~drop[x.clamp_min(0)] & ~drop[y.clamp_min(0)]
        p = C.c[up] if up is not None else None
        if hist is not None:
            keep &= y != p
        ix, iy, x, y = ix[keep], iy[keep], x[keep], y[keep]
        p = p[keep] if p is not None else None
        k = once(C.poem[ix], x, y, p)
        self.ix, self.iy, self.x, self.y, self.poem = ix[k], iy[k], x[k], y[k], C.poem[ix][k]
        self.p, self.hist, self.P = p[k] if p is not None else None, hist, C.P

    def part(self, lo, hi):
        """the same pocket on poems lo..hi-1"""
        k = (self.poem >= lo) & (self.poem < hi)
        out = object.__new__(Cell)
        out.ix, out.iy, out.x, out.y, out.poem = self.ix[k], self.iy[k], self.x[k], self.y[k], self.poem[k] - lo
        out.p, out.hist, out.P = self.p[k] if self.p is not None else None, self.hist, hi - lo
        return out

    def members(self, lab):
        if self.hist is None:
            return slice(None)
        r = lab[self.p] == lab[self.x]
        return r if self.hist else ~r


NAMES = {"a1": "lines 1 and 2", "a2": "lines 2 and 3", "a3": "lines 3 and 4", "a4": "later lines", "a5": "last two lines of a closed stanza",
         "b1": "after a repeated end", "b2": "after a rhyme", "b3": "after neither",
         "c2": "stanza of 2 lines", "c3": "stanza of 3 lines", "c4": "stanza of 4 lines", "c5": "stanza of 5-6 lines", "c7": "stanza of 7+ lines",
         "d1": "first stanza", "d2": "middle stanzas", "d3": "final stanza", "d4": "open tail",
         "e1": "every second line", "e2": "lines set with breaks", "e3": "equally long lines", "e4": "couplets (comma in both)",
         "e5": "stanza end to stanza end", "e6": "across a ~"}


def selections(C):
    """pocket -> (first lines, second lines, lines two up or None, hist)"""
    i, up, st = C.nx, C.up, C.st[C.nx]
    j, n, closed, place = C.j[i], C.s_n[st], C.s_closed[st] == 1, C.s_place[st]
    rep = (up >= 0) & (C.c[up] == C.c[i])
    other = (up >= 0) & (C.c[up] != C.c[i])
    plain = lambda k: (i[k], i[k] + 1, None, None)  # noqa: E731
    out = {"a1": plain(j == 0), "a2": plain(j == 1), "a3": plain(j == 2), "a4": plain(j > 2),
           "a5": plain(closed & (n >= 3) & (j == n - 2)),
           "b1": (i[rep], i[rep] + 1, up[rep], None), "b2": (i[other], i[other] + 1, up[other], True), "b3": (i[other], i[other] + 1, up[other], False)}
    for key, k in (("c2", n == 2), ("c3", n == 3), ("c4", n == 4), ("c5", (n == 5) | (n == 6)), ("c7", n > 6)):
        out[key] = plain(closed & k)
    for key, k in zip(("d1", "d2", "d3", "d4"), PLACES.values()):
        out[key] = plain(place == k)
    out["e1"] = (C.two, C.two + 2, None, None)
    out["e2"] = plain(C.brk[i] & C.brk[i + 1])
    out["e3"] = plain((C.n[i] == C.n[i + 1]) & (C.n[i] >= 3))
    out["e4"] = plain(C.comma[i] & C.comma[i + 1])
    out["e5"] = (*C.closers, None, None)
    out["e6"] = (*C.across, None, None)
    return out


def crossings(C):
    """every crossing of two of the queue's cuts"""
    i, up, st = C.nx, C.up, C.st[C.nx]
    j, n, closed, place = C.j[i], C.s_n[st], C.s_closed[st] == 1, C.s_place[st]
    a = {"lines 1-2": j == 0, "lines 2-3": j == 1, "lines 3-4": j == 2, "later lines": j > 2}
    b = {"after a repeat": True, "after a rhyme": True, "after neither": True}
    c = {"2 lines": closed & (n == 2), "3 lines": closed & (n == 3), "4 lines": closed & (n == 4),
         "5-6 lines": closed & ((n == 5) | (n == 6)), "7+ lines": closed & (n > 6), "open": ~closed}
    d = {"first stanza": place == 1, "middle stanza": place == 2, "final stanza": place == 3}
    rep = (up >= 0) & (C.c[up] == C.c[i])
    other = (up >= 0) & (C.c[up] != C.c[i])
    out = {}
    for u, v in ((a, c), (a, d), (c, d)):
        for ku, su in u.items():
            for kv, sv in v.items():
                k = su & sv
                out[f"{ku}, {kv}"] = (i[k], i[k] + 1, None, None)
    for u in (a, c, d):
        for ku, su in u.items():
            for kv in b:
                k = su & (rep if kv == "after a repeat" else other)
                out[f"{ku}, {kv}"] = (i[k], i[k] + 1, up[k], None if kv == "after a repeat" else kv == "after a rhyme")
    return {k: s for k, s in out.items() if len(s[0])}


# ====================================================================== rates, chance, intervals
def resamples(P, R, salt):
    """poems x resamples: how often each poem is drawn"""
    g = gen(salt)
    return torch.stack([torch.bincount(torch.randint(P, (P,), generator=g), minlength=P).double() for _ in range(R)], 1).contiguous()


def level(cell, lab, w=None):
    """pairs, rhymes, rhymes expected if the second ends were dealt out again; one entry per column of w"""
    k = cell.members(lab)
    po, x, y = cell.poem[k], cell.x[k], cell.y[k]
    ban = cell.p[k] if cell.hist is not None else None
    hit = (lab[x] == lab[y]).double()
    R = 1 if w is None else w.shape[1]
    CX, CY, CP, H = (torch.zeros(K, R, dtype=F64) for _ in range(3)), None, None, torch.zeros(R, dtype=F64)
    CX, CY, CP = CX
    for i in range(0, len(x), 8192):
        s = slice(i, i + 8192)
        u = torch.ones(len(x[s]), 1, dtype=F64) if w is None else w[po[s]]
        CX.index_add_(0, x[s], u)
        CY.index_add_(0, y[s], u)
        H += hit[s] @ u
        if ban is not None:
            CP.index_add_(0, ban[s], u)
    n, same, G = CX.sum(0), (CX * CY).sum(0), int(lab.max()) + 1
    gx, gy = (torch.zeros(G, R, dtype=F64).index_add_(0, lab, z) for z in (CX, CY))
    num, den = (gx * gy).sum(0) - same, n * n - same
    if ban is not None:
        b = (CP * CY).sum(0)
        den = den - b
        if cell.hist:
            num = num - b
    return n, H, n * num / den.clamp_min(1)


def lt(h, e):
    return ((h + 0.5) / (e + 0.5)).log()


class Est:
    """tilt of one pocket under one count, with its standard error on the logarithm"""

    def __init__(self, cell, lab, w=None):
        n, h, e = level(cell, lab)
        self.n, self.h, self.e = int(n[0]), int(h[0]), float(e[0])
        self.rate, self.chance = (self.h / self.n, self.e / self.n) if self.n else (math.nan, math.nan)
        self.tilt = self.h / self.e if self.e else math.nan
        self.lt = float(lt(h, e)[0])
        if w is not None and self.n:
            _, h, e = level(cell, lab, w)
            self.draws = lt(h, e)
            self.se = float(self.draws.std())

    def ci(self, z=1.959964):
        return math.exp(self.lt - z * self.se), math.exp(self.lt + z * self.se)

    def text(self, z=1.959964):
        lo, hi = self.ci(z)
        return f"{self.tilt:.2f} [{lo:.2f}, {hi:.2f}]"


def shuffles(S, salt):
    """the 376 characters swap their labels; both counts with the same swap"""
    g = gen(salt)
    s = torch.stack([torch.randperm(K, generator=g) for _ in range(S)])
    return {k: v[s] for k, v in COUNTS.items()}


def shuffled(cell, labs):
    """log tilt under every shuffled labelling, and the plain tilt"""
    S, G = len(labs), int(labs.max()) + 1
    if cell.hist is None:
        key, cnt = torch.unique(torch.minimum(cell.x, cell.y) * K + torch.maximum(cell.x, cell.y), return_counts=True)
        u, v, cnt = key // K, key % K, cnt.double()
        small = labs.to(torch.int8)
        h = torch.cat([(small[i:i + 100][:, u] == small[i:i + 100][:, v]).double() @ cnt for i in range(0, S, 100)])
        cx, cy = (torch.bincount(z, minlength=K).double() for z in (cell.x, cell.y))
        gx, gy = (torch.zeros(S, G, dtype=F64).scatter_add_(1, labs, z.expand(S, K)) for z in (cx, cy))
        n, same = float(len(cell.x)), float(cx @ cy)
        e = n * ((gx * gy).sum(1) - same) / (n * n - same)
    else:
        hs, es = [], []
        for i in range(0, S, 50):
            la = labs[i:i + 50]
            lx, ly, lp = la[:, cell.x], la[:, cell.y], la[:, cell.p]
            mem = ((lp == lx) if cell.hist else (lp != lx)).double()
            cx, cy, cp = (torch.zeros(len(la), K, dtype=F64).scatter_add_(1, z.expand(len(la), -1), mem) for z in (cell.x, cell.y, cell.p))
            n, same, b = mem.sum(1), (cx * cy).sum(1), (cp * cy).sum(1)
            gx, gy = (torch.zeros(len(la), G, dtype=F64).scatter_add_(1, la, z) for z in (cx, cy))
            num = (gx * gy).sum(1) - same - (b if cell.hist else 0)
            hs.append((mem * (lx == ly)).sum(1))
            es.append(n * num / (n * n - same - b).clamp_min(1))
        h, e = torch.cat(hs), torch.cat(es)
    return lt(h, e), h / e.clamp_min(1e-9)


def far_share(C, cell, lab):
    """for each pair: share of rhymes with the first end among the line-ends three or more lines away in the same poem"""
    out = []
    g = torch.arange(C.ends.shape[1])
    for i in range(0, len(cell.x), 20000):
        s = slice(i, i + 20000)
        E = C.ends[C.poem[cell.ix[s]]]
        ok = (E >= 0) & ((g - C.g[cell.ix[s]][:, None]).abs() >= 3) & (g != C.g[cell.iy[s]][:, None]) & (E != cell.x[s][:, None])
        if cell.hist is not None:
            ok &= E != cell.p[s][:, None]
        h = ok & (lab[E.clamp_min(0)] == lab[cell.x[s]][:, None])
        out.append(torch.where(ok.any(1), h.sum(1) / ok.sum(1).clamp_min(1), torch.tensor(-1.0)))
    return torch.cat(out).double()


def near_far(C, cell, lab, w):
    """rate with the neighbour / rate with line-ends from elsewhere in the poem, and its plain 95% interval"""
    k = torch.zeros(len(cell.x), dtype=torch.bool)
    k[cell.members(lab)] = True
    sh = far_share(C, cell, lab)
    k &= sh >= 0
    hit = (lab[cell.x] == lab[cell.y]).double()[k]
    a, b = (torch.bincount(cell.poem[k], weights=z, minlength=cell.P) for z in (hit, sh[k]))
    r = float(a.sum() / b.sum())
    d = ((a @ w) / (b @ w)).log()
    se = float(d.std())
    return r, r * math.exp(-1.959964 * se), r * math.exp(1.959964 * se), float(hit.mean()), float(sh[k].mean())


# ====================================================================== gates
HAND = "~花落，水流。你聽。我的。愛了。~唱。唱。想\n~月色，天\n風水，年\n~也。\n來。\n在。白。月"
HAND_WANT = {"a1": "流聽 天年 也來", "a2": "聽的 唱想 來在", "a3": "的了 在白", "a4": "", "a5": "的了 唱想", "b1": "唱想", "b2": "在白",
             "b3": "聽的 的了 來在", "c2": "天年", "c3": "唱想", "c4": "流聽 聽的 的了", "c5": "", "c7": "", "d1": "流聽 聽的 的了",
             "d2": "唱想", "d3": "天年", "d4": "也來 來在 在白", "e1": "聽了 來白", "e2": "天年 也來", "e3": "天年", "e4": "天年",
             "e5": "了想 想年", "e6": "了唱 想天 年也"}


def gates():
    hdr("GATES")
    print("D51 — line-end sound geometry, conditional (run 20261225-wave7-D51)" + ("   SMOKE TEST" if SMOKE else ""))
    gate(f"G1 weights sha256 {SHA}", sha() == SHA)
    seeds = list(range(FIRST, FIRST + 12))
    gate("G2 batched generator equals stock generate() on 12 of the fresh seeds", batch(seeds) == [poem(m, s) for s in seeds])
    old = [x.rstrip("\n").replace("⏎", "\n") for x in open(os.path.join(D15, "corpus.txt"), encoding="utf8")]
    gate("G2 and on D15's 400 stock poems, seeds 1..400", many(1, 400) == old)
    C = Corpus(old)
    allp = lambda c: Cell(c, c.nx, c.nx + 1)  # noqa: E731

    def two(c):
        i = torch.arange(len(c.c) - 2)
        i = i[c.st[:-2] == c.st[2:]]
        return Cell(c, i, i + 2)

    def line(what, cell):
        e = Est(cell, CLS)
        print(f"   {what}: {e.n} pairs, {e.rate:.4f} rhyme, {e.rate - e.chance:+.4f} above chance")
        return f"{e.n}, {e.rate:.4f}, {e.rate - e.chance:+.4f}"
    got = [len(C.c), len(C.nx), int((C.c[C.nx] == C.c[C.nx + 1]).sum())]
    print(f"   D15's 400 poems: {got[0]} lines, {got[1]} neighbours, {got[2]} with the same character")
    gate("G3 D15, lines, neighbours, same character", got == [6091, 4291, 757])
    gate("G3 D15, neighbouring line-ends", line("D15's 400 poems", allp(C)) == "3168, 0.0616, +0.0033")
    gate("G3 D15, lines two apart", line("lines two apart", two(C)).startswith("2356, 0.0615"))
    gate("G3 D15, stanza ends", line("stanza ends", Cell(C, *C.closers)).startswith("927, 0.0658"))
    more = [x.rstrip("\n").replace("⏎", "\n") for x in open(os.path.join(D15, "corpus-fresh.txt"), encoding="utf8")]
    gate("G3 D15, its 1,600 fresh poems", line("its 1,600 fresh poems", allp(Corpus(more))).startswith("12672, 0.0656"))
    with gzip.open(os.path.join(D28, "cache", "poems-INTACT.tsv.gz"), "rt", encoding="utf8") as f:
        t28 = [x.split("\t")[1].replace("⏎", "\n") for x in f]
    e = Est(allp(Corpus(t28)), CLS)
    print(f"   D28's 4,000 poems: {e.n:,} pairs, {100 * e.rate:.2f}% rhyme, {100 * e.chance:.2f}% by chance")
    gate("G3 D28", f"{e.n:,} {100 * e.rate:.2f}% {100 * e.chance:.2f}%" == "31,785 6.05% 5.71%")
    # D15's swap on its own slots
    ends = Counter(C.c.tolist())
    seen, slots = set(), []
    for i in C.nx.tolist():
        p = int(C.poem[i])
        if int(C.j[i]) == 0 and p not in seen:
            seen.add(p)
            slots.append((p, (int(C.pos[i]),), int(C.pos[i + 1]), int(C.c[i])))
    pool = [c for c, k in ends.items() if k >= 5]
    subs = replacements(slots, pool, torch.Generator().manual_seed(20261224 + 8))
    Q = odds(old, slots, subs)
    a, b = pull(Q, subs, CLS)
    s, t = itself(Q, subs)
    print(f"   D15's swap: {len(slots)} slots, {len(pool)} characters, boost for rhymes {float(a.sum() / b.sum()):.3f}, for itself {float(s.sum() / t.sum()):.3f}")
    gate("G3 D15, swap", f"{float(a.sum() / b.sum()):.3f} {float(s.sum() / t.sum()):.3f}" == "1.008 3.941")
    raw = W["descriptors"][96:115][:, CH].argmax(0)
    ok = int((raw == ROW)[HAS_ROW].sum())
    er = "".join(V[CH[k]] for k in (~HAS_ROW).nonzero().flatten().tolist())
    gate("G4 rows read from the weights file agree with D15's sheet", ok == 372 and int(HAS_ROW.sum()) == 372, f"{ok} of 372; without a row of their own: {er}")
    H = Corpus([HAND])
    bad = []
    for key, (ix, iy, up, hist) in selections(H).items():
        c = Cell(H, ix, iy, up, hist)
        k = c.members(CLS)
        text = " ".join(V[CH[x]] + V[CH[y]] for x, y in zip(c.x[k].tolist(), c.y[k].tolist()))
        if text != HAND_WANT[key]:
            bad.append(f"{key}: '{text}' instead of '{HAND_WANT[key]}'")
    gate("G5 a poem written by hand, 23 pockets", not bad and len(HAND_WANT) == 23, "; ".join(bad))


def placebo(cells):
    g, worst = gen(1), (0.0, "")
    for key, cell in cells.items():
        for cname, lab in COUNTS.items():
            k = cell.members(lab)
            x, y = cell.x[k], cell.y[k]
            p = cell.p[k] if cell.hist is not None else None
            if len(x) < MIN_N:
                continue
            r = []
            for _ in range(200):
                y2 = y[torch.randperm(len(y), generator=g)]
                ok = y2 != x
                if p is not None:
                    ok &= y2 != p
                r.append(float((lab[x] == lab[y2])[ok].double().mean()))
            r = torch.tensor(r, dtype=F64)
            z = abs(float(r.mean()) - Est(cell, lab).chance) / (float(r.std()) / 200 ** 0.5)
            worst = max(worst, (z, f"{key} {cname}"))
    gate("G6 placebo: second ends really dealt out again, 200 times, average rate equals the computed chance", worst[0] < 4,
         f"largest gap {worst[0]:.2f} standard errors ({worst[1]})")


# ====================================================================== S1: the swap
def last_odds(ids):
    """probabilities of the next character after each row, same arithmetic as daughter.py's forward()"""
    T, half, x = ids.shape[1], m.c["width"] // 2, m.embed[ids]
    for l in range(m.c["layers"]):
        h, add = rms_norm(x), 0
        for i in range(m.c["heads"]):
            n = f"layers.{l}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    x = rms_norm(x)
    k = x @ W["pointer.k"].T
    k = torch.cat([torch.nn.functional.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], -1)
    s = (k @ (x[:, -1] @ W["pointer.q"].T)[:, :, None])[:, :, 0] / m.c["width"] ** 0.5 + W[f"position.{m.c['heads']}"][T - 1, :T]
    both = torch.cat([x[:, -1] @ m.unembed.T + W["bias"][T - 1], s], -1).softmax(-1)
    return both[:, :384].scatter_add(1, ids, both[:, 384:])


def replacements(slots, pool, g, n=8):
    out = []
    for *_, orig in slots:
        cand = [c for c in pool if c != orig]
        out.append([cand[k] for k in torch.randperm(len(cand), generator=g)[:n].tolist()])
    return torch.tensor(out)


def odds(texts, slots, subs):
    """slots x replacements x 376: her odds for the next character once the end above has been replaced"""
    Q = torch.zeros(len(slots), subs.shape[1], K, dtype=torch.float32)
    by = {}
    for s, (_, _, stop, _) in enumerate(slots):
        by.setdefault(stop, []).append(s)
    checked = False
    for stop in sorted(by):
        for i in range(0, len(by[stop]), 32):
            group = by[stop][i:i + 32]
            ids = torch.tensor([m.encode(texts[slots[s][0]][:stop]) for s in group])[:, None].repeat(1, subs.shape[1], 1)
            for r, s in enumerate(group):
                for pos in slots[s][1]:
                    ids[r, :, pos] = CHT[subs[s]]
            ids = ids.flatten(0, 1)
            p = last_odds(ids)
            if not checked:
                checked = True
                if float((p - m.forward(ids)[:, -1].exp()).abs().max()) > 1e-12:
                    gate("the short forward pass equals daughter.py's", False)
            Q[group] = p[:, CHT].view(len(group), -1, K).float()
    return Q


def pull(Q, subs, lab):
    """per slot: odds of the rhymes of each replacement, and of the same characters after replacements they do not rhyme with"""
    ls = lab[subs]
    M = (ls[:, :, None] == lab[None, None]).float()
    M.scatter_(2, subs[:, :, None], 0.0)                    # a character is no rhyme of itself
    num = (Q * M).sum(-1)
    cross = Q @ M.transpose(1, 2)                           # after replacement l, the rhymes of replacement k
    ok = (ls[:, :, None] != ls[:, None, :]).float()
    cnt = ok.sum(1)
    den = (cross * ok).sum(1) / cnt.clamp_min(1)
    use = (cnt > 0).float()
    return (num * use).sum(1).double(), (den * use).sum(1).double()


def itself(Q, subs):
    allq = torch.gather(Q, 2, subs[:, None].expand(-1, subs.shape[1], -1))
    num = torch.diagonal(allq, dim1=1, dim2=2)
    return num.sum(1).double(), ((allq.sum(1) - num) / (subs.shape[1] - 1)).sum(1).double()


def part_swap(C, texts):
    hdr("S1 — THE SWAP: replace the end above, read her odds for the next end")
    sel, g = selections(C), gen(20)
    many_, few = (60, 20) if SMOKE else (4000, 600)
    diff = lambda ix, iy: C.c[ix] != C.c[iy]  # noqa: E731
    pick = lambda ix, n: ix[torch.randperm(len(ix), generator=g)[:n]]  # noqa: E731
    rows = {}                                               # (first line, second line, both ends) -> number of the slot
    nxt = C.nx[diff(C.nx, C.nx + 1)]
    for i in pick(nxt, many_).tolist():
        rows.setdefault((i, i + 1, False), len(rows))
    keys = [k for k in NAMES if k not in ("b2", "b3")]
    groups = {}
    for k in keys:
        ix, iy, _, _ = sel[k]
        ok = diff(ix, iy)
        ix, iy, double = ix[ok], iy[ok], k == "b1"
        have = [(a, b, double) for a, b in zip(ix.tolist(), iy.tolist()) if (a, b, double) in rows]
        if len(have) < few:
            for t in torch.randperm(len(ix), generator=g).tolist():
                if len(have) >= few:
                    break
                r = (int(ix[t]), int(iy[t]), double)
                if r not in rows:
                    rows[r] = len(rows)
                    have.append(r)
        groups[k] = have
    slots = [(int(C.poem[a]), (int(C.pos[a - 1]), int(C.pos[a])) if dbl else (int(C.pos[a]),), int(C.pos[b]), int(C.c[a])) for a, b, dbl in rows]
    # b-pocket slots replace both of the repeated ends, all others the one end above
    ends = torch.bincount(C.c, minlength=K)
    pool = (ends >= (3 if SMOKE else 100)).nonzero().flatten().tolist()
    subs = replacements(slots, pool, g)
    Q = odds(texts, slots, subs)
    note(f"swap: {len(slots)} slots read")
    allrow = [r for r in rows if not r[2] and r[1] == r[0] + 1 and int(C.st[r[0]]) == int(C.st[r[1]])][:many_]
    groups = {"all": allrow} | groups
    idx = {k: torch.tensor([rows[r] for r in v]) for k, v in groups.items() if len(v) >= MIN_N}
    est, null = {}, {}
    labs = shuffles(SWAPSHUF, 21)
    for cname, lab in COUNTS.items():
        a, b = pull(Q, subs, lab)
        sh = [pull(Q, subs, x) for x in labs[cname]]
        for k, i in idx.items():
            est[k, cname] = float(a[i].sum() / b[i].sum())
            null[k, cname] = torch.tensor([float(u[i].sum() / v[i].sum()) for u, v in sh], dtype=F64)
    keys = list(est)
    N = torch.stack([null[k].log() for k in keys], 1)
    mu, sd = N.mean(0), N.std(0)
    z = (torch.tensor([math.log(est[k]) for k in keys], dtype=F64) - mu) / sd
    top = ((N - mu) / sd).amax(1)
    s, t = itself(Q, subs)
    print(f"{len(slots)} places in the fresh poems, 8 replacements each from {len(pool)} characters that end at least {3 if SMOKE else 100} lines; {SWAPSHUF} label shuffles")
    print("boost = odds of the characters that rhyme with the replacement / of the same characters after a replacement they do not rhyme with")
    print(f"{'pocket':40s} {'places':>6s}   {'classes':>7s} {'shuffles, 95%':>15s} {'p all':>6s}   {'rows':>7s} {'shuffles, 95%':>15s} {'p all':>6s}   the character itself")
    seen = []
    for k in idx:
        line = f"{(k + ' ' + NAMES[k]) if k in NAMES else 'all neighbouring lines':40s} {len(idx[k]):6d}"
        for cname in COUNTS:
            n = null[k, cname]
            zz = float(z[keys.index((k, cname))])
            p = float((1 + (top >= zz).sum()) / (1 + SWAPSHUF))
            line += f"   {est[k, cname]:7.3f} {f'{float(n.quantile(0.025)):.3f}-{float(n.quantile(0.975)):.3f}':>15s} {p:6.3f}"
            if p <= 0.05:
                seen.append(f"{k} ({cname})")
        print(line + f"   {float(s[idx[k]].sum() / t[idx[k]].sum()):.2f}")
    print(f"pulls seen (p <= 0.05 after correction for all pockets and both counts): {', '.join(seen) or 'none'}")
    vals = [est[k] for k in keys]
    print(f"boosts run from {min(vals):.3f} to {max(vals):.3f}")
    note("swap done")
    return est, seen


# ====================================================================== the main parts
def corpus_line(name, C):
    nd = len(Cell(C, C.nx, C.nx + 1).x)
    print(f"{name}: {C.P} poems, {len(C.c)} complete lines ({len(C.c) / C.P:.1f} per poem), {len(C.s_n)} stanzas with a complete line, "
          f"{int((C.s_closed == 1).sum())} of them closed; {len(C.nx)} neighbouring lines, {int((C.c[C.nx] == C.c[C.nx + 1]).sum())} end on the same character; "
          f"{nd} pairs of different characters, each once per poem")


def part_all(C, F, w):
    hdr("ALL NEIGHBOURING LINES TOGETHER — D15's picture on new poems")
    for cname, lab in COUNTS.items():
        cell = Cell(C, C.nx, C.nx + 1)
        for name, c, ww in (("all 30,000" if not SMOKE else "all", cell, w), ("fresh", cell.part(0, F), None), ("reused", cell.part(F, C.P), None)):
            e = Est(c, lab, ww)
            print(f"{cname:8s} {name:11s} {e.n:7d} pairs  {100 * e.rate:.2f}% rhyme  {100 * e.chance:.2f}% by chance  "
                  + (f"tilt {e.text()}" if ww is not None else f"tilt {e.tilt:.2f}"))
        e = Est(Cell(C, C.nx, C.nx + 1, drop=ISPART), lab, w)
        print(f"{cname:8s} without particles {e.n} pairs  {100 * e.rate:.2f}% rhyme  {100 * e.chance:.2f}% by chance  tilt {e.text()}")
        r, lo, hi, a, b = near_far(C, cell, lab, w)
        print(f"{cname:8s} neighbour {100 * a:.2f}%, line-ends three or more lines away in the same poem {100 * b:.2f}%: ratio {r:.2f} [{lo:.2f}, {hi:.2f}]")
        t, x = shuffled(cell, LABS[cname])
        p = float((1 + (t >= Est(cell, lab).lt).sum()) / (1 + len(t)))
        print(f"{cname:8s} rows shuffled: tilt {float(x.quantile(0.025)):.2f} to {float(x.quantile(0.975)):.2f} in 95% of {len(t)} shuffles; as high as hers in {p:.4f}")


def part_main(C, F, w):
    hdr("THE 23 POCKETS")
    sel = selections(C)
    cells = {k: Cell(C, *sel[k]) for k in NAMES}
    placebo(cells)
    est = {(k, c): Est(cells[k], lab, w) for k in NAMES for c, lab in COUNTS.items()}
    judged = [k for k in est if est[k].n >= MIN_N]
    dev = torch.stack([(est[k].draws - est[k].lt).abs() / est[k].se for k in judged], 1).amax(1)
    crit = float(dev.quantile(0.95))
    note("pockets: intervals done")
    sh = {k: shuffled(cells[k[0]], LABS[k[1]]) for k in judged}
    N = torch.stack([sh[k][0] for k in judged], 1)
    mu, sd = N.mean(0), N.std(0)
    z = {k: float((est[k].lt - mu[i]) / sd[i]) for i, k in enumerate(judged)}
    top = ((N - mu) / sd).amax(1)
    pall = {k: float((1 + (top >= z[k]).sum()) / (1 + len(top))) for k in judged}
    pone = {k: float((1 + (N[:, i] >= est[k].lt).sum()) / (1 + len(top))) for i, k in enumerate(judged)}
    zcrit = float(top.quantile(0.95))
    note("pockets: shuffles done")
    half = {k: (Est(cells[k[0]].part(0, F), COUNTS[k[1]]), Est(cells[k[0]].part(F, C.P), COUNTS[k[1]])) for k in est}
    print(f"pairs, rhyme, chance and tilt on all {C.P} poems; [ ] = 95% for all {len(judged)} lines of the table at once ({crit:.2f} standard errors); "
          f"shuffled = tilt in 95% of {len(top)} shuffles of the rhyme labels; p all = after correction for the whole table")
    for cname in COUNTS:
        print(f"\n{cname:8s} {'pocket':38s} {'pairs':>7s} {'rhyme':>7s} {'chance':>7s}   {'tilt':19s} {'fresh':>5s} {'reused':>6s}   {'shuffled':>11s} {'z':>5s} {'p one':>7s} {'p all':>7s}")
        for k in NAMES:
            e = est[k, cname]
            if (k, cname) not in judged:
                print(f"         {k + ' ' + NAMES[k]:38s} {e.n:7d}   too few pairs to judge")
                continue
            x = sh[k, cname][1]
            a, b = half[k, cname]
            print(f"         {k + ' ' + NAMES[k]:38s} {e.n:7d} {100 * e.rate:6.2f}% {100 * e.chance:6.2f}%   {e.text(crit):19s} {a.tilt:5.2f} {b.tilt:6.2f}   "
                  f"{float(x.quantile(0.025)):5.2f}-{float(x.quantile(0.975)):.2f} {z[k, cname]:+5.1f} {pone[k, cname]:7.4f} {pall[k, cname]:7.4f}")
    A = {k: est[k].ci(crit)[0] > 1 and pall[k] <= 0.05 and half[k][0].tilt > 1 and half[k][1].tilt > 1 for k in judged}
    B = {k: A[k] and est[k].tilt >= BAR for k in judged}
    print("\nbar A, by its parts:")
    lab = lambda ks: ", ".join(f"{k} {c}" for k, c in ks) or "none"  # noqa: E731
    print(f"   (i) interval above 1: {lab([k for k in judged if est[k].ci(crit)[0] > 1])}")
    print(f"   (ii) beats the shuffled rows: {lab([k for k in judged if pall[k] <= 0.05])}")
    print(f"   (iii) above 1 on both sets: {sum(half[k][0].tilt > 1 and half[k][1].tilt > 1 for k in judged)} of {len(judged)}")
    print(f"bar A, above chance: {lab([k for k in judged if A[k]])}")
    print(f"bar B, a habit (tilt {BAR} or more): {lab([k for k in judged if B[k]])}")
    print(f"tilts run from {min(est[k].tilt for k in judged):.2f} to {max(est[k].tilt for k in judged):.2f}; highest upper end of an interval "
          f"{max(est[k].ci(crit)[1] for k in judged):.2f} ({lab([max(judged, key=lambda k: est[k].ci(crit)[1])])})")
    by = sorted(judged, key=lambda k: -z[k])
    print("the five that lean most against the shuffled rows: " + "; ".join(f"{k} {NAMES[k]} ({c}) tilt {est[k, c].tilt:.2f}, z {z[k, c]:+.1f}" for k, c in by[:5]))
    print("the five highest tilts: " + "; ".join(f"{k} {NAMES[k]} ({c}) {est[k, c].tilt:.2f}" for k, c in sorted(judged, key=lambda k: -est[k].tilt)[:5]))

    hdr("BAR C — RHYME OR WORDS? every pocket without the sentence particles, and against far lines of the same poem")
    print(f"particles: {PARTICLES}; [ ] = plain 95% intervals; far = line-ends three or more lines away in the same poem")
    okC = {}
    for cname, la in COUNTS.items():
        print(f"\n{cname:8s} {'pocket':38s} {'pairs':>7s} {'rhyme':>7s} {'chance':>7s}   {'tilt without particles':22s}  {'neighbour':>9s} {'far':>7s}   ratio")
        for k in NAMES:
            if (k, cname) not in judged:
                continue
            e = Est(Cell(C, *sel[k], drop=ISPART), la, w)
            r, lo, hi, a, b = near_far(C, cells[k], la, w)
            okC[k, cname] = e.n >= MIN_N and e.tilt >= BAR and e.ci()[0] > 1 and lo > 1
            print(f"         {k + ' ' + NAMES[k]:38s} {e.n:7d} {100 * e.rate:6.2f}% {100 * e.chance:6.2f}%   {e.text():22s}  {100 * a:8.2f}% {100 * b:6.2f}%   {r:.2f} [{lo:.2f}, {hi:.2f}]")
    note("bar C done")
    return dict(sel=sel, cells=cells, est=est, judged=judged, crit=crit, z=z, zcrit=zcrit, mu=dict(zip(judged, mu.tolist())),
                sd=dict(zip(judged, sd.tolist())), A=A, B=B, C=okC, pall=pall, lean=by[0])


def part_crossed(C, F, X):
    hdr("CROSSED POCKETS — searched on the reused poems, confirmed on the fresh ones")
    wr, wf = resamples(C.P - F, BOOT, 3), resamples(F, BOOT, 4)
    cells = {k: Cell(C, *s) for k, s in crossings(C).items()}
    rows = []
    for name, cell in cells.items():
        r, f = cell.part(F, C.P), cell.part(0, F)
        for cname, lab in COUNTS.items():
            e = Est(r, lab)
            if e.n >= MIN_N:
                rows.append((name, cname, Est(r, lab, wr), Est(f, lab, wf)))
    found = [x for x in rows if x[2].tilt >= BAR and x[2].ci()[0] > 1]
    k = len(found)
    print(f"{len(rows)} crossings with at least {MIN_N} pairs on the reused poems (both counts); tilts {min(x[2].tilt for x in rows):.2f} to {max(x[2].tilt for x in rows):.2f}")
    print(f"carried over (tilt {BAR} or more, plain 95% interval above 1): {k}")
    print("the ten highest on the reused poems, and the same crossing on the fresh ones:")
    print(f"   {'crossing':44s} {'count':8s} {'pairs':>6s} {'reused':19s} {'pairs':>6s} {'fresh':19s}")
    for name, cname, r, f in sorted(rows, key=lambda x: -x[2].tilt)[:10]:
        print(f"   {name:44s} {cname:8s} {r.n:6d} {r.text():19s} {f.n:6d} {f.text():19s}")
    zk = float(torch.special.ndtri(torch.tensor(1 - 0.025 / max(k, 1), dtype=F64)))
    ok = []
    for name, cname, r, f in found:
        t, _ = shuffled(cells[name].part(0, F), LABS[cname])
        p = float((1 + (t >= f.lt).sum()) / (1 + len(t)))
        good = f.n >= MIN_N and f.tilt >= BAR and f.ci(zk)[0] > 1 and p <= 0.05 / k
        print(f"   carried over: {name}, {cname}: fresh {f.n} pairs, tilt {f.text(zk)} at level 1 - 0.05/{k}, shuffled rows p {p:.4f} -> {'confirmed' if good else 'not confirmed'}")
        if good:
            ix = crossings(C)[name]
            e = Est(Cell(C, *ix, drop=ISPART), COUNTS[cname], X["w"])
            nf = near_far(C, cells[name], COUNTS[cname], X["w"])
            c = e.n >= MIN_N and e.tilt >= BAR and e.ci()[0] > 1 and nf[1] > 1
            print(f"      bar C: without particles {e.n} pairs, tilt {e.text()}; neighbour / far {nf[0]:.2f} [{nf[1]:.2f}, {nf[2]:.2f}] -> {'passes' if c else 'fails'}")
            ok.append((name, cname, c))
    print(f"confirmed: {len(ok)}")
    both = [(x[2].lt, x[3].lt) for x in rows if x[3].n >= MIN_N]
    a, b = torch.tensor(both, dtype=F64).T
    a, b = a - a.mean(), b - b.mean()
    print(f"does a crossing that leans on one set lean on the other? correlation of the log tilts over {len(both)} crossings {float((a @ b) / (a.norm() * b.norm())):.2f}")
    note("crossed pockets done")
    return ok


def part_verdict(X, crossed):
    hdr("PREREGISTERED VERDICT (rules in PREREG.md)")
    J = X["judged"]
    full = [k for k in J if X["B"][k] and X["C"][k]] + [x for x in crossed if x[2]]
    a = [k for k in J if X["A"][k]] + list(crossed)
    out = [k for k in J if X["est"][k].ci(X["crit"])[1] < BAR]
    v = "SUPPORTED" if full else "PARTIALLY SUPPORTED" if a else "REFUTED" if len(out) == len(J) else "NO STRUCTURE"
    say = lambda ks: ", ".join(" ".join(str(y) for y in k[:2]) for k in ks) or "none"  # noqa: E731
    print(f"pass A, B and C: {say(full)}")
    print(f"pass A: {say(a)}")
    print(f"a tilt of {BAR} excluded by the simultaneous interval: {len(out)} of {len(J)} (pocket, count) lines; not excluded: {say([k for k in J if k not in out])}")
    print(f"PREREGISTERED VERDICT: {v}")
    return v


# ====================================================================== secondary parts
def part_sound(C, w):
    hdr("S2 — BY SOUND: neighbouring line-ends inside one rhyme, all poems")
    cell = Cell(C, C.nx, C.nx + 1)
    cx, cy = (torch.bincount(z, minlength=K).double() for z in (cell.x, cell.y))
    n, same = float(len(cell.x)), float(cx @ cy)
    pairs = Counter(zip(torch.minimum(cell.x, cell.y).tolist(), torch.maximum(cell.x, cell.y).tolist()))
    CX, CY = torch.zeros(K, w.shape[1], dtype=F64), torch.zeros(K, w.shape[1], dtype=F64)
    for i in range(0, len(cell.x), 8192):
        u = w[cell.poem[i:i + 8192]]
        CX.index_add_(0, cell.x[i:i + 8192], u)
        CY.index_add_(0, cell.y[i:i + 8192], u)
    N, SAME = CX.sum(0), (CX * CY).sum(0)
    for cname, lab in COUNTS.items():
        names = CLASSES if cname == "classes" else [str(96 + r) for r in range(19)] + ["er"]
        print(f"\n{cname:8s} {'rhyme':10s} {'pairs':>6s} {'chance':>7s}   {'tilt, plain 95%':19s} most common pairs")
        rows = []
        for g_, nm in enumerate(names):
            k = lab == g_
            e = n * float(cx[k].sum() * cy[k].sum() - cx[k] @ cy[k]) / (n * n - same)
            hit = (lab[cell.x] == g_) & (lab[cell.y] == g_)
            h = int(hit.sum())
            H = torch.zeros(1, w.shape[1], dtype=F64)
            idx = cell.poem[hit]
            for i in range(0, len(idx), 8192):
                H += w[idx[i:i + 8192]].sum(0)
            E = N * (CX[k].sum(0) * CY[k].sum(0) - (CX[k] * CY[k]).sum(0)) / (N * N - SAME)
            se = float(lt(H[0], E).std())
            z0 = float(lt(torch.tensor(float(h)), torch.tensor(e)))
            best = sorted(((c, a, b) for (a, b), c in pairs.items() if lab[a] == g_ and lab[b] == g_), reverse=True)[:3]
            rows.append((h / e if e else 0, nm, h, e, math.exp(z0 - 1.959964 * se), math.exp(z0 + 1.959964 * se),
                         "  ".join(f"{V[CH[a]]}{V[CH[b]]} {c}" for c, a, b in best)))
        for t, nm, h, e, lo, hi, best in sorted(rows, reverse=True):
            print(f"         {nm:10s} {h:6d} {e:7.0f}   {f'{t:.2f} [{lo:.2f}, {hi:.2f}]':19s} {best}")


def pair_table(cell, lab, n=10):
    """which rhyming pairs of characters come more often than chance"""
    k = cell.members(lab)
    x, y = cell.x[k], cell.y[k]
    p = cell.p[k] if cell.hist is not None else None
    cx, cy = (torch.bincount(z, minlength=K).double() for z in (x, y))
    e = Est(cell, lab)
    E = cx[:, None] * cy[None]
    if p is not None:                                       # a return to p is not possible: take those cells out
        E = E - torch.zeros(K * K, dtype=F64).index_add_(0, x * K + p, cy[p]).view(K, K)
    E.fill_diagonal_(0)
    E = E * e.n / E.sum()
    O = torch.zeros(K * K, dtype=F64).index_add_(0, x * K + y, torch.ones(len(x), dtype=F64)).view(K, K)
    O, E = O + O.T, E + E.T
    r = (lab[:, None] == lab[None]) & torch.ones(K, K, dtype=torch.bool).triu(1)
    D = torch.where(r, O - E, torch.tensor(0.0, dtype=F64)).flatten()
    order = D.argsort(descending=True, stable=True)
    fmt = lambda i: f"{V[CH[i // K]]}{V[CH[i % K]]} {int(O.flatten()[i])} against {float(E.flatten()[i]):.0f}"  # noqa: E731
    print(f"   surplus {e.h - e.e:+.0f} pairs ({e.h} against {e.e:.0f}). Most over chance: " + "; ".join(fmt(i) for i in order[:n].tolist()))
    print("   most under chance: " + "; ".join(fmt(i) for i in order.flip(0)[:5].tolist()))
    kind = ISPART.long()[:, None] + ISPART.long()[None]
    for q, nm in ((2, "two particles"), (1, "one particle"), (0, "no particle")):
        s = r & (kind == q)
        print(f"   {nm}: {int(O[s].sum())} against {float(E[s].sum()):.0f} ({float((O - E)[s].sum()):+.0f})")
    print(f"   the five pairs furthest over chance make {float(D[order[:5]].sum()):+.0f}; without them the tilt is "
          f"{(e.h - float(O.flatten()[order[:5]].sum())) / (e.e - float(E.flatten()[order[:5]].sum())):.2f}")


def part_pairs(C, X):
    hdr("S3 — WHICH CHARACTERS MAKE THE SURPLUS")
    for cname, lab in COUNTS.items():
        print(f"all neighbouring lines, {cname}:")
        pair_table(Cell(C, C.nx, C.nx + 1), lab)
    done = set()
    for k, cname in sorted(X["judged"], key=lambda k: -X["z"][k])[:3]:
        if k not in done:
            done.add(k)
            print(f"{k} {NAMES[k]}, {cname}:")
            pair_table(X["cells"][k], COUNTS[cname])


def small_table(title, C, w, ref=None, keys=None):
    print(f"{title}\n{'pocket':40s} " + "   ".join(f"{c + ': pairs':>15s} {'rhyme':>6s} {'chance':>6s} {'tilt, plain 95%':19s}" + ("  as written" if ref else "") for c in COUNTS))
    sel = {"all": (C.nx, C.nx + 1, None, None)} | selections(C)
    out = {}
    for k in ["all"] + (keys or list(NAMES)):
        line = f"{(k + ' ' + NAMES[k]) if k in NAMES else 'all neighbouring lines':40s} "
        cells = []
        for cname, lab in COUNTS.items():
            c = Cell(C, *sel[k])
            e = Est(c, lab)
            if e.n < MIN_N:
                cells.append(f"{e.n:15d}   too few pairs" + " " * 24)
                continue
            e = out[k, cname] = Est(c, lab, w)
            r = ""
            if ref:
                r = f"  {ref[k, cname].tilt:10.2f}" if (k, cname) in ref else " " * 12
            cells.append(f"{e.n:15d} {100 * e.rate:5.2f}% {100 * e.chance:5.2f}% {e.text():19s}" + r)
        print(line + "   ".join(cells))
    return out


def matrix_level(cell, M, w=None, hist_lab=None):
    """mean of M over the pairs and its expectation when the second ends are dealt again (M: any pair measure)"""
    k = cell.members(hist_lab) if cell.hist is not None else slice(None)
    po, x, y = cell.poem[k], cell.x[k], cell.y[k]
    R = 1 if w is None else w.shape[1]
    CX, CY, H, CB, CP = (torch.zeros(K, R, dtype=F64) for _ in range(5))
    H = H[0]
    p = cell.p[k] if cell.hist is not None else None
    v = M[x, y]
    for i in range(0, len(x), 8192):
        s = slice(i, i + 8192)
        u = torch.ones(len(x[s]), 1, dtype=F64) if w is None else w[po[s]]
        CX.index_add_(0, x[s], u)
        CY.index_add_(0, y[s], u)
        H = H + v[s] @ u
        if p is not None:
            CB.index_add_(0, p[s], M[x[s], p[s]][:, None] * u)
            CP.index_add_(0, p[s], u)
    D = M.clone()
    D.fill_diagonal_(0)
    n = CX.sum(0)
    num, den = ((D @ CY) * CX).sum(0), n * n - (CX * CY).sum(0)
    if p is not None:
        num, den = num - (CB * CY).sum(0), den - (CP * CY).sum(0)
    return H / n, num / den


def part_other(C, texts, w, X):
    hdr("S5 — OTHER RULES")
    A = Corpus(texts, commas=True)
    small_table("commas end lines too (D42, D48)", A, w, {**X["est"]}, [k for k in NAMES if k != "e4"])
    print("\nnear rhymes count (the largest shared weight lies in a rhyme row), and D15's graded measure, mean similarity over rows 96-127 times 100")
    print(f"share of all pairs of different characters: near rhyme {100 * float(NEAR[~torch.eye(K, dtype=torch.bool)].double().mean()):.1f}%, classes "
          f"{100 * float((CLS[:, None] == CLS[None])[~torch.eye(K, dtype=torch.bool)].double().mean()):.1f}%, rows {100 * float((ROW[:, None] == ROW[None])[~torch.eye(K, dtype=torch.bool)].double().mean()):.1f}%")
    print(f"{'pocket':40s} {'near rhyme':>10s} {'chance':>7s}   {'tilt, plain 95%':19s}   {'similarity':>10s} {'chance':>7s}   above chance, plain 95%")
    cells = {"all": Cell(C, C.nx, C.nx + 1)} | X["cells"]
    for k, cell in cells.items():
        if len(cell.x) < MIN_N:
            continue
        a, b = matrix_level(cell, NEAR.double(), hist_lab=ROW)
        A_, B_ = matrix_level(cell, NEAR.double(), w, hist_lab=ROW)
        t, se = float(a / b), float((A_ / B_).log().std())
        c, d = matrix_level(cell, SIM, hist_lab=ROW)
        C_, D_ = matrix_level(cell, SIM, w, hist_lab=ROW)
        s2 = float((C_ - D_).std())
        df = float(c - d)
        print(f"{(k + ' ' + NAMES[k]) if k in NAMES else 'all neighbouring lines':40s} {100 * float(a):9.2f}% {100 * float(b):6.2f}%   "
              f"{f'{t:.2f} [{t * math.exp(-1.959964 * se):.2f}, {t * math.exp(1.959964 * se):.2f}]':19s}   {100 * float(c):10.2f} {100 * float(d):7.2f}   "
              f"{100 * df:+.2f} [{100 * (df - 1.959964 * s2):+.2f}, {100 * (df + 1.959964 * s2):+.2f}]")
    k, cname = X["lean"]
    ix, iy, up, hist = X["sel"][k]
    lab = COUNTS[cname]
    if hist is not None:
        r = lab[C.c[up]] == lab[C.c[ix]]
        r = r if hist else ~r
        ix, iy = ix[r], iy[r]
    print(f"\nthe pocket that leans most, {k} {NAMES[k]} ({cname}), other characters of the same lines:")
    for nm, ch in (("the line-ends", C.c), ("last but one", C.but1), ("first", C.first)):
        e = Est(Cell(C, ix, iy, chars=ch), lab, w)
        print(f"   {nm:14s} {e.n:6d} pairs  {100 * e.rate:.2f}% rhyme  {100 * e.chance:.2f}% by chance  tilt {e.text()}")
    note("other rules done")


def part_planted(C, X):
    hdr("S6 — WHAT WOULD HAVE BEEN NOTICED: rhyme planted in a share of the pairs, bar A applied")
    g = gen(30)
    print(f"{PLANT} repeats each; noticed = interval above 1 and z above {X['zcrit']:.2f}, the 95% point of the largest z in the shuffles")
    print(f"{'pocket':40s} " + "   ".join(f"{c}: {'2%':>5s} {'5%':>5s} {'10%':>5s}  tilt at 5%" for c in COUNTS))
    ok5, tot, tilt5, ok2 = 0, 0, [], 0
    for k in NAMES:
        line = []
        for cname, lab in COUNTS.items():
            if (k, cname) not in X["judged"]:
                line.append(f"{'too few pairs':>38s}")
                continue
            cell, e0 = X["cells"][k], X["est"][k, cname]
            mem = cell.members(lab)
            x, y = cell.x[mem], cell.y[mem]
            p = cell.p[mem] if cell.hist is not None else None
            cy = torch.bincount(y, minlength=K).double()
            table = (lab[:, None] == lab[None]).double() * cy
            table.fill_diagonal_(0)
            can = table.sum(1) > 0
            cdf = (table / table.sum(1, keepdim=True).clamp_min(1e-9)).cumsum(1).clamp_max(1)
            flat = (cdf + torch.arange(K)[:, None] * 2).flatten()          # one long rising list, one stretch per first end
            res, t5 = [], 0.0
            for q in (0.02, 0.05, 0.10):
                hits = 0
                for _ in range(PLANT):
                    y2 = y.clone()
                    i = ((torch.rand(len(y), generator=g) < q) & can[x]).nonzero().flatten()
                    u = torch.rand(len(i), generator=g, dtype=F64) * 0.999999 + x[i] * 2
                    y2[i] = (torch.searchsorted(flat, u, right=True) - x[i] * K).clamp(0, K - 1)
                    c2 = object.__new__(Cell)
                    good = y2 != x if p is None else (y2 != x) & (y2 != p)
                    c2.x, c2.y, c2.poem, c2.P, c2.hist, c2.p = x[good], y2[good], torch.zeros(int(good.sum()), dtype=torch.long), 1, cell.hist, p[good] if p is not None else None
                    e = Est(c2, lab)
                    hits += e.lt - X["crit"] * e0.se > 0 and (e.lt - X["mu"][k, cname]) / X["sd"][k, cname] > X["zcrit"]
                    t5 += e.tilt / PLANT if q == 0.05 else 0
                res.append(hits / PLANT)
            line.append(f"{' ' * len(cname)}  {res[0]:5.2f} {res[1]:5.2f} {res[2]:5.2f}  {t5:10.2f}")
            tot += 1
            ok5 += res[1] >= 0.80
            ok2 += res[0] >= 0.80
            tilt5.append(t5)
        print(f"{k + ' ' + NAMES[k]:40s} " + "   ".join(line))
    print(f"noticed at least 80% of the time: 2% planted in {ok2} of {tot} lines, 5% planted in {ok5} of {tot}; a tilt of {min(tilt5):.2f} to {max(tilt5):.2f} is what 5% planted looks like")
    note("planted done")


EXTRA = {"透": ("侯 ou", 18), "哭": ("模 u", 6), "髮": None}      # line-ends of the agents that she does not have


def part_agents():
    hdr("S7 — THE AGENTS' OWN VERSE, as printed by OpenAI (D12's natural.txt)")
    blocks, name = {}, None
    for x in open(os.path.join(D12, "natural.txt"), encoding="utf8"):
        x = x.rstrip("\n")
        if x.startswith("== "):
            name = x[3:].split(" | ")[0]
            blocks[name] = []
        elif name and x and not x.startswith("#"):
            blocks[name] += [y for y in x.replace("，", "。" if x.endswith("，") else "，").replace("？", "。").split("。") if y]
    lab = {c: {k: int(v[CI[k]]) for k in CI} for c, v in COUNTS.items()}
    for ch, v in EXTRA.items():
        if v and ch not in CI:
            lab["classes"][ch], lab["rows"][ch] = CLASSES.index(v[0]), v[1] if v[1] != 6 else 6
    miss = {ln[-1] for b in blocks.values() for ln in b if ln[-1] not in lab["rows"]}
    print(f"line-ends outside her vocabulary, sound added by hand: {''.join(sorted({ln[-1] for b in blocks.values() for ln in b if ln[-1] not in CI} - miss)) or 'none'}; left out: {''.join(sorted(miss)) or 'none'}")
    tot = Counter()
    for nm, b in blocks.items():
        ends = [ln[-1] for ln in b]
        if len(ends) < 2:
            continue
        line = f"   {nm}: {len(ends)} lines, ends {''.join(ends)}"
        for d, what in ((1, "neighbours"), (2, "every second line")):
            ps = [(ends[i], ends[i + d]) for i in range(len(ends) - d) if d == 1 or i % 2 == 1]
            ps = [q for q in ps if q[0] != q[1] and q[0] not in miss and q[1] not in miss]
            r = {c: sum(lab[c][u] == lab[c][v] for u, v in ps) for c in COUNTS}
            tot[what] += len(ps)
            for c in COUNTS:
                tot[what, c] += r[c]
            line += f"; {what} that rhyme {r['classes']} (classes) {r['rows']} (rows) of {len(ps)}"
        print(line)
    for what in ("neighbours", "every second line"):
        print(f"all: {what} {tot[what]}, rhyming {tot[what, 'classes']} by classes ({100 * tot[what, 'classes'] / tot[what]:.0f}%), {tot[what, 'rows']} by rows ({100 * tot[what, 'rows'] / tot[what]:.0f}%)")


def part_repeat(C):
    hdr("S8 — REPETITION BY POCKET: the same character twice, against the pocket's ends dealt out again")
    sel = {"all": (C.nx, C.nx + 1, None, None)} | selections(C)
    print(f"{'pocket':40s} {'pairs':>7s} {'same':>7s} {'chance':>7s}   times chance")
    for k, (ix, iy, up, hist) in sel.items():
        if hist is not None:
            r = CLS[C.c[up]] == CLS[C.c[ix]]
            r = r if hist else ~r
            ix, iy = ix[r], iy[r]
        if len(ix) < MIN_N:
            continue
        x, y = C.c[ix], C.c[iy]
        cx, cy = (torch.bincount(z, minlength=K).double() for z in (x, y))
        s, e = float((x == y).double().mean()), float(cx @ cy) / len(x) ** 2
        print(f"{(k + ' ' + NAMES[k]) if k in NAMES else 'all neighbouring lines':40s} {len(x):7d} {100 * s:6.1f}% {100 * e:6.1f}%   {s / e:.2f}")


def examples(C, X):
    hdr("EXAMPLES — by rule: the first fresh poems with a pair in the pocket that leans most, and the most common such rhymes")
    k, cname = X["lean"]
    lab, cell = COUNTS[cname], X["cells"][k]
    mem = torch.zeros(len(cell.x), dtype=torch.bool)
    mem[cell.members(lab)] = True
    i = (mem & (lab[cell.x] == lab[cell.y])).nonzero().flatten()
    c = Counter(V[CH[a]] + V[CH[b]] for a, b in zip(cell.x[i].tolist(), cell.y[i].tolist()))
    print(f"{k} {NAMES[k]} ({cname}); rhymes there, most common: " + "  ".join(f"{a} {n}" for a, n in c.most_common(12)))
    for t in i[:3].tolist():
        a, b = int(cell.ix[t]), int(cell.iy[t])
        lo = int(C.pos[a - 1]) if C.j[a] > 0 else int(C.pos[a]) - 6
        lo = max(0, C.texts[int(cell.poem[t])].rfind("~", 0, lo + 1))
        print(f"   seed {FIRST + int(cell.poem[t])}: {show(C.texts[int(cell.poem[t])][lo:int(C.pos[b]) + 2])}   ({V[CH[int(cell.x[t])]]} / {V[CH[int(cell.y[t])]]})")


# ====================================================================== added after the verdict, no weight
def pull_matrix(Q, subs, M):
    """pull() for partners that are given by a table instead of a label"""
    Mx = M[subs].float()                                    # slots x 8 x 376
    Mx.scatter_(2, subs[:, :, None], 0.0)
    num = (Q * Mx).sum(-1)
    cross = Q @ Mx.transpose(1, 2)                          # after replacement l, the partners of replacement k
    part = torch.gather(Mx, 2, subs[:, None].expand(-1, subs.shape[1], -1)).transpose(1, 2)      # l, k: is l a partner of k
    ok = (1 - part) * (1 - torch.eye(subs.shape[1]))
    cnt = ok.sum(1)
    den = (cross * ok).sum(1) / cnt.clamp_min(1)
    use = (cnt > 0).float()
    return (num * use).sum(1).double(), (den * use).sum(1).double()


def explore(C, F, texts):
    hdr("EXPLORATORY — added after the verdict, logged in PREREG.md, no weight")
    sel, w = selections(C), resamples(C.P, BOOT, 5)
    every = (C.nx, C.nx + 1, None, None)
    print("E1. ARE THE PARTICLES WHY ALL LINES TOGETHER BEAT MOST SHUFFLED SHEETS?")
    for cname, lab in COUNTS.items():
        for nm, s in (("all neighbouring lines", every), ("b2 after a rhyme", sel["b2"])):
            for what, drop in (("as written", None), ("without particles", ISPART)):
                cell = Cell(C, *s, drop=drop)
                e = Est(cell, lab, w)
                t, x = shuffled(cell, LABS[cname])
                print(f"   {cname:8s} {nm:24s} {what:18s} {e.n:7d} pairs  {100 * e.rate:.2f}% rhyme  {100 * e.chance:.2f}% by chance  tilt {e.text()}  shuffled sheets "
                      f"{float(x.quantile(0.025)):.2f}-{float(x.quantile(0.975)):.2f}, as high as hers in {100 * float((1 + (t >= e.lt).sum()) / (1 + len(t))):.1f}%")

    print("\nE2. THE RHYME FAMILY THAT LEANS MOST, against the family that leans most in a shuffled sheet")
    cell = Cell(C, *every)
    cx, cy = (torch.bincount(z, minlength=K).double() for z in (cell.x, cell.y))
    n, same = float(len(cell.x)), float(cx @ cy)
    key, cnt = torch.unique(torch.minimum(cell.x, cell.y) * K + torch.maximum(cell.x, cell.y), return_counts=True)
    u, v, cnt = key // K, key % K, cnt.double()

    def families(lab, G):
        a, b, c = (torch.zeros(G, dtype=F64).index_add_(0, lab, z) for z in (cx, cy, cx * cy))
        e = n * (a * b - c) / (n * n - same)
        hit = lab[u] == lab[v]
        return torch.zeros(G, dtype=F64).index_add_(0, lab[u][hit], cnt[hit]), e
    floor = 5 if SMOKE else 100
    for cname, lab in COUNTS.items():
        G = int(lab.max()) + 1
        names = CLASSES if cname == "classes" else [str(96 + r) for r in range(19)] + ["er"]
        h, e = families(lab, G)
        r = torch.where(e >= floor, h / e.clamp_min(1e-9), torch.tensor(0.0, dtype=F64))
        k = int(r.argmax())
        top = []
        for x in LABS[cname]:
            h2, e2 = families(x, G)
            top.append(float(torch.where(e2 >= floor, h2 / e2.clamp_min(1e-9), torch.tensor(0.0, dtype=F64)).max()))
        top = torch.tensor(top, dtype=F64)
        print(f"   {cname}: families with at least {floor} expected pairs {int((e >= floor).sum())}; leans most: {names[k]}, {int(h[k])} pairs against {float(e[k]):.0f}, tilt {float(r[k]):.2f}. "
              f"Shuffled sheets, largest family: median {float(top.quantile(0.5)):.2f}, 95% below {float(top.quantile(0.95)):.2f}; as lean as hers in {100 * float((top >= r[k]).double().mean()):.1f}%")

    print("\nE3. AFTER A RHYME: WHICH WORDS")
    e = Est(cell, CLS)
    print(f"   all neighbouring lines, classes: {e.h - e.e:+.0f} rhymes over chance in {C.P} poems, one in every {C.P / (e.h - e.e):.0f} poems; {e.n / C.P:.1f} pairs per poem")
    for cname, lab in COUNTS.items():
        c2 = Cell(C, *sel["b2"])
        print(f"   {cname}:")
        pair_table(c2, lab)
        k = c2.members(lab)
        three = Counter("".join(sorted(V[CH[q]] for q in t)) for t in zip(c2.p[k].tolist(), c2.x[k].tolist(), c2.y[k].tolist()) if lab[t[1]] == lab[t[2]])
        tot = sum(three.values())
        e = Est(c2, lab, w)
        r, lo, hi, a, b = near_far(C, c2, lab, w)
        print(f"   three ends in a row on one rhyme: {tot}; most common: " + "  ".join(f"{t} {q}" for t, q in three.most_common(12)))
        print(f"   chance {100 * e.chance:.2f}%, line-ends three or more lines away in the same poem {100 * b:.2f}%, the next line {100 * a:.2f}%; ratio {r:.2f} [{lo:.2f}, {hi:.2f}]")

    print("\nE4. SOUND AGAINST MEANING")
    T = W["descriptors"][:96][:, CH].T
    T = T / T.norm(dim=1, keepdim=True)
    M = (T @ T.T > 0.5).double()
    M.fill_diagonal_(0)
    print(f"   close in meaning = cosine over the tag rows 0-95 above 0.5, {100 * float(M.sum()) / (K * (K - 1)):.1f}% of all pairs of characters")
    tilts = {}
    for k in ["all"] + [k for k in NAMES if k not in ("b2", "b3")]:
        s = every if k == "all" else sel[k]
        for what, drop in (("with", None), ("without", ISPART)):
            c = Cell(C, *s, drop=drop)
            if len(c.x) >= MIN_N:
                a, b = matrix_level(c, M)
                tilts[k, what] = float(a / b)
                if k == "all":
                    A, B = matrix_level(c, M, w)
                    se = float((A / B).log().std())
                    t = float(a / b)
                    print(f"   all neighbouring lines, {what} particles: {100 * float(a):.2f}% close in meaning, {100 * float(b):.2f}% by chance, tilt {t:.2f} [{t * math.exp(-1.959964 * se):.2f}, {t * math.exp(1.959964 * se):.2f}]")
    for what in ("with", "without"):
        z = {k: t for (k, q), t in tilts.items() if q == what and k != "all"}
        lo, hi = min(z, key=z.get), max(z, key=z.get)
        print(f"   {len(z)} pockets, {what} particles: tilt {z[lo]:.2f} ({lo} {NAMES[lo]}) to {z[hi]:.2f} ({hi} {NAMES[hi]})")
    D, g = Corpus(texts[:F]), gen(40)
    i = D.nx[D.c[D.nx] != D.c[D.nx + 1]]
    i = i[torch.randperm(len(i), generator=g)[:60 if SMOKE else 2000]].tolist()
    slots = [(int(D.poem[a]), (int(D.pos[a]),), int(D.pos[a + 1]), int(D.c[a])) for a in i]
    pool = (torch.bincount(D.c, minlength=K) >= (3 if SMOKE else 100)).nonzero().flatten().tolist()
    subs = replacements(slots, pool, g)
    Q = odds(D.texts, slots, subs)
    s, t = itself(Q, subs)
    pick = torch.randint(len(slots), (1000, len(slots)), generator=g)
    for nm, (a, b) in (("rhymes of the replacement, classes", pull(Q, subs, CLS)), ("rhymes of the replacement, rows", pull(Q, subs, ROW)),
                       ("characters close to it in meaning", pull_matrix(Q, subs, M)), ("close in meaning, no particles on either side", pull_matrix(Q, subs, M * (~ISPART)[:, None] * (~ISPART)[None])), ("the replacement itself", (s, t))):
        d = a[pick].sum(1) / b[pick].sum(1)
        print(f"   swap, {len(slots)} new places, odds of {nm}: {float(a.sum() / b.sum()):.3f} [{float(d.quantile(0.025)):.3f}, {float(d.quantile(0.975)):.3f}]")
    note("exploratory part done")


def explore2(C, F, texts):
    print("\nE5. SOUND, OR THREE WORDS? the two rows that lean most, with the three members that end most lines set apart")
    cell = Cell(C, C.nx, C.nx + 1)
    cx, cy = (torch.bincount(z, minlength=K).double() for z in (cell.x, cell.y))
    n, same = float(len(cell.x)), float(cx @ cy)
    O = torch.zeros(K * K, dtype=F64).index_add_(0, cell.x * K + cell.y, torch.ones(len(cell.x), dtype=F64)).view(K, K)
    E = cx[:, None] * cy[None] * n / (n * n - same)
    E.fill_diagonal_(0)
    w = resamples(C.P, BOOT, 5)
    ends = torch.bincount(C.c, minlength=K)
    rows = []
    for r in range(19):
        k = (ROW == r).nonzero().flatten()
        o, e = float(O[k][:, k].sum()), float(E[k][:, k].sum())
        if e >= (5 if SMOKE else 100):
            rows.append((o / e, r, k))
    D, g = Corpus(texts[:F]), gen(50)
    pool = (torch.bincount(D.c, minlength=K) >= (3 if SMOKE else 100)).nonzero().flatten()
    i = D.nx[D.c[D.nx] != D.c[D.nx + 1]]
    for _, r, k in sorted(rows, key=lambda t: -t[0])[:2]:
        k = k[torch.argsort(ends[k], descending=True, stable=True)]
        top = k[:3]
        names = lambda ks: "".join(V[CH[int(z)]] for z in ks)  # noqa: E731
        print(f"   row {96 + r}: {names(k)}; lines they end {' '.join(str(int(ends[z])) for z in k)}; set apart {names(top)}")
        inrow = torch.zeros(K, dtype=torch.bool)
        inrow[k] = True
        intop = torch.zeros(K, dtype=torch.bool)
        intop[top] = True
        a = inrow[cell.x] & inrow[cell.y]
        three = a & intop[cell.x] & intop[cell.y]
        for nm, sel_, pairs in (("all pairs of the row", a, inrow[:, None] & inrow[None]), ("among the three", three, intop[:, None] & intop[None]),
                                ("all other pairs of the row", a & ~three, (inrow[:, None] & inrow[None]) & ~(intop[:, None] & intop[None]))):
            o, e = int(sel_.sum()), float(E[pairs].sum())
            per = torch.bincount(cell.poem[sel_], minlength=C.P).double() @ w
            se = float((per + 0.5).log().std())             # chance hardly moves from resample to resample, the count does
            print(f"      text, {nm:27s} {o:4d} pairs against {e:4.0f}, tilt {o / e:.2f} [{o / e * math.exp(-1.959964 * se):.2f}, {o / e * math.exp(1.959964 * se):.2f}]")
        pick = i[torch.randperm(len(i), generator=g)[:20 if SMOKE else 600]].tolist()
        slots = [(int(D.poem[z]), (int(D.pos[z]),), int(D.pos[z + 1]), int(D.c[z])) for z in pick]
        out = pool[~inrow[pool]]
        subs = torch.stack([torch.cat([k, out[torch.randperm(len(out), generator=g)[:8]]]) for _ in slots])
        Q = odds(D.texts, slots, subs)[:, :, k].double()      # places x (members, 8 outsiders) x members
        base = Q[:, len(k):].mean(1)                        # places x members: her odds for each member after an outsider
        t3 = torch.zeros(len(k), len(k), dtype=torch.bool)
        t3[:3, :3] = True
        off = ~torch.eye(len(k), dtype=torch.bool)
        draw = torch.randint(len(slots), (1000, len(slots)), generator=g)
        for nm, M in (("all pairs of the row", off), ("among the three", t3 & off), ("all other pairs of the row", off & ~t3)):
            u = (Q[:, :len(k)] * M).sum((1, 2))
            v = (base[:, None] * M).sum((1, 2))
            d = u[draw].sum(1) / v[draw].sum(1)
            print(f"      swap, {nm:27s} {len(slots)} places, odds of the one after the other {float(u.sum() / v.sum()):.3f} [{float(d.quantile(0.025)):.3f}, {float(d.quantile(0.975)):.3f}]")
        m3 = Q[:, :3].sum(0) / base.sum(0)
        print("      swap, word by word: " + "  ".join(f"{names([k[a_]])} then {names([k[b_]])} {float(m3[a_, b_]):.2f}" for a_ in range(3) for b_ in range(3) if a_ != b_))
    note("second exploratory round done")


def explore3(C):
    print("\nE6. THE SAME TWO ROWS AGAINST FAR LINES OF THE SAME POEM: how often is another member of the row the next line-end, and how often a line-end three or more lines away")
    cell, w = Cell(C, C.nx, C.nx + 1), resamples(C.P, BOOT, 5)
    cx, cy = (torch.bincount(z, minlength=K).double() for z in (cell.x, cell.y))
    for r in (108, 110):
        row, k = ROW == r - 96, ROW[cell.x] == r - 96
        c = object.__new__(Cell)
        c.ix, c.iy, c.x, c.y, c.poem, c.p, c.hist, c.P = cell.ix[k], cell.iy[k], cell.x[k], cell.y[k], cell.poem[k], None, None, cell.P
        q, lo, hi, a, b = near_far(C, c, ROW, w)
        e = float((cx[row] * (cy[row].sum() - cy[row])).sum() / (cx[row] * (len(cell.y) - cy[row])).sum())
        print(f"   row {r}: {len(c.x)} pairs start in it; second end in it too: any line-end dealt out {100 * e:.2f}%, next line {100 * a:.2f}%, far lines of the same poem {100 * b:.2f}%; "
              f"next over far {q:.2f} [{lo:.2f}, {hi:.2f}], far over dealt out {b / e:.2f}")
    note("third exploratory round done")


def explore4(C):
    print("\nE7. NUMBERS ABOVE IN THE FORM THE BRIEF QUOTES THEM")
    old = Corpus([x.rstrip("\n").replace("⏎", "\n") for x in open(os.path.join(D15, "corpus.txt"), encoding="utf8")])
    a, b = Est(Cell(old, old.nx, old.nx + 1), CLS), Est(Cell(C, C.nx, C.nx + 1), CLS)
    print(f"   D15's 400 poems: {100 * a.rate:.1f}% rhyme, {100 * a.chance:.1f}% by chance; these {C.P} poems: {100 * b.rate:.1f}% against {100 * b.chance:.1f}%, {100 * (b.rate - b.chance):+.2f} points")
    print(f"   {BAR} times chance would be {100 * (BAR - 1) * b.chance:.1f} more rhymes in 100 pairs")


def main():
    if PROBE:
        t = time.time()
        batch(list(range(9_700_001, 9_700_251)))
        print(f"probe: {1000 * (time.time() - t) / 250:.1f} ms per poem")
        return
    global LABS
    if EXPLORE or EXPLORE2 or EXPLORE3 or EXPLORE4:
        new = fresh()
        old = many(FIRST + 50_000, 600) if SMOKE else sum((saved(os.path.join(D42, f"poems-{x}on.jsonl.gz")) for x in ("", "fresh-")), [])
        LABS = shuffles(SHUF, 2)
        if EXPLORE3 or EXPLORE4:
            (explore3 if EXPLORE3 else explore4)(Corpus(new + old))
        else:
            (explore if EXPLORE else explore2)(Corpus(new + old), len(new), new + old)
        gate("G1 weights sha256 unchanged after the exploratory part", sha() == SHA)
        return
    gates()
    note("gates done")
    new = fresh()
    if SMOKE:
        old, off = many(FIRST + 50_000, 600), many(FIRST + 50_000, 300, pointer=False)
    else:
        old, off = (sum((saved(os.path.join(D42, f"poems-{x}{y}.jsonl.gz")) for x in ("", "fresh-")), []) for y in ("on", "off"))
        gate("D42's sets have 20000 poems each", len(old) == len(off) == 20000)
    C, O, F = Corpus(new + old), Corpus(off), len(new)
    hdr("CORPUS")
    print(f"FRESH: seeds {FIRST}..{FIRST + F - 1}; REUSED: D42's stock poems, seeds 4200001..4220000; OFF: D42's, same seeds, pointer cut; prompt ~, 80 characters, temperature 0.85")
    corpus_line("FRESH", Corpus(new))
    corpus_line("ALL = FRESH + REUSED", C)
    corpus_line("OFF", O)
    note("poems read")
    LABS = shuffles(SHUF, 2)
    w = resamples(C.P, BOOT, 5)
    part_all(C, F, w)
    X = part_main(C, F, w)
    X["w"] = w
    part_verdict(X, part_crossed(C, F, X))
    part_swap(Corpus(new), new)
    part_sound(C, w)
    part_pairs(C, X)
    hdr("S4 — WITHOUT THE POINTER")
    small_table("D42's 20,000 poems with the pointer cut", O, resamples(O.P, BOOT, 6), X["est"])
    note("pointer off done")
    part_other(C, new + old, w, X)
    part_planted(C, X)
    part_agents()
    part_repeat(C)
    examples(C, X)
    hdr("END")
    gate("G1 weights sha256 unchanged at the end", sha() == SHA)
    explore(C, F, new + old)
    gate("G1 weights sha256 unchanged after the exploratory part", sha() == SHA)
    explore2(C, F, new + old)
    gate("G1 weights sha256 unchanged after the exploratory part", sha() == SHA)
    explore3(C)
    gate("G1 weights sha256 unchanged after the exploratory part", sha() == SHA)
    explore4(C)
    gate("G1 weights sha256 unchanged after the exploratory part", sha() == SHA)
    note("end")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc(file=sys.stdout)                # stderr is thrown away by the lane's run command
        sys.exit(1)
