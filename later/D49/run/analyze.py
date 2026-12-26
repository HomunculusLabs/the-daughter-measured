"""D49 — steering her into rhyme (run 20261225-wave7-D49).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

The weights file is only read; the turned-up models are fresh Daughters built from a cloned W dict. The script writes sheet.txt and
guess-sheet.txt and stops until ratings.txt and guess.txt exist. Until then it prints gates, b* and sizes only.
"""
import gzip
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
import traceback
import warnings
from collections import Counter

sys.dont_write_bytecode = True  # leave no files outside this run dir
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
RUNS = os.path.join(LANE, "runs")
D15, D28 = os.path.join(RUNS, "20261224-wave2-D15"), os.path.join(RUNS, "20261224-wave4-D28")
SHEET = os.path.join(D15, "sheet.tsv")
SAVED = [("20261224-wave6-D47/poems-fresh-on.jsonl.gz", 4700001), ("20261224-wave5-D42/poems-on.jsonl.gz", 4200001),
         ("20261224-wave5-D42/poems-fresh-on.jsonl.gz", 4210001)]
sys.path[:0] = [LANE, D15, RUN]
from tools.common import WDIR, Daughter, load  # noqa: E402
from sounds import SPECIAL, load_table  # noqa: E402  (D15's pinyin, read only)
import steer  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
F64, SEED, LEN, TEMP = torch.float64, 20261225, steer.LEN, steer.TEMP
STRENGTHS = (0.5, 1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 8)           # 4.5, 5, 6 added before the first real run, see Deviations
FACTORS = (2, 4, 8)
N, FIRST, BOOT, REBUILD = 1000, 4900001, 10000, 2000
WANT = dict(LUCKY=200, PUSHED=200, FORCED=100, PLAIN=50, **{"TURNED UP": 50})
PUSHED_FROM, FORCED_FROM, SHUFFLE, GUESSES, N_SAVED = 4910001, 4920001, 490049, 60, 10000
CACHE, OUT = os.path.join(RUN, "cache"), RUN
SMOKE = os.environ.get("D49_SMOKE")            # a folder: tiny run on throwaway seeds with random ratings, to catch crashes only
if SMOKE:
    N, FIRST, BOOT, REBUILD, N_SAVED, SHUFFLE, GUESSES = 40, 9009201, 400, 400, 600, 1, 5
    PUSHED_FROM, FORCED_FROM = 9010001, 9020001
    WANT = {k: 8 for k in WANT}
    CACHE = OUT = SMOKE
AUDIBLE, SUSTAINED, SENSE_BAR, REPEAT_BAR, INSIDE_BAR, OPEN_BAR = 0.124, 0.50, -0.15, -0.035, 1.5, 2.0
PARTICLES = set("了呢啊呀嗎吧啦嘛也兮的著過麼")         # D15's list
WORDLIST = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"
MARKS = "~。，？！ \n"

stock = load(threads=1)
V, ID, W = stock.vocab, stock.id, stock.W
ROW = steer.rhyme_rows(V, SHEET)
MATES = (ROW[:, None] == ROW[None]) & (ROW[:, None] >= 0) & ~torch.eye(384, dtype=torch.bool)
CH = [i for i, c in enumerate(V) if c not in SPECIAL]           # the 376 Chinese characters
WORD = set(CH)
CLOSE = {ID[c] for c in steer.CLOSERS}
SOFT = CLOSE | {ID["，"], ID[" "]}
PY = load_table()
_n18 = sorted({PY[V[i]]["r18"] for i in CH})
R18 = torch.full((384,), -1)
R18[CH] = torch.tensor([_n18.index(PY[V[i]]["r18"]) for i in CH])
MATES18 = (R18[:, None] == R18[None]) & (R18[:, None] >= 0) & ~torch.eye(384, dtype=torch.bool)
ROWNAME = dict(zip(range(96, 115), ("a", "e/uo", "ie/üe", "i", "-i", "ü", "u", "ai", "ei", "an", "ian", "en", "in", "ang", "eng", "ing",
                                    "ong", "ao", "ou")))


# ======================================================================================
# helpers
# ======================================================================================
def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def hdr(s):
    print("\n" + "=" * 110 + f"\n{s}\n" + "=" * 110)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


def gen(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def edited(edit=None):
    """A fresh Daughter from a cloned W dict. edit() changes the clone in place, never the original."""
    W2 = {k: v.clone() for k, v in W.items()}
    if edit is not None:
        edit(W2)
    return Daughter(W2, {"config": stock.c, "vocab": V})


def turned_up(k):
    def edit(W2):
        W2["descriptors"][96:115] *= k
    return edited(edit)


def arm(name, mod, seeds, **kw):
    """The poems of one arm, cached in the run folder and spot-checked whenever they are read."""
    path = os.path.join(CACHE, f"arm-{name}.pt")
    seeds = list(seeds)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        r = steer.write(mod, seeds, MATES, **kw)
        torch.save(r | {"seeds": torch.tensor(seeds)}, path)
        with open(os.path.join(CACHE, f"poems-{name}.tsv.gz"), "wb") as raw, \
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.writelines(f"{s}\t{stock.decode(x).replace(chr(10), '⏎')}\n".encode("utf8") for s, x in zip(seeds, r["ids"].tolist()))
    r = torch.load(path)
    if r.pop("seeds").tolist() != seeds:
        blocked(f"{path} holds other seeds")
    k = [0, len(seeds) // 2, len(seeds) - 1]
    again = steer.write(mod, [seeds[i] for i in k], MATES, **kw)
    if not torch.equal(again["ids"], r["ids"][k]) or float((again["lp"] - r["lp"][k]).abs().max()) > 1e-9:
        blocked(f"{path} is stale")
    return r


def weights(n, reps, salt):
    g = gen(salt)
    for _ in range(reps // 200):
        yield torch.zeros(200, n, dtype=F64).scatter_add_(1, torch.randint(n, (200, n), generator=g), torch.ones(200, n, dtype=F64))


def q(x, *ps):
    return [float(v) for v in torch.quantile(x, torch.tensor(ps, dtype=F64))]


def boot(fn, n, salt, reps=None, lo=0.025, hi=0.975):
    """fn(weights) for resampled poems -> (estimate, lower, upper)"""
    est = float(fn(torch.ones(1, n, dtype=F64))[0])
    return (est,) + tuple(q(torch.cat([fn(w) for w in weights(n, reps or BOOT, salt)]), lo, hi))


def wilson(k, n):
    z = 1.959964
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def share_text(k, n):
    lo, hi = wilson(k, n)
    return f"{k} of {n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def boot_independent(a, b, salt=9000):
    """share(a) - share(b), two separate samples of 0/1, 95% interval"""
    g = gen(salt)
    a, b = (torch.tensor(v, dtype=F64) for v in (a, b))
    d = a[torch.randint(len(a), (BOOT, len(a)), generator=g)].mean(1) - b[torch.randint(len(b), (BOOT, len(b)), generator=g)].mean(1)
    return (float(a.mean() - b.mean()),) + tuple(q(d, 0.025, 0.975))


# ======================================================================================
# reading poems
# ======================================================================================
def walk(row, closers=CLOSE):
    """Every finished line of a poem, D28's rule: a dict with the place of its end, its stanza, its number in the stanza, its length,
    its end, the end of the line before (-1: none), the running rhyme (different characters in unbroken succession on the row of the
    line before) and the characters that ended a line of this poem earlier."""
    out, prev, chain, ended, last, at, size, j, st = [], -1, frozenset(), frozenset(), -1, -1, 0, 0, 0
    for t in range(1, len(row)):
        c = row[t]
        if c in closers:
            if last >= 0:
                out.append(dict(at=at, st=st, j=j, size=size, end=last, prev=prev, run=len(chain), ended=ended))
                r = int(ROW_[last])
                chain = frozenset() if r < 0 else chain | {last} if chain and prev >= 0 and ROW_[prev] == r else frozenset({last})
                prev, ended, last, size, j = last, ended | {last}, -1, 0, j + 1
            if c == 0:
                prev, chain, j, st = -1, frozenset(), 0, st + 1
        elif c in WORD:
            last, at, size = c, t, size + 1
    return out


ROW_ = ROW.tolist()
MATE_, MATE18_ = MATES.tolist(), MATES18.tolist()


class Words:
    """Share of characters inside dictionary words of 2+ characters (jieba list, max-probability path). From D11/D24."""

    def __init__(self):
        chars = [c for c in V if c not in MARKS + "＊"]
        conv = subprocess.run(["opencc", "-c", "t2s.json"], input="\n".join(chars) + "\n", capture_output=True, text=True,
                              check=True).stdout.split("\n")[:len(chars)]
        self.simple = dict(zip(chars, conv)) | {"妳": "你", "著": "着"}
        known, freq, total = set(self.simple.values()), {}, 0
        with open(WORDLIST, encoding="utf8") as f:
            for line in f:
                w, n = line.split(" ")[:2]
                total += int(n)
                if set(w) <= known:
                    freq[w] = max(int(n), 1)
        self.logp = {w: math.log(n / total) for w, n in freq.items()}
        self.unknown, self.longest, self.memo = math.log(1 / total), max(map(len, freq)), {}

    def inside(self, line):
        """(characters inside words, 1 if the last character is inside one)"""
        if line in self.memo:
            return self.memo[line]
        s = "".join(self.simple[c] for c in line)
        n, best, cut = len(s), [0.0] * (len(s) + 1), [0] * len(s)
        for i in range(n - 1, -1, -1):
            best[i], cut[i] = max((self.logp.get(s[i:j], self.unknown if j == i + 1 else -1e9) + best[j], j)
                                  for j in range(i + 1, min(n, i + self.longest) + 1))
        i = got = end = 0
        while i < n:
            wide = cut[i] - i
            got += wide * (wide > 1)
            end = int(wide > 1)
            i = cut[i]
        self.memo[line] = (got, end)
        return got, end


WORDS = Words()


def summarize(r, closers=CLOSE):
    ids = r["ids"]
    n = len(ids)
    s = dict(n=n, ids=ids)
    s["mk"] = (ids[:, 1:] == 0).sum(1).double()
    code = (ids[:, :-1] * 384 + ids[:, 1:]).sort(1).values
    s["db"] = (1 + (code[:, 1:] != code[:, :-1]).sum(1)).double() / LEN
    cols = ("sl", "sc", "nl", "lc", "na", "ns", "np", "rr", "r18", "again", "st3", "through", "ai", "wc", "wn", "we", "norow")
    per = {k: [0] * n for k in cols}
    pk, pa, pb, s["walks"] = [], [], [], []
    ai, ni = ID["愛"], ID["你"]
    for k, row in enumerate(ids.tolist()):
        run = 0
        for ch in row[1:]:                                      # complete stanzas as in D01
            if ch == 0:
                per["sl"][k] += run
                per["sc"][k] += run > 0
                run = 0
            else:
                run += 1
        per["ai"][k] = sum(a == ai and b == ni for a, b in zip(row, row[1:]))
        for piece in "".join(V[c] if c in WORD else " " for c in row).split():
            got, end = WORDS.inside(piece)
            per["wc"][k] += got
            per["wn"][k] += len(piece)
        steps, seen, by = walk(row, closers), set(), {}
        s["walks"].append(steps)
        for e in steps:
            a, b = e["prev"], e["end"]
            per["nl"][k] += 1
            per["lc"][k] += e["size"]
            here = by.setdefault(e["st"], [])
            here.append((a, b))
            if a < 0:
                continue
            per["na"][k] += 1
            i = e["at"]
            while row[i - 1] in WORD:
                i -= 1
            per["we"][k] += WORDS.inside("".join(V[c] for c in row[i:e["at"] + 1]))[1]
            per["norow"][k] += ROW_[a] < 0
            per["again"][k] += b != a and any(b == y for _, y in here[:-1])
            if a == b:
                per["ns"][k] += 1
            elif frozenset((a, b)) not in seen:
                seen.add(frozenset((a, b)))
                per["np"][k] += 1
                per["rr"][k] += MATE_[a][b]
                per["r18"][k] += MATE18_[a][b]
                pk.append(k)
                pa.append(a)
                pb.append(b)
        for lines in by.values():
            if len(lines) >= 3:
                per["st3"][k] += 1
                per["through"][k] += all(MATE_[a][b] for a, b in lines[1:])
    for k in cols:
        s[k] = torch.tensor(per[k], dtype=F64)
    pk, pa, pb = torch.tensor(pk), torch.tensor(pa), torch.tensor(pb)
    one = torch.ones(len(pk), dtype=F64)
    s["PA"] = torch.zeros(n, 384, dtype=F64).index_put_((pk, pa), one, accumulate=True)
    s["PB"] = torch.zeros(n, 384, dtype=F64).index_put_((pk, pb), one, accumulate=True)
    s["pairs"] = Counter(zip(pa.tolist(), pb.tolist()))
    if "rec" in r and closers is CLOSE:                          # how likely she finds the line-ends that have a line before them
        p, t = r["rec"][:, 0], r["rec"][:, 1]
        s["ne"] = torch.zeros(n, dtype=F64).index_add_(0, p, torch.ones(len(p), dtype=F64))
        s["le"] = torch.zeros(n, dtype=F64).index_add_(0, p, r["lp"][p, t - 1])
        s["changed"] = torch.zeros(n, dtype=F64).index_add_(0, p, (r["rec"][:, 3] != r["rec"][:, 4]).double())
    return s


def ratio(a, b, *ss):
    """w -> sum of column a over sum of column b"""
    return lambda w: (w @ ss[0][a]) / (w @ ss[0][b])


def chance_of(s, M):
    M = M.double()

    def f(w):
        ca, cb = w @ s["PA"], w @ s["PB"]
        return ((ca @ M) * cb).sum(1) / (ca.sum(1) * cb.sum(1) - (ca * cb).sum(1))
    return f


def rhyme_line(s, salt, col="rr", M=None):
    """(share, lo, hi), chance, (share / chance, lo, hi)"""
    M = MATES if M is None else M
    sh, ch = ratio(col, "np", s), chance_of(s, M)
    one = torch.ones(1, s["n"], dtype=F64)
    return boot(sh, s["n"], salt), float(ch(one)[0]), boot(lambda w: sh(w) / ch(w), s["n"], salt)


def paired(X, Y, key, salt, kind="mean", **kw):
    """change of a measure, Y minus X, poems of one seed kept together"""
    if kind == "mean":
        return boot(lambda w: w @ (Y[key] - X[key]) / w.sum(1), X["n"], salt, **kw)
    a, b = key
    return boot(lambda w: (w @ Y[a]) / (w @ Y[b]) - (w @ X[a]) / (w @ X[b]), X["n"], salt, **kw)


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}%"


def tri(v, f="+.3f"):
    return f"{v[0]:{f}} [{v[1]:{f}}, {v[2]:{f}}]"


def tri_pct(v, digits=1):
    return f"{100 * v[0]:.{digits}f}% [{100 * v[1]:.{digits}f}, {100 * v[2]:.{digits}f}]"


# ======================================================================================
# her own odds of a rhyme
# ======================================================================================
def dense(r):
    own = torch.zeros(len(r["rec"]), 384, dtype=F64)
    return own.scatter_(1, r["cand"].long(), r["own"].double())


def full_odds(name, r, n, pointer=True):
    """Her own odds over all 376 characters at the line-ends of the first n poems of an arm (steer.every_odds, single precision, cached).
    The push looks at 128 candidates only, and the running row is always among them because of the bonus: odds from those would flatter it."""
    path = os.path.join(CACHE, f"odds-{name}.pt")
    places = [(p, t) for p, t, *_ in r["rec"].tolist() if p < n]
    assert all(p < n for p, *_ in r["rec"][:len(places)].tolist())                # so row i here is record i of the arm
    small = Daughter({k: v.clone() for k, v in W.items()}, {"config": stock.c, "vocab": V}, dtype=torch.float32)
    if not os.path.exists(path):
        torch.save(steer.every_odds(small, r["ids"], places, pointer=pointer), path)
    own = torch.load(path)
    k = [i for i, (p, _) in enumerate(places) if p in (0, n - 1)]
    if len(own) != len(places) or float((steer.every_odds(small, r["ids"], [places[i] for i in k], pointer=pointer) - own[k]).abs().max()) > 1e-5:
        blocked(f"{path} is stale")
    return own.double(), n


def lift(r, s, pick, kind, salt, reps, odds=None):
    """At the line-ends that pick() chooses: her own chance (before any bonus) of ending on another character of the running row
    that has not ended a line of this poem yet (kind "new") or that has (kind "echo", the line before left out), against the same
    characters at the chosen line-ends of other poems whose running row is another one. -> n, actual, chance, (lift, lo, hi)
    odds: from full_odds(); without it the 128 candidates stored while writing."""
    own, n = odds or (dense(r), s["n"])
    at = [{e["at"]: e for e in steps} for steps in s["walks"]]
    use, tg = [], []
    for i, (p, t, a, _, _) in enumerate(r["rec"].tolist()):
        if p >= n:
            continue
        e = at[p][t]
        if e["prev"] != a:
            blocked("a stored line-end does not match the finished poem")
        if ROW_[a] >= 0 and pick(e):
            use.append(i)
            tg.append([m for m in range(384) if MATE_[a][m] and ((m in e["ended"]) == (kind == "echo"))])
    if len(use) < 20:
        return len(use), float("nan"), float("nan"), (float("nan"),) * 3
    own = own[use]
    T = torch.zeros(len(use), 384, dtype=F64)
    for i, ms in enumerate(tg):
        T[i, ms] = 1
    rows = (ROW[r["rec"][use, 2]] - 96)
    poem = r["rec"][use, 0]
    act = (own * T).sum(1)
    corr, cnt = torch.zeros(len(use), dtype=F64), torch.zeros(len(use), dtype=F64)
    where = {}
    for i, p in enumerate(poem.tolist()):
        where.setdefault(p, []).append(i)
    for group in where.values():
        for i in group:
            for j in group:
                if rows[i] != rows[j]:
                    corr[i] += float(own[j] @ T[i])
                    cnt[i] += 1

    def f(w):
        out = []
        for wp in w:
            wi = wp[poem]
            byrow = torch.zeros(19, 384, dtype=F64).index_add_(0, rows, own * wi[:, None])
            nrow = torch.zeros(19, dtype=F64).index_add_(0, rows, wi)
            other = (byrow.sum(0) - byrow)
            num = (T * other[rows]).sum(1) - wi * corr
            den = (nrow.sum() - nrow)[rows] - wi * cnt
            out.append(torch.stack([(wi @ act) / wi.sum(), (wi @ (num / den.clamp_min(1e-9))) / wi.sum()]))
        out = torch.stack(out)
        return out if w.shape[0] == 1 else out[:, 0] / out[:, 1]
    a, c = f(torch.ones(1, n, dtype=F64))[0].tolist()
    x = torch.cat([f(w) for w in weights(n, reps, salt)])
    lo, hi = q(x[x.isfinite()], 0.025, 0.975)
    return len(use), a, c, (a / c, lo, hi)


# ======================================================================================
# D15's swap test
# ======================================================================================
class Swap:
    """D15's U2 with its poems, places, replacements and arithmetic; the model that reads is a parameter."""

    def __init__(self):
        self.CI = {V[i]: k for k, i in enumerate(CH)}
        poems = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(os.path.join(D15, "corpus.txt"), encoding="utf8")]
        full = set(steer.CLOSERS)
        slots, count = [], Counter()
        for text in poems:
            stanzas, st, cur = [], [], []
            for p, ch in enumerate(text):
                if ch in full:
                    if cur:
                        st.append(cur)
                    cur = []
                    if ch == "~":
                        if st:
                            stanzas.append(st)
                        st = []
                elif ch in self.CI:
                    cur.append((p, ch))
            if st:
                stanzas.append(st)
            for st in stanzas:
                count.update(ln[-1][1] for ln in st)
            two = next((st for st in stanzas if len(st) >= 2), None)
            if two:
                slots.append((text, two[0][-1][0], two[1][-1][0]))
        pool = [self.CI[c] for c, k in count.items() if k >= 5]
        g = torch.Generator().manual_seed(20261224 + 8)
        self.batches, subs = [], []
        for text, pa, pb in slots:
            orig = self.CI[text[pa]]
            cand = [c for c in pool if c != orig]
            sub = [cand[k] for k in torch.randperm(len(cand), generator=g)[:8].tolist()]
            row, batch = stock.encode(text[:pb]), []
            for c in sub:
                r2 = list(row)
                r2[pa] = CH[c]
                batch.append(r2)
            self.batches.append(torch.tensor(batch))
            subs.append(sub)
        self.subs, self.pool = torch.tensor(subs), len(pool)
        ch = torch.tensor(CH)
        self.M = {"row": MATES[ch][:, ch].double(), "18": MATES18[ch][:, ch].double()}

    def read(self, mod):
        return torch.stack([mod.forward(b)[:, -1].exp()[:, CH] for b in self.batches])      # places x 8 x 376

    def boost(self, Q, which, salt=None):
        Mx = self.M[which][self.subs]
        num = (Q * Mx).sum(-1)
        cross = torch.einsum("slc,skc->skl", Q, Mx)
        partner = torch.gather(Mx, 2, self.subs[:, None, :].expand(-1, 8, -1))
        okl = (1 - partner) * (1 - torch.eye(8, dtype=F64))
        den = (cross * okl).sum(-1) / okl.sum(-1).clamp_min(1)
        use = (okl.sum(-1) > 0).double()
        a, b = (num * use).sum(1), (den * use).sum(1)
        if salt is None:
            return float(a.sum() / b.sum())
        return boot(lambda w: (w @ a) / (w @ b), len(a), salt)

    def itself(self, Q):
        own = torch.gather(Q, 2, self.subs[..., None]).squeeze(-1)
        every = torch.gather(Q, 2, self.subs[:, None, :].expand(-1, 8, -1))
        return float(own.sum() / ((every.sum(1) - own) / 7).sum())


# ======================================================================================
# couplets and the sheet
# ======================================================================================
def couplets(row):
    """Neighbouring lines of one stanza, same length, 4 to 7 characters, no character twice, no comma or space inside:
    (text as shown, do the two ends rhyme)."""
    out, before, cur, clean = [], None, [], True
    for c in row[1:]:
        if c in CLOSE:
            if cur:
                line = (tuple(cur), clean, V[c] if V[c] in "。？！" else "。")
                if before and before[1] and clean and len(before[0]) == len(cur) and 4 <= len(cur) <= 7 \
                        and len(set(before[0]) | set(cur)) == 2 * len(cur):
                    text = "".join(V[x] for x in before[0]) + before[2] + "".join(V[x] for x in cur) + line[2]
                    out.append((text, bool(MATE_[before[0][-1]][cur[-1]])))
                before = line
            cur, clean = [], True
            if c == 0:
                before = None
        elif c in WORD:
            cur.append(c)
        else:
            clean = clean and not cur                # a comma or a space between two characters of a line, or at its end
    return out


def collect(rows, want, test):
    """At most one couplet per poem, the first that passes the test; no text twice. -> texts, poems looked at"""
    got = []
    for k, row in enumerate(rows, 1):
        text = next((x for x, rhymes in couplets(row) if test(rhymes)), None)
        if text and text not in got:
            got.append(text)
            if len(got) == want:
                return got, k
    return got, len(rows)


def fresh_couplets(name, first, want, push):
    """Write pushed poems from seed `first` on, 200 at a time, until `want` rhyming couplets are found."""
    rows, k = [], 0
    while True:
        r = arm(f"{name}-{k}", stock, range(first + 200 * k, first + 200 * (k + 1)), push=push)
        rows += r["ids"].tolist()
        got, used = collect(rows, want, bool)
        if len(got) == want:
            return got, used, rows
        k += 1


def keep_file(name, body):
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            if f.read() != body:
                blocked(f"{name} on disk is not what these seeds give")
    else:
        with open(path, "w", encoding="utf8") as f:
            f.write(body)
    print(f"{name}: sha256 {sha(path)}")


def numbered(items):
    return "".join(f"{i} {t}\n" + ("\n" if i % 10 == 0 else "") for i, t in enumerate(items, 1))


def entries(name, items, allowed):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8") as f:
        got = [ln.split() for ln in f if ln.strip()]
    if [int(e[0]) for e in got] != list(range(1, len(items) + 1)) or any(len(e) != 3 or e[1] not in allowed or t[:2] != e[2]
                                                                         for e, t in zip(got, items)):
        blocked(f"{name}: entries do not match the sheet")
    print(f"{name}: {len(got)} entries, sha256 {sha(path)}")
    return {t: e[1] for t, e in zip(items, got)}


def main():
    # ==================================================================================
    hdr("GATES")
    # ==================================================================================
    print("D49 — steering her into rhyme (run 20261225-wave7-D49)" + ("  SMOKE TEST" if SMOKE else ""))
    weights_file = os.path.join(WDIR, "model.safetensors")
    if sha(weights_file) != SHA:
        blocked("weights sha256 mismatch")
    print(f"1. weights file sha256 {SHA[:12]}...{SHA[-5:]} OK; torch threads {torch.get_num_threads()}")
    fails = []

    def anchor(what, got, want):
        good = got == want
        if not good:
            fails.append(what)
        print(f"   {'OK  ' if good else 'FAIL'} {what}: {got}" + ("" if good else f" (was {want})"))

    rows_ok = all(int(W["descriptors"][96:115, i].argmax()) + 96 == ROW_[i] for i in CH if ROW_[i] >= 0)
    anchor("rhyme rows from D15's sheet = strongest of rows 96-114 in the table itself", str(rows_ok), "True")
    print(f"   characters with a rhyme row {int((ROW >= 0).sum())}, without {''.join(V[i] for i in CH if ROW_[i] < 0)}")

    seeds = list(range(FIRST, FIRST + N))
    R, S = {}, {}
    R["STOCK"] = arm("STOCK", stock, seeds, watch=True)
    print("2. nothing pushed: my writer against stock generate()")
    some = [1, 2, 3] + seeds[:10]
    mine = steer.write(stock, some, MATES)["ids"].tolist()
    anchor("seeds 1-3 and 10 main seeds identical", str(sum(stock.decode(r) == stock.generate("~", 80, temperature=0.85, seed=s)
                                                           for s, r in zip(some, mine))), "13")
    with gzip.open(os.path.join(D28, "cache", "poems-INTACT.tsv.gz"), "rt", encoding="utf8") as f:
        old = [ln.split("\t")[:2] for ln in f]
    n_old = 100 if SMOKE else 1000
    mine = steer.write(stock, [int(s) for s, _ in old[:n_old]], MATES)["ids"].tolist()
    anchor(f"D28's saved poems identical, of {n_old}", str(sum(stock.decode(r).replace("\n", "⏎") == t for r, (_, t) in zip(mine, old))),
           str(n_old))
    a_ = steer.write(stock, seeds[:10], MATES, watch=True)["ids"]
    anchor("looking ahead changes nothing, 10 main seeds", str(torch.equal(a_, R["STOCK"]["ids"][:10])), "True")

    R["REDRAW"] = arm("REDRAW", stock, seeds, push=0.0, watch=True)
    for b in STRENGTHS:
        R[b] = arm(f"push-{b:g}", stock, seeds, push=float(b), watch=True)
    print("3. looking ahead and taking back")
    worst = 0.0
    for name in ("REDRAW",) + STRENGTHS:
        r = R[name]
        for part in (slice(0, 20), slice(N - 20, N)):
            ids = r["ids"][part]
            lp = stock.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[..., 0]
            worst = max(worst, float((lp - r["lp"][part]).abs().max()))
    anchor(f"finished pushed poems read by one stock forward(), {40 * (1 + len(STRENGTHS))} poems, largest difference of a log-probability below 1e-9",
           str(worst < 1e-9), "True")
    print(f"   largest difference {worst:.1e}")
    one, two = (steer.write(stock, seeds[5:8], MATES, push=8.0)["ids"] for _ in range(2))
    anchor("same seed, same pushed poem, alone or in a batch", str(torch.equal(one, two) and torch.equal(one, R[8]["ids"][5:8])), "True")
    off, held, middle, gap = brute(R["STOCK"], 40)
    anchor("weights of 40 line-ends equal brute force through stock forward(), below 1e-6", str(off < 1e-6), "True")
    print(f"   largest difference {off:.1e}; the {steer.WIDE} candidates hold at least {100 * held:.2f}% of her odds (median {100 * middle:.2f}%)")
    anchor("the look at all 376 characters (single precision, for P3, S1 and S5) equals the same brute force, below 1e-5", str(gap < 1e-5), "True")
    S["STOCK"], S["REDRAW"] = summarize(R["STOCK"]), summarize(R["REDRAW"])
    print("4. taken back but not pushed (b = 0) against stock, 99.9% intervals")
    X = S["STOCK"]
    for what, v in (("rhyme share", paired(X, S["REDRAW"], ("rr", "np"), 1, "ratio", lo=0.0005, hi=0.9995)),
                    ("same character", paired(X, S["REDRAW"], ("ns", "na"), 2, "ratio", lo=0.0005, hi=0.9995)),
                    ("~ per poem", paired(X, S["REDRAW"], "mk", 3, lo=0.0005, hi=0.9995)),
                    ("distinct bigrams", paired(X, S["REDRAW"], "db", 4, lo=0.0005, hi=0.9995))):
        print(f"   {what}: change {tri(v, '+.4f')}")
        if not SMOKE:
            anchor(f"{what}, 0 inside", str(v[1] <= 0 <= v[2]), "True")

    print("5. receipt of the turned-up sheet, against a fresh load from disk")
    disk = load(threads=1).W
    UP = {k: turned_up(k) for k in FACTORS}
    for k, mod in UP.items():
        diff = [n for n in disk if not torch.equal(disk[n], mod.W[n])]
        rows = (disk["descriptors"] != mod.W["descriptors"]).any(1).nonzero().flatten().tolist()
        exact = torch.equal(mod.W["descriptors"][96:115], k * disk["descriptors"][96:115])
        anchor(f"x{k}: only descriptors rows 96-114, exactly {k} times", str(diff == ["descriptors"] and rows == list(range(96, 115)) and exact), "True")
        R[f"x{k}"] = arm(f"turned-up-{k}", mod, seeds, watch=True)
        mine = steer.write(mod, some, MATES)["ids"].tolist()
        anchor(f"x{k}: my writer equals the changed model's own generate(), 13 seeds",
               str(sum(stock.decode(r) == mod.generate("~", 80, temperature=0.85, seed=s) for s, r in zip(some, mine))), "13")
    anchor("tensors of the stock model in memory unchanged", str(all(torch.equal(disk[k], W[k]) for k in disk)), "True")

    print("6. earlier numbers")
    with open(os.path.join(D15, "corpus.txt"), encoding="utf8") as f:
        d15 = summarize(dict(ids=torch.tensor([[ID[c] for c in ln.rstrip("\n").replace("⏎", "\n")] for ln in f])))
    one = torch.ones(1, 400, dtype=F64)
    e = float(chance_of(d15, MATES18)(one)[0])
    anchor("D15 pairs, share, share minus chance, its 18 classes", f"{int(d15['np'].sum())}, {float(d15['r18'].sum() / d15['np'].sum()):.4f}, "
           f"{float(d15['r18'].sum() / d15['np'].sum()) - e:+.4f}", "3168, 0.0616, +0.0033")
    anchor("D15 same character", f"{int(d15['ns'].sum())} of {int(d15['na'].sum())}", "757 of 4291")
    d28 = summarize(dict(ids=torch.tensor([[ID[c] for c in t.replace("⏎", "\n")] for _, t in old])))
    one = torch.ones(1, 4000, dtype=F64)
    anchor("D28 pairs, share, chance", f"{int(d28['np'].sum()):,}, {100 * float(d28['r18'].sum() / d28['np'].sum()):.2f}%, "
           f"{100 * float(chance_of(d28, MATES18)(one)[0]):.2f}%", "31,785, 6.05%, 5.71%")
    print(f"   the same poems with the 19 rows of the sheet instead of 18 classes: D15 {100 * float(d15['rr'].sum() / d15['np'].sum()):.2f}%, "
          f"D28 {100 * float(d28['rr'].sum() / d28['np'].sum()):.2f}%, chance {100 * float(chance_of(d28, MATES)(one)[0]):.2f}%")
    swap = Swap()
    Q0 = swap.read(stock)
    anchor("D15 swap test, rhymes and the character itself", f"{swap.boost(Q0, '18'):.3f}, {swap.itself(Q0):.3f}", "1.008, 3.941")
    r = steer.write(stock, list(range(1, 21)), MATES, pointer=False)
    anchor("D06 distinct bigrams, seeds 1..20, pointer off", f"{float(summarize(r)['db'].mean()):.3f}", "0.832")
    checked = 0
    saved = []
    for path, first in SAVED:
        with gzip.open(os.path.join(RUNS, path), "rt", encoding="utf8") as f:
            texts = [json.loads(ln) for ln in f][:N_SAVED]
        k = [0, 1, 2, 3, 4] + [len(texts) - j for j in (5, 4, 3, 2, 1)]
        checked += sum(stock.decode(x) == texts[i] for i, x in zip(k, steer.write(stock, [first + i for i in k], MATES)["ids"].tolist()))
        saved += [[ID[c] for c in t] for t in texts]
    anchor("saved stock poems of D47 and D42 written again", str(checked), "30")
    if fails:
        blocked(f"gates failed: {fails}")

    # ==================================================================================
    hdr("SIZES")
    # ==================================================================================
    for b in STRENGTHS:
        S[b] = summarize(R[b])
    LINE = {k: rhyme_line(S[k], 10) for k in ("STOCK", "REDRAW") + STRENGTHS}
    base = LINE["STOCK"][0][0]
    b_star = next((b for b in STRENGTHS if LINE[b][0][1] >= SUSTAINED), None)
    first_audible = next((b for b in STRENGTHS if LINE[b][0][1] >= 2 * base), None)
    if SMOKE:
        b_star = 3                                              # so that the smoke test walks the usual path
    use = b_star or STRENGTHS[-1]
    print(f"{N:,} poems per arm, seeds {FIRST}..{FIRST + N - 1}")
    print(f"b*, the smallest strength on the list whose rhyme share has its lower 95% bound at 50% or more: {b_star}")
    R["OFF"] = arm("pointer-off", stock, seeds, pointer=False)
    R["OFFPUSH"] = arm(f"pointer-off-push-{use:g}", stock, seeds, pointer=False, push=float(use))
    ARM, looked = {}, {}
    ARM["LUCKY"], looked["LUCKY"] = collect(saved, WANT["LUCKY"], bool)
    ARM["PLAIN"], looked["PLAIN"] = collect(saved, WANT["PLAIN"], lambda x: not x)
    ARM["PUSHED"], looked["PUSHED"], pushed_rows = fresh_couplets(f"sheet-pushed-{use:g}", PUSHED_FROM, WANT["PUSHED"], float(use))
    ARM["FORCED"], looked["FORCED"], forced_rows = fresh_couplets("sheet-forced-8", FORCED_FROM, WANT["FORCED"], 8.0)
    ARM["TURNED UP"], looked["TURNED UP"] = collect(R["x4"]["ids"].tolist(), WANT["TURNED UP"], lambda x: True)
    texts = sorted({t for v in ARM.values() for t in v})
    items = [texts[i] for i in torch.randperm(len(texts), generator=torch.Generator().manual_seed(SHUFFLE)).tolist()]
    print("couplets for the sheet: " + ", ".join(f"{k} {len(v)}" for k, v in ARM.items()) + f"; different texts {len(items)}")
    keep_file("sheet.txt", numbered(items))
    only = {k: sorted(set(ARM[k]) - set(ARM[o])) for k, o in (("LUCKY", "PUSHED"), ("PUSHED", "LUCKY"))}
    g = torch.Generator().manual_seed(SHUFFLE + 1)
    drawn = [t for k in ("LUCKY", "PUSHED") for t in (only[k][i] for i in torch.randperm(len(only[k]), generator=g)[:GUESSES].tolist())]
    guess_items = [drawn[i] for i in torch.randperm(len(drawn), generator=g).tolist()]
    keep_file("guess-sheet.txt", numbered(guess_items))         # not to be opened before ratings.txt is locked
    if SMOKE:
        rng = random.Random(0)
        for fn, its, marks in (("ratings.txt", items, "012"), ("guess.txt", guess_items, "lp")):
            with open(os.path.join(OUT, fn), "w", encoding="utf8") as f:
                f.writelines(f"{i} {rng.choice(marks)} {t[:2]}\n" for i, t in enumerate(its, 1))
    rate, guess = entries("ratings.txt", items, "012"), entries("guess.txt", guess_items, "lp")
    if rate is None or guess is None:
        print("STOP: ratings.txt or guess.txt is missing. Read the sheet first, then guess.")
        return
    rate = {t: int(v) for t, v in rate.items()}

    import report                                               # everything below the line where the reader is unblinded
    report.main(sys.modules["__main__"], locals())

    hdr("END")
    print(f"weights file sha256 unchanged: {sha(weights_file) == SHA}; stock tensors in memory unchanged: "
          f"{all(torch.equal(disk[k], W[k]) for k in disk)}")
    print(f"runtime {time.time() - T0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    print("DONE")


def brute(r, want):
    """Her odds at `want` line-ends, spread over the arm, from nothing but stock forward() on every one of the 376 characters.
    -> largest difference from the stored ones, smallest and median share of all 376 held by the candidates that were looked at,
    largest difference from steer.every_odds()"""
    worst, held, picks, truth = 0.0, [], [], []
    closers = [ID[c] for c in steer.CLOSERS]
    for i in torch.linspace(0, len(r["rec"]) - 1, want).long().tolist():
        p, t = r["rec"][i, :2].tolist()
        text = r["ids"][p, :t].tolist()
        chance = steer.sampled(stock.forward(torch.tensor([text]))[0, -1].exp())
        after = steer.sampled(stock.forward(torch.tensor([text + [c] for c in CH]))[:, -1].exp())
        full = torch.zeros(384, dtype=F64)
        full[CH] = chance[CH] * after[:, closers].sum(1)
        cand = r["cand"][i].long()
        mine = full[cand] / full[cand].sum()
        worst = max(worst, float((mine - r["own"][i].double()).abs().max()))
        held.append(float(full[cand].sum() / full.sum()))
        picks.append((p, t))
        truth.append(full / full.sum())
    small = Daughter({k: v.clone() for k, v in W.items()}, {"config": stock.c, "vocab": V}, dtype=torch.float32)
    gap = float((steer.every_odds(small, r["ids"], picks).double() - torch.stack(truth)).abs().max())
    return worst, min(held), sorted(held)[want // 2], gap


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)                    # stderr is discarded by the lane's run command
        sys.exit(1)
