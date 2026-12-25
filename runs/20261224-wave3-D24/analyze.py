"""D24 — do the poems still read well without the pointer? (run 20261224-wave3-D24)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

The script writes sheet1.txt and sheet2.txt, prints only the gates, and stops until ratings1.txt, ratings2.txt
and guess1.txt exist. The key to a sheet is never written or printed before that; it is recomputed from the
seeds. --smoke runs the same code on other seeds, in a temporary folder, with random ratings, to catch crashes.
"""
import hashlib
import math
import os
import random
import subprocess
import sys
import tempfile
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

SMOKE = "--smoke" in sys.argv
OUT = tempfile.mkdtemp(prefix="d24-smoke-") if SMOKE else RUN
D11 = os.path.join(LANE, "runs", "20261224-wave2-D11")
ARMS = {"ON": (0.85, True), "OFF": (0.85, False), "HOT": (1.0, True)}  # temperature, pointer
CHARS = 80
BASE = 900_000 if SMOKE else 240_000
MATCHED, HEAT = range(BASE + 1, BASE + 121), range(BASE + 121, BASE + 181)
SCROLLS, PER_SCROLL, SCROLL_BASE = 160, 16, BASE + 10_000
FRESH = range(BASE + 20_001, BASE + 20_501)
PLANTS, SHUFFLE_SEED = 60, 20261224 if SMOKE else 240024
DELIMS = "~。，？！ \n"
WORDLIST = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"
BUCKETS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))
MEASURES = {  # name -> sign expected in PREREG.md, 0 = none
    "distinct bigrams": 1, "repeated lines": -1, "~ per poem": 1, "longest stanza": -1, "愛你": 0,
    "entropy": 1, "copy budget": -1, "confidence": -1, "weakest character": 0, "word cover": 1}


# ---------- small tools ----------
def hdr(s):
    print("\n" + "=" * 92 + f"\n{s}\n" + "=" * 92)


def abort(msg):
    print(f"ABORT: {msg}")
    sys.exit(1)


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pad(s, n):
    """left-justify to n columns, counting a Chinese character as two"""
    return s + " " * max(0, n - len(s) - sum(ord(c) > 0x2E80 for c in s))


def show(text):
    return text.replace("\n", "⏎")


# ---------- statistics (wilson, interval, paired, boot_paired: from D11's analyze.py) ----------
def paired(d):
    """mean and 95% t interval of per-seed differences (t = 1.98 at n = 120, 1.965 at n = 500)"""
    n, mu = len(d), mean(d)
    t = 1.96 + 2.4 / (n - 1)
    half = t * math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1) / n)
    return mu, mu - half, mu + half


def wilson(k, n):
    z = 1.959964
    if not n:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_p(k, n):
    """two-sided exact p for k of n against one half"""
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n) if n else 1.0


def interval(d):
    d = d[~d.isnan()].sort().values
    return float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])


def boot_mean(d, reps=10_000):
    """mean of d with a 95% bootstrap interval"""
    g = torch.Generator().manual_seed(0)
    d = torch.tensor(d, dtype=torch.float64)
    return (float(d.mean()),) + interval(d[torch.randint(len(d), (reps, len(d)), generator=g)].mean(1))


def boot_paired(a, b, reps=10_000):
    """share(a) - share(b) for two arms read on the same scrolls; None = no couplet on that scroll"""
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(len(a), (reps, len(a)), generator=g)
    share = []
    for v in (a, b):
        has = torch.tensor([x is not None for x in v], dtype=torch.float64)
        val = torch.tensor([x or 0 for x in v], dtype=torch.float64)
        share.append(((val[idx].sum(1) / has[idx].sum(1)), float(val.sum() / has.sum())))
    return (share[0][1] - share[1][1],) + interval(share[0][0] - share[1][0])


def ranks(v):
    """average ranks along the last dimension"""
    return (v[..., :, None] > v[..., None, :]).sum(-1).double() + \
        ((v[..., :, None] == v[..., None, :]).sum(-1).double() + 1) / 2


def pearson(a, b):
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.pow(2).sum(-1) * b.pow(2).sum(-1)).sqrt()


def track(x, y, reps=10_000):
    """rank correlation, 95% bootstrap interval over pairs, permutation p"""
    x = torch.tensor([round(v, 9) for v in x], dtype=torch.float64)
    y = torch.tensor(y, dtype=torch.float64)
    rx, ry = ranks(x), ranks(y)
    rho = float(pearson(rx, ry))
    g = torch.Generator().manual_seed(0)
    boot, hits = [], 0
    for _ in range(reps // 500):
        i = torch.randint(len(x), (500, len(x)), generator=g)
        boot.append(pearson(ranks(x[i]), ranks(y[i])))
        j = torch.rand(500, len(x), generator=g).argsort(-1)
        hits += int((pearson(rx, ry[j]).abs() >= abs(rho) - 1e-12).sum())
    return (rho,) + interval(torch.cat(boot)) + ((1 + hits) / (1 + reps),)


def holm(ps):
    order, out, worst = sorted(range(len(ps)), key=ps.__getitem__), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = worst
    return out


# ---------- writing poems ----------
def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def fast_poems(m, seeds, temp, pointer=True):
    """D11's batched generator, copied unchanged: a key/value cache, each step computes only the newest
    character. pointer=False is D06's cut. Returns (text, mean entropy in bits, mean copy budget)."""
    W, width, half = m.W, m.c["width"], m.c["width"] // 2
    B, root = len(seeds), math.sqrt(width)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, CHARS + 1, dtype=torch.long)
    ids[:, 0] = m.id["~"]
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads + ["pointer"]}
    V = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=torch.float64) for n in K}
    own, copied = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)

    def scores(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = x @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(CHARS):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = norm(x), 0
            for i in range(m.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = scores(h, n, i, t).softmax(-1)
                V[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None, :] @ V[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, scores(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
            p, c = both[:, :m.c["vocab"]].clone(), both[:, m.c["vocab"]:]
            p.scatter_add_(1, ids[:, :t + 1], c)
            copied += c.sum(-1)
        else:
            p = logits.softmax(-1)
        own += torch.special.entr(p).sum(-1) / math.log(2)
        lp = p.log()
        lp[:, 1] = -torch.inf
        q = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return [(m.decode(r), float(e) / CHARS, float(c) / CHARS)
            for r, e, c in zip(ids.tolist(), own, copied)]


def write(m, arm, seeds, size=100):
    seeds, out = list(seeds), []
    for i in range(0, len(seeds), size):
        out += fast_poems(m, seeds[i:i + size], *ARMS[arm])
    return out


def stock_poem(m, arm, seed):
    """Stock generate(). For OFF its forward is D06's second route: stock forward, the copied part taken
    back out, the rest scaled up to 1. Shares no model code with fast_poems."""
    temp, pointer = ARMS[arm]
    if pointer:
        return poem(m, seed, n=CHARS, temperature=temp)
    stock = m.forward

    def forward(ids, cache=None):
        c, T = {}, ids.shape[1]
        p = stock(ids, c).exp()
        rest = p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), c["copy"])
        rest = rest.clamp_min(0)
        return (rest / rest.sum(-1, keepdim=True)).log()

    m.forward = forward
    try:
        return poem(m, seed, n=CHARS, temperature=temp)
    finally:
        del m.forward


# ---------- reading poems (lines_of, pairs_of, distinct, Words: from D11's analyze.py) ----------
def lines_of(text):
    """(line, first mark after it, stanza number) for every closed line"""
    out, cur, stanza = [], "", 0
    for ch in text:
        if ch in DELIMS:
            if cur:
                out.append((cur, ch, stanza))
                cur = ""
            stanza += ch == "~"
        else:
            cur += ch
    return out


def pairs_of(text):
    """(shown text, is it clean) for every couplet-shaped pair, in reading order"""
    ls, out = lines_of(text), []
    for (a, ma, sa), (b, mb, sb) in zip(ls, ls[1:]):
        if sa == sb and len(a) == len(b) and 4 <= len(a) <= 7:
            shown = a + (ma if ma in "。，？！" else "。") + b + (mb if mb in "。？！" else "。")
            out.append((shown, len(set(a + b)) == len(a + b)))
    return out


def distinct(text):
    return len({text[i:i + 2] for i in range(len(text) - 1)}) / (len(text) - 1)


class Words:
    """Share of characters inside dictionary words of 2+ characters (jieba list, max-probability path)."""

    def __init__(self, m):
        chars = [c for c in m.vocab if c not in DELIMS + "＊"]
        conv = subprocess.run(["opencc", "-c", "t2s.json"], input="\n".join(chars) + "\n",
                              capture_output=True, text=True, check=True).stdout.split("\n")[:len(chars)]
        self.simple = dict(zip(chars, conv)) | {"妳": "你", "著": "着"}  # opencc leaves these two alone
        if any(len(v) != 1 for v in self.simple.values()):
            abort("character mapping is not one to one")
        known, freq, total = set(self.simple.values()), {}, 0
        with open(WORDLIST, encoding="utf8") as f:
            for line in f:
                w, n = line.split(" ")[:2]
                total += int(n)
                if set(w) <= known:
                    freq[w] = max(int(n), 1)
        self.logp = {w: math.log(n / total) for w, n in freq.items()}
        self.unknown, self.longest = math.log(1 / total), max(map(len, freq))

    def inside(self, line):
        s = "".join(self.simple[c] for c in line)
        n, best, cut = len(s), [0.0] * (len(s) + 1), [0] * len(s)
        for i in range(n - 1, -1, -1):
            best[i], cut[i] = max((self.logp.get(s[i:j], self.unknown if j == i + 1 else -1e9) + best[j], j)
                                  for j in range(i + 1, min(n, i + self.longest) + 1))
        i = got = 0
        while i < n:
            got += (cut[i] - i) * (cut[i] - i > 1)
            i = cut[i]
        return got

    def cover(self, lines):
        lines = list(lines)
        return sum(map(self.inside, lines)) / max(1, sum(map(len, lines)))


def closing(texts):
    """D05's count: per stanza length so far, how often a 。 is followed by ~ -> {bucket: (hits, n)}"""
    got = {b: [0, 0] for b in BUCKETS}
    for text in texts:
        length = 0
        for t in range(1, CHARS):
            length = 0 if text[t] == "~" else length + 1
            if text[t] == "。":
                b = next(b for b in BUCKETS if b[0] <= length <= b[1])
                got[b][0] += text[t + 1] == "~"
                got[b][1] += 1
    return got


def rates(got):
    return " ".join(f"{100 * k / n:.1f}" for k, n in got.values())


def measure(m, words, rows):
    """the ten measures of PREREG.md for each (text, entropy, copy budget)"""
    ids = torch.tensor([m.encode(r[0]) for r in rows])
    gm, low = [], []
    for part in ids.split(60):
        lp = m.forward(part[:, :-1]).gather(2, part[:, 1:, None])[:, :, 0]
        gm += lp.mean(1).exp().tolist()
        low += lp.min(1).values.exp().tolist()
    out = []
    for (text, own, copy), g, w in zip(rows, gm, low):
        ls = [x for x, _, _ in lines_of(text)]
        out.append({"distinct bigrams": distinct(text), "repeated lines": 1 - len(set(ls)) / len(ls) if ls else 0.0,
                    "~ per poem": text[1:].count("~"), "longest stanza": max(map(len, text[1:].split("~"))),
                    "愛你": text.count("愛你"), "entropy": own, "copy budget": copy, "confidence": g,
                    "weakest character": w, "word cover": words.cover(ls)})
    return out


# ---------- the sheets ----------
def keep(name, body):
    """write a sheet once; later runs must rebuild exactly what was read"""
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            if f.read() != body:
                abort(f"{name} on disk is not the sheet these seeds give")
    else:
        with open(path, "w", encoding="utf8") as f:
            f.write(body)
    print(f"{name}: sha256 {sha(path)}")


def make_sheet1(pairs, name="sheet1.txt", shuffle=SHUFFLE_SEED):
    """pairs: (kind, seed, {arm: text}). Order, sides and tags come from one generator; no arm is written."""
    g = torch.Generator().manual_seed(shuffle)
    order = torch.randperm(len(pairs), generator=g).tolist()
    off_first = torch.randint(0, 2, (len(pairs),), generator=g).tolist()
    letters = "abcdefghjkmnpqrstuvwxyz"
    tags = [a + b for a in letters for b in letters]
    tags = [tags[i] for i in torch.randperm(len(tags), generator=g).tolist()]
    items, body = [], ""
    for n, (i, first) in enumerate(zip(order, off_first), 1):
        kind, seed, text = pairs[i]
        arms = sorted(text, key=lambda a: (a == "OFF") != bool(first))
        items.append({"n": n, "kind": kind, "seed": seed, "arms": arms, "texts": [text[a] for a in arms],
                      "tags": tags[2 * n - 2:2 * n]})
        body += f"#{n}\n" + "".join(f"{tag}  {show(text[a])}\n" for tag, a in zip(items[-1]["tags"], arms)) + "\n"
    keep(name, body)
    return items


def make_sheet2(texts, name="sheet2.txt", shuffle=SHUFFLE_SEED + 1):
    texts = sorted(set(texts))
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(shuffle)).tolist()
    items = [texts[i] for i in order]
    keep(name, "".join(f"{i} {t}\n" + ("\n" if i % 10 == 0 else "") for i, t in enumerate(items, 1)))
    return items


def entries(name, count):
    """the non-empty lines of a hand-written file, split; None if it does not exist yet"""
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8") as f:
        got = [line.split() for line in f if line.strip()]
    if sorted(int(e[0]) for e in got) != list(range(1, count + 1)):
        abort(f"{name}: needs exactly one entry for each of 1..{count}")
    print(f"{name}: {len(got)} entries, sha256 {sha(path)}")
    return sorted(got, key=lambda e: int(e[0]))


def read_ratings1(items, name="ratings1.txt"):
    got = entries(name, len(items))
    for it, e in zip(items, got or []):
        side = {it["tags"][0]: 0, it["tags"][1]: 1, "=": None}.get(e[1], "bad") if len(e) == 5 else "bad"
        marks = [int(x) for x in e[2:4]] if side != "bad" else []
        ok = side != "bad" and all(x in (0, 1, 2) for x in marks) and (
            marks[0] == marks[1] and e[4] == "-" if side is None else marks[side] >= marks[1 - side] and e[4] in "srh")
        if not ok:
            abort(f"{name}: bad entry '{' '.join(e)}'")
        it["marks"] = dict(zip(it["arms"], marks))
        it["why"], it["side"] = e[4], side
        it["pref"] = 0 if side is None else 1 if it["arms"][side] == "OFF" else -1
    return got


def read_guess1(items, name="guess1.txt"):
    got = entries(name, len(items))
    for it, e in zip(items, got or []):
        if len(e) != 2 or e[1] not in it["tags"]:
            abort(f"{name}: bad entry '{' '.join(e)}'")
        it["guess"] = it["arms"][it["tags"].index(e[1])] == "OFF"
    return got


def read_ratings2(items, name="ratings2.txt"):
    got = entries(name, len(items))
    for t, e in zip(items, got or []):
        if len(e) != 3 or e[1] not in ("0", "1", "2") or t[:2] != e[2]:
            abort(f"{name}: bad entry '{' '.join(e)}'")
    return got and {t: int(e[1]) for t, e in zip(items, got)}


def d11_plants(taken):
    """60 couplets rated by D11's reader, without any I had seen with a rating"""
    with open(os.path.join(D11, "output.txt"), encoding="utf8") as f:
        printed = f.read()
    rated, skip = {}, set(taken)
    for k in (1, 2, 3):
        with open(os.path.join(D11, f"sheet{k}.txt"), encoding="utf8") as f:
            sheet = dict(line.split() for line in f if line.strip())
        with open(os.path.join(D11, f"ratings{k}.txt"), encoding="utf8") as f:
            for n, r, head in (line.split() for line in f if line.strip()):
                if sheet[n][:2] != head:
                    abort("D11's sheets and ratings do not line up")
                rated[sheet[n]] = int(r)
        if k == 3:
            skip |= {sheet[str(n)] for n in range(1, 23)}
    pool = sorted(t for t in rated if t not in skip and t not in printed)
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(SHUFFLE_SEED + 2)).tolist()
    return {pool[i]: rated[pool[i]] for i in order[:PLANTS]}, len(rated), len(pool)


def first_couplets(m, arm):
    """D11's arm U: per scroll, the first couplet-shaped pair of its 16 poems. Also how many poems it took."""
    found, poems = [None] * SCROLLS, [PER_SCROLL] * SCROLLS
    for j in range(PER_SCROLL):
        todo = [s for s in range(SCROLLS) if found[s] is None]
        if not todo:
            break
        for s, (text, _, _) in zip(todo, write(m, arm, [SCROLL_BASE + PER_SCROLL * s + j for s in todo])):
            ps = pairs_of(text)
            if ps:
                found[s], poems[s] = ps[0][0], j + 1
    return found, poems


def random_ratings(items1, items2, names=("ratings1.txt", "guess1.txt", "ratings2.txt")):
    rng = random.Random(0)
    with open(os.path.join(OUT, names[0]), "w", encoding="utf8") as f, \
            open(os.path.join(OUT, names[1]), "w", encoding="utf8") as h:
        for it in items1:
            a, b, side = rng.randint(0, 2), rng.randint(0, 2), rng.choice([0, 0, 1, 1, None])
            a, b = (a, a) if side is None else (max(a, b), min(a, b)) if side == 0 else (min(a, b), max(a, b))
            f.write(f"{it['n']} {'=' if side is None else it['tags'][side]} {a} {b} {'-' if side is None else rng.choice('srh')}\n")
            h.write(f"{it['n']} {rng.choice(it['tags'])}\n")
    with open(os.path.join(OUT, names[2]), "w", encoding="utf8") as f:
        f.writelines(f"{i} {rng.randint(0, 2)} {t[:2]}\n" for i, t in enumerate(items2, 1))


# ---------- reporting ----------
def share_text(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n if n else float('nan'):.3f} ({k} of {n}) [{lo:.3f}, {hi:.3f}]"


def diff_text(r):
    return f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"


def wins(items):
    """OFF's wins, the other arm's wins, ties"""
    c = Counter(it["pref"] for it in items)
    return c[1], c[-1], c[0]


def report_wins(label, items, other):
    a, b, tie = wins(items)
    print(f"  {label}: OFF preferred {a}, {other} preferred {b}, cannot choose {tie}")
    print(f"    OFF's share of the decided pairs: {share_text(a, a + b)}, exact two-sided p {binom_p(a, a + b):.4f}")
    r = boot_mean([(it["pref"] + 1) / 2 for it in items])
    print(f"    the same with ties as half a win: {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
    return a, b


# ---------- added after unblinding (PREREG.md, Deviations): no effect on the verdict ----------
STANZA_BASE, STANZA_PAIRS = BASE + 30_001, 120
BOOK_BASE, BOOK_SLOTS = BASE + 40_001, 120


def last_stanza(text):
    """the last closed stanza of 10 to 30 characters, or None"""
    closed = [s.strip(" \n") for s in text[1:].split("~")[:-1]]
    return next((s for s in reversed(closed) if 10 <= len(s) <= 30), None)


def stanza_pairs(m):
    """seeds in order until 120 have such a stanza in both arms, with different texts"""
    pairs, start = [], STANZA_BASE
    while True:
        seeds = range(start, start + 100)
        for s, x, z in zip(seeds, write(m, "OFF", seeds), write(m, "ON", seeds)):
            off, on = last_stanza(x[0]), last_stanza(z[0])
            if off and on and off != on:
                pairs.append(("stanza", s, {"OFF": off, "ON": on}))
                if len(pairs) == STANZA_PAIRS:
                    return pairs
        start += 100


def two_lines(shown):
    half = len(shown) // 2
    return shown[:half - 1], shown[half:-1]


def book(m, texts, size):
    """D11's recipe: everyone's couplets without a repeated character, her most confident first, no line reused"""
    clean = sorted({t for x in texts for t, ok in pairs_of(x) if ok})
    conf, by_len = {}, {}
    for t in clean:
        by_len.setdefault(len(t), []).append(t)
    for group in by_len.values():
        for i in range(0, len(group), 500):
            ids = torch.tensor([m.encode("~" + t) for t in group[i:i + 500]])
            lp = m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[:, :, 0]
            conf |= dict(zip(group[i:i + 500], lp.mean(1).exp().tolist()))
    used, out = set(), []
    for t in sorted(clean, key=lambda t: (-conf[t], t)):
        if not used & set(two_lines(t)):
            out.append(t)
            used |= set(two_lines(t))
            if len(out) == size:
                break
    return out, conf, len(clean)


def boot_independent(a, b, reps=10_000):
    """share(a) - share(b) with a 95% bootstrap interval, two separate samples of 0/1 (from D11)"""
    g = torch.Generator().manual_seed(0)
    a, b = (torch.tensor(v, dtype=torch.float64) for v in (a, b))
    d = a[torch.randint(len(a), (reps, len(a)), generator=g)].mean(1) \
        - b[torch.randint(len(b), (reps, len(b)), generator=g)].mean(1)
    return (float(a.mean() - b.mean()),) + interval(d)


TIME_WORDS = {"年年", "歲歲", "月月", "朝朝", "暮暮"}  # real doubles that the dictionary lacks


def stutters(words, text):
    """the same character twice in a row where that is not a word (看看 and 年年 are words, 也也 is not)"""
    return [x + z for x, z in zip(text, text[1:]) if x == z and x not in DELIMS
            and x + z not in TIME_WORDS and words.simple[x] * 2 not in words.logp]


def stutter_report(words, corpus, couplet, rate2, groups):
    hdr("E3 — stutters: a doubled character that is not a word. Eleventh measure, thought of after unblinding")
    n = {arm: [stutters(words, r[0]) for r in rows] for arm, rows in corpus.items()}
    print(f"  {len(FRESH)} fresh poems per arm:")
    for arm, v in n.items():
        top = Counter(x for w in v for x in w).most_common(10)
        print(f"    {arm:3s}  per poem {mean(map(len, v)):.3f}; poems with at least one {sum(map(bool, v))} of {len(v)}; "
              "most common: " + ", ".join(f"{w} {k}" for w, k in top))
    for x, z in (("OFF", "ON"), ("HOT", "ON"), ("OFF", "HOT")):
        print(f"    {x} minus {z}: " + diff_text(paired([len(i) - len(j) for i, j in zip(n[x], n[z])])))
    for label, items, other in groups:
        c = {arm: [len(stutters(words, dict(zip(it["arms"], it["texts"]))[arm])) for it in items] for arm in ("OFF", other)}
        d = [x - z for x, z in zip(c["OFF"], c[other])]
        r = track(d, [it["pref"] for it in items])
        print(f"  {label}: {other} {mean(c[other]):.3f}, OFF {mean(c['OFF']):.3f}, OFF minus {other} {diff_text(paired(d))}\n"
              f"    rank correlation with the preference {diff_text(r)}, p {r[3]:.4f}")
        for name, test in ((f"more in {other}", lambda x: x < 0), ("same number", lambda x: x == 0), ("more in OFF", lambda x: x > 0)):
            x, z, _ = wins([it for it, v in zip(items, d) if test(v)])
            print(f"    {name}: OFF preferred {share_text(x, x + z)}")
    for arm, v in couplet.items():
        hit = [t for t in v if t and stutters(words, t)]
        print(f"  first couplets, {arm}: {len(hit)} of {len(v)} have a stutter, {sum(rate2[t] == 2 for t in hit)} of those rated ready")


STANZA_MEASURES = {"distinct bigrams": 1, "repeated lines": -1, "confidence": 1, "weakest character": 1, "word cover": 1, "length": 0}


def stanza_measures(m, words, stanza):
    text = "~" + stanza
    ids = torch.tensor([m.encode(text)])
    lp = m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[0, :, 0]
    ls = [line for line, _, _ in lines_of(text + "~")]
    return {"distinct bigrams": distinct(text), "repeated lines": 1 - len(set(ls)) / len(ls), "confidence": float(lp.mean().exp()),
            "weakest character": float(lp.min().exp()), "word cover": words.cover(ls), "length": len(stanza)}


def stanza_report(m, words, items):
    hdr("E4 — which measure tracks the preference between two stanzas? E1's pairs, difference OFF minus ON")
    v = {arm: [stanza_measures(m, words, dict(zip(it["arms"], it["texts"]))[arm]) for it in items] for arm in ("ON", "OFF")}
    y = [it["pref"] for it in items]
    d = {k: [x[k] - z[k] for x, z in zip(v["OFF"], v["ON"])] for k in STANZA_MEASURES}
    got = {k: track(d[k], y) for k in STANZA_MEASURES}
    adj = dict(zip(STANZA_MEASURES, holm([got[k][3] for k in STANZA_MEASURES])))
    n = sum(map(abs, y))
    print("  measure             ON      OFF     OFF minus ON               rank correlation            p       Holm    picks my choice")
    for k in sorted(STANZA_MEASURES, key=lambda k: -abs(got[k][0])):
        sign = STANZA_MEASURES[k] or 1
        hit = sum(0.5 if abs(x) < 1e-9 else float(x * sign * z > 0) for x, z in zip(d[k], y) if z)
        print(f"  {pad(k, 18)}  {mean(x[k] for x in v['ON']):6.3f}  {mean(x[k] for x in v['OFF']):6.3f}  {diff_text(paired(d[k])):25s}  "
              f"{diff_text(got[k]):26s}  {got[k][3]:.4f}  {adj[k]:.4f}  {'higher' if sign > 0 else 'lower'}: {hit:g} of {n}")


def added(m, couplet, rate2, items1, corpus, words):
    print("\n" + "-" * 92 + "\nADDED AFTER UNBLINDING (PREREG.md, Deviations). Exploratory, no effect on the verdict\n" + "-" * 92)
    print("P2 again, split by whether the couplet repeats its own line:")
    for label, want in (("repeats its line", True), ("two different lines", False)):
        v = {arm: [None if t is None or (two_lines(t)[0] == two_lines(t)[1]) != want else int(rate2[t] == 2)
                   for t in couplet[arm]] for arm in couplet}
        n = {arm: [x for x in v[arm] if x is not None] for arm in v}
        print(f"  {label}: ready ON {share_text(sum(n['ON']), len(n['ON']))}, OFF {share_text(sum(n['OFF']), len(n['OFF']))}; "
              f"OFF minus ON {diff_text(boot_paired(v['OFF'], v['ON']))}")

    fresh_book, ready_there = [], 0
    with open(os.path.join(D11, "output.txt"), encoding="utf8") as f:
        for line in f.read().split("THE FRESH BOOK", 1)[1].splitlines():
            if "  rated " in line:
                fresh_book.append(line.split()[-1])
                ready_there += "  rated 2 " in line
    again, _, _ = book(m, [r[0] for r in write(m, "ON", range(100_000 + 16 * 300, 100_000 + 16 * 360))], 60)
    print(f"gate, recipe code: {sum(x == z for x, z in zip(again, fresh_book))} of {len(fresh_book)} couplets of D11's fresh book rebuilt, in order")
    if again != fresh_book:
        abort("D11's recipe is not reproduced")

    pairs = stanza_pairs(m)
    print(f"E1: {len(pairs)} stanza pairs from seeds {pairs[0][1]}..{pairs[-1][1]}")
    items3 = make_sheet1(pairs, "sheet3.txt", SHUFFLE_SEED + 3)
    seeds = range(BOOK_BASE, BOOK_BASE + 16 * BOOK_SLOTS)
    books = {arm: book(m, [r[0] for r in write(m, arm, seeds)], BOOK_SLOTS) for arm in ("ON", "OFF")}
    print(f"E2: {len(seeds)} poems per arm, seeds {seeds[0]}..{seeds[-1]}, {BOOK_SLOTS} slots")
    items4 = make_sheet2([t for b, _, _ in books.values() for t in b], "sheet4.txt", SHUFFLE_SEED + 4)
    print(f"sheet 4: {len(items4)} different couplets")
    if SMOKE:
        random_ratings(items3, items4, ("ratings3.txt", "guess3.txt", "ratings4.txt"))
    if not read_ratings1(items3, "ratings3.txt") or not (rate4 := read_ratings2(items4, "ratings4.txt")) \
            or not read_guess1(items3, "guess3.txt"):
        print("STOP: ratings3.txt, ratings4.txt or guess3.txt is missing. Read the sheets first.")
        return

    hdr("E1 — one stanza against one stanza, same seed, pointer off against on")
    text = {arm: [dict(zip(it["arms"], it["texts"]))[arm] for it in items3] for arm in ("ON", "OFF")}
    print("  stanza length, mean characters: " + ", ".join(f"{arm} {mean(map(len, text[arm])):.1f}" for arm in text)
          + "; stanzas that repeat a line: " + ", ".join(
              f"{arm} {sum(len(set(x)) < len(x) for x in ([l for l, _, _ in lines_of(t + '~')] for t in text[arm]))}" for arm in text))
    report_wins(f"{len(items3)} stanza pairs", items3, "ON")
    for arm in ("ON", "OFF"):
        r = [it["marks"][arm] for it in items3]
        print(f"  {arm:3s}  ready (2) {share_text(r.count(2), len(r))}, almost {r.count(1)}, broken {r.count(0)}, mean mark {mean(r):.3f}")
    for what, f in (("mean mark", lambda x: x), ("share rated 2", lambda x: x == 2), ("share rated 0", lambda x: x == 0)):
        print(f"  OFF minus ON, {what}: " + diff_text(boot_mean([f(it["marks"]["OFF"]) - f(it["marks"]["ON"]) for it in items3])))
    for sign, arm in ((1, "OFF"), (-1, "ON")):
        c = Counter(it["why"] for it in items3 if it["pref"] == sign)
        print(f"  main reason when {arm} won: s {c['s']}, r {c['r']}, h {c['h']}")
    k = sum(it["guess"] for it in items3)
    print(f"  pointer-less stanza picked out: {share_text(k, len(items3))}, exact two-sided p {binom_p(k, len(items3)):.4f}")
    for name, sub in (("right", [it for it in items3 if it["guess"]]), ("wrong", [it for it in items3 if not it["guess"]])):
        x, z, tie = wins(sub)
        print(f"    guess {name}: OFF preferred {x}, ON {z}, cannot choose {tie}; OFF's share {share_text(x, x + z)}")
    believed = sum((it["pref"] == 1) == it["guess"] for it in items3 if it["pref"])
    print(f"    preferred the stanza believed to be pointer-less: {share_text(believed, sum(it['pref'] != 0 for it in items3))}")
    first = Counter(it["side"] for it in items3)
    print(f"  the stanza shown first was preferred in {share_text(first[0], first[0] + first[1])}")

    hdr("E2 — D11's recipe with the pointer on and off")
    ready = {}
    for arm, (b, conf, n) in books.items():
        r = [rate4[t] for t in b]
        ready[arm] = [int(x == 2) for x in r]
        half = len(b) // 2
        print(f"  {arm:3s}  {n} different clean couplets in the pool; ready (2) {share_text(r.count(2), len(r))}, almost {r.count(1)}, "
              f"broken {r.count(0)}; more confident half {sum(ready[arm][:half])} of {half}, less confident half "
              f"{sum(ready[arm][half:])} of {len(b) - half}; mean confidence {mean(conf[t] for t in b):.3f}")
    print(f"  ready, OFF minus ON: {diff_text(boot_independent(ready['OFF'], ready['ON']))}")
    print(f"  couplets in both books: {len(set(books['ON'][0]) & set(books['OFF'][0]))}")
    print(f"  D11's reader on D11's own fresh book, same recipe, pointer on: ready {share_text(ready_there, len(fresh_book))}")

    stutter_report(words, corpus, couplet, rate2, (
        ("matched pairs", [it for it in items1 if it["kind"] == "matched"], "ON"),
        ("heat pairs", [it for it in items1 if it["kind"] == "heat"], "HOT"),
        ("stanza pairs, E1", items3, "ON")))
    stanza_report(m, words, items3)

    hdr("SHEET 3 UNBLINDED — pair, seed, preferred arm, reason, guess; then arm, mark, stanza")
    for it in items3:
        won = "tie" if it["side"] is None else it["arms"][it["side"]]
        print(f"#{it['n']} seed {it['seed']}  preferred: {won}  reason: {it['why']}  guess: {'right' if it['guess'] else 'wrong'}")
        for arm, t in zip(it["arms"], it["texts"]):
            print(f"  {arm:3s} {it['marks'][arm]}  {show(t)}")
    hdr("SHEET 4 UNBLINDED — slot: mark and couplet, ON | OFF, most confident first")
    for i, (x, z) in enumerate(zip(books["ON"][0], books["OFF"][0]), 1):
        print(f"  {i:3d}  {rate4[x]} {x} | {rate4[z]} {z}")


def main():
    t0 = time.time()
    weights = os.path.join(WDIR, "model.safetensors")
    hash_before = sha(weights)
    m = load(threads=1)

    hdr("D24 — pointer-off readability: setup")
    print(f"arms: ON pointer on, temperature 0.85; OFF pointer off, temperature 0.85; HOT pointer on, temperature 1.0")
    print(f"prompt '~', {CHARS} characters; torch threads: {torch.get_num_threads()}")
    print(f"sheet 1: {len(MATCHED)} matched pairs OFF/ON (seeds {MATCHED[0]}..{MATCHED[-1]}), "
          f"{len(HEAT)} heat pairs OFF/HOT (seeds {HEAT[0]}..{HEAT[-1]})")
    print(f"sheet 2: first couplet of {SCROLLS} scrolls of {PER_SCROLL} poems, ON and OFF, from seed {SCROLL_BASE}; "
          f"{PLANTS} plants from D11")
    print(f"weights sha256: {hash_before}")

    # ---------- gates ----------
    hdr("GATES")

    def anchor(label, got, want):
        print(f"  {label}: {got} (earlier run: {want}) {'OK' if got == want else 'FAIL'}")
        if got != want:
            abort("an earlier run is not reproduced")

    old = {arm: write(m, arm, range(1, 501)) for arm in ("ON", "OFF")}
    print("earlier runs, seeds as they used them:")
    for arm, lo, hi, want in (("ON", 0, 20, "0.693 4.295 3.700 0.950"), ("OFF", 0, 20, "0.832 4.647 3.750 1.000"),
                              ("ON", 20, 200, "0.668 4.192 3.778 1.483"), ("OFF", 20, 200, "0.810 4.556 4.239 1.911")):
        r = old[arm][lo:hi]
        anchor(f"D06 {arm}, seeds {lo + 1}..{hi}: distinct bigrams, entropy, ~, 愛你",
               f"{mean(distinct(x[0]) for x in r):.3f} {mean(x[1] for x in r):.3f} "
               f"{mean(x[0][1:].count('~') for x in r):.3f} {mean(x[0].count('愛你') for x in r):.3f}", want)
    for arm, want in (("ON", "21.9 28.3 30.3 19.3 8.7"), ("OFF", "17.4 28.0 35.5 35.7 33.5")):
        anchor(f"D05 {arm}, seeds 1..500: % of 。 followed by ~ at 1-5, 6-10, 11-20, 21-40, 41-79 characters",
               rates(closing([x[0] for x in old[arm]])), want)

    P = {("matched", "OFF"): write(m, "OFF", MATCHED), ("matched", "ON"): write(m, "ON", MATCHED),
         ("heat", "OFF"): write(m, "OFF", HEAT), ("heat", "HOT"): write(m, "HOT", HEAT)}
    SEEDS = {"matched": MATCHED, "heat": HEAT}
    for (kind, arm), rows in P.items():
        same = sum(r[0] == stock_poem(m, arm, s) for s, r in zip(SEEDS[kind], rows))
        print(f"  {kind} pairs, {arm}: {same} of {len(rows)} poems identical to the stock path")
        if same != len(rows):
            abort("the batched generator is not faithful")
    drift = max(float((m.W[k] - v).abs().max()) for k, v in load(threads=1).W.items())
    print(f"  weights in memory against a fresh load: max abs difference {drift:.1e}")

    # ---------- sheets ----------
    hdr("SHEETS")
    pairs = [(kind, s, {"OFF": a[0], other: b[0]})
             for kind, other in (("matched", "ON"), ("heat", "HOT"))
             for s, a, b in zip(SEEDS[kind], P[kind, "OFF"], P[kind, other])]
    if any(len(set(t.values())) < 2 for _, _, t in pairs):
        abort("a pair has two identical poems")
    items1 = make_sheet1(pairs)
    couplet, needed = {}, {}
    for arm in ("ON", "OFF"):
        couplet[arm], needed[arm] = first_couplets(m, arm)
    fresh = [t for arm in couplet for t in couplet[arm] if t]
    plants, d11_total, d11_pool = d11_plants(fresh)
    items2 = make_sheet2(fresh + list(plants))
    print(f"sheet 1: {len(items1)} pairs. Sheet 2: {len(items2)} different couplets, {len(plants)} of them planted "
          f"(from {d11_pool} unseen of {d11_total} that D11 rated)")
    if SMOKE:
        random_ratings(items1, items2)
    if not read_ratings1(items1) or not (rate2 := read_ratings2(items2)) or not read_guess1(items1):
        print("STOP: ratings1.txt, ratings2.txt or guess1.txt is missing. Read the sheets first.")
        return

    words = Words(m)
    M = {key: dict(zip(SEEDS[key[0]], measure(m, words, rows))) for key, rows in P.items()}
    matched = sorted((it for it in items1 if it["kind"] == "matched"), key=lambda it: it["seed"])
    heat = sorted((it for it in items1 if it["kind"] == "heat"), key=lambda it: it["seed"])
    for it in items1:
        off, other = M[it["kind"], "OFF"][it["seed"]], M[it["kind"], "ON" if it["kind"] == "matched" else "HOT"][it["seed"]]
        it["d"] = {k: off[k] - other[k] for k in MEASURES}

    # ---------- P1, S1, S2, S6, S9 ----------
    hdr("P1 — which poem would the reader rather hand on? Same seed, pointer off against on")
    k_off, k_on = report_wins(f"{len(matched)} matched pairs", matched, "ON")
    p1_lo, p1_hi = wilson(k_off, k_off + k_on)
    P1 = p1_lo > 0.5
    print("\nS1, heat pairs: pointer off at 0.85 against pointer on at 1.0")
    h_off, h_hot = report_wins(f"{len(heat)} heat pairs", heat, "HOT")

    print("\nS2, marks on D11's scale stretched to a whole poem:")
    print("  arm                    reads well (2)                       almost (1)   broken (0)   mean mark")
    for label, group, arm in (("ON, matched pairs", matched, "ON"), ("OFF, matched pairs", matched, "OFF"),
                              ("HOT, heat pairs", heat, "HOT"), ("OFF, heat pairs", heat, "OFF")):
        r = [it["marks"][arm] for it in group]
        print(f"  {pad(label, 21)}  {share_text(r.count(2), len(r)):35s}  {r.count(1):3d}          {r.count(0):3d}          {mean(r):.3f}")
    for label, group, other in (("OFF minus ON", matched, "ON"), ("OFF minus HOT", heat, "HOT")):
        for what, f in (("mean mark", lambda x: x), ("share rated 2", lambda x: x == 2), ("share rated 0", lambda x: x == 0)):
            print(f"  {label}, {what}: " + diff_text(boot_mean([f(it["marks"]["OFF"]) - f(it["marks"][other]) for it in group])))

    print("\nS9, the reader's main reason, by winner (s = more natural lines, r = the other one loops, h = holds together):")
    for label, group, other in (("matched", matched, "ON"), ("heat", heat, "HOT")):
        for sign, arm in ((1, "OFF"), (-1, other)):
            c = Counter(it["why"] for it in group if it["pref"] == sign)
            print(f"  {label} pairs won by {arm:3s}: s {c['s']}, r {c['r']}, h {c['h']}")

    first = Counter(it["side"] for it in items1)
    print(f"\nS6, order: the poem shown first was preferred in {share_text(first[0], first[0] + first[1])} of all decided pairs")
    shared = [len(os.path.commonprefix(it["texts"])) - 1 for it in items1]
    print(f"characters two poems of a pair share at the start, after the prompt: mean {mean(shared):.1f}, "
          f"median {sorted(shared)[len(shared) // 2]}")

    # ---------- S3 ----------
    hdr("S3 — how blind was the reader? Guessed after all ratings were in")
    for label, group, other in (("matched", matched, "ON"), ("heat", heat, "HOT")):
        k = sum(it["guess"] for it in group)
        rule = sum(1.0 if it["d"]["distinct bigrams"] > 1e-9 else 0.5 if abs(it["d"]["distinct bigrams"]) <= 1e-9 else 0.0
                   for it in group)
        print(f"  {label} pairs: pointer-less poem picked out {share_text(k, len(group))}; "
              f"the rule 'more distinct bigrams' {rule / len(group):.3f} ({rule:g} of {len(group)})")
        for name, sub in (("right", [it for it in group if it["guess"]]), ("wrong", [it for it in group if not it["guess"]])):
            a, b, tie = wins(sub)
            print(f"    guess {name}: OFF preferred {a}, {other} {b}, cannot choose {tie}; OFF's share {share_text(a, a + b)}")
        believed = sum((it["pref"] == 1) == it["guess"] for it in group if it["pref"])
        print(f"    preferred the poem believed to be pointer-less: {share_text(believed, sum(it['pref'] != 0 for it in group))}")

    # ---------- P2, S5 ----------
    hdr("P2 — the lines by themselves: D11's couplets, D11's scale, no selection")
    print("  arm    ready (rated 2)                       almost (1)   broken (0)   mean mark   poems until a couplet turned up")
    ready = {}
    for arm in ("ON", "OFF"):
        r = [rate2[t] for t in couplet[arm] if t]
        ready[arm] = [None if t is None else int(rate2[t] == 2) for t in couplet[arm]]
        print(f"  {arm:4s}   {share_text(r.count(2), len(r)):35s}   {r.count(1):3d}          {r.count(0):3d}          {mean(r):.3f}"
              f"       {mean(needed[arm]):.2f}")
    p2 = boot_paired(ready["OFF"], ready["ON"])
    P2 = p2[1] > -0.15
    print(f"  ready, OFF minus ON, paired by scroll: {diff_text(p2)}")
    both = [(rate2[a], rate2[b]) for a, b in zip(couplet["OFF"], couplet["ON"]) if a and b]
    print(f"  mean mark, OFF minus ON: {diff_text(boot_mean([a - b for a, b in both]))}")
    broken = boot_mean([(a == 0) - (b == 0) for a, b in both])
    print(f"  broken, OFF minus ON: {diff_text(broken)}")
    print(f"  scrolls with the same couplet in both arms: {sum(a == b and a is not None for a, b in zip(couplet['ON'], couplet['OFF']))}; "
          f"couplets that repeat a character: ON {sum(len(set(t)) < len(t) - (t[len(t) // 2 - 1] == t[-1]) for t in couplet['ON'] if t)}, "
          f"OFF {sum(len(set(t)) < len(t) - (t[len(t) // 2 - 1] == t[-1]) for t in couplet['OFF'] if t)}")
    print("\nS5, agreement with D11's reader on the plants:")
    a, b = [rate2[t] for t in plants], list(plants.values())
    same, yes = mean(x == y for x, y in zip(a, b)), mean((x == 2) == (y == 2) for x, y in zip(a, b))
    pa, pb = mean(x == 2 for x in a), mean(y == 2 for y in b)
    chance = pa * pb + (1 - pa) * (1 - pb)
    print(f"  same mark {round(same * len(a))} of {len(a)}, same ready/not ready call {round(yes * len(a))} of {len(a)}, "
          f"kappa for that call {(yes - chance) / (1 - chance):.3f}")
    print(f"  rated ready: here {pa:.3f}, D11 {pb:.3f}; mean mark here {mean(a):.3f}, D11 {mean(b):.3f}")
    print(f"  marks, rows D11's 2 1 0, columns mine 2 1 0: " + "; ".join(
        " ".join(str(sum(x == i and y == j for x, y in zip(a, b))) for i in (2, 1, 0)) for j in (2, 1, 0)))
    print("  D11's own number for the first couplet found at 0.85, pointer on: 0.400 (24 of 60)")

    # ---------- P3, S8 ----------
    hdr("P3 — which measure tracks the preference? Matched pairs, difference OFF minus ON")
    y = [it["pref"] for it in matched]
    got = {k: track([it["d"][k] for it in matched], y) for k in MEASURES}
    adj = dict(zip(MEASURES, holm([got[k][3] for k in MEASURES])))
    print("  measure             ON      OFF     OFF minus ON               rank correlation            p       Holm    expected")
    for k in sorted(MEASURES, key=lambda k: -abs(got[k][0])):
        on, off = mean(v[k] for v in M["matched", "ON"].values()), mean(v[k] for v in M["matched", "OFF"].values())
        print(f"  {pad(k, 18)}  {on:6.3f}  {off:6.3f}  {diff_text(paired([it['d'][k] for it in matched])):25s}  {diff_text(got[k]):26s}"
              f"  {got[k][3]:.4f}  {adj[k]:.4f}  {({1: '+', -1: '-', 0: 'none'})[MEASURES[k]]}")
    best = max(MEASURES, key=lambda k: abs(got[k][0]))
    P3 = best in ("distinct bigrams", "repeated lines") and got[best][0] * MEASURES[best] > 0 and adj[best] < 0.05
    print(f"  strongest: {best}; measures below 0.05 after Holm: {', '.join(k for k in MEASURES if adj[k] < 0.05) or 'none'}")

    print("\npicking the better poem of a matched pair by one number, share of decided pairs where that is the reader's pick:")
    print(f"  always the pointer-less one: {share_text(k_off, k_off + k_on)}")
    for k, sign in MEASURES.items():
        sign = sign or 1
        hit = sum(0.5 if abs(it["d"][k]) < 1e-9 else float(it["d"][k] * sign * it["pref"] > 0) for it in matched if it["pref"])
        print(f"  {'higher' if sign > 0 else 'lower'} {pad(k, 18)} {hit / (k_off + k_on):.3f} ({hit:g} of {k_off + k_on})")

    print("\nS8, OFF's wins by third of the difference (lowest, middle, highest), matched pairs:")
    third = len(matched) // 3
    for k in MEASURES:
        order = sorted(matched, key=lambda it: (round(it["d"][k], 9), it["seed"]))
        cells = []
        for part in (order[:third], order[third:-third], order[-third:]):
            a, b, _ = wins(part)
            cells.append(f"{a} of {a + b} ({mean(it['d'][k] for it in part):+.3f})")
        print(f"  {pad(k, 18)}  " + "   ".join(cells))
    order = sorted(matched, key=lambda it: (round(it["d"]["distinct bigrams"], 9), it["seed"]))[:third]
    a, b, tie = wins(order)
    print(f"  the third with the least difference in distinct bigrams: OFF's share {share_text(a, a + b)}, cannot choose {tie}")

    print("\nthe same rank correlations elsewhere (exploratory):   heat pairs                  all pairs, OFF minus the other")
    for k in MEASURES:
        r1 = track([it["d"][k] for it in heat], [it["pref"] for it in heat])
        r2 = track([it["d"][k] for it in items1], [it["pref"] for it in items1])
        print(f"  {pad(k, 50)}  {diff_text(r1):26s}  {diff_text(r2)}")
    print("measures in the heat pairs, HOT and OFF:")
    for k in MEASURES:
        print(f"  {pad(k, 18)}  {mean(v[k] for v in M['heat', 'HOT'].values()):6.3f}  {mean(v[k] for v in M['heat', 'OFF'].values()):6.3f}  "
              f"OFF minus HOT {diff_text(paired([it['d'][k] for it in heat]))}")

    # ---------- S4, S7, S10 ----------
    hdr(f"S4, S7, S10 — the premise again: {len(FRESH)} fresh seeds per arm ({FRESH[0]}..{FRESH[-1]})")
    corpus = {arm: write(m, arm, FRESH) for arm in ARMS}
    print("  % of 。 followed by ~, by characters since the last ~:")
    for arm, rows in corpus.items():
        c = closing([r[0] for r in rows])
        print(f"    {arm:3s}  " + "   ".join(f"{lo}-{hi}: {100 * c[lo, hi][0] / c[lo, hi][1]:.1f}% (n={c[lo, hi][1]})" for lo, hi in BUCKETS))
    C = {arm: measure(m, words, rows) for arm, rows in corpus.items()}
    print("  per poem             ON      OFF     HOT     OFF minus ON               HOT minus ON               OFF minus HOT")
    for k in MEASURES:
        cell = lambda a, b: diff_text(paired([x[k] - z[k] for x, z in zip(C[a], C[b])]))
        print(f"  {pad(k, 18)}  " + "  ".join(f"{mean(v[k] for v in C[arm]):6.3f}" for arm in ARMS)
              + f"  {cell('OFF', 'ON'):25s}  {cell('HOT', 'ON'):25s}  {cell('OFF', 'HOT')}")
    for arm, rows in corpus.items():
        ps = [p for r in rows for p in pairs_of(r[0])]
        none = sum("~" not in r[0][1:] for r in rows)
        print(f"  {arm:3s}  couplets per poem {len(ps) / len(rows):.3f}, without a repeated character "
              f"{sum(ok for _, ok in ps) / len(rows):.3f}; poems that never write ~: {none} of {len(rows)}")

    # ---------- verdict ----------
    hdr("VERDICT — rules from PREREG.md")
    print(f"P1  OFF preferred, interval above 0.5: [{p1_lo:.3f}, {p1_hi:.3f}] -> {P1}")
    print(f"P2  ready share OFF minus ON stays above -0.15: lower end {p2[1]:+.3f} -> {P2}")
    print(f"P3  the strongest measure is a repetition measure, right sign, Holm p < 0.05: {best}, "
          f"{got[best][0]:+.3f}, {adj[best]:.4f} -> {P3}")
    verdict = ("REFUTED" if p1_hi < 0.5 or not (P1 or P2 or P3) else "SUPPORTED" if P1 and P2 and P3
               else "PARTIALLY SUPPORTED")
    print(f"PREREGISTERED VERDICT: {verdict} ({P1 + P2 + P3} of 3 predictions hold)")
    print("option B, by the rule fixed in PREREG.md: " + (
        "whole stanzas and poems are written with the pointer off" if P1 else
        "the pointer stays on" if p1_hi < 0.5 else "reading does not settle it; D05's structural argument is all there is"))

    # ---------- everything that was read ----------
    hdr("SHEET 1 UNBLINDED — pair number, kind, seed, preferred arm, reason, guess; then arm, mark, poem")
    for it in items1:
        won = "tie" if it["side"] is None else it["arms"][it["side"]]
        print(f"#{it['n']} {it['kind']} seed {it['seed']}  preferred: {won}  reason: {it['why']}  guess: {'right' if it['guess'] else 'wrong'}")
        for arm, text in zip(it["arms"], it["texts"]):
            print(f"  {arm:3s} {it['marks'][arm]}  {show(text)}")
    example = next(it for it in matched if it["pref"])
    print(f"\nthe brief's example, the matched pair with the lowest seed that was decided: #{example['n']}, seed {example['seed']}")

    hdr("SHEET 2 UNBLINDED — scroll: mark and couplet, ON | OFF")
    for s, (a, b) in enumerate(zip(couplet["ON"], couplet["OFF"]), 1):
        print(f"  {s:3d}  " + " | ".join(f"{rate2[t]} {t}" if t else "- nothing found" for t in (a, b)))
    print("plants: D11's mark, mine, couplet")
    for t, r in plants.items():
        print(f"  {r} {rate2[t]} {t}")

    added(m, couplet, rate2, items1, corpus, words)

    print(f"\nweights file unchanged on disk: {sha(weights) == hash_before}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the lane's run command
        sys.exit(1)
