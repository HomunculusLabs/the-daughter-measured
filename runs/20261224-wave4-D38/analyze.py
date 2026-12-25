"""D38 — the pointer dial (run 20261224-wave4-D38)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

Writes the poems (poems.json.gz) and the sheets, prints only the gates, and stops until the four files with marks and
guesses exist. The key to a sheet is never written or printed before that; it is recomputed from the seeds. --smoke
runs the same code on other seeds, in a temporary folder, with random marks, to catch crashes.
"""
import gzip
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter

sys.dont_write_bytecode = True  # write nothing outside the run dir
from dial import CHARS, LANE, RUN, TEMP, WDIR, load, poem, stock_poem, write  # noqa: E402

import torch  # noqa: E402

sys.stdout.reconfigure(line_buffering=True)

SMOKE = "--smoke" in sys.argv
OUT = tempfile.mkdtemp(prefix="d38-smoke-") if SMOKE else RUN
D24 = os.path.join(LANE, "runs", "20261224-wave3-D24")
NINE = [i / 8 for i in range(9)]
FIVE = [0.0, 0.25, 0.5, 0.75, 1.0]
AT = [0, 2, 4, 6, 8]  # where the five sit among the nine
PAST, RAW = [1.5, 2.0, 4.0], [0.0, 0.25, 0.5, 0.75]
BASE = 900_000 if SMOKE else 380_000
CORPUS = range(BASE + 1, BASE + (121 if SMOKE else 5001))
N_PAGES, N_PAST, N_RAW = (60, 60, 60) if SMOKE else (1000, 1000, 500)
SHEET1 = range(BASE + 10_001, BASE + (10_011 if SMOKE else 10_081))
STANZA_BASE, STANZAS = BASE + 11_001, 10 if SMOKE else 100
SHUFFLE = 1 if SMOKE else 38_2024
DELIMS = "~。，？！ \n"
WORDLIST = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"
BUCKETS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))
LONG = "closing 41-79"
REGISTERED = ("distinct bigrams", LONG, "愛你")
NEVER = "never closes"


# ---------- small tools (statistics from D24's analyze.py) ----------
def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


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


def wilson(k, n):
    z = 1.959964
    if not n:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def share_text(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n if n else float('nan'):.3f} ({k} of {n}) [{lo:.3f}, {hi:.3f}]"


def interval(d):
    d = d[~d.isnan()].sort().values
    return float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])


def ci(x, d, f="+.3f"):
    lo, hi = interval(d)
    return f"{x:{f}} [{lo:{f}}, {hi:{f}}]"


def resample(num, den, reps=10_000, chunk=200):
    """value of a column = sum(num) / sum(den); for the data, and for reps resamples of the rows (seeds)"""
    g, n, out = torch.Generator().manual_seed(0), len(num), []
    ones = torch.ones(chunk, n, dtype=torch.float64)
    for _ in range(reps // chunk):
        w = torch.zeros(chunk, n, dtype=torch.float64).scatter_add_(1, torch.randint(n, (chunk, n), generator=g), ones)
        out.append((w @ num) / (w @ den))
    return num.sum(0) / den.sum(0), torch.cat(out)


def sign_flip(d, reps=10_000):
    """two-sided p for a mean of paired differences"""
    d = torch.as_tensor(d, dtype=torch.float64)
    flips = torch.randint(0, 2, (reps, len(d)), generator=torch.Generator().manual_seed(0)).double() * 2 - 1
    return (1 + int(((flips * d).mean(1).abs() >= abs(float(d.mean())) - 1e-12).sum())) / (1 + reps)


def holm(ps):
    order, out, worst = sorted(range(len(ps)), key=ps.__getitem__), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = worst
    return out


def ranks(v):
    """average ranks along the last dimension"""
    return (v[..., :, None] > v[..., None, :]).sum(-1).double() + ((v[..., :, None] == v[..., None, :]).sum(-1).double() + 1) / 2


def pearson(a, b):
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.pow(2).sum(-1) * b.pow(2).sum(-1)).sqrt()


def grouped_rho(x, y, reps=2000):
    """rank correlation of two [seed, setting] tables. All items at once, and within settings (average of the
    per-setting correlations); both with resampled seeds."""
    x, y = (torch.as_tensor(v, dtype=torch.float64).mul(1e9).round().div(1e9) for v in (x, y))
    g = torch.Generator().manual_seed(0)

    def both(i):
        a, b = x[i], y[i]                       # [..., seeds, settings]
        inside = pearson(ranks(a.transpose(-1, -2)), ranks(b.transpose(-1, -2)))
        return pearson(ranks(a.flatten(-2)), ranks(b.flatten(-2))), inside.nanmean(-1)

    out = [both(torch.randint(len(x), (20, len(x)), generator=g)) for _ in range(reps // 20)]
    whole, inside = both(torch.arange(len(x)))
    return (float(whole), torch.cat([o[0] for o in out])), (float(inside), torch.cat([o[1] for o in out]))


# ---------- reading poems (lines_of, Words: from D11 and D24) ----------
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
        self.unknown, self.longest, self.memo = math.log(1 / total), max(map(len, freq)), {}

    def inside(self, line):
        if line not in self.memo:
            s = "".join(self.simple[c] for c in line)
            n, best, cut = len(s), [0.0] * (len(s) + 1), [0] * len(s)
            for i in range(n - 1, -1, -1):
                best[i], cut[i] = max((self.logp.get(s[i:j], self.unknown if j == i + 1 else -1e9) + best[j], j)
                                      for j in range(i + 1, min(n, i + self.longest) + 1))
            i = got = 0
            while i < n:
                got += (cut[i] - i) * (cut[i] - i > 1)
                i = cut[i]
            self.memo[line] = got
        return self.memo[line]


def count(row, words):
    """everything counted on one poem: {name: (numerator, denominator)}; the value of a setting is sum over sum"""
    text, entropy, used = row
    ls, where = lines_of(text), {}
    for line, _, stanza in ls:
        where.setdefault(line, Counter())[stanza] += 1
    refrain = any(len(line) >= 3 and len(c) >= 2 for line, c in where.items())
    loop = any(max(c.values()) >= 3 for c in where.values())
    out = {"distinct bigrams": (len({text[i:i + 2] for i in range(CHARS)}) / CHARS, 1), "愛你": (text.count("愛你"), 1),
           NEVER: ("~" not in text[1:], 1), "~ per poem": (text[1:].count("~"), 1),
           "longest stanza": (max(map(len, text[1:].split("~"))), 1),
           "repeated lines": (1 - len(where) / len(ls) if ls else 0.0, 1),
           "refrain": (refrain, 1), "loop": (loop, 1), "refrain, no loop": (refrain and not loop, 1),
           "entropy": (entropy, 1), "copied share": (used, 1),
           "word cover": (sum(words.inside(x) for x, _, _ in ls), max(1, sum(len(x) for x, _, _ in ls)))}
    closing, length = {b: [0, 0] for b in BUCKETS}, 0  # D05's count
    for t in range(1, CHARS):
        length = 0 if text[t] == "~" else length + 1
        if text[t] == "。":
            b = next(b for b in BUCKETS if b[0] <= length <= b[1])
            closing[b][0] += text[t + 1] == "~"
            closing[b][1] += 1
    return out | {f"closing {lo}-{hi}": tuple(v) for (lo, hi), v in closing.items()}


def tables(arms, words):
    """arms: list of lists of rows, same seeds -> {name: (num, den)}, tensors [seed, arm]"""
    per = [[count(r, words) for r in rows] for rows in arms]
    return {k: tuple(torch.tensor([[float(per[a][i][k][z]) for a in range(len(arms))] for i in range(len(arms[0]))],
                                  dtype=torch.float64) for z in (0, 1)) for k in per[0][0]}


def values(tab):
    return {k: (n.sum(0) / d.sum(0)).tolist() for k, (n, d) in tab.items()}


# ---------- poems on disk ----------
class Store:
    """poems.json.gz: every poem this run wrote. Later runs only recount."""

    def __init__(self):
        self.path = os.path.join(OUT, "poems.json.gz")
        self.data = {}
        if os.path.exists(self.path):
            with gzip.open(self.path, "rt", encoding="utf8") as f:
                self.data = json.load(f)

    def get(self, key, make):
        if key not in self.data:
            t0 = time.time()
            self.data[key] = make()
            with gzip.open(self.path + ".tmp", "wt", encoding="utf8", compresslevel=6) as f:
                json.dump(self.data, f, ensure_ascii=False)
            os.replace(self.path + ".tmp", self.path)
            print(f"  [wrote '{key}' in {time.time() - t0:.0f} s]", file=sys.stderr)
        return self.data[key]


def rows_of(got, dials):
    return [[[t, round(h, 9), round(c, 9)] for t, h, c in got[d]] for d in dials]


# ---------- sheets ----------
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


def head(text):
    """first two characters that are not layout; a check that a mark sits on the right line"""
    return "".join(c for c in text if c not in DELIMS)[:2]


def make_sheet(name, texts, plants, seed):
    """texts: {seed: [text at each setting]}. As many blocks as settings. Each block has every seed once, equally many at
    each setting (Latin square over a random order). A text that two settings share is shown once."""
    rng, ways = random.Random(seed), len(next(iter(texts.values())))
    order, plants, shown, items = list(texts), list(plants), set(), []
    rng.shuffle(order)
    rng.shuffle(plants)
    for b in range(ways):
        block = []
        for i, s in enumerate(order):
            t = texts[s][(i + b) % ways]
            if (s, t) not in shown:
                shown.add((s, t))
                block.append({"seed": s, "text": t, "at": [k for k in range(ways) if texts[s][k] == t], "block": b + 1})
        block += [dict(p, block=b + 1) for p in plants[b::ways]]
        rng.shuffle(block)
        items += block
    body, b = "", 0
    for n, it in enumerate(items, 1):
        it["n"] = n
        if it["block"] != b:
            b = it["block"]
            body += f"== block {b} ==\n"
        body += f"{n}  {show(it['text'])}\n"
    keep(name, body)
    return items


def d24_sheet():
    """D24's sheet 1 as unblinded in its output.txt: [(kind, seed, {arm: (mark, shown text)})]. Never printed here."""
    with open(os.path.join(D24, "output.txt"), encoding="utf8") as f:
        part = f.read().split("SHEET 1 UNBLINDED", 1)[1].split("\nthe brief's example", 1)[0]
    out = []
    for block in re.split(r"\n(?=#\d+ )", part)[1:]:
        lines = [x for x in block.split("\n") if x.strip()]
        kind, seed = re.match(r"#\d+ (\w+) seed (\d+)", lines[0]).groups()
        out.append((kind, int(seed), {a: (int(k), t) for a, k, t in (re.match(r"  (\w+) +(\d)  (.*)", x).groups() for x in lines[1:3])}))
    if Counter(k for k, _, _ in out) != {"matched": 120, "heat": 60}:
        abort("D24's sheet does not parse")
    return out


def calibration_and_plants():
    rng = random.Random(38)
    old = d24_sheet()
    pool = [(arm, k, t, s) for kind, s, v in old if kind == "heat" for arm, (k, t) in v.items()]
    rng.shuffle(pool)
    want, used, body = {2: 5, 1: 5, 0: 2}, set(), "D24's marks on 12 poems from its heat pairs (arms not shown)\n"
    for _, k, t, s in pool:
        if want[k] and s not in used:
            want[k] -= 1
            used.add(s)
            body += f"mark {k}  {t}\n"
    keep("calibration.txt", body)
    pairs = [(s, v) for kind, s, v in old if kind == "matched" and s != 240001]
    rng.shuffle(pairs)
    return [{"plant": (arm, v[arm][0]), "seed": s, "text": v[arm][1].replace("⏎", "\n"), "at": [4 if arm == "ON" else 0]}
            for i, (s, v) in enumerate(pairs[:30]) for arm in (("ON", "OFF")[i % 2],)]


def last_stanza(text):
    """D24's unit: the last closed stanza of 10 to 30 characters, or None"""
    closed = [s.strip(" \n") for s in text[1:].split("~")[:-1]]
    return next((s for s in reversed(closed) if 10 <= len(s) <= 30), None)


def complete_stanzas(m, start=STANZA_BASE, dials=FIVE, want=STANZAS):
    """seeds in order until enough of them have such a stanza at every setting -> [seed, [poem per setting]]"""
    out = []
    while len(out) < want:
        got = write(m, range(start, start + 50), dials)
        for i in range(50):
            if all(last_stanza(got[d][i][0]) for d in dials):
                out.append([start + i, [got[d][i][0] for d in dials]])
        start += 50
    return out[:want]


# ---------- marks and guesses ----------
def read_marks(name, items):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf8") as f:
        got = {int(e[0]): e[1:] for e in (line.split() for line in f) if e}
    if sorted(got) != list(range(1, len(items) + 1)):
        abort(f"{name}: needs one entry for each of 1..{len(items)}; missing {[n for n in range(1, len(items) + 1) if n not in got][:10]}")
    for it in items:
        e = got[it["n"]]
        if len(e) != 3 or e[0] not in ("0", "1", "2") or (e[1] == "-") != (e[0] == "2") or e[1] not in "-srh" or e[2] != head(it["text"]):
            abort(f"{name}: bad entry {it['n']} {' '.join(e)}")
        it["mark"], it["why"] = int(e[0]), e[1]
    print(f"{name}: {len(got)} entries, sha256 {sha(path)}")
    return True


def read_guess(name, items):
    path, digits = os.path.join(OUT, name), ""
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                start, *d = line.split()
                if int(start) != len(digits) + 1:
                    abort(f"{name}: row {start} should start at {len(digits) + 1}")
                digits += "".join(d)
    if len(digits) != len(items) or not set(digits) <= set("01234"):
        abort(f"{name}: {len(digits)} guesses for {len(items)} items")
    for it, d in zip(items, digits):
        it["guess"] = int(d)
    print(f"{name}: {len(digits)} guesses, sha256 {sha(path)}")
    return True


def random_marks(sheets, top=4):
    rng = random.Random(0)
    for k, items in sheets:
        with open(os.path.join(OUT, f"ratings{k}.txt"), "w", encoding="utf8") as f:
            for it in items:
                r = rng.randint(0, 2)
                f.write(f"{it['n']} {r} {'-' if r == 2 else rng.choice('srh')} {head(it['text'])}\n")
        with open(os.path.join(OUT, f"guess{k}.txt"), "w", encoding="utf8") as f:
            for i in range(0, len(items), 10):
                f.write(f"{i + 1} {''.join(rng.choice('01234'[:top + 1]) for _ in items[i:i + 10])}\n")


# ---------- curves ----------
def bend_of(r):
    return (r[..., 2] + r[..., 4] + r[..., 6]) / 3 - 0.5


def curve(y, Y):
    """r = share of the way from silence to full echo at each of the nine settings, for data and resamples"""
    return (y - y[0]) / (y[8] - y[0]), (Y - Y[:, :1]) / (Y[:, 8:] - Y[:, :1])


def curve_report(names, data, boots):
    out = {}
    for k in names:
        r, R = curve(data[k], boots[k])
        print(f"  {k}: from {float(data[k][0]):.4f} in silence to {float(data[k][8]):.4f} at full echo, change "
              + ci(float(data[k][8] - data[k][0]), boots[k][:, 8] - boots[k][:, 0], "+.4f"))
        print("    share of the way, r:  " + "   ".join(f"at {NINE[i]:g}: {ci(float(r[i]), R[:, i], '.3f')}" for i in (2, 4, 6)))
        b, B = float(bend_of(r)), bend_of(R)
        q = [(float(r[j] - r[i]), R[:, j] - R[:, i]) for i, j in zip(AT, AT[1:])]
        big = max(range(4), key=lambda i: q[i][0])
        print(f"    average bend {ci(b, B)}; share done by each quarter-turn: " + ", ".join(ci(x, d, ".3f") for x, d in q))
        e = [(float(r[i + 1] - r[i]), R[:, i + 1] - R[:, i]) for i in range(8)]
        top = max(range(8), key=lambda i: e[i][0])
        off = max(range(1, 8), key=lambda i: abs(float(r[i]) - NINE[i]))
        print(f"    S1, eighths of a turn: {' '.join(f'{x:.3f}' for x, _ in e)}; largest {NINE[top]:g} to {NINE[top + 1]:g}: {ci(*e[top], '.3f')}; "
              f"farthest from the line at {NINE[off]:g}: {ci(float(r[off]) - NINE[off], R[:, off] - NINE[off])}")
        out[k] = {"bend": b, "largest": q[big][0], "low": interval(q[big][1])[0], "half": float(r[4]), "half_hi": interval(R[:, 4])[1]}
    return out


# ---------- S2: every page at every setting ----------
def read_pages(m, texts, dials):
    """per poem: summed odds of a repeated bigram; summed odds of ~ over 。 at 41-79 and how many such 。; summed odds of
    你 after 愛 and how many 愛; summed odds of 愛; the pointer's share at full strength (all steps, and at those 。)"""
    V, ids, out = m.c["vocab"], torch.tensor([m.encode(t) for t in texts]), []
    tilde, stop, love, you = (m.id[c] for c in "~。愛你")
    T = CHARS
    lower, step = torch.ones(T, T, dtype=torch.bool).tril(-1), torch.arange(T)
    for part in ids.split(100):
        x, nxt, cache = part[:, :-1], part[:, 1:], {}
        lp, B = m.forward(x, cache), len(part)
        where = x[:, None, :].expand(-1, T, -1)
        copied = torch.zeros(B, T, V, dtype=torch.float64).scatter_add_(2, where, cache["copy"])
        own, s = (lp.exp() - copied).clamp_min(0), cache["copy"].sum(-1, keepdim=True)
        twin = ((x[:, :, None] == x[:, None, :]) & lower).double()
        seen = torch.zeros(B, T, V, dtype=torch.float64).scatter_add_(2, nxt[:, None, :].expand(-1, T, -1), twin) > 0
        depth = step - torch.where(x == tilde, step, 0).cummax(1).values
        late, love_now = ((x == stop) & (depth >= 41)).double(), (x == love).double()
        cols = []
        for d in dials:
            p = (own + d * copied) / (1 - s + d * s)
            p[..., 1] = 0
            q = p.pow(1 / TEMP)
            q /= q.sum(-1, keepdim=True)
            cols.append(torch.stack([(q * seen).sum((1, 2)), (q[..., tilde] * late).sum(1), late.sum(1),
                                     (q[..., you] * love_now).sum(1), love_now.sum(1), q[..., love].sum(1),
                                     s[..., 0].sum(1), (s[..., 0] * late).sum(1)], -1))
        out.append(torch.stack(cols, 1))
    return torch.cat(out)  # [poem, dial, 8]


def why_straight(m, corpus):
    hdr(f"S2 — why straight, or why not: {N_PAGES} seeds, each page read at every setting")
    P = torch.stack([read_pages(m, [r[0] for r in corpus[i][:N_PAGES]], NINE) for i in AT], 1)  # [poem, page, dial, 8]
    one = torch.full_like(P[..., 0], CHARS)
    for name, num, den in (("odds of repeating a bigram, per character", P[..., 0], one), (f"odds of ~ after a 。 at 41-79", P[..., 1], P[..., 2]),
                           ("odds of 你 after 愛", P[..., 3], P[..., 4]), ("odds of 愛, per character", P[..., 5], one)):
        y, Y = resample(num.flatten(1), den.flatten(1))
        y, Y = y.view(5, 9), Y.view(-1, 5, 9)
        print(f"\n  {name}\n    page written at   read at " + "  ".join(f"{d:6g}" for d in FIVE))
        for a in range(5):
            print(f"    {FIVE[a]:<15g}           " + "  ".join(f"{float(y[a, i]):.4f}" for i in AT))

        def path(z):
            own = torch.stack([z[..., a, AT[a]] for a in range(5)], -1)
            total = own[..., 4:] - own[..., :1]
            direct = torch.stack([z[..., a, AT[a]] - z[..., a, 0] for a in range(5)], -1)
            history = z[..., :, 0] - z[..., :1, 0]
            fixed = z[..., 4, :] - z[..., 4, :1]
            return {"own page": (own - own[..., :1]) / total, "direct": direct / total, "history": history / total,
                    "fixed": (fixed / fixed[..., 8:])[..., AT]}
        got, G = path(y), path(Y)
        for k, label in (("own page", "whole change, own page"), ("direct", "  of which direct (this step's copying)"),
                         ("history", "  of which history (the page is different)"),
                         ("fixed", "direct effect on one fixed page (full echo), share of its full size")):
            print(f"    {pad(label, 68)} " + "   ".join(f"{FIVE[a]:g}: {ci(float(got[k][a]), G[k][:, a], '.3f')}" for a in range(1, 5)))
        b = lambda z: z[..., 1:4].mean(-1) - 0.5
        print(f"    average bend: own page {ci(float(b(got['own page'])), b(G['own page']))}, fixed page {ci(float(b(got['fixed'])), b(G['fixed']))}, "
              f"history {ci(float(b(got['history'] / got['history'][4])), b(G['history'] / G['history'][:, 4:]))}")
    y, Y = resample(P[:, :, 0, 6:].flatten(1), torch.stack([one[:, :, 0], P[:, :, 0, 2]], -1).flatten(1))
    print("\n  the pointer's share of her probability at full strength, by how the page was written (0 / 0.25 / 0.5 / 0.75 / 1):")
    for z, label in ((0, "all steps"), (1, "after a 。 at 41-79")):
        print(f"    {label}: " + "   ".join(ci(float(y[2 * a + z]), Y[:, 2 * a + z], ".3f") for a in range(5)))
    n = P[:, :, 0, 2].sum(0)
    print("  。 at 41-79 on these pages: " + " / ".join(f"{int(x)}" for x in n))


# ---------- the reader ----------
def read_report(name, items, seeds):
    """marks of one sheet; returns (trend interval, sweet spot found)"""
    table, why = {}, {k: Counter() for k in range(5)}
    for it in items:
        if "plant" not in it:
            for k in it["at"]:
                table[it["seed"], k] = it["mark"]
                why[k][it["why"]] += 1
    M = torch.tensor([[table[s, k] for k in range(5)] for s in seeds], dtype=torch.float64)
    n = len(M)
    y, Y = resample(M, torch.ones_like(M))
    print(f"  setting   reads well (2)                      almost (1)  broken (0)  mean mark                 why not 2: s lines, r stuck, h not together")
    for k, d in enumerate(FIVE):
        r = M[:, k].tolist()
        print(f"  {d:<8g}  {share_text(r.count(2), n):34s}  {r.count(1):4d}        {r.count(0):4d}        {ci(float(y[k]), Y[:, k], '.3f'):24s}  "
              f"s {why[k]['s']}, r {why[k]['r']}, h {why[k]['h']}")
    c = torch.tensor([-0.8, -0.4, 0.0, 0.4, 0.8], dtype=torch.float64)
    trend = interval(Y @ c)
    two, Two = resample((M == 2).double(), torch.ones_like(M))
    print(f"  trend, fitted change over the whole dial: mean mark {ci(float(y @ c), Y @ c)}, share that reads well {ci(float(two @ c), Two @ c)}")
    print(f"  the two ends, 1 minus 0: mean mark {ci(float(y[4] - y[0]), Y[:, 4] - Y[:, 0])}, share that reads well {ci(float(two[4] - two[0]), Two[:, 4] - Two[:, 0])}")
    print(f"  first half of the dial, 0.5 minus 0: {ci(float(y[2] - y[0]), Y[:, 2] - Y[:, 0])}; second half, 1 minus 0.5: {ci(float(y[4] - y[2]), Y[:, 4] - Y[:, 2])}")
    mid, Mid = y[1:4].mean(), Y[:, 1:4].mean(1)
    a, b = (float(mid - y[0]), Mid - Y[:, 0]), (float(mid - y[4]), Mid - Y[:, 4])
    one = interval(a[1])[0] > 0 and interval(b[1])[0] > 0
    print(f"  sweet spot (i), average of the three middle settings minus 0: {ci(*a)}, minus 1: {ci(*b)} -> {one}")
    ps = [max(sign_flip(M[:, k] - M[:, 0]), sign_flip(M[:, k] - M[:, 4])) for k in (1, 2, 3)]
    found = []
    for k, p, h in zip((1, 2, 3), ps, holm(ps)):
        hit = h < 0.05 and float(y[k]) > max(float(y[0]), float(y[4]))
        found.append(hit)
        print(f"  sweet spot (ii), {FIVE[k]:g} minus 0: {ci(float(y[k] - y[0]), Y[:, k] - Y[:, 0])}, minus 1: "
              f"{ci(float(y[k] - y[4]), Y[:, k] - Y[:, 4])}, larger p {p:.4f}, Holm {h:.4f} -> {hit}")
    sweet = one or any(found)
    print(f"  {name}: trend downwards {trend[1] < 0}; sweet spot {sweet}")
    return M, trend, sweet


def blind_report(name, items, seeds, M):
    G, D = {}, {}
    for it in items:
        if "plant" not in it:
            for k in it["at"]:
                G[it["seed"], k] = it["guess"]
                t = it["text"]
                D[it["seed"], k] = len(set(zip(t, t[1:]))) / (len(t) - 1)
    G, D = (torch.tensor([[z[s, k] for k in range(5)] for s in seeds], dtype=torch.float64) for z in (G, D))
    truth = torch.arange(5, dtype=torch.float64).expand_as(G)
    n = G.numel()
    print(f"  {name}: exact setting guessed {share_text(int((G == truth).sum()), n)}, chance 0.200; within one step {share_text(int(((G - truth).abs() <= 1).sum()), n)}")
    (rho, R), _ = grouped_rho(G, truth.contiguous())
    (cue, C), _ = grouped_rho(-D, truth.contiguous())
    print(f"    rank correlation with the true setting: my guess {ci(rho, R)}, fewer distinct bigrams {ci(cue, C)}")
    ends = [0.5 if a == b else float(a > b) for a, b in zip(G[:, 4].tolist(), G[:, 0].tolist())]
    print(f"    the two ends of a seed, full echo guessed higher than silence: {mean(ends):.3f} ({sum(ends):g} of {len(ends)}), ties count half")
    print("    average guess by true setting: " + " / ".join(f"{float(x):.2f}" for x in G.mean(0)))
    _, (rho, R) = grouped_rho(M, G)
    print(f"    mark against guess among items with the same true setting: rank correlation {ci(rho, R)}")
    return G


def confidence(m, texts):
    """her average probability per character (geometric mean), stock model, text after ~"""
    out = {}
    for t in set(texts):
        ids = torch.tensor([m.encode("~" + t)])
        out[t] = float(m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[0, :, 0].mean().exp())
    return out


def cut(text):
    """PREREG's example: up to the second ~ or 40 characters after the first"""
    end = text.find("~", 1)
    return text[:end + 1] if 0 < end <= 40 else text[:41]


# ---------- added after unblinding (PREREG.md, Deviations): exploratory, no effect on the verdict ----------
THREE = FIVE[:3]
SHEET3_BASE, STANZAS3 = BASE + 12_001, 10 if SMOKE else 120


def sheet3(m, store):
    poems = {s: row for s, row in store.get("sheet 3", lambda: complete_stanzas(m, SHEET3_BASE, THREE, STANZAS3))}
    stock = store.get("stock 3", lambda: [[stock_poem(m, d, s) for d in THREE] for s in poems])
    items = make_sheet("sheet3.txt", {s: [last_stanza(t) for t in row] for s, row in poems.items()}, [], SHUFFLE + 2)
    same = sum(a == b for row, other in zip(poems.values(), stock) for a, b in zip(row, other))
    print(f"sheet 3: {len(items)} stanzas, from {len(poems)} seeds between {min(poems)} and {max(poems)}; "
          f"{same} of {3 * len(poems)} poems identical to stock generate() with ln(dial) added")
    if same != 3 * len(poems):
        abort("the generator is not faithful")
    return items, poems


def partial_rho(mark, x, length, reps=2000):
    """rank correlation of mark and x with length held fixed, within settings, averaged; resampled seeds"""
    mark, x, length = (torch.as_tensor(v, dtype=torch.float64).mul(1e9).round().div(1e9) for v in (mark, x, length))
    g = torch.Generator().manual_seed(0)

    def f(i):
        a, b, c = (ranks(v[i].transpose(-1, -2)) for v in (mark, x, length))
        ab, ac, bc = pearson(a, b), pearson(a, c), pearson(b, c)
        return ((ab - ac * bc) / ((1 - ac ** 2) * (1 - bc ** 2)).sqrt()).nanmean(-1)

    return float(f(torch.arange(len(x)))), torch.cat([f(torch.randint(len(x), (20, len(x)), generator=g)) for _ in range(reps // 20)])


def score_report(m, label, M, st):
    """E4: does her confidence track the mark once length is held fixed?"""
    conf = confidence(m, [t for row in st.values() for t in row])
    C = torch.tensor([[conf[t] for t in row] for row in st.values()], dtype=torch.float64)
    L = torch.tensor([[float(len(t)) for t in row] for row in st.values()], dtype=torch.float64)
    print(f"  {label}: mark and confidence {ci(*grouped_rho(M, C)[1])}, with length held fixed {ci(*partial_rho(M, C, L))}; mark and length {ci(*grouped_rho(M, L)[1])}")
    third, cells = len(C) // 3, []
    for k in range(M.shape[1]):
        order = C[:, k].argsort(descending=True).tolist()
        cells.append(f"{FIVE[k]:g}: {sum(M[i, k] == 2 for i in order[:third])} of {third} against {sum(M[i, k] == 2 for i in order[third:])} of {len(order) - third}")
    print("    reads well, surest third against the rest, by setting: " + "; ".join(cells))
    top = [float(M[i, k]) for k in range(M.shape[1]) for i in C[:, k].argsort(descending=True)[:third].tolist()]
    print(f"    surest third, all settings: {share_text(top.count(2), len(top))}")


def neighbours(M):
    ps = [sign_flip(M[:, k + 1] - M[:, k]) for k in range(M.shape[1] - 1)]
    y, Y = resample(M, torch.ones_like(M))
    for k, (p, h) in enumerate(zip(ps, holm(ps))):
        print(f"    {FIVE[k]:g} to {FIVE[k + 1]:g}: mean mark {ci(float(y[k + 1] - y[k]), Y[:, k + 1] - Y[:, k])}, p {p:.4f}, Holm {h:.4f}")


def added(m, words, store, corpus, data, M2, st2):
    print("\n" + "-" * 100 + "\nADDED AFTER UNBLINDING (PREREG.md, Deviations). Exploratory, no effect on the verdict\n" + "-" * 100)
    items, poems = sheet3(m, store)
    if SMOKE:
        random_marks(((3, items),), 2)
    if not read_marks("ratings3.txt", items) or not read_guess("guess3.txt", items):
        print("STOP: ratings3.txt or guess3.txt is missing. Read sheet 3 first.")
        return
    st3 = {s: [last_stanza(t) for t in row] for s, row in poems.items()}
    mark = {(it["seed"], k): it["mark"] for it in items for k in it["at"]}
    guess = {(it["seed"], k): it["guess"] for it in items for k in it["at"]}
    M3 = torch.tensor([[mark[s, k] for k in range(3)] for s in poems], dtype=torch.float64)
    G3 = torch.tensor([[guess[s, k] for k in range(3)] for s in poems], dtype=torch.float64)

    hdr(f"E1 — a step for the reader between 0.25 and 0.5? Sheet 3, {len(M3)} fresh seeds at 0, 0.25 and 0.5")
    y, Y = resample(M3, torch.ones_like(M3))
    for k, d in enumerate(THREE):
        r = M3[:, k].tolist()
        print(f"  {d:<6g}  reads well {share_text(r.count(2), len(r))}, almost {r.count(1)}, broken {r.count(0)}, mean mark {ci(float(y[k]), Y[:, k], '.3f')}")
    step = Y[:, 1] - Y[:, 2]
    print(f"  0.25 minus 0.5: mean mark {ci(float(y[1] - y[2]), step)} -> step confirmed {interval(step)[0] > 0}")
    print(f"  0 minus 0.25: mean mark {ci(float(y[0] - y[1]), Y[:, 0] - Y[:, 1])}; 0 minus 0.5: {ci(float(y[0] - y[2]), Y[:, 0] - Y[:, 2])}")
    both = torch.cat([M2[:, :3], M3])
    y, Y = resample(both, torch.ones_like(both))
    r = [both[:, k].tolist().count(2) for k in range(3)]
    print(f"  sheets 2 and 3 together, {len(both)} seeds: reads well " + " / ".join(f"{x}" for x in r) + f" of {len(both)}; 0 minus 0.25: {ci(float(y[0] - y[1]), Y[:, 0] - Y[:, 1])}; "
          f"0.25 minus 0.5: {ci(float(y[1] - y[2]), Y[:, 1] - Y[:, 2])}; 0 minus 0.5: {ci(float(y[0] - y[2]), Y[:, 0] - Y[:, 2])}")
    truth = torch.arange(3, dtype=torch.float64).expand_as(G3).contiguous()
    print(f"  my guess against the true setting: exact {share_text(int((G3 == truth).sum()), G3.numel())}, chance 0.333; rank correlation {ci(*grouped_rho(G3, truth)[0])}")
    print(f"  mark against guess within setting: {ci(*grouped_rho(M3, G3)[1])}")

    hdr("E2 — sheet 2, neighbouring settings")
    neighbours(M2)

    hdr("E3 — why closing bends early: the share the pointer really takes, at its own setting on its own pages")
    late, every = [], []
    for a in range(1, 5):
        P = read_shares(m, [r[0] for r in corpus[AT[a]][:N_PAGES]], FIVE[a])
        every.append(float(P[:, 0].sum() / P[:, 1].sum()))
        late.append(float(P[:, 2].sum() / P[:, 3].sum()))
    for label, v in (("all steps", every), ("after a 。 at 41-79", late)):
        print(f"  {label}: " + " / ".join(f"{x:.3f}" for x in v) + " at 0.25 / 0.5 / 0.75 / 1; share of the way " + " / ".join(f"{x / v[-1]:.3f}" for x in v[:-1]))
    r = curve(data[LONG], data[LONG][None])[0]
    print("  closing at 41-79, share of the way (P1): " + " / ".join(f"{float(r[i]):.3f}" for i in (2, 4, 6)))
    lo, hi = float(data[NEVER][0]), float(data[NEVER][8])
    for k in (8, 12, 16):
        r0, r1 = 1 - lo ** (1 / k), 1 - hi ** (1 / k)
        print(f"  never closes, if the closing rate moves as measured and a poem has {k} 。: "
              + " / ".join(f"{((1 - r0 - float(r[i]) * (r1 - r0)) ** k - lo) / (hi - lo):.3f}" for i in (2, 4, 6)))
    v = curve(data[NEVER], data[NEVER][None])[0]
    print("  never closes, as counted (P2): " + " / ".join(f"{float(v[i]):.3f}" for i in (2, 4, 6)))

    hdr("E4 — her confidence and the mark, with length held fixed")
    score_report(m, "sheet 2", M2, st2)
    score_report(m, "sheet 3", M3, st3)

    hdr("THE BRIEF'S EXAMPLE, by the rule in PREREG.md: lowest seed on sheet 2 with five different stanzas")
    s = min(s for s, row in st2.items() if len(set(row)) == 5)
    i = list(st2).index(s)
    for k in range(5):
        print(f"  seed {s} at {FIVE[k]:g}, mark {int(M2[i, k])}: {show(st2[s][k])}")
    hdr("SHEET 3 UNBLINDED — number, seed, setting, mark, reason, guess, stanza")
    for it in sorted(items, key=lambda it: (it["seed"], it["at"])):
        print(f"#{it['n']} {it['seed']} at {'+'.join(f'{FIVE[k]:g}' for k in it['at'])}: {it['mark']} {it['why']} guess {FIVE[it['guess']]:g}  {show(it['text'])}")
    later(m, words, store, corpus, data, (("sheet 2", M2, st2), ("sheet 3", M3, st3)))


def scaled_poem(m, dial, seed):
    """stock generate() with the pointer's scores multiplied by the dial"""
    stock = m._scores

    def patched(x, name, index):
        s = stock(x, name, index)
        return torch.where(s.isinf(), s, s * dial) if name == "pointer" else s

    m._scores = patched
    try:
        return poem(m, seed, n=CHARS, temperature=TEMP)
    finally:
        del m._scores


def later(m, words, store, corpus, data, sheets):
    print("\n" + "-" * 100 + "\nADDED SECOND (PREREG.md, Deviations). Exploratory, no effect on the verdict\n" + "-" * 100)
    raw = store.data["scores times dial"]
    hdr(f"E5 — the literal reading: the pointer's raw scores multiplied by the dial, {len(raw[0])} seeds")
    same = [sum(scaled_poem(m, d, s) == raw[a][i][0] for i, s in enumerate(CORPUS[:12])) for a, d in enumerate(RAW)]
    print("  poems identical to stock generate() with the scores multiplied, by setting: " + " ".join(f"{x} of 12" for x in same))
    if min(same) != 12:
        abort("the generator is not faithful")
    tab = tables(raw + [corpus[8][:len(raw[0])]], words)
    for k in REGISTERED + ("copied share",):
        y, Y = resample(*tab[k])
        q, Q = (y[1:] - y[:-1]) / (y[4] - y[0]), (Y[:, 1:] - Y[:, :-1]) / (Y[:, 4:] - Y[:, :1])
        big = int(q.argmax())
        print(f"  {k}: " + " / ".join(f"{float(v):.4f}" for v in y) + " at x 0 / 0.25 / 0.5 / 0.75 / 1; share done by each quarter-turn: "
              + ", ".join(ci(float(q[i]), Q[:, i], ".3f") for i in range(4))
              + f"; a break by P1's rule: {float(q[big]) > 0.5 and interval(Q[:, big])[0] > 1 / 3}")

    hdr("E6 — what do the stanzas she is sure of say?")
    for label, M, st in sheets:
        rows = list(st.values())
        conf = confidence(m, [t for row in rows for t in row])
        C = torch.tensor([[conf[t] for t in row] for row in rows], dtype=torch.float64)
        third, parts = len(C) // 3, {"surest third": [], "the rest": []}
        for k in range(M.shape[1]):
            for j, i in enumerate(C[:, k].argsort(descending=True).tolist()):
                parts["surest third" if j < third else "the rest"].append((rows[i][k], float(M[i, k])))
        for name, part in parts.items():
            print(f"  {label}, {name}: reads well {share_text(sum(x == 2 for _, x in part), len(part))}; has 愛你 {share_text(sum('愛你' in t for t, _ in part), len(part))}; "
                  f"{len(set(t for t, _ in part))} different texts; {sum(len(t) for t, _ in part) / len(part):.1f} characters")

    hdr("THE BRIEF'S TABLE — counts from above, rounded, at 0 / 0.25 / 0.5 / 0.75 / 1")
    for k, scale, f in (("distinct bigrams", 1, ".3f"), ("愛你", 1, ".2f"), (LONG, 100, ".1f"), (NEVER, 100, ".1f"), ("refrain", 100, ".1f"), ("loop", 100, ".1f")):
        print(f"  {k}: " + " / ".join(f"{scale * float(data[k][i]):{f}}" + "%" * (scale == 100) for i in AT))
    v = values(tables(store.data["past full strength"], words))
    print("  loop past full strength, at 1.5 / 2 / 4: " + " / ".join(f"{100 * x:.1f}%" for x in v["loop"]))


def read_shares(m, texts, dial):
    """per poem: the share the dialled pointer takes, summed over steps, and steps; the same after a 。 at 41-79"""
    ids, out = torch.tensor([m.encode(t) for t in texts]), []
    step = torch.arange(CHARS)
    for part in ids.split(100):
        x, cache = part[:, :-1], {}
        m.forward(x, cache)
        s = cache["copy"].sum(-1)
        s = dial * s / (1 - s + dial * s)
        depth = step - torch.where(x == m.id["~"], step, 0).cummax(1).values
        late = ((x == m.id["。"]) & (depth >= 41)).double()
        out.append(torch.stack([s.sum(1), torch.full((len(part),), float(CHARS), dtype=torch.float64), (s * late).sum(1), late.sum(1)], 1))
    return torch.cat(out)


# ---------- main ----------
def main():
    t0 = time.time()
    weights = os.path.join(WDIR, "model.safetensors")
    hash_before = sha(weights)
    m = load(threads=1)
    words, store = Words(m), Store()
    if "--sheet3" in sys.argv:  # write sheet 3 and stop, so that it can be read
        sheet3(m, store)
        return

    hdr("D38 — the pointer dial: setup")
    print("next character = (p + dial * copied) / (1 - s + dial * s); dial 1 = stock, dial 0 = D06's cut (pointer off)")
    print(f"prompt '~', {CHARS} characters, temperature {TEMP}; torch threads: {torch.get_num_threads()}")
    print(f"counts: seeds {CORPUS[0]}..{CORPUS[-1]} at " + " ".join(f"{d:g}" for d in NINE))
    print(f"weights sha256: {hash_before}")

    # ---------- gates ----------
    hdr("GATES")

    def anchor(label, got, want):
        print(f"  {label}: {got} (earlier run: {want}) {'OK' if got == want else 'FAIL'}")
        if got != want:
            abort("an earlier run is not reproduced")

    old = store.get("ends 1..500", lambda: rows_of(write(m, range(1, 501), [0.0, 1.0]), [0.0, 1.0]))
    fresh = store.get("ends 260001..260500", lambda: rows_of(write(m, range(260001, 260501), [0.0, 1.0]), [0.0, 1.0]))
    for a, lo, hi, want in ((1, 0, 20, "0.693 4.295 3.700 0.950"), (0, 0, 20, "0.832 4.647 3.750 1.000"),
                            (1, 20, 200, "0.668 4.192 3.778 1.483"), (0, 20, 200, "0.810 4.556 4.239 1.911")):
        v = values(tables([old[a][lo:hi]], words))
        anchor(f"D06, dial {a}, seeds {lo + 1}..{hi}: distinct bigrams, entropy, ~, 愛你",
               " ".join(f"{v[k][0]:.3f}" for k in ("distinct bigrams", "entropy", "~ per poem", "愛你")), want)
    names = [f"closing {lo}-{hi}" for lo, hi in BUCKETS]
    for label, rows, a, want in (("D05, dial 1, seeds 1..500", old, 1, "21.9 28.3 30.3 19.3 8.7"), ("D05, dial 0, seeds 1..500", old, 0, "17.4 28.0 35.5 35.7 33.5"),
                                 ("D24, dial 1, seeds 260001..260500", fresh, 1, "21.9 31.4 29.0 21.8 10.5"),
                                 ("D24, dial 0, seeds 260001..260500", fresh, 0, "16.4 31.5 36.6 35.3 28.2")):
        v = values(tables([rows[a]], words))
        anchor(f"{label}: % of 。 followed by ~ at 1-5, 6-10, 11-20, 21-40, 41-79 characters", " ".join(f"{100 * v[k][0]:.1f}" for k in names), want)
    for a, want in ((1, "0.687 0.103 3.740 39.556 1.508 4.235 0.255 45"), (0, "0.818 0.025 4.070 32.492 1.842 4.571 0.000 3")):
        v = values(tables([fresh[a]], words))
        anchor(f"D24, dial {a}, seeds 260001..260500: distinct bigrams, repeated lines, ~, longest stanza, 愛你, entropy, copied share, never closes",
               " ".join(f"{v[k][0]:.3f}" for k in ("distinct bigrams", "repeated lines", "~ per poem", "longest stanza", "愛你", "entropy", "copied share"))
               + f" {round(500 * v[NEVER][0])}", want)

    sheet1 = store.get("sheet 1", lambda: rows_of(write(m, SHEET1, FIVE), FIVE))
    sheet2 = store.get("sheet 2", lambda: complete_stanzas(m))
    texts1 = {s: [sheet1[k][i][0] for k in range(5)] for i, s in enumerate(SHEET1)}
    poems2 = {s: row for s, row in sheet2}

    # ---------- sheets ----------
    hdr("SHEETS")
    items1 = make_sheet("sheet1.txt", texts1, calibration_and_plants(), SHUFFLE)
    items2 = make_sheet("sheet2.txt", {s: [last_stanza(t) for t in row] for s, row in poems2.items()}, [], SHUFFLE + 1)
    print(f"sheet 1: {len(items1)} texts, 30 of them plants, from seeds {SHEET1[0]}..{SHEET1[-1]}; "
          f"sheet 2: {len(items2)} stanzas, from {len(poems2)} seeds between {min(poems2)} and {max(poems2)}")
    if SMOKE:
        random_marks(((1, items1), (2, items2)))

    stock = store.get("stock", lambda: [[[stock_poem(m, d, s) for d in FIVE] for s in seeds] for seeds in (texts1, poems2)])
    for label, mine, theirs in (("sheet 1", texts1, stock[0]), ("sheet 2", poems2, stock[1])):
        same = [sum(row[k] == other[k] for row, other in zip(mine.values(), theirs)) for k in range(5)]
        print(f"  poems behind {label} identical to stock generate() with ln(dial) added, by setting: " + " ".join(f"{x} of {len(theirs)}" for x in same))
        if min(same) != len(theirs):
            abort("the generator is not faithful")
    drift = max(float((m.W[k] - v).abs().max()) for k, v in load(threads=1).W.items())
    print(f"  weights in memory against a fresh load: max abs difference {drift:.1e}")

    parts = []
    for i in range(0, len(CORPUS), 1000):
        seeds = CORPUS[i:i + 1000]
        parts.append(store.get(f"corpus {seeds[0]}..{seeds[-1]}", lambda: rows_of(write(m, seeds, NINE), NINE)))
    corpus = [[r for part in parts for r in part[a]] for a in range(9)]
    past = store.get("past full strength", lambda: rows_of(write(m, CORPUS[:N_PAST], PAST), PAST))
    raw = store.get("scores times dial", lambda: rows_of(write(m, CORPUS[:N_RAW], RAW, raw_scores=True), RAW))
    print(f"corpus: {len(corpus[0])} poems at each of {len(corpus)} settings; past full strength {len(past[0])} at each of {len(past)}; "
          f"scores times dial {len(raw[0])} at each of {len(raw)}")

    have = [f(n, i) for f, n, i in ((read_marks, "ratings1.txt", items1), (read_marks, "ratings2.txt", items2),
                                    (read_guess, "guess1.txt", items1), (read_guess, "guess2.txt", items2))]
    if not all(have):
        print("STOP: marks or guesses are missing. Read the sheets first.")
        return

    # ---------- P1, P2, S1, S8 ----------
    tab = tables(corpus, words)
    keys = list(tab)
    y, Y = resample(torch.cat([tab[k][0] for k in keys], 1), torch.cat([tab[k][1] for k in keys], 1))
    data = {k: y[9 * i:9 * i + 9] for i, k in enumerate(keys)}
    boots = {k: Y[:, 9 * i:9 * i + 9] for i, k in enumerate(keys)}

    hdr(f"THE DIAL, COUNTED — {len(CORPUS)} poems per setting")
    print("  " + pad("", 20) + "".join(f"{d:>9g}" for d in NINE))
    for k in keys:
        print("  " + pad(k, 20) + "".join(f"{float(v):9.4f}" for v in data[k]))
    print("  intervals at the five settings (0 / 0.25 / 0.5 / 0.75 / 1):")
    for k in keys:
        print("  " + pad(k, 20) + "   ".join(ci(float(data[k][i]), boots[k][:, i], ".4f") for i in AT))
    print("  how many 。 stand 41-79 characters into a stanza: " + " / ".join(f"{int(x)}" for x in tab[LONG][1].sum(0)))

    hdr("P1 — straight lines? r = share of the way from silence (0) to full echo (1)")
    got = curve_report(REGISTERED, data, boots)
    straight = {k: abs(got[k]["bend"]) <= 0.10 and got[k]["largest"] <= 0.5 for k in REGISTERED}
    broke = {k: got[k]["largest"] > 0.5 and got[k]["low"] > 1 / 3 for k in REGISTERED}
    for k in REGISTERED:
        print(f"  {k}: straight by the registered rule {straight[k]}, break {broke[k]}")

    hdr("P2 — what compounds over a poem: never writes another ~")
    tail = curve_report((NEVER,), data, boots)[NEVER]
    lo, hi = float(data[NEVER][0]), float(data[NEVER][8])
    for k in (8, 12, 16):
        r0, r1 = 1 - lo ** (1 / k), 1 - hi ** (1 / k)
        print(f"    if every 。 had a straight-line closing rate and a poem had {k} of them, r would be "
              + " / ".join(f"{((1 - r0 - d * (r1 - r0)) ** k - lo) / (hi - lo):.3f}" for d in (0.25, 0.5, 0.75)))

    hdr("S1, S4, S8 — the other measures, same reading")
    curve_report([k for k in keys if k not in REGISTERED + (NEVER, "word cover")], data, boots)
    print(f"  word cover, 1 minus 0: {ci(float(data['word cover'][8] - data['word cover'][0]), boots['word cover'][:, 8] - boots['word cover'][:, 0], '+.4f')}")

    why_straight(m, corpus)

    hdr(f"S3 — past full strength, {N_PAST} seeds")
    v = values(tables([corpus[8][:N_PAST]] + past, words))
    print("  " + pad("", 20) + "".join(f"{d:>9g}" for d in [1.0] + PAST))
    for k in keys:
        print("  " + pad(k, 20) + "".join(f"{x:9.4f}" for x in v[k]))

    hdr(f"S5 — the other reading: the pointer's scores multiplied by the dial, {N_RAW} seeds")
    v = values(tables(raw + [corpus[8][:N_RAW], corpus[0][:N_RAW]], words))
    print("  " + pad("", 20) + "".join(f"{'x ' + format(d, 'g'):>9s}" for d in RAW) + "    stock      off")
    for k in keys:
        print("  " + pad(k, 20) + "".join(f"{x:9.4f}" for x in v[k]))

    # ---------- P3, S6, S7, S9 ----------
    hdr(f"P3 — the reader. Sheet 1, whole poems one at a time, {len(texts1)} seeds")
    M1, trend, sweet1 = read_report("sheet 1", items1, list(texts1))
    hdr(f"P3 — the reader. Sheet 2, single stanzas, {len(poems2)} seeds")
    M2, _, sweet2 = read_report("sheet 2", items2, list(poems2))

    hdr("S6 — how blind was I?")
    blind_report("sheet 1", items1, list(texts1), M1)
    blind_report("sheet 2", items2, list(poems2), M2)

    hdr("S7 — D24's reader and me: 30 of its poems, planted on sheet 1")
    pl = [it for it in items1 if "plant" in it]
    a, b = [it["mark"] for it in pl], [it["plant"][1] for it in pl]
    same, call = sum(x == z for x, z in zip(a, b)), mean((x == 2) == (z == 2) for x, z in zip(a, b))
    pa, pb = mean(x == 2 for x in a), mean(z == 2 for z in b)
    chance = pa * pb + (1 - pa) * (1 - pb)
    print(f"  same mark {same} of {len(pl)}; same call on 'reads well' {round(call * len(pl))} of {len(pl)}, kappa {(call - chance) / (1 - chance):.3f}")
    print(f"  mean mark: mine {mean(a):.3f}, D24's {mean(b):.3f}; reads well: mine {a.count(2)}, D24's {b.count(2)} of {len(pl)}")
    for arm in ("OFF", "ON"):
        z = [it for it in pl if it["plant"][0] == arm]
        print(f"    pointer {arm.lower()}: mean mark mine {mean(it['mark'] for it in z):.3f}, D24's {mean(it['plant'][1] for it in z):.3f} (n={len(z)})")
    print("  D24's own ends: poems that read well 0.492 (59 of 120) off, 0.333 (40 of 120) on; stanzas 0.375 (45 of 120) off, 0.308 (37 of 120) on")

    hdr("S10 — does her own confidence, or word cover, track the mark on a stanza? Within setting")
    st = {s: [last_stanza(t) for t in row] for s, row in poems2.items()}
    conf = confidence(m, [t for row in st.values() for t in row])
    cover = lambda t: sum(words.inside(x) for x, _, _ in lines_of(t + "~")) / max(1, sum(len(x) for x, _, _ in lines_of(t + "~")))
    for label, f in (("her confidence", conf.get), ("word cover", cover)):
        _, (rho, R) = grouped_rho(M2, [[f(t) for t in row] for row in st.values()])
        print(f"  {label}: rank correlation with the mark {ci(rho, R)}")
    c = torch.tensor([[conf[t] for t in row] for row in st.values()], dtype=torch.float64)
    third = len(c) // 3
    for name, part in (("least sure third", slice(0, third)), ("middle", slice(third, len(c) - third)), ("surest third", slice(len(c) - third, None))):
        marks = [float(M2[i, k]) for k in range(5) for i in c[:, k].argsort()[part].tolist()]
        print(f"    {name} of each setting: reads well {share_text(marks.count(2), len(marks))}")

    # ---------- verdict ----------
    hdr("VERDICT — rules from PREREG.md")
    P1, P2 = all(straight.values()), tail["half"] <= 1 / 3 and tail["half_hi"] < 0.5
    P3 = trend[1] < 0 and not sweet1 and not sweet2
    print(f"P1  straight lines: {', '.join(f'{k} {v}' for k, v in straight.items())} -> {P1}; breaks: {', '.join(k for k in REGISTERED if broke[k]) or 'none'}")
    print(f"P2  never closes, r(0.5) at most 1/3 and interval below 0.5: {tail['half']:.3f}, upper end {tail['half_hi']:.3f} -> {P2}")
    print(f"P3  marks fall on sheet 1 (interval [{trend[0]:+.3f}, {trend[1]:+.3f}]) and no sweet spot (sheet 1 {sweet1}, sheet 2 {sweet2}) -> {P3}")
    verdict = ("REFUTED" if any(broke.values()) or sweet1 or not (P1 or P2 or P3) else "SUPPORTED" if P1 and P2 and P3 else "PARTIALLY SUPPORTED")
    print(f"PREREGISTERED VERDICT: {verdict} ({P1 + P2 + P3} of 3 predictions hold)")
    print("option B, by the rule fixed in PREREG.md: " + ("the best middle setting" if sweet1 or sweet2 else "pointer off stays"))

    # ---------- everything that was read ----------
    hdr("SHEET 1 UNBLINDED — number, seed, setting, mark, reason, guess, poem")
    for it in sorted(items1, key=lambda it: ("plant" in it, it["seed"], it["at"])):
        tag = f"plant {it['plant'][0]} D24 {it['plant'][1]}" if "plant" in it else "+".join(f"{FIVE[k]:g}" for k in it["at"])
        print(f"#{it['n']} {it['seed']} at {tag}: {it['mark']} {it['why']} guess {FIVE[it['guess']]:g}  {show(it['text'])}")
    print("\nthe brief's example, fixed in advance:")
    for k in (0, 2, 4):
        s = SHEET1[0]
        print(f"  seed {s} at {FIVE[k]:g}, mark {int(M1[0, k])}: {show(cut(texts1[s][k]))}")
    hdr("SHEET 2 UNBLINDED — number, seed, setting, mark, reason, guess, stanza")
    for it in sorted(items2, key=lambda it: (it["seed"], it["at"])):
        print(f"#{it['n']} {it['seed']} at {'+'.join(f'{FIVE[k]:g}' for k in it['at'])}: {it['mark']} {it['why']} guess {FIVE[it['guess']]:g}  {show(it['text'])}")

    added(m, words, store, corpus, data, M2, st)

    print(f"\nweights file unchanged on disk: {sha(weights) == hash_before}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the lane's run command
        sys.exit(1)
