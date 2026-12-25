"""D34 — the stanza-closing link (run 20261224-wave4-D34)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

--sheets writes sheet1.txt and sheet2.txt, prints gates only and stops. The key to a sheet is never written or
printed before the ratings exist; it is recomputed from the seeds. --smoke runs everything on a few other seeds, in
a temporary folder, with random ratings, only to catch crashes.
"""
import gzip
import hashlib
import math
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from itertools import product

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, Daughter, load, poem  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SMOKE, SHEETS_ONLY = "--smoke" in sys.argv, "--sheets" in sys.argv
OUT = tempfile.mkdtemp(prefix="d34-smoke-") if SMOKE else RUN
F64, INF = torch.float64, torch.inf
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEEDS = list(range(9001, 9061)) if SMOKE else list(range(3400001, 3403001))
N, LEN, TEMP, BOOT, SEED, CHUNK = len(SEEDS), 80, 0.85, 2000, 20261224, 125
ARMS = {"ON": (True, None), "CUT": (True, "open"), "CTRL": (True, "other"), "OFF": (False, None), "OFFCUT": (False, "open")}
BUCKETS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))
BANDS = ((3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 40), (41, 79))     # equal age, P4
HEADS = ((0, 0), (0, 1), (1, 0), (1, 1))
SHEET1 = {"base": 9100 if SMOKE else 3_410_000, "pairs": 12 if SMOKE else 120, "shuffle": 340034, "bare": True}
SHEET2 = {"base": 9400 if SMOKE else 3_420_000, "pairs": 6 if SMOKE else 60, "shuffle": 340035, "bare": False}
WORDLIST = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"
DELIMS = "~。，？！ \n"

m = load(threads=1)
W, V, WIDTH, HALF = m.W, m.c["vocab"], m.c["width"], m.c["width"] // 2
TILDE, STAR, STOP, AI, NI = (m.id[c] for c in "~＊。愛你")
MARKS = torch.tensor([m.id[c] for c in DELIMS + "＊"])
FUTURE = torch.ones(128, 128, dtype=torch.bool).triu(1)


# ---------- small tools ----------
def note(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", file=sys.stderr, flush=True)


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def abort(why):
    print(f"GATE FAILED: {why} -> abort, no verdict")
    sys.exit(1)


def need(ok, why):
    if not ok:
        abort(why)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def weights_sha():
    return sha(os.path.join(WDIR, "model.safetensors"))


def rng(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def ch(i):
    return {"\n": "⏎", " ": "␣"}.get(m.vocab[i], m.vocab[i])


def show(text):
    return text.replace("\n", "⏎")


# ---------- the model again, with the link as a switch ----------
def rms(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def keys(x, name):
    """The first half of a key describes the character before, the second half the character itself."""
    k = x @ W[name + ".k"].T
    return torch.cat([F.pad(k[:, :-1, :HALF], (0, 0, 1, 0)), k[:, :, HALF:]], -1)


def scores(x, name, index):
    T = x.shape[1]
    s = (x @ W[name + ".q"].T) @ keys(x, name).transpose(1, 2) / WIDTH ** 0.5 + W[f"position.{index}"][:T, :T]
    return s.masked_fill(FUTURE[:T, :T], -INF)


def opener(ids):
    """For every step the place of the last ~ at or before it."""
    return torch.where(ids == TILDE, torch.arange(ids.shape[1]), -1).cummax(1).values


def cut_links(s, ids, link):
    """L0H0's scores [B, T, T] with looks taken away. link: "open" = from every 。 to the ~ that opened its stanza;
    "other" = from every 。 to the strongest place that is not a ~; a tuple of ints = from every 。 to the places so many
    back; a pair of tensors (t, j) = in row r only from step t[r] to place j[r], as D16 did it."""
    if link is None:
        return s
    s = s.clone()
    if torch.is_tensor(link[0]):
        s[torch.arange(len(ids)), link[0], link[1]] = -INF
        return s
    b, t = (ids == STOP).nonzero(as_tuple=True)
    if link == "open":
        s[b, t, opener(ids)[b, t]] = -INF
    elif link == "other":
        s[b, t, s[b, t].masked_fill(ids[b] == TILDE, -INF).argmax(-1)] = -INF
    else:
        for k in link:
            ok = t - k >= 0
            s[b[ok], t[ok], t[ok] - k] = -INF
    return s


def read(ids, link=None, off=(), edit=None):
    """ids [B, T] -> vocabulary logits and pointer scores, before their common softmax. off: heads silenced at every 。.
    edit: a function that changes L0H0's output, given (its weights, its values, output, ids)."""
    x, stop = m.embed[ids], (ids == STOP)[..., None]
    for l in (0, 1):
        h, add = rms(x), 0
        for i in (0, 1):
            n = f"layers.{l}.heads.{i}"
            s = scores(h, n, i)
            if (l, i) == (0, 0):
                s = cut_links(s, ids, link)
            a, v = s.softmax(-1), h @ W[n + ".v"].T
            out = a @ v
            if (l, i) == (0, 0) and edit is not None:
                out = edit(a, v, out, ids)
            out = out @ W[n + ".o"].T
            add = add + (out.masked_fill(stop, 0.0) if (l, i) in off else out)
        x = x + add
        x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    x = rms(x)
    return x @ m.unembed.T + W["bias"][:ids.shape[1]], scores(x, "pointer", 2)


def join(logits, s, ids):
    """Probability of every next character, copied part included."""
    both = torch.cat([logits, s], -1).softmax(-1)
    return both[..., :V].scatter_add(2, ids[:, None, :].expand(-1, ids.shape[1], -1), both[..., V:])


def odds(lp):
    """Log-probabilities or logits -> what she draws from: ＊ removed, temperature 0.85."""
    lp = lp.clone()
    lp[..., STAR] = -INF
    return (lp / TEMP).softmax(-1)


def tilde_odds(ids, **how):
    """Her odds of a ~ at every step: with the pointer, and without it."""
    on, off = [], []
    for c in ids[:, :LEN].split(CHUNK):
        logits, s = read(c, **how)
        on.append(odds(join(logits, s, c).log())[..., TILDE])
        off.append(odds(logits)[..., TILDE])
    return torch.cat(on), torch.cat(off)


class Stock(Daughter):
    """Stock code with one method overridden: the link is cut in _scores, place by place. For the gates only."""
    link = None

    def forward(self, ids, cache=None):
        self.pages = ids.tolist()
        return super().forward(ids, cache)

    def _scores(self, x, name, index):
        s = super()._scores(x, name, index)
        if self.link and name == "layers.0.heads.0":
            for b, page in enumerate(self.pages):
                start = 0
                for t, c in enumerate(page):
                    if c == TILDE:
                        start = t
                    elif c == STOP and self.link == "open":
                        s[b, t, start] = -INF
                    elif c == STOP:
                        weight = s[b, t].softmax(-1).tolist()
                        s[b, t, max((j for j in range(t + 1) if page[j] != TILDE), key=weight.__getitem__)] = -INF
        return s


stock = Stock.load(WDIR)


def slow(seed, arm):
    """The same poem through stock generate(). Pointer off = D06's second route: the copied part taken back out."""
    pointer, stock.link = ARMS[arm]
    try:
        if pointer:
            return stock.encode(poem(stock, seed, n=LEN, temperature=TEMP))
        whole = Stock.forward

        def forward(ids, cache=None):
            c = {}
            p = whole(stock, ids, c).exp()
            rest = (p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), c["copy"])).clamp_min(0)
            return (rest / rest.sum(-1, keepdim=True)).log()

        stock.forward = forward
        try:
            return stock.encode(poem(stock, seed, n=LEN, temperature=TEMP))
        finally:
            del stock.forward
    finally:
        stock.link = None


# ---------- writing: D11's batched writer (as in D24 and D27), plus the link ----------
def write(seeds, arm):
    pointer, link = ARMS[arm]
    B, root = len(seeds), math.sqrt(WIDTH)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((B, LEN + 1), TILDE)
    names = [f"layers.{l}.heads.{i}" for l, i in HEADS]
    K = {n: torch.zeros(B, LEN, WIDTH, dtype=F64) for n in names + ["pointer"]}
    U = {n: torch.zeros(B, LEN, WIDTH, dtype=F64) for n in names}
    before = {n: torch.zeros(B, HALF, dtype=F64) for n in K}
    opened = torch.zeros(B, dtype=torch.long)

    def score(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :HALF], K[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = x @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        now = ids[:, t]
        opened = torch.where(now == TILDE, t, opened)
        r = (now == STOP).nonzero()[:, 0]
        x = m.embed[now]
        for l in (0, 1):
            h, add = rms(x), 0
            for i in (0, 1):
                n = f"layers.{l}.heads.{i}"
                s = score(h, n, i, t)
                if link and (l, i) == (0, 0) and len(r):
                    j = opened[r] if link == "open" else s[r].masked_fill(ids[r, :t + 1] == TILDE, -INF).argmax(-1)
                    s[r, j] = -INF
                U[n][:, t] = h @ W[n + ".v"].T
                add = add + (s.softmax(-1)[:, None, :] @ U[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, score(x, "pointer", 2, t)], -1).softmax(-1)
            q = odds(both[:, :V].scatter_add(1, ids[:, :t + 1], both[:, V:]).log())
        else:
            q = odds(logits)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


def many(seeds, arm, size=250):
    seeds = list(seeds)
    return torch.cat([write(seeds[i:i + size], arm) for i in range(0, len(seeds), size)])


def corpus(arm):
    """The main poems of one arm, kept in the run dir so that a re-run does not have to write them again."""
    if SMOKE:
        return many(SEEDS, arm)
    path = os.path.join(RUN, f"corpus-{arm}.txt.gz")
    if not os.path.exists(path):
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in many(SEEDS, arm).tolist():
                f.write((show(m.decode(r)) + "\n").encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f])
    need(ids.shape == (N, LEN + 1), f"{path} has the wrong shape")
    probe = [0, N // 2, N - 1]
    need(torch.equal(write([SEEDS[i] for i in probe], arm), ids[probe]), f"{path} is stale")
    return ids


# ---------- estimates: seeds are resampled, with the same draws for every arm ----------
DRAWS = torch.zeros(BOOT, N, dtype=F64).scatter_add_(1, torch.randint(0, N, (BOOT, N), generator=rng()), torch.ones(BOOT, N, dtype=F64))


class Est:
    """A number and its value in every resample; arithmetic works on both."""

    def __init__(self, v, b):
        self.v, self.b = float(v), b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __mul__(self, o): return self._do(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b)

    def logit(self):
        p = min(max(self.v, 1e-4), 1 - 1e-4)
        q = self.b.clamp(1e-4, 1 - 1e-4)
        return Est(math.log(p / (1 - p)), (q / (1 - q)).log())

    def ci(self):
        b = self.b[~self.b.isnan()]
        return b.quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist() if len(b) else [float("nan")] * 2

    def above(self, bar=0.0): return self.ci()[0] > bar
    def below(self, bar=0.0): return self.ci()[1] < bar

    def s(self, d=3, sign="", scale=1.0, unit=""):
        lo, hi = self.ci()
        return f"{scale * self.v:{sign}.{d}f}{unit} [{scale * lo:{sign}.{d}f}, {scale * hi:{sign}.{d}f}]"

    def pct(self): return self.s(1, "", 100, "%")
    def pts(self): return self.s(1, "+", 100)


def ratio(num, den):
    """num, den [seeds]"""
    num, den = num.double(), den.double()
    return Est(num.sum() / den.sum() if den.sum() else float("nan"), (DRAWS @ num) / (DRAWS @ den))


def avg(x, mask):
    """Mean of x over the masked steps, [seeds, steps]"""
    return ratio((x.double() * mask).sum(1), mask.sum(1))


def per_poem(x):
    return ratio(x, torch.ones(N))


def by_site(x, who):
    """Mean over places, each belonging to poem who[i]"""
    return ratio(torch.zeros(N, dtype=F64).index_add_(0, who, x.double()), torch.bincount(who, minlength=N))


class Book:
    """Poems and their geometry. At step t she has read inp[:, t] and writes nxt[:, t]."""

    def __init__(self, ids):
        self.ids, self.inp, self.nxt = ids, ids[:, :LEN], ids[:, 1:]
        self.age = torch.arange(LEN) - opener(self.inp)               # characters since the last ~
        self.stop, self.closed = self.inp == STOP, self.nxt == TILDE
        self.love = self.stop.clone()
        self.love[:, :3] = False
        self.love[:, 3:] &= (self.inp[:, 2:-1] == NI) & (self.inp[:, 1:-2] == AI)
        z = ids[:, 1:] == TILDE
        self.first = torch.where(z.any(1), z.double().argmax(1), 10 ** 6)       # characters in the first stanza

    def at(self, lo, hi):
        return self.stop & (self.age >= lo) & (self.age <= hi)


def gap_at_equal_age(b, x, weights):
    """Log odds of closing after 愛你。 minus after any other 。, band by band. Also both rates at the ages of 愛你。."""
    total = rate_love = rate_rest = None
    for (lo, hi), w in zip(BANDS, weights):
        if not w:
            continue
        z = b.at(lo, hi)
        a, c = avg(x, z & b.love), avg(x, z & ~b.love)
        parts = ((a.logit() - c.logit()) * w, a * w, c * w)
        total, rate_love, rate_rest = parts if total is None else (total + parts[0], rate_love + parts[1], rate_rest + parts[2])
    return total, rate_love, rate_rest


# ---------- reading poems (lines_of, distinct, Words: from D11 and D24) ----------
def lines_of(text):
    """(line, stanza number) for every closed line"""
    out, cur, stanza = [], "", 0
    for c in text:
        if c in DELIMS:
            if cur:
                out.append((cur, stanza))
                cur = ""
            stanza += c == "~"
        else:
            cur += c
    return out


def distinct(text):
    return len({text[i:i + 2] for i in range(len(text) - 1)}) / (len(text) - 1)


class Words:
    """Share of characters inside dictionary words of 2+ characters (jieba list, max-probability path), D11."""

    def __init__(self):
        chars = [c for c in m.vocab if c not in DELIMS + "＊"]
        conv = subprocess.run(["opencc", "-c", "t2s.json"], input="\n".join(chars) + "\n", capture_output=True, text=True,
                              check=True).stdout.split("\n")[:len(chars)]
        self.simple = dict(zip(chars, conv)) | {"妳": "你", "著": "着"}
        need(all(len(v) == 1 for v in self.simple.values()), "character mapping is not one to one")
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


# ---------- the sheets ----------
def bare(text):
    """A poem without its layout: ~, line breaks and spaces are dropped after a mark and shown as one / after a character."""
    out = ""
    for c in text[1:]:
        if c not in "~\n ":
            out += c
        elif out and out[-1] not in "。，？！/":
            out += "/"
    return out.rstrip("/")


def keep(name, body):
    """Write a sheet once; later runs must rebuild exactly what was read."""
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            need(f.read() == body, f"{name} on disk is not the sheet these seeds give")
    else:
        with open(path, "w", encoding="utf8") as f:
            f.write(body)
    print(f"{name}: sha256 {sha(path)}")


def make_sheet(name, plan):
    """Seeds in order until there are enough pairs that part within the first 40 characters shown. No arm is written."""
    form, pairs, start, tried = bare if plan["bare"] else show, [], plan["base"] + 1, 0
    while len(pairs) < plan["pairs"]:
        seeds = list(range(start, start + 100))
        texts = {arm: [m.decode(r) for r in many(seeds, arm).tolist()] for arm in ("ON", "CUT")}
        for i, s in enumerate(seeds):
            text = {arm: texts[arm][i] for arm in texts}
            if len(pairs) < plan["pairs"]:
                tried += 1
                if len(os.path.commonprefix([form(t) for t in text.values()])) < 40:
                    pairs.append((s, text))
        start += 100
    g = torch.Generator().manual_seed(plan["shuffle"])
    order, first = torch.randperm(len(pairs), generator=g).tolist(), torch.randint(0, 2, (len(pairs),), generator=g).tolist()
    letters = "abcdefghjkmnpqrstuvwxyz"
    tags = [a + b for a in letters for b in letters]
    tags = [tags[i] for i in torch.randperm(len(tags), generator=g).tolist()]
    items, body = [], ""
    for n, (i, cut_first) in enumerate(zip(order, first), 1):
        seed, text = pairs[i]
        arms = ["CUT", "ON"] if cut_first else ["ON", "CUT"]
        items.append({"n": n, "seed": seed, "arms": arms, "texts": [text[a] for a in arms], "tags": tags[2 * n - 2:2 * n]})
        body += f"#{n}\n" + "".join(f"{tag}  {form(text[a])}\n" for tag, a in zip(items[-1]["tags"], arms)) + "\n"
    keep(name, body)
    print(f"  {len(items)} pairs; seeds used up to {max(it['seed'] for it in items)}, {tried} tried")
    return items


def entries(name, count):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8") as f:
        got = [line.split() for line in f if line.strip()]
    need(sorted(int(e[0]) for e in got) == list(range(1, count + 1)), f"{name}: needs exactly one entry for each of 1..{count}")
    print(f"{name}: {len(got)} entries, sha256 {sha(path)}")
    return sorted(got, key=lambda e: int(e[0]))


def read_ratings(items, name):
    got = entries(name, len(items))
    for it, e in zip(items, got or []):
        side = {it["tags"][0]: 0, it["tags"][1]: 1, "=": None}.get(e[1], "bad") if len(e) == 5 else "bad"
        marks = [int(x) for x in e[2:4]] if side != "bad" else []
        ok = side != "bad" and all(x in (0, 1, 2) for x in marks) and (
            marks[0] == marks[1] and e[4] == "-" if side is None else marks[side] >= marks[1 - side] and e[4] in "srh")
        need(ok, f"{name}: bad entry '{' '.join(e)}'")
        it["marks"], it["why"], it["side"] = dict(zip(it["arms"], marks)), e[4], side
        it["pref"] = 0 if side is None else 1 if it["arms"][side] == "CUT" else -1
    return bool(got)


def read_guesses(items, name):
    got = entries(name, len(items))
    for it, e in zip(items, got or []):
        need(len(e) == 2 and e[1] in it["tags"], f"{name}: bad entry '{' '.join(e)}'")
        it["guess"] = it["arms"][it["tags"].index(e[1])] == "CUT"
    return bool(got)


def random_ratings(items, ratings, guesses):
    r = random.Random(0)
    with open(os.path.join(OUT, ratings), "w", encoding="utf8") as f, open(os.path.join(OUT, guesses), "w", encoding="utf8") as h:
        for it in items:
            a, b, side = r.randint(0, 2), r.randint(0, 2), r.choice([0, 0, 1, 1, None])
            a, b = (a, a) if side is None else (max(a, b), min(a, b)) if side == 0 else (min(a, b), max(a, b))
            f.write(f"{it['n']} {'=' if side is None else it['tags'][side]} {a} {b} {'-' if side is None else r.choice('srh')}\n")
            h.write(f"{it['n']} {r.choice(it['tags'])}\n")


def wilson(k, n):
    if not n:
        return float("nan"), float("nan")
    z = 1.959964
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def share_text(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n if n else float('nan'):.3f} ({k} of {n}) [{lo:.3f}, {hi:.3f}]"


def boot_mean(d, reps=10_000):
    d = torch.tensor([float(x) for x in d], dtype=F64)
    b = d[torch.randint(len(d), (reps, len(d)), generator=torch.Generator().manual_seed(0))].mean(1).sort().values
    return float(d.mean()), float(b[int(0.025 * reps)]), float(b[int(0.975 * reps) - 1])


def diff_text(r):
    return f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"


def wins(items):
    c = Counter(it["pref"] for it in items)
    return c[1], c[-1], c[0]


def report_sheet(items):
    a, b, tie = wins(items)
    print(f"  preferred: CUT {a}, ON {b}, cannot choose {tie}; CUT's share of the decided pairs {share_text(a, a + b)}")
    for arm in ("ON", "CUT"):
        r = [it["marks"][arm] for it in items]
        print(f"  {arm:3s}  reads well (2) {share_text(r.count(2), len(r))}, almost (1) {r.count(1)}, broken (0) {r.count(0)}, mean mark {mean(r):.3f}")
    out = {}
    for what, f in (("reads well", lambda x: x == 2), ("broken", lambda x: x == 0), ("mean mark", lambda x: x)):
        out[what] = boot_mean([float(f(it["marks"]["CUT"])) - float(f(it["marks"]["ON"])) for it in items])
        print(f"  CUT minus ON, {what}: {diff_text(out[what])}")
    same = sum(it["marks"]["CUT"] == it["marks"]["ON"] for it in items)
    print(f"  same mark for both poems of a pair: {same} of {len(items)}")
    k = sum(it["guess"] for it in items)
    print(f"  S5 the CUT poem picked out: {share_text(k, len(items))}")
    for name, sub in (("right", [it for it in items if it["guess"]]), ("wrong", [it for it in items if not it["guess"]])):
        x, z, _ = wins(sub)
        print(f"     guess {name}: CUT preferred {share_text(x, x + z)}")
    side = Counter(it["side"] for it in items)
    print(f"     the poem shown first was preferred: {share_text(side[0], side[0] + side[1])}")
    more = sum(1.0 if x > z else 0.5 if x == z else 0.0 for x, z in (
        [dict(zip(it["arms"], it["texts"]))[arm].count("~") for arm in ("CUT", "ON")] for it in items))
    print(f"     the CUT poem has more ~ in {more:g} of {len(items)} pairs (ties count half)")
    for sign, arm in ((1, "CUT"), (-1, "ON")):
        c = Counter(it["why"] for it in items if it["pref"] == sign)
        print(f"     main reason when {arm} won: s {c['s']}, r {c['r']}, h {c['h']}")
    return (a, b), out


# ---------- C1: which head sees the 愛你 ----------
def two_pages(real, other, t):
    """Log odds of ~ (pointer off) at step t[r] when each of the four heads sees either the real page or the other one.
    The pages differ only before t; everything at t is computed from what the heads bring. -> [16, rows], bit h of the
    index set = head h sees the real page."""
    r, T = torch.arange(len(t)), real.shape[1]
    page = {}
    for key, ids in ((1, real), (0, other)):
        x = m.embed[ids]
        h, outs = rms(x), []
        for i in (0, 1):
            n = f"layers.0.heads.{i}"
            outs.append(scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T)
        x = x + outs[0] + outs[1]
        x = x + (rms(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
        page[key] = ([o[r, t] for o in outs], rms(x))
    seen = torch.arange(T)[None, :] <= t[:, None]
    result = torch.empty(16, len(t), dtype=F64)
    own = m.embed[real[r, t]]
    for a, b in product((0, 1), repeat=2):
        x = own + page[a][0][0] + page[b][0][1]
        x = x + (rms(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
        h, outs = rms(x), {}
        for i in (0, 1):
            n = f"layers.1.heads.{i}"
            for key in (0, 1):
                g = page[key][1].clone()
                g[r, t] = h                                             # the 。 itself is never swapped
                s = ((h @ W[n + ".q"].T)[:, None, :] @ keys(g, n).transpose(1, 2))[:, 0] / WIDTH ** 0.5 + W[f"position.{i}"][t, :T]
                outs[i, key] = (s.masked_fill(~seen, -INF).softmax(-1)[:, None, :] @ (g @ W[n + ".v"].T))[:, 0] @ W[n + ".o"].T
        for c, d in product((0, 1), repeat=2):
            y = x + outs[0, c] + outs[1, d]
            y = rms(y + (rms(y) @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T)
            p = odds(y @ m.unembed.T + W["bias"][t])[:, TILDE]
            result[a + 2 * b + 4 * c + 8 * d] = (p / (1 - p)).log()
    return result


def reading_list(ids, t):
    """One page, one 。 step: log odds of ~ (pointer off) when L0H0 brings what a single character would say, for each of
    the 384; row 384 is its real look. Everything on the 。 is recomputed, the page before it stays as it is."""
    x, T, root = m.embed[ids[None, :t + 1]], t + 1, WIDTH ** 0.5
    h, outs = rms(x), []
    for i in (0, 1):
        n = f"layers.0.heads.{i}"
        outs.append(scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T)
    x = x + outs[0] + outs[1]
    g = rms(x + (rms(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T)[0]
    said = rms(m.embed) @ W["layers.0.heads.0.v"].T @ W["layers.0.heads.0.o"].T
    y = m.embed[ids[t]] + outs[1][0, t] + torch.cat([said, outs[0][0, t:]])
    y = y + (rms(y) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
    h, add = rms(y), 0
    for i in (0, 1):
        n = f"layers.1.heads.{i}"
        key, q, own = keys(g[None], n)[0], h @ W[n + ".q"].T, h @ W[n + ".k"].T
        s = q @ key.T / root
        s[:, t] = (q[:, :HALF] @ key[t, :HALF] + (q[:, HALF:] * own[:, HALF:]).sum(-1)) / root
        a = (s + W[f"position.{i}"][t, :T]).softmax(-1)
        add = add + (a[:, :t] @ (g[:t] @ W[n + ".v"].T) + a[:, t:] * (h @ W[n + ".v"].T)) @ W[n + ".o"].T
    y = y + add
    y = rms(y + (rms(y) @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T)
    p = odds(y @ m.unembed.T + W["bias"][t])[:, TILDE]
    return (p / (1 - p)).log()


def shapley(f):
    """f [16, ...] -> [4, ...]"""
    out = []
    for h in range(4):
        total = 0
        for s in range(16):
            if not s >> h & 1:
                k = bin(s).count("1")
                total = total + math.factorial(k) * math.factorial(3 - k) / 24 * (f[s | 1 << h] - f[s])
        out.append(total)
    return torch.stack(out)


# ---------- main ----------
def anchors():
    print("4. anchors")
    for arm, want in (("ON", "21.9 28.3 30.3 19.3 8.7"), ("OFF", "17.4 28.0 35.5 35.7 33.5")):
        b = Book(many(range(1, 501), arm))
        got = " ".join(f"{100 * float(b.closed[b.at(*k)].double().mean()):.1f}" for k in BUCKETS)
        print(f"   D05, seeds 1..500, {arm}: % of 。 followed by ~ at 1-5, 6-10, 11-20, 21-40, 41-79: {got} (D05: {want})")
        need(got == want, "D05 does not come back")
    b = Book(many(range(2001, 3001), "ON"))
    who, t = b.at(1, 5).nonzero(as_tuple=True)
    j = opener(b.inp)[who, t]
    was, one = [], []
    for k in torch.arange(len(t)).split(CHUNK):
        r = torch.arange(len(k))
        was.append(odds(read(b.inp[who[k]])[0][r, t[k]])[:, TILDE])
        one.append(odds(read(b.inp[who[k]], link=(t[k], j[k]))[0][r, t[k]])[:, TILDE])
    every = tilde_odds(b.ids, link="open")[1][who, t]
    got = f"{len(t)} {100 * float(torch.cat(was).mean()):.1f} {100 * float(torch.cat(one).mean()):.1f}"
    print(f"   D16, seeds 2001..3000, pointer off, 。 at 1-5: places, odds of ~ intact, with that one link cut: {got} (D16: 3425 17.8 33.5)")
    print(f"     the same places with the link cut at every 。 of the page, as in this run: {100 * float(every.mean()):.1f}%")
    need(got == "3425 17.8 33.5", "D16 does not come back")
    b = Book(many(range(31001, 32001), "ON"))
    late = torch.arange(LEN) >= 20
    x, z = b.stop & b.love & late, b.stop & ~b.love & late
    got = f"{float(b.closed[x].double().mean()):.3f} {int(x.sum())} {float(b.closed[z].double().mean()):.3f} {int(z.sum())}"
    print(f"   D22, seeds 31001..32000, steps 20..79: ~ after 愛你。 (n), after any other 。 (n): {got} (D22: 0.508 959 0.217 9668)")
    need(got == "0.508 959 0.217 9668", "D22 does not come back")


def main():
    hdr("D34 — the stanza-closing link: gates")
    print(f"1. weights sha256 {weights_sha()}")
    need(weights_sha() == SHA, "weights")
    k = 4 if SMOKE else 40
    for arm in ARMS:
        same = sum(a == slow(s, arm) for s, a in zip(SEEDS, write(SEEDS[:k], arm).tolist()))
        print(f"2. writer, {arm}: {same} of {k} poems identical to stock generate()")
        need(same == k, "writer")
    note("writer checked")
    sheets = {1: make_sheet("sheet1.txt", SHEET1), 2: make_sheet("sheet2.txt", SHEET2)}
    if SHEETS_ONLY:
        print("STOP: sheets written. Read them first.")
        return
    if SMOKE:
        for k in (1, 2):
            random_ratings(sheets[k], f"ratings{k}.txt", f"guess{k}.txt")

    B, conf = {}, {}
    for arm in ARMS:
        B[arm] = Book(corpus(arm))
        note(f"{arm} written")
    for arm, (_, link) in ARMS.items():
        worst, lp_next = 0.0, []
        for c in B[arm].ids.split(CHUNK):
            stock.link = None
            plain = stock.forward(c[:, :LEN])
            lp_next.append(plain.gather(2, c[:, 1:, None])[:, :, 0])
            if arm != "CTRL":
                stock.link = link
                ref = stock.forward(c[:, :LEN]) if link else plain
                worst = max(worst, float((ref - join(*read(c[:, :LEN], link=link), c[:, :LEN]).log()).abs().max()))
        stock.link = None
        conf[arm] = torch.cat(lp_next)
        if arm != "CTRL":
            print(f"3. my forward against stock{' with the link cut by the subclass' if link else ''}, {N} {arm} poems: max abs log-prob difference {worst:.3e} (limit 1e-6)")
            need(worst < 1e-6, "reader")
    note("reader checked")
    if "--no-anchors" not in sys.argv:
        anchors()
    note("anchors done")

    # ---------------------------------------------------------------- closure
    on, cut = B["ON"], B["CUT"]
    hdr(f"P1, S1. CLOSURE: how often a 。 is followed by ~, by characters since the last ~ ({N} poems per arm, seeds {SEEDS[0]}..{SEEDS[-1]})")
    print("  arm      " + "".join(f"{f'{lo}-{hi}':<22s}" for lo, hi in BUCKETS) + "all 。")
    rate = {arm: {k: avg(b.closed, b.at(*k)) for k in BUCKETS + ((1, 79),)} for arm, b in B.items()}
    for arm, b in B.items():
        print(f"  {arm:<7s}  " + "".join(f"{rate[arm][k].pct():<22s}" for k in BUCKETS) + rate[arm][1, 79].pct())
        print("     n     " + "".join(f"{int(b.at(*k).sum()):<22d}" for k in BUCKETS) + str(int(b.stop.sum())))
    diff = {}
    for x, z in (("CUT", "ON"), ("CTRL", "ON"), ("OFFCUT", "OFF"), ("OFF", "ON")):
        diff[x] = {k: rate[x][k] - rate[z][k] for k in rate[x]}
        print(f"  {x} minus {z}, points: " + ", ".join(f"{lo}-{hi} {diff[x][lo, hi].pts()}" for lo, hi in BUCKETS) + f", all {diff[x][1, 79].pts()}")
    print("  age by age:   " + "".join(f"{a:>7d}" for a in range(1, 11)))
    for arm, b in B.items():
        print(f"    {arm:<10s}  " + "".join(f"{100 * float(b.closed[b.at(a, a)].double().mean()) if b.at(a, a).any() else float('nan'):6.1f}%" for a in range(1, 11)))
    print("    。 per arm   " + "".join(f"{int(on.at(a, a).sum()):>7d}" for a in range(1, 11)) + "   (ON)")
    third = diff["CTRL"][1, 5].v <= diff["CUT"][1, 5].v / 3
    P1 = diff["CUT"][1, 5].v >= 0.08 and diff["CUT"][1, 5].above() and third
    print(f"P1 passes (at least +8.0 points at 1-5, interval above 0; control at most a third): {P1}")

    hdr("P2, S1. LENGTH")
    tildes = {arm: per_poem((b.nxt == TILDE).sum(1)) for arm, b in B.items()}
    short = {arm: per_poem(b.first.clamp(max=40)) for arm, b in B.items()}
    print("  arm      ~ per poem              first stanza, mean, cap 40   median   closed within 5 / 10 / 20 / 40 / ever        closed stanzas: mean length, median")
    for arm, b in B.items():
        inner = torch.cat([(z[1:] - z[:-1] - 1) for z in ((r == TILDE).nonzero()[:, 0] for r in b.ids)]).double()
        print(f"  {arm:<7s}  {tildes[arm].s(3):<22s}  {short[arm].s(2):<27s}  {int(b.first.sort().values[N // 2]):4d}     "
              + " / ".join(f"{100 * float((b.first <= k).double().mean()):.1f}%" for k in (5, 10, 20, 40, 79)) + f"     {float(inner.mean()):.2f}, {int(inner.median())}")
    more, less = {}, {}
    for x, z in (("CUT", "ON"), ("CTRL", "ON"), ("OFFCUT", "OFF"), ("OFF", "ON")):
        more[x], less[x] = tildes[x] / tildes[z] - 1.0, short[x] / short[z] - 1.0
        print(f"  {x} against {z}: ~ per poem {more[x].s(1, '+', 100, '%')}, difference {(tildes[x] - tildes[z]).s(3, '+')}; first stanza {less[x].s(1, '+', 100, '%')}, "
              f"difference {(short[x] - short[z]).s(2, '+')} characters")
    P2a, P2b = more["CUT"].v >= 0.10 and more["CUT"].above(), less["CUT"].v <= -0.07 and less["CUT"].below()
    print(f"P2 passes (~ at least +10%: {P2a}; first stanza at least 7% shorter: {P2b}): {P2a and P2b}")

    hdr("P4. DOES 愛你。 KEEP ITS PULL? ~ after 愛你。 and after any other 。")
    count = torch.tensor([int((on.at(*k) & on.love).sum()) for k in BANDS], dtype=F64)
    for b in B.values():
        for i, k in enumerate(BANDS):
            if min(int((b.at(*k) & b.love).sum()), int((b.at(*k) & ~b.love).sum())) < 5:
                count[i] = 0
    weights = (count / count.sum()).tolist() if count.sum() else [1.0] + [0.0] * (len(BANDS) - 1)
    print("  weights of the ages, from 愛你。 in ON: " + ", ".join(f"{lo}-{hi} {w:.3f}" for (lo, hi), w in zip(BANDS, weights)))
    print("  arm      愛你。: share of all 。   ~ follows it            other 。                | at equal age: 愛你。   other 。   gap in log odds")
    G = {}
    for arm, b in B.items():
        g, a, c = gap_at_equal_age(b, b.closed, weights)
        G[arm] = g
        print(f"  {arm:<7s}  {avg(b.love, b.stop).pct():<22s}   {avg(b.closed, b.love).pct():<22s}  {avg(b.closed, b.stop & ~b.love).pct():<22s}  |"
              f"               {100 * a.v:.1f}%    {100 * c.v:.1f}%      {g.s(3)}")
    for x, z in (("CUT", "ON"), ("CTRL", "ON"), ("OFFCUT", "OFF"), ("OFF", "ON")):
        print(f"  gap, {x} over {z}: {(G[x] / G[z]).s(2)}")
    P4 = (G["CUT"] / G["ON"]).v >= 0.75 and G["CUT"].above()
    print("  by age, 愛你。 / other 。:  " + "".join(f"{f'{lo}-{hi}':<16s}" for lo, hi in BANDS))
    for arm in ("ON", "CUT", "OFF", "OFFCUT"):
        b = B[arm]
        f = lambda z: 100 * float(b.closed[z].double().mean()) if z.any() else float("nan")
        print(f"    {arm:<7s}                " + "".join(f"{f'{f(b.at(*k) & b.love):.1f} / {f(b.at(*k) & ~b.love):.1f}':<16s}" for k in BANDS))
    print(f"P4 passes (CUT keeps at least 0.75 of the gap, interval above 0): {P4}")
    note("free writing done")

    # ---------------------------------------------------------------- fixed text
    hdr("S2. ON THE SPOT OR THROUGH THE PAGE? Her odds of ~ after a 。 at 1-5 characters, pointer on")
    read_on = {arm: {None: tilde_odds(B[arm].ids), "open": tilde_odds(B[arm].ids, link="open")} for arm in ("ON", "CUT")}
    cell = {(w, l): avg(read_on[w][l][0], B[w].at(1, 5)) for w in ("ON", "CUT") for l in (None, "open")}
    for w in ("ON", "CUT"):
        print(f"  written by {w:<3s}: read with the link {cell[w, None].pct()}, read without it {cell[w, 'open'].pct()}, observed {rate[w][1, 5].pct()}")
    total = cell["CUT", "open"] - cell["ON", None]
    spot = ((cell["ON", "open"] - cell["ON", None]) + (cell["CUT", "open"] - cell["CUT", None])) / 2
    print(f"  total {total.pts()} points, on the spot {spot.pts()}, through the page {(total - spot).pts()}; share on the spot {(spot / total).s(2)}")
    print("  the same page (written by ON), by age, with the link -> without:  " + ", ".join(
        f"{lo}-{hi} {100 * avg(read_on['ON'][None][0], on.at(lo, hi)).v:.1f}% -> {100 * avg(read_on['ON']['open'][0], on.at(lo, hi)).v:.1f}%" for lo, hi in BUCKETS))
    print("  the same, pointer off:                                            " + ", ".join(
        f"{lo}-{hi} {100 * avg(read_on['ON'][None][1], on.at(lo, hi)).v:.1f}% -> {100 * avg(read_on['ON']['open'][1], on.at(lo, hi)).v:.1f}%" for lo, hi in BUCKETS))

    hdr("S3. WHAT ELSE THE CUT CHANGES (pages written by ON, pointer on)")
    young, tot, kl = on.at(1, 5), torch.zeros(2, V, dtype=F64), []
    for k in range(0, N, CHUNK):
        c = on.inp[k:k + CHUNK]
        a, b = (join(*read(c, link=l), c).log() for l in (None, "open"))
        kl.append((a.exp() * (a - b)).sum(-1) / math.log(2))
        z = young[k:k + CHUNK]
        tot[0] += odds(a[z]).sum(0)
        tot[1] += odds(b[z]).sum(0)
    kl, tot = torch.cat(kl), tot / young.sum()
    d = tot[1] - tot[0]
    order = d.argsort().tolist()
    word = lambda i: f"{ch(i)} {100 * float(tot[0, i]):.1f}% -> {100 * float(tot[1, i]):.1f}%"
    print("  after a 。 at 1-5 characters, up:   " + ", ".join(word(i) for i in order[::-1][:6]))
    print("  after a 。 at 1-5 characters, down: " + ", ".join(word(i) for i in order[:8]))
    print(f"  KL divergence, bits: after a 。 at 1-5 {avg(kl, young).s(4)}, at 6-20 {avg(kl, on.at(6, 20)).s(4)}, at 21-79 {avg(kl, on.at(21, 79)).s(4)}, "
          f"after anything else {avg(kl, ~on.stop).s(5)}")
    note("S2, S3 done")

    hdr("S4. WITHOUT A READER")
    words = Words()
    names = ("distinct bigrams", "repeated lines", "word cover", "characters per line", "愛你 per poem", "one-line stanzas", "lines per closed stanza", "confidence")
    table = {}
    for arm, b in B.items():
        rows = []
        for r in b.ids.tolist():
            text = m.decode(r)
            ls = lines_of(text)
            lines, done = [x for x, _ in ls], text[1:].count("~")
            per = Counter(k for _, k in ls if k <= done)          # stanza 1 is the first; the last, open one is left out
            rows.append((distinct(text), 1 - len(set(lines)) / len(lines) if lines else 0.0, words.cover(lines), mean(map(len, lines)) if lines else 0.0,
                         text.count("愛你"), sum(v == 1 for v in per.values()), sum(per.values()), len(per)))
        t = torch.tensor(rows, dtype=F64)
        table[arm] = [per_poem(t[:, 0]), per_poem(t[:, 1]), per_poem(t[:, 2]), per_poem(t[:, 3]), per_poem(t[:, 4]),
                      ratio(t[:, 5], t[:, 7]), ratio(t[:, 6], t[:, 7]), per_poem(conf[arm].mean(1).exp())]
    print("                            " + "".join(f"{arm:<10s}" for arm in B) + "CUT minus ON                OFFCUT minus OFF")
    for i, name in enumerate(names):
        print(f"  {name:<24s}  " + "".join(f"{table[arm][i].v:<10.3f}" for arm in B)
              + f"{(table['CUT'][i] - table['ON'][i]).s(3, '+'):<26s}  {(table['OFFCUT'][i] - table['OFF'][i]).s(3, '+')}")
    note("S4 done")

    # ---------------------------------------------------------------- what carries 愛你。
    hdr("C1, C2. WHICH HEAD SEES THE 愛你, WHICH CHARACTER COUNTS (pages written by ON, pointer off)")
    g = rng(1)
    who, t = (on.love & (torch.arange(LEN) >= 3)).nonzero(as_tuple=True)
    pick = torch.randperm(len(who), generator=g)[:40 if SMOKE else 1000].sort().values
    who, t = who[pick], t[pick]
    ew, et = (on.stop & ~on.love & (torch.arange(LEN) >= 3)).nonzero(as_tuple=True)
    c2, c1 = on.inp[ew, et - 2], on.inp[ew, et - 1]
    ok = ~torch.isin(c2, MARKS) & ~torch.isin(c1, MARKS)
    pool = {"both": torch.stack([c2[ok], c1[ok]], 1), "only 愛": c2[(c1 == NI) & ~torch.isin(c2, MARKS)], "only 你": c1[(c2 == AI) & ~torch.isin(c1, MARKS)]}
    print(f"  {len(who)} places from {len(set(who.tolist()))} poems; pool of other line ends {len(pool['both'])}, of X你。 {len(pool['only 愛'])}, of 愛X。 {len(pool['only 你'])}; 4 draws each")
    real, f_all, drop, worst = on.inp[who], [], {k: [] for k in pool}, 0.0
    for _ in range(4):
        for kind, source in pool.items():
            other, new = real.clone(), source[torch.randint(len(source), (len(who),), generator=g)]
            r = torch.arange(len(who))
            if kind == "both":
                other[r, t - 2], other[r, t - 1] = new[:, 0], new[:, 1]
            else:
                other[r, t - (2 if kind == "only 愛" else 1)] = new
            plain = []
            for q in (real, other):
                p = torch.cat([odds(read(q[k])[0][torch.arange(len(k)), t[k]])[:, TILDE] for k in r.split(CHUNK)])
                plain.append((p / (1 - p)).log())
            drop[kind].append(plain[0] - plain[1])
            if kind == "both":
                f = torch.cat([two_pages(real[k], other[k], t[k]) for k in r.split(CHUNK)], 1)
                worst = max(worst, float((f[15] - plain[0]).abs().max()), float((f[0] - plain[1]).abs().max()))
                f_all.append(f)
                swapped_odds = plain[1].sigmoid() if len(f_all) == 1 else swapped_odds + plain[1].sigmoid()
                real_odds = plain[0].sigmoid()
    print(f"5. all heads on the real page against the plain forward, all on the other page against its plain forward: max difference {worst:.1e} (limit 1e-9)")
    need(worst < 1e-9, "two-page forward")
    f = torch.stack(f_all).mean(0)
    whole = by_site(f[15] - f[0], who)
    raw = gap_at_equal_age(on, read_on["ON"][None][1], weights)[0]
    print(f"  odds of ~ after 愛你。 {by_site(real_odds, who).pct()}, with another line end in its place {by_site(swapped_odds / 4, who).pct()}")
    print(f"  drop in log odds {whole.s(3)}; the gap at equal age on these pages is {raw.s(3)}, so the two characters account for {(whole / raw).s(2)} of it")
    print("  share of that drop      Shapley               if only this head sees 愛你   lost if only this head does not")
    sh = shapley(f)
    carry = {}
    for i, (l, h) in enumerate(HEADS):
        carry[l, h] = by_site(sh[i], who) / whole
        print(f"    L{l}H{h}                {carry[l, h].s(2):<22s} {(by_site(f[1 << i] - f[0], who) / whole).s(2):<28s} {(by_site(f[15] - f[15 ^ (1 << i)], who) / whole).s(2)}")
    best = max(carry, key=lambda k: carry[k].v)
    print(f"  carrier by the rule (share at least 0.50): {f'L{best[0]}H{best[1]}' if carry[best].v >= 0.5 else 'none'}")
    for kind in pool:
        print(f"  C2 replaced {kind:<7s}: log odds of ~ fall by {by_site(torch.stack(drop[kind]).mean(0), who).s(3)}")
    note("C1, C2 done")

    hdr("C3. HOW MUCH OF THE GAP IS LEFT when a look is taken away at every 。 (pages written by ON, pointer off)")
    print("  taken away                                  ~ after 愛你。    after other 。, same ages    gap in log odds         left")
    for name, how in (("nothing", {}), ("L0H0's look at the opening ~", {"link": "open"}), ("L0H0's look 1 back (你)", {"link": (1,)}), ("L0H0's look 2 back (愛)", {"link": (2,)}),
                      ("L0H0's looks 1 and 2 back", {"link": (1, 2)}), ("L0H0's looks 1 to 3 back", {"link": (1, 2, 3)}), ("all of L0H0", {"off": ((0, 0),)}),
                      ("all of L0H1", {"off": ((0, 1),)}), ("all of L1H0", {"off": ((1, 0),)}), ("all of L1H1", {"off": ((1, 1),)})):
        x = read_on["ON"][how.get("link")][1] if how in ({}, {"link": "open"}) else tilde_odds(on.ids, **how)[1]
        gap_, a, c = gap_at_equal_age(on, x, weights)
        print(f"  {name:<42s}  {100 * a.v:5.1f}%           {100 * c.v:5.1f}%                       {gap_.s(3):<22s}  {(gap_ / raw).s(2)}")
    x = on.inp
    look = torch.cat([scores(rms(m.embed[c]), "layers.0.heads.0", 0).softmax(-1) for c in x.split(CHUNK)])
    ib, it_ = on.stop.nonzero(as_tuple=True)
    for name, z in (("愛你。", on.love), ("other 。", on.stop & ~on.love & (on.age >= 3))):
        w_, t_ = z.nonzero(as_tuple=True)
        row, r = look[w_, t_], torch.arange(len(w_))
        print(f"  where L0H0 looks from {name:<7s} (n={len(w_)}): 1 back {100 * float(row[r, t_ - 1].mean()):.1f}%, 2 back {100 * float(row[r, t_ - 2].mean()):.1f}%, "
              f"3 back {100 * float(row[r, t_ - 3].mean()):.1f}%, the opening ~ {100 * float(row[r, opener(x)[w_, t_]].mean()):.1f}%, itself {100 * float(row[r, t_].mean()):.1f}%")
    note("C3 done")

    hdr("C4. L0H0'S READING LIST: its look from a 。 put wholly on one character (pointer off)")
    w_, t_ = (on.stop & (on.age >= 1)).nonzero(as_tuple=True)
    k = torch.randperm(len(w_), generator=rng(2))[:20 if SMOKE else 300]
    w_, t_ = w_[k], t_[k]
    base = odds(read(on.inp[w_])[0][torch.arange(len(w_)), t_])[:, TILDE]
    got = [reading_list(on.inp[p], int(q)) for p, q in zip(w_.tolist(), t_.tolist())]
    listed = torch.stack([x[:V] for x in got]).mean(0)
    worst = max(abs(float(x[V]) - math.log(float(p) / (1 - float(p)))) for x, p in zip(got, base))
    print(f"  check: with its real look in place of a character this gives the plain forward within {worst:.1e}")
    need(worst < 1e-9, "reading list")
    keep_ = [c for c in range(V) if c != STAR]
    order = sorted(keep_, key=lambda c: -float(listed[c]))
    place = {c: 1 + order.index(c) for c in keep_}
    tell = lambda c: f"{ch(c)} {100 / (1 + math.exp(-float(listed[c]))):.0f}%"
    print(f"  {len(w_)} 。 steps; odds of ~ as she looks {100 * float(base.mean()):.1f}%. Below: odds at the mean log odds over those steps")
    print("  lets go most:     " + ", ".join(tell(c) for c in order[:16]))
    print("  holds back most:  " + ", ".join(tell(c) for c in order[::-1][:16]))
    print("  places among the 383 characters, 1 = lets go most: " + ", ".join(f"{ch(c)} {place[c]} ({tell(c).split()[-1]})" for c in (TILDE, AI, NI, m.id["妳"], m.id["我"], m.id["字"], m.id["來"], m.id["聲"], STOP, m.id["，"], m.id["\n"], m.id[" "])))
    note("C4 done")

    hdr("C5. HOW THE ~ LINK HOLDS BACK, 。 at 1-5 characters (pages written by ON, pointer off)")

    def parts(message, freed):
        """L0H0's output at every 。: with or without what the opening ~ says, with or without its weight given to the others."""
        def edit(a, v, out, ids):
            b, t = (ids == STOP).nonzero(as_tuple=True)
            j = opener(ids)[b, t]
            w = a[b, t, j][:, None]
            said_, rest = w * v[b, j], out[b, t] - w * v[b, j]
            out = out.clone()
            out[b, t] = (said_ if message else 0) + (rest / (1 - w).clamp_min(1e-12) if freed else rest)
            return out
        return edit

    P = {(a, b): avg(tilde_odds(on.ids, edit=parts(a, b))[1], young) for a in (True, False) for b in (True, False)}
    print(f"  as she is {P[True, False].pct()}; without the ~'s message {P[False, False].pct()}; its weight also given to the others, message kept {P[True, True].pct()}; "
          f"both, which is the cut {P[False, True].pct()}")
    check = avg(read_on["ON"]["open"][1], young).v
    need(abs(check - P[False, True].v) < 1e-9 and abs(avg(read_on["ON"][None][1], young).v - P[True, False].v) < 1e-9, "C5 parts do not add up to the cut")
    whole5 = P[False, True] - P[True, False]
    msg = ((P[False, False] - P[True, False]) + (P[False, True] - P[True, True])) / 2
    print(f"  the cut adds {whole5.pts()} points; the message accounts for {(msg / whole5).s(2)} of it, the freed weight for the rest")
    note("C5 done")

    # ---------------------------------------------------------------- reading
    hdr("P3, S5. READABILITY")
    names = [f"{x}{k}.txt" for x in ("ratings", "guess") for k in (1, 2)]
    waited = time.time()
    while not all(os.path.exists(os.path.join(OUT, x)) for x in names) and time.time() - waited < 2400:
        time.sleep(5)
    if time.time() - waited > 1:
        print(f"(waited {time.time() - waited:.0f} s for the reader)")
    if not all(read_ratings(sheets[k], f"ratings{k}.txt") for k in (1, 2)) or not all(read_guesses(sheets[k], f"guess{k}.txt") for k in (1, 2)):
        print("STOP: ratings or guesses are missing. Read the sheets first.")
        return
    print(f"sheet 1, layout taken off the page ({len(sheets[1])} pairs):")
    (a, b), out = report_sheet(sheets[1])
    lo, hi = wilson(a, a + b)
    P3a, P3b = out["reads well"][1] > -0.15, not hi < 0.5
    k = sum(it["guess"] for it in sheets[1])
    print(f"  the blind held (interval of the guesses not above 0.5): {not wilson(k, len(sheets[1]))[0] > 0.5}")
    print(f"P3 passes (reads well, CUT minus ON, stays above -0.15: {P3a}; preference not wholly below 0.5: {P3b}): {P3a and P3b}")
    print(f"sheet 2, as she wrote them ({len(sheets[2])} pairs; no weight in the verdict):")
    report_sheet(sheets[2])

    # ---------------------------------------------------------------- verdict
    hdr("VERDICT (rules from PREREG.md)")
    P = [P1, P2a and P2b, P3a and P3b, P4]
    e = diff["CUT"][1, 5]
    print(f"  P1 closure     CUT minus ON at 1-5 characters {e.pts()} points, control {diff['CTRL'][1, 5].pts()}: {P[0]}")
    print(f"  P2 length      ~ per poem {more['CUT'].s(1, '+', 100, '%')}, first stanza {less['CUT'].s(1, '+', 100, '%')}: {P[1]}")
    print(f"  P3 readability reads well {diff_text(out['reads well'])}, preferred {share_text(a, a + b)}: {P[2]}")
    print(f"  P4 愛你。      gap kept {(G['CUT'] / G['ON']).s(2)}: {P[3]}")
    verdict = "REFUTED" if not e.above() else "SUPPORTED" if all(P) else "PARTIALLY SUPPORTED"
    print(f"  verdict: {verdict} ({sum(P)} of 4 predictions hold)")

    # ---------------------------------------------------------------- what was read
    for k, form in ((1, bare), (2, show)):
        hdr(f"SHEET {k} UNBLINDED — pair, seed, preferred arm, reason, guess; then arm, mark, poem")
        for it in sheets[k]:
            won = "tie" if it["side"] is None else it["arms"][it["side"]]
            print(f"#{it['n']} seed {it['seed']}  preferred: {won}  reason: {it['why']}  guess: {'right' if it['guess'] else 'wrong'}")
            for arm, text in zip(it["arms"], it["texts"]):
                print(f"  {arm:3s} {it['marks'][arm]}  {form(text)}")
    example = min((it for it in sheets[1] if it["pref"]), key=lambda it: it["seed"])
    print(f"\nthe brief's example, sheet 1's decided pair with the lowest seed, with its layout: #{example['n']}, seed {example['seed']}")
    for arm, text in zip(example["arms"], example["texts"]):
        print(f"  {arm:3s} {example['marks'][arm]}  {show(text)}")


def finish():
    ok = weights_sha() == SHA
    print(f"\nweights sha256 at the end: {weights_sha()}, {'unchanged' if ok else 'CHANGED'}")
    need(ok, "weights changed")
    print(f"runtime {time.time() - T0:.0f} s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB, torch threads {torch.get_num_threads()}")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
        finish()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the lane's run command
        sys.exit(1)
