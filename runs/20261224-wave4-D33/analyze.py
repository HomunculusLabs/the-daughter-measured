"""D33 — the pointer muted only where she stands on a 。 (run 20261224-wave4-D33)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>&1 | tee output.txt

The first run writes the poems (poems.json.gz), sheet1.txt and sheet2.txt, prints only the gates and stops. The key to
a sheet is never written or printed before ratings1.txt, ratings2.txt and guess1.txt exist; it is recomputed from the
seeds. --smoke runs the same code on other seeds, in a temporary folder, with random ratings, to catch crashes.
"""
import gzip
import importlib.util
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from types import SimpleNamespace

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
SMOKE, ONLY_SHEET3 = "--smoke" in sys.argv, "--sheet3" in sys.argv
sys.argv = sys.argv[:1]  # the flag is not meant for D24's module

# D24's helper functions (closing, lines_of, distinct, Words, wilson, ...), so that the counts are the same code.
# Its main() does not run. Its output folder is pointed here, so nothing can be written into D24's run.
spec = importlib.util.spec_from_file_location("d24", os.path.join(LANE, "runs", "20261224-wave3-D24", "analyze.py"))
d24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d24)
OUT = tempfile.mkdtemp(prefix="d33-smoke-") if SMOKE else RUN
d24.OUT = d24.RUN = OUT
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
hdr, abort, mean, show, pad = d24.hdr, d24.abort, d24.mean, d24.show, d24.pad

SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
CHARS, TEMP, T0 = 80, 0.85, 20
TILDE, UNKNOWN, STOP = 0, 1, 2  # ids of ~, ＊ and 。 (checked in main)
ARMS = ("ON", "DOT", "REST", "OFF")
MUTED = {  # on which steps the pointer is cut, given the character she stands on
    "ON": lambda c: torch.zeros_like(c, dtype=torch.bool), "DOT": lambda c: c == STOP,
    "REST": lambda c: c != STOP, "OFF": lambda c: torch.ones_like(c, dtype=torch.bool)}
BASE = 9_000 if SMOKE else 3_300_000
CORPUS = range(BASE + 1, BASE + (61 if SMOKE else 5001))
PAIRS, ENDINGS, REPS = (10, 10, 200) if SMOKE else (90, 60, 2000)
SHEET1, SHEET2 = BASE + 90_000, {"ON": BASE + 92_001, "DOT": BASE + 94_001, "OFF": BASE + 96_001}
STANZAS, SHEET3 = 10 if SMOKE else 100, {"DOT": BASE + 97_001, "OFF": BASE + 98_001, "ON": BASE + 99_001}
SHUFFLE = 1 if SMOKE else 330_024
BUCKETS, LONG, ALL = d24.BUCKETS, (41, 79), (1, 79)
MARKS = "。，？！"


# ---------- writing ----------
def write_batch(m, arm, seeds):
    """D11's batched generator as D24 used it (key/value cache, each step computes only the newest character), with the
    pointer cut per step. Off = D06's cut. Returns (text, mean entropy in bits, mean copy budget)."""
    W, V, width, half = m.W, m.c["vocab"], m.c["width"], m.c["width"] // 2
    B, root = len(seeds), math.sqrt(width)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, CHARS + 1, dtype=torch.long)
    ids[:, 0] = TILDE
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads + ["pointer"]}
    val = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=torch.float64) for n in K}
    own, spent = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)

    def scores(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = x @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(CHARS):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = d24.norm(x), 0
            for i in range(m.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = scores(h, n, i, t).softmax(-1)
                val[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None, :] @ val[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (d24.norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = d24.norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        both = torch.cat([logits, scores(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
        copy = both[:, V:]
        full = both[:, :V].clone().scatter_add_(1, ids[:, :t + 1], copy)
        off = MUTED[arm](ids[:, t])
        p = torch.where(off[:, None], logits.softmax(-1), full)
        own += torch.special.entr(p).sum(-1) / math.log(2)
        spent += copy.sum(-1) * ~off
        lp = p.log()
        lp[:, UNKNOWN] = -torch.inf
        q = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return [[m.decode(r), float(e) / CHARS, float(c) / CHARS] for r, e, c in zip(ids.tolist(), own, spent)]


STORE, store = os.path.join(OUT, "poems.json.gz"), {}


def poems(m, arm, seeds):
    """rows of write_batch for these seeds, from poems.json.gz if they are there"""
    key = f"{arm} {seeds[0]}..{seeds[-1]}"
    if key not in store:
        store[key] = [r for i in range(0, len(seeds), 100) for r in write_batch(m, arm, seeds[i:i + 100])]
        with gzip.open(STORE + ".part", "wt", encoding="utf8") as f:
            json.dump(store, f, ensure_ascii=False)
        os.replace(STORE + ".part", STORE)
    return store[key]


def stock_poem(m, arm, seed):
    """Stock generate() around the stock forward. On the muted steps the copied part is taken back out and the rest
    scaled up to 1 (D06's second route). Shares no model code with write_batch."""
    stock = m.forward

    def forward(ids, cache=None):
        c, T = {}, ids.shape[1]
        p = stock(ids, c).exp()
        rest = p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), c["copy"])
        rest = rest.clamp_min(0)
        return torch.where(MUTED[arm](ids)[..., None], rest / rest.sum(-1, keepdim=True), p).log()

    m.forward = forward
    try:
        return poem(m, seed, n=CHARS, temperature=TEMP)
    finally:
        del m.forward


# ---------- reading finished pages ----------
def drawn(p):
    """what she samples from: temperature 0.85, ＊ removed"""
    return (p.log().index_fill(-1, torch.tensor([UNKNOWN]), -torch.inf) / TEMP).softmax(-1)


def look(m, arm, texts):
    """Stock forward on finished pages: what the pointer holds, and her odds with and without it, at every step."""
    ids, got = torch.tensor([m.encode(t) for t in texts]), {}
    for part in ids.split(100):
        page, cache = part[:, :CHARS], {}
        p = m.forward(page, cache).exp()
        copy = cache["copy"]
        copied = torch.zeros_like(p).scatter_add_(2, page[:, None, :].expand(-1, CHARS, -1), copy)
        rest = (p - copied).clamp_min(0)
        on, off = drawn(p), drawn(rest / rest.sum(-1, keepdim=True))
        used = torch.where(MUTED[arm](page)[..., None], off, on)
        for name, v in (("budget", copy.sum(-1)), ("top", page.gather(1, copy.argmax(-1))),
                        ("stop_copied", copied[..., STOP] / p[..., STOP]), ("on_tilde", on[..., TILDE]),
                        ("off_tilde", off[..., TILDE]), ("used_tilde", used[..., TILDE]),
                        ("on_stop", on[..., STOP]), ("off_stop", off[..., STOP])):
            got.setdefault(name, []).append(v)
    r = SimpleNamespace(**{k: torch.cat(v) for k, v in got.items()})
    r.cur, r.nxt, r.t = ids[:, :CHARS], ids[:, 1:], torch.arange(CHARS)
    r.depth = r.t - torch.where(r.cur == TILDE, r.t, 0).cummax(1).values  # characters since the last ~
    r.muted = MUTED[arm](r.cur)
    r.dot = r.cur == STOP
    r.first = torch.where((r.nxt == TILDE).any(1), (r.nxt == TILDE).double().argmax(1), 999)  # D05: characters before the first ~
    return r


def depth(r, bucket):
    return (r.depth >= bucket[0]) & (r.depth <= bucket[1])


def counts(words, text):
    ls = d24.lines_of(text)
    lines, ends, ps = [x for x, _, _ in ls], Counter(e for _, e, _ in ls), d24.pairs_of(text)
    n = max(1, len(lines))
    c = {"distinct bigrams": d24.distinct(text), "repeated lines": 1 - len(set(lines)) / n if lines else 0.0,
         "repeated openings": 1 - len({x[0] for x in lines}) / n if lines else 0.0,
         "stutters": len(d24.stutters(words, text)), "愛你": text.count("愛你"), "~ per poem": text[1:].count("~"),
         "longest stanza": max(map(len, text[1:].split("~"))), "word cover": words.cover(lines),
         "couplets": len(ps), "clean couplets": sum(ok for _, ok in ps), "never closes": "~" not in text[1:],
         "lines": len(lines), "line characters": sum(map(len, lines)), "one character": sum(len(x) == 1 for x in lines),
         "4 to 7": sum(4 <= len(x) <= 7 for x in lines)}
    return c | {"ends " + e: ends[e] for e in "。？！， \n~"}


# ---------- estimates with intervals: seeds resampled, the same draws for every arm ----------
class Est:
    """sum(num) / sum(den) over the seeds. v[0] is the estimate, the rest are resamples; arithmetic works on all of them."""
    W = None

    def __init__(self, v):
        self.v = v

    @classmethod
    def of(cls, num, den=None):
        num = torch.as_tensor(num, dtype=torch.float64)
        den = torch.ones(len(num), dtype=torch.float64) if den is None else torch.as_tensor(den, dtype=torch.float64)
        return cls((cls.W @ num) / (cls.W @ den))

    def __sub__(self, o): return Est(self.v - o.v)
    def __add__(self, o): return Est(self.v + o.v)
    def __truediv__(self, o): return Est(self.v / (o.v if isinstance(o, Est) else o))

    @property
    def x(self): return float(self.v[0])

    @property
    def ends(self): return d24.interval(self.v[1:])

    def s(self, digits=3, sign="", scale=1):
        lo, hi = self.ends
        return f"{scale * self.x:{sign}.{digits}f} [{scale * lo:{sign}.{digits}f}, {scale * hi:{sign}.{digits}f}]"


def draws(n):
    g = torch.Generator().manual_seed(20261224)
    W = torch.zeros(REPS + 1, n, dtype=torch.float64)
    W[0] = 1
    for i in range(1, REPS + 1):
        W[i] = torch.bincount(torch.randint(n, (n,), generator=g), minlength=n)
    Est.W = W


def rate(hit, among):
    """share of the steps in `among` that are a hit, two [poem, step] tensors"""
    return Est.of((hit * among).sum(1), among.sum(1))


# ---------- the sheets ----------
def ending(text):
    """the last two lines of the last closed stanza that has two lines or more, as she wrote them"""
    for stanza in reversed(text[1:].split("~")[:-1]):
        lines = re.findall(r"[^。，？！ \n]+[。，？！ \n]*", stanza)
        if len(lines) >= 2:
            return "".join(lines[-2:]).strip(" \n")
    return None


def make_pairs(name, dot, others, shuffle):
    """dot: (seed, text) for every pair; others: {arm: [(seed, text), ...]} in the same order. Order, sides and tags come from
    one generator, and no arm is written. DOT stands first in half of each kind."""
    kinds = [(k, *x) for k, v in others.items() for x in v]
    n = len(kinds)
    g = torch.Generator().manual_seed(shuffle)
    order = torch.randperm(n, generator=g).tolist()
    dot_first = [i < len(v) // 2 for v in others.values() for i in torch.randperm(len(v), generator=g).tolist()]
    letters = "abcdefghjkmnpqrstuvwxyz"
    tags = [a + b for a in letters for b in letters]
    tags = [tags[i] for i in torch.randperm(len(tags), generator=g).tolist()]
    items, body = [], ""
    for k, i in enumerate(order, 1):
        kind, seed, text = kinds[i]
        two = [("DOT", dot[i][1]), (kind, text)]
        two = two if dot_first[i] else two[::-1]
        if text == dot[i][1]:
            abort(f"{name}: a pair has two identical texts")
        items.append({"n": k, "kind": kind, "seeds": (dot[i][0], seed), "arms": [a for a, _ in two],
                      "texts": [x for _, x in two], "tags": tags[2 * k - 2:2 * k]})
        body += f"#{k}\n" + "".join(f"{tag}  {show(x)}\n" for tag, (_, x) in zip(items[-1]["tags"], two)) + "\n"
    d24.keep(name, body)
    return items


def make_sheet1(m):
    """90 pairs DOT/ON, then 90 DOT/OFF, two different seeds per pair"""
    n = 2 * PAIRS
    take = lambda arm, seeds: [(s, r[0]) for s, r in zip(seeds, poems(m, arm, seeds))]  # noqa: E731
    return make_pairs("sheet1.txt", take("DOT", range(SHEET1 + 1, SHEET1 + n + 1)),
                      {"ON": take("ON", range(SHEET1 + 1001, SHEET1 + 1001 + PAIRS)),
                       "OFF": take("OFF", range(SHEET1 + 1001 + PAIRS, SHEET1 + 1001 + n))}, SHUFFLE)


def make_sheet3(m):
    """E2: one closed stanza of 10 to 30 characters against another, 100 pairs DOT/OFF and 50 DOT/ON"""
    def take(arm, start, n):
        got = []
        while len(got) < n:
            got += [(s, x) for s, x in ((s, d24.last_stanza(r[0])) for s, r in
                                        zip(range(start, start + 100), poems(m, arm, range(start, start + 100)))) if x]
            start += 100
        return got[:n]
    n = {"OFF": STANZAS, "ON": STANZAS // 2}
    return make_pairs("sheet3.txt", take("DOT", SHEET3["DOT"], sum(n.values())), {a: take(a, SHEET3[a], k) for a, k in n.items()}, SHUFFLE + 3)


def make_sheet2(m):
    found = {}
    for arm, start in SHEET2.items():
        found[arm] = []
        while len(found[arm]) < ENDINGS:
            found[arm] += [e for e in (ending(r[0]) for r in poems(m, arm, range(start, start + 100))) if e]
            start += 100
        found[arm] = [show(e) for e in found[arm][:ENDINGS]]
    texts = sorted({e for v in found.values() for e in v})
    items = [texts[i] for i in torch.randperm(len(texts), generator=torch.Generator().manual_seed(SHUFFLE + 1)).tolist()]
    d24.keep("sheet2.txt", "".join(f"{i} {t}\n" + ("\n" if i % 10 == 0 else "") for i, t in enumerate(items, 1)))
    return items, found


def check_word(t):
    return "".join(t.split())[:2]


def read_pairs(items, ratings, guesses):
    """ratings: number, tag of the preferred text or =, mark left, mark right, reason. guesses: number, tag of DOT, on/off.
    False if a file is missing."""
    r1, g1 = d24.entries(ratings, len(items)), d24.entries(guesses, len(items))
    if not (r1 and g1):
        return False
    for it, e, g in zip(items, r1, g1):
        side = {it["tags"][0]: 0, it["tags"][1]: 1, "=": None}.get(e[1], "bad") if len(e) == 5 else "bad"
        marks = [int(x) for x in e[2:4]] if side != "bad" else []
        ok = side != "bad" and all(x in (0, 1, 2) for x in marks) and (
            marks[0] == marks[1] and e[4] == "-" if side is None else marks[side] >= marks[1 - side] and e[4] in "srh")
        if not ok or len(g) != 3 or g[1] not in it["tags"] or g[2] not in ("on", "off"):
            abort(f"bad entry '{' '.join(e)}' or '{' '.join(g)}'")
        it["marks"], it["why"], it["side"] = dict(zip(it["arms"], marks)), e[4], side
        it["pref"] = 0 if side is None else 1 if it["arms"][side] == "DOT" else -1
        it["right"] = it["arms"][it["tags"].index(g[1])] == "DOT"
        it["right kind"] = g[2].upper() == it["kind"]
    return True


def read_sheets(items, endings):
    """ratings2: number, mark, first two characters. None if a file is missing."""
    r2 = d24.entries("ratings2.txt", len(endings))
    if not read_pairs(items, "ratings1.txt", "guess1.txt") or not r2:
        return None
    for t, e in zip(endings, r2):
        if len(e) != 3 or e[1] not in ("0", "1", "2") or e[2] != check_word(t):
            abort(f"ratings2.txt: bad entry '{' '.join(e)}'")
    return {t: int(e[1]) for t, e in zip(endings, r2)}


def random_pairs(items, ratings, guesses):
    rng = random.Random(0)
    with open(os.path.join(OUT, ratings), "w") as f, open(os.path.join(OUT, guesses), "w") as h:
        for it in items:
            a, b, side = rng.randint(0, 2), rng.randint(0, 2), rng.choice([0, 0, 1, 1, None])
            a, b = (a, a) if side is None else (max(a, b), min(a, b)) if side == 0 else (min(a, b), max(a, b))
            f.write(f"{it['n']} {'=' if side is None else it['tags'][side]} {a} {b} {'-' if side is None else rng.choice('srh')}\n")
            h.write(f"{it['n']} {rng.choice(it['tags'])} {rng.choice(['on', 'off'])}\n")


def random_ratings(items, endings):
    random_pairs(items, "ratings1.txt", "guess1.txt")
    rng = random.Random(1)
    with open(os.path.join(OUT, "ratings2.txt"), "w", encoding="utf8") as f:
        f.writelines(f"{i} {rng.randint(0, 2)} {check_word(t)}\n" for i, t in enumerate(endings, 1))


# ---------- the run ----------
def gates(m, items):
    pairs = [("DOT", s[0], dict(zip(it["arms"], it["texts"]))["DOT"]) for it in items for s in [it["seeds"]]] \
        + [(it["kind"], it["seeds"][1], dict(zip(it["arms"], it["texts"]))[it["kind"]]) for it in items]
    rest = range(SHEET1 + 1, SHEET1 + (6 if SMOKE else 41))
    pairs += [("REST", s, r[0]) for s, r in zip(rest, poems(m, "REST", rest))]
    for arm in ARMS:
        v = [x == stock_poem(m, a, s) for a, s, x in pairs if a == arm]
        print(f"2. writer, {arm}: {sum(v)} of {len(v)} poems identical to the stock path")
        if not all(v):
            abort("the batched generator is not faithful")

    def anchor(label, got, want):
        print(f"{label}: {got} (earlier run: {want}) {'OK' if got == want else 'FAIL'}")
        if got != want:
            abort("an earlier run is not reproduced")

    for arm, table, lines in (("ON", "21.9 28.3 30.3 19.3 8.7", "3.778 1.483"), ("OFF", "17.4 28.0 35.5 35.7 33.5", "4.239 1.911")):
        texts = [r[0] for r in poems(m, arm, range(1, 501))]
        anchor(f"3. D05 {arm}, seeds 1..500: % of 。 followed by ~ at 1-5, 6-10, 11-20, 21-40, 41-79 characters",
               d24.rates(d24.closing(texts)), table)
        anchor(f"3. D06 {arm}, seeds 21..200: ~ and 愛你 per poem",
               f"{mean(t[1:].count('~') for t in texts[20:200]):.3f} {mean(t.count('愛你') for t in texts[20:200]):.3f}", lines)
    r = look(m, "ON", [x[0] for x in poems(m, "ON", range(30_001, 31_001))])
    s = (r.nxt == STOP) & (r.t >= T0)
    anchor("4. D22, seeds 30001..31000: steps that write a 。, top target an earlier 。, copied share of its probability",
           f"{int(s.sum())} {float((r.top == STOP)[s].double().mean()):.3f} {float(r.stop_copied[s].mean()):.3f}", "10839 0.703 0.410")


def verdict_rules(p1, opened, p2, p3):
    lo = p1.ends[0]
    P1 = p1.x >= 2 / 3 and lo >= 0.5
    P2 = all(v.x >= 0.8 and v.ends[0] > 0.8 for v in p2)
    P3 = all(v[0] > 0.35 for v in p3)
    refuted = opened.ends[0] <= 0 <= opened.ends[1] or opened.x < 0 or p1.x < 1 / 3 or not (P2 or P3)
    return P1, P2, P3, "REFUTED" if refuted else "SUPPORTED" if P1 and P2 and P3 else "PARTIALLY SUPPORTED"


def main():
    t0 = time.time()
    weights = os.path.join(WDIR, "model.safetensors")
    m = load(threads=1)
    assert [m.id[c] for c in "~＊。"] == [TILDE, UNKNOWN, STOP]
    hdr("D33 — the pointer muted only where she stands on a 。" + ("   SMOKE TEST" if SMOKE else ""))
    print("arms: ON pointer on; DOT off where she stands on a 。, on elsewhere; REST on there, off elsewhere; OFF off everywhere")
    print(f"corpus: {len(CORPUS)} seeds, {CORPUS[0]}..{CORPUS[-1]}, the same for all four arms; prompt '~', {CHARS} characters, temperature {TEMP}")
    print(f"95% intervals: {REPS} resamples of the seeds, the same for every arm; torch threads {torch.get_num_threads()}")
    if os.path.exists(STORE):
        with gzip.open(STORE, "rt", encoding="utf8") as f:
            store.update(json.load(f))
        print(f"poems.json.gz: {sum(map(len, store.values()))} poems from an earlier run of this script")

    hdr("SHEETS")
    if ONLY_SHEET3:  # write the sheet of E2 and stop; nothing about any arm is printed
        print(f"sheet 3: {len(make_sheet3(m))} pairs")
        return
    items = make_sheet1(m)
    endings, found = make_sheet2(m)
    print(f"sheet 1: {len(items)} pairs, DOT seeds {SHEET1 + 1}..{SHEET1 + 2 * PAIRS}, the others {SHEET1 + 1001}..{SHEET1 + 1000 + 2 * PAIRS}. "
          f"Sheet 2: {len(endings)} different endings, {ENDINGS} per arm")

    hdr("GATES")
    print(f"1. weights sha256 {d24.sha(weights)}")
    if d24.sha(weights) != SHA:
        abort("wrong weights")
    if SMOKE:
        random_ratings(items, endings)
    gates(m, items)
    text = {arm: [r[0] for r in poems(m, arm, CORPUS)] for arm in ARMS}
    for arm in ARMS:
        part = CORPUS[::max(1, len(CORPUS) // 50)]
        again = [r[0] for r in write_batch(m, arm, part)]
        if again != [text[arm][s - CORPUS[0]] for s in part]:
            abort("poems.json.gz is not what these seeds give")
    print(f"   corpus: {len(part)} poems per arm written again, identical")
    L = {arm: look(m, arm, text[arm]) for arm in ARMS}
    for arm, r in L.items():
        z = []
        for b in (ALL, LONG):
            s = r.dot & depth(r, b)
            p = r.used_tilde[s]
            z.append(float(((r.nxt == TILDE)[s].sum() - p.sum()) / (p * (1 - p)).sum().sqrt()))
            got = d24.closing(text[arm]) if b == LONG else None
            if got and [int((s & (r.nxt == TILDE)).sum()), int(s.sum())] != got[LONG]:
                abort("two ways of counting the closure disagree")
        print(f"5. {arm}: ~ after a 。, written against the odds she drew from: {z[0]:+.2f} standard errors over all 。, {z[1]:+.2f} at 41-79")
        if max(map(abs, z)) > 4:
            abort("odds and text disagree")

    marks2 = read_sheets(items, endings)
    if marks2 is None:
        print(f"\nweights file unchanged on disk: {d24.sha(weights) == SHA}; {time.time() - t0:.0f} s")
        print("STOP: ratings1.txt, ratings2.txt or guess1.txt is missing. Read the sheets first.")
        return
    report(m, items, marks2, found, text, L)
    added(m, text, L)
    print(f"\nweights file unchanged on disk: {d24.sha(weights) == SHA}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


def list_pairs(items):
    for it in items:
        won = "tie" if it["side"] is None else it["arms"][it["side"]]
        print(f"#{it['n']} DOT/{it['kind']} seeds {it['seeds'][0]} and {it['seeds'][1]}  preferred: {won}  reason: {it['why']}  "
              f"DOT picked out: {'yes' if it['right'] else 'no'}")
        for a, x in zip(it["arms"], it["texts"]):
            print(f"  {a:4s} {it['marks'][a]}  {show(x)}")


def read_report(items, whole=True):
    """preference, marks and blindness for a sheet of pairs; returns the Wilson interval of DOT's share against each arm"""
    p3 = {}
    for k in ("ON", "OFF"):
        sub = [it for it in items if it["kind"] == k]
        n = Counter(it["pref"] for it in sub)
        p3[k] = d24.wilson(n[1], n[1] + n[-1])
        print(f"  DOT against {k}, {len(sub)} pairs: DOT preferred {n[1]}, {k} preferred {n[-1]}, cannot choose {n[0]}")
        print(f"    DOT's share of the decided pairs: {d24.share_text(n[1], n[1] + n[-1])}, exact two-sided p {d24.binom_p(n[1], n[1] + n[-1]):.4f}" + (" (bar: interval above 0.35)" if whole else ""))
        for sign, a in ((1, "DOT"), (-1, k)):
            w = Counter(it["why"] for it in sub if it["pref"] == sign)
            print(f"    main reason when {a} won: s {w['s']}, r {w['r']}, h {w['h']}")
        d = d24.boot_mean([it["marks"]["DOT"] - it["marks"][k] for it in sub])
        print(f"    mean mark, DOT minus {k}: {d24.diff_text(d)}")

    print(("\nS5 — " if whole else "\n  ") + "marks (2 reads well, 1 almost, 0 broken):")
    for label, a, sub in (("DOT, all its poems" if whole else "DOT, all", "DOT", items), ("DOT, against ON", "DOT", [it for it in items if it["kind"] == "ON"]),
                          ("DOT, against OFF", "DOT", [it for it in items if it["kind"] == "OFF"]),
                          ("ON", "ON", [it for it in items if it["kind"] == "ON"]), ("OFF", "OFF", [it for it in items if it["kind"] == "OFF"])):
        v = [it["marks"][a] for it in sub]
        print(f"  {label:20s} reads well {d24.share_text(v.count(2), len(v))}, almost {v.count(1)}, broken {v.count(0)}, mean mark {mean(v):.3f}")
    if whole:
        print("  D24's reader, same scale: ON 0.333 (40 of 120), OFF 0.492 (59 of 120)")

    print(("\nS6 — " if whole else "\n  ") + "how blind was the reader? Guessed after all ratings were in")
    more = lambda it: d24.distinct(dict(zip(it["arms"], it["texts"]))["DOT"]) - d24.distinct(dict(zip(it["arms"], it["texts"]))[it["kind"]])  # noqa: E731
    for k in ("ON", "OFF", None):
        sub = [it for it in items if k in (it["kind"], None)]
        g = sum(it["right"] for it in sub)
        lo, hi = d24.wilson(g, len(sub))
        print(f"  {f'DOT against {k}' if k else 'all pairs'}: DOT picked out {d24.share_text(g, len(sub))}, exact two-sided p {d24.binom_p(g, len(sub)):.4f}"
              + (f" -> {'blind' if lo <= 0.5 <= hi else 'NOT blind'} by the rule" if k else "")
              + f"; kind of pair named right {d24.share_text(sum(it['right kind'] for it in sub), len(sub))}")
        for name, part in (("right", [it for it in sub if it["right"]]), ("wrong", [it for it in sub if not it["right"]])):
            n = Counter(it["pref"] for it in part)
            print(f"    guess {name}: DOT preferred {d24.share_text(n[1], n[1] + n[-1])}, cannot choose {n[0]}")
        if k:
            v = [more(it) for it in sub]
            print(f"    the rule 'DOT is the {'more' if k == 'ON' else 'less'} varied {'poem' if whole else 'stanza'}' (distinct bigrams) is right in "
                  f"{sum((x > 0) == (k == 'ON') and x != 0 for x in v)} of {len(sub)}")
    n = [(more(it) > 0) == (it["pref"] > 0) for it in items if it["pref"] and more(it)]
    print(f"  the more varied {'poem' if whole else 'stanza'} of a pair was preferred in {d24.share_text(sum(n), len(n))}")
    n = Counter(it["side"] for it in items)
    print(f"{'S9 — the poem' if whole else '  the stanza'} shown first was preferred in {d24.share_text(n[0], n[0] + n[1])} of the decided pairs")
    return p3


def report(m, items, marks2, found, text, L):
    draws(len(CORPUS))
    words = d24.Words(m)
    C = {arm: [counts(words, x) for x in text[arm]] for arm in ARMS}
    col = lambda arm, k: [float(c[k]) for c in C[arm]]  # noqa: E731
    per_poem = lambda k: {arm: Est.of(col(arm, k)) for arm in ARMS}  # noqa: E731
    share = lambda k, n: {arm: Est.of(col(arm, k), col(arm, n)) for arm in ARMS}  # noqa: E731

    # ---------- P1 ----------
    hdr("P1 — does the closure open? How often a 。 is followed by ~, by characters since the last ~ (D05's count)")
    print("  characters   " + "".join(f"{arm:<17s}" for arm in ARMS) + "DOT minus ON               DOT brings back, share of OFF minus ON")
    close = {}
    for b in BUCKETS + (ALL,):
        close[b] = {arm: rate(r.nxt == TILDE, r.dot & depth(r, b)) for arm, r in L.items()}
        c, n = close[b], {arm: int((r.dot & depth(r, b)).sum()) for arm, r in L.items()}
        gap = c["OFF"] - c["ON"]
        back = ((c["DOT"] - c["ON"]) / gap).s(2) if gap.ends[0] > 0 or gap.ends[1] < 0 else "- (OFF minus ON not clear of 0)"
        print(f"  {'all 。' if b == ALL else f'{b[0]}-{b[1]}':<{10 if b == ALL else 11}s}  " + "".join(f"{100 * c[a].x:4.1f}% (n={n[a]:5d})  " for a in ARMS)
              + f"{(c['DOT'] - c['ON']).s(1, '+', 100):25s}  {back}")
    c = close[LONG]
    print("  at 41-79, with intervals: " + "; ".join(f"{a} {c[a].s(1, '', 100)}" for a in ARMS))
    print(f"  at 41-79: DOT minus OFF {(c['DOT'] - c['OFF']).s(1, '+', 100)} points; REST minus ON {(c['REST'] - c['ON']).s(1, '+', 100)} points")
    print("  over all 。, with intervals: " + "; ".join(f"{a} {close[ALL][a].s(1, '', 100)}" for a in ARMS))
    opened, p1 = c["DOT"] - c["ON"], (c["DOT"] - c["ON"]) / (c["OFF"] - c["ON"])
    print(f"  P1 ratio: {p1.s(2)} (bar 2/3, lower end at least 0.50)")

    print("\n  first stanza closed within     " + "".join(f"{a:<9s}" for a in ARMS) + "DOT minus ON               DOT minus OFF (points)")
    for top in (10, 20, 30, 40, 79):
        e = {a: Est.of((r.first <= top).double()) for a, r in L.items()}
        print(f"  {top} characters                  " + "".join(f"{100 * e[a].x:5.1f}%   " for a in ARMS)
              + f"{(e['DOT'] - e['ON']).s(1, '+', 100):25s}  {(e['DOT'] - e['OFF']).s(1, '+', 100)}")
    e = per_poem("never closes")
    print("  poems that never write another ~: " + ", ".join(f"{a} {int(sum(col(a, 'never closes')))}" for a in ARMS) + f" of {len(CORPUS)} each")

    print("\nS2 — inside control: ~ after a ？, where DOT keeps the pointer")
    q = m.id["？"]
    for label, b in (("all ？", ALL), ("21-79 characters into the stanza", (21, 79))):
        e = {a: rate(r.nxt == TILDE, (r.cur == q) & depth(r, b)) for a, r in L.items()}
        print(f"  {label}: " + "; ".join(f"{a} {e[a].s(1, '', 100)} (n={int(((r.cur == q) & depth(r, b)).sum())})" for a, r in L.items()))
        print(f"    DOT minus ON {(e['DOT'] - e['ON']).s(1, '+', 100)} points, OFF minus ON {(e['OFF'] - e['ON']).s(1, '+', 100)} points")

    print("\nS4 — her odds of ~ on a 。 at 41-79, on the pages of each arm")
    for a, r in L.items():
        s = r.dot & depth(r, LONG)
        print(f"  {a:4s} pages: with the pointer {rate(r.on_tilde, s).s(1, '', 100)}, without {rate(r.off_tilde, s).s(1, '', 100)}; "
              f"copy budget there {rate(r.budget, s).x:.3f}")
    e = {a: rate(r.off_tilde, r.dot & depth(r, LONG)) for a, r in L.items()}
    print(f"  without the pointer, DOT pages minus OFF pages {(e['DOT'] - e['OFF']).s(1, '+', 100)} points, "
          f"DOT pages minus ON pages {(e['DOT'] - e['ON']).s(1, '+', 100)} points")

    # ---------- P2 ----------
    hdr("P2 — do line ends keep the pointer's help? Steps t = 20..79 on which she writes a 。 (D22's steps)")
    held = {}
    print("  arm    n        top target an earlier 。    copied share of its probability   her odds of it with / without the pointer   without it under 10%")
    for a, r in L.items():
        s = (r.nxt == STOP) & (r.t >= T0)
        live = s & ~r.muted  # where the pointer is cut it helps with nothing
        held[a] = (rate((r.top == STOP) & live, s), rate(r.stop_copied * live, s))
        print(f"  {a:4s}   {int(s.sum()):6d}   {held[a][0].s():25s}   {held[a][1].s():25s}         "
              f"{100 * rate(r.on_stop, s).x:.1f}% / {100 * rate(r.off_stop, s).x:.1f}%                             {rate(r.off_stop < 0.1, s).s(1, '', 100)}")
    p2 = [held["DOT"][i] / held["ON"][i] for i in (0, 1)]
    print(f"  DOT over ON: top target {p2[0].s(3)}, copied share {p2[1].s(3)} (bar 0.80, interval above it)")
    s = {a: (r.t >= T0) & (r.cur > STOP) & ~torch.isin(r.cur, torch.tensor([m.id[x] for x in MARKS + " \n"])) for a, r in L.items()}
    e = {a: rate(L[a].on_stop - L[a].off_stop, s[a]) for a in ("ON", "DOT")}
    print(f"  the pointer's push on 。 on every step that stands on a word, points: ON pages {e['ON'].s(2, '+', 100)}, DOT pages {e['DOT'].s(2, '+', 100)}")

    # ---------- S1 ----------
    hdr("S1 — repetition and the 2 x 2 split: which steps does each effect come from?")
    print("  per poem             ON      DOT     REST    OFF     DOT minus ON               muting on a 。             muting elsewhere           DOT goes this share of the way to OFF")
    rows = {k: per_poem(k) for k in ("distinct bigrams", "repeated lines", "repeated openings", "stutters", "愛你", "~ per poem", "longest stanza",
                                     "word cover")}
    rows["mean line length"] = share("line characters", "lines")
    rows["closing at 41-79"], rows["closing, all 。"] = close[LONG], close[ALL]
    for i, k in ((1, "entropy, bits"), (2, "copy budget")):
        rows[k] = {a: Est.of([r[i] for r in store[f"{a} {CORPUS[0]}..{CORPUS[-1]}"]]) for a in ARMS}
    for k, e in rows.items():
        half = lambda x, y: Est((x.v + y.v) / 2)  # noqa: E731
        gap = e["OFF"] - e["ON"]
        way = ((e["DOT"] - e["ON"]) / gap).s(2) if gap.ends[0] > 0 or gap.ends[1] < 0 else "- (OFF minus ON not clear of 0)"
        print(f"  {pad(k, 18)}  " + "".join(f"{e[a].x:6.3f}  " for a in ARMS) + f"{(e['DOT'] - e['ON']).s(3, '+'):25s}  "
              f"{half(e['DOT'] - e['ON'], e['OFF'] - e['REST']).s(3, '+'):25s}  {half(e['REST'] - e['ON'], e['OFF'] - e['DOT']).s(3, '+'):25s}  {way}")
    print("  poems with at least one stutter: " + ", ".join(f"{a} {sum(x > 0 for x in col(a, 'stutters'))}" for a in ARMS) + f" of {len(CORPUS)} each")

    # ---------- S3 ----------
    hdr("S3 — line ends")
    kind = torch.full((m.c["vocab"],), 3)
    for i, group in enumerate(("~", "\n", " ", None, MARKS)):
        for x in group or "":
            kind[m.id[x]] = i
    for label, x in (("a 。", STOP), ("a ？", q)):
        print(f"  what follows {label}:           ~                    line break           space                a word               another mark")
        e = {a: [rate(kind[r.nxt] == i, r.cur == x) for i in range(5)] for a, r in L.items()}
        for a in ARMS:
            print(f"    {a:4s} (n={int((L[a].cur == x).sum()):6d})        " + "  ".join(f"{v.s(1, '', 100):19s}" for v in e[a]))
        apart = lambda a, b: Est(sum((u.v - w.v).abs() for u, w in zip(e[a], e[b])) / 2)  # noqa: E731
        print("    share that lands elsewhere (total variation): " + ", ".join(f"{a} against {b} {100 * apart(a, b).x:.1f}%" for a, b in (("DOT", "ON"), ("DOT", "OFF"), ("OFF", "ON"))))
        top = {a: Counter(m.vocab[i] for i in r.nxt[(r.cur == x) & (kind[r.nxt] == 3)].tolist()) for a, r in L.items()}
        for a in ARMS:
            n = sum(top[a].values())
            print(f"    {a:4s} words that open the next line: " + " ".join(f"{w} {100 * k / n:.1f}%" for w, k in top[a].most_common(8)))
    print("  what closes a line, share of all closed lines, and line length:")
    print("    arm    。      ？      ！      ，      space   break   ~       mean length   one character   4 to 7 characters   lines per poem")
    for a in ARMS:
        n = sum(col(a, "lines"))
        print(f"    {a:4s}  " + "  ".join(f"{100 * sum(col(a, 'ends ' + x)) / n:5.1f}%" for x in "。？！， \n~")
              + f"  {sum(col(a, 'line characters')) / n:.3f}         {100 * sum(col(a, 'one character')) / n:4.1f}%           {100 * sum(col(a, '4 to 7')) / n:4.1f}%               {n / len(CORPUS):.2f}")
    e = {a: rate(kind[r.nxt] == 4, kind[r.cur] == 4) for a, r in L.items()}
    print("  a mark straight after a mark: " + "; ".join(f"{a} {e[a].s(2, '', 100)}%" for a in ARMS))

    # ---------- S8 ----------
    print("\nS8 — supply for D11's couplet recipe, per poem:")
    for k in ("couplets", "clean couplets"):
        e = per_poem(k)
        print(f"  {k}: " + "; ".join(f"{a} {e[a].s()}" for a in ARMS))

    # ---------- P3 ----------
    hdr("P3 — the blind read: which poem would the reader rather hand on? Two different seeds per pair")
    p3 = read_report(items)

    hdr("S7 — stanza endings: are they good places to stop? (2 it ends, 1 it calls for more, 0 it breaks off)")
    v = {a: [marks2[e] for e in found[a]] for a in found}
    for a in found:
        print(f"  {a:4s} it ends {d24.share_text(v[a].count(2), len(v[a]))}, calls for more {v[a].count(1)}, breaks off {v[a].count(0)}, mean mark {mean(v[a]):.3f}")
    for a, b in (("DOT", "ON"), ("DOT", "OFF"), ("OFF", "ON")):
        d = d24.boot_independent([float(x == 2) for x in v[a]], [float(x == 2) for x in v[b]])
        print(f"  it ends, {a} minus {b}: {d24.diff_text(d)}")

    # ---------- verdict ----------
    hdr("VERDICT — rules from PREREG.md")
    P1, P2, P3, verdict = verdict_rules(p1, opened, p2, list(p3.values()))
    print(f"P1  closure opens: brings back {p1.x:.2f} of the gap (bar 2/3), lower end {p1.ends[0]:.2f} (bar 0.50) -> {P1}")
    print(f"P2  line ends keep the pointer: {p2[0].x:.3f} and {p2[1].x:.3f} of ON, lower ends {p2[0].ends[0]:.3f} and {p2[1].ends[0]:.3f} (bar 0.80) -> {P2}")
    print(f"P3  the reader does not lose: lower ends {p3['ON'][0]:.3f} against ON, {p3['OFF'][0]:.3f} against OFF (bar 0.35) -> {P3}")
    print(f"PREREGISTERED VERDICT: {verdict} ({P1 + P2 + P3} of 3 predictions hold)")
    print("option B, by the rule fixed in PREREG.md: " + (
        "whole stanzas change to DOT" if p3["OFF"][0] > 0.5 else "D24's advice stands, whole stanzas with the pointer off everywhere"))

    hdr("SHEET 1 UNBLINDED — pair, kind, seeds, preferred arm, reason, guess; then arm, mark, poem")
    list_pairs(items)
    hdr("SHEET 2 UNBLINDED — mark and ending")
    for a in found:
        print(f"  {a}: " + " | ".join(f"{marks2[e]} {e}" for e in found[a]))


# ---------- added after unblinding (PREREG.md, Deviations): no effect on the verdict ----------
def added(m, text, L):
    print("\n" + "-" * 92 + "\nADDED AFTER UNBLINDING (PREREG.md, Deviations). Exploratory, no effect on the verdict\n" + "-" * 92)
    items = make_sheet3(m)
    if SMOKE:
        random_pairs(items, "ratings3.txt", "guess3.txt")

    hdr("E1 — what is still missing against OFF? A ~ follows 愛你。 far more often than any other 。")
    love, you = m.id["愛"], m.id["你"]
    for label, b in (("all 。", ALL), ("41-79", LONG)):
        part, own, other = {}, {}, {}
        for a, r in L.items():
            s = r.dot & depth(r, b)
            after = torch.zeros_like(s)
            after[:, 2:] = s[:, 2:] & (r.cur[:, 1:-1] == you) & (r.cur[:, :-2] == love)
            part[a], own[a], other[a] = rate(after, s), rate(r.nxt == TILDE, after), rate(r.nxt == TILDE, s & ~after)
            print(f"  {label:6s} {a:4s} 愛你。 is {part[a].s(1, '', 100)}% of them; ~ follows it {own[a].s(1, '', 100)}%, any other 。 {other[a].s(1, '', 100)}%")
        for x, y in (("DOT", "OFF"), ("DOT", "ON")):
            lift = Est(((own[x].v - other[x].v) + (own[y].v - other[y].v)) / 2)
            mix = Est((part[x].v - part[y].v) * lift.v)
            total = Est((part[x].v * own[x].v + (1 - part[x].v) * other[x].v) - (part[y].v * own[y].v + (1 - part[y].v) * other[y].v))
            print(f"  {label:6s} {x} minus {y}: {total.s(1, '+', 100)} points = different share of 愛你。 {mix.s(1, '+', 100)} + different rates {(total - mix).s(1, '+', 100)}; "
                  f"the share explains {(mix / total).s(2)}")

    hdr("E3 — what stands before a ~? ~ per poem, by the character it follows")
    groups = (("a 。", "。"), ("another mark", "，？！"), ("a line break or space", "\n "), ("another ~", "~"))
    print("  arm    all     " + "".join(f"{g:<25s}" for g, _ in groups) + "a word                    share of her ~ that end a stanza without a mark, straight after a word")
    e = {}
    for a, r in L.items():
        hit = r.nxt == TILDE
        ids = [torch.isin(r.cur, torch.tensor([m.id[c] for c in x])) for _, x in groups]
        word = ~torch.stack(ids).any(0)
        e[a] = rate(word, hit)
        print(f"  {a:4s}  {Est.of(hit.sum(1)).x:5.3f}    " + "".join(f"{Est.of((hit & i).sum(1)).s():25s}" for i in ids)
              + f"{Est.of((hit & word).sum(1)).s():25s}  {e[a].s(1, '', 100)}%")
    print(f"  that share, DOT minus OFF {(e['DOT'] - e['OFF']).s(1, '+', 100)} points, DOT minus ON {(e['DOT'] - e['ON']).s(1, '+', 100)} points")
    print("  。 per poem: " + ", ".join(f"{a} {Est.of(r.dot.sum(1)).s(2)}" for a, r in L.items()))

    if not read_pairs(items, "ratings3.txt", "guess3.txt"):
        print("STOP: ratings3.txt or guess3.txt is missing. Read sheet 3 first.")
        return
    hdr("E2 — one stanza against one stanza (the last closed one of 10 to 30 characters), different seeds")
    size = {a: mean(len(dict(zip(it["arms"], it["texts"]))[a]) for it in items if a in it["arms"]) for a in ("DOT", "OFF", "ON")}
    print("  mean characters: " + ", ".join(f"{a} {v:.1f}" for a, v in size.items()))
    read_report(items, whole=False)
    hdr("SHEET 3 UNBLINDED — pair, kind, seeds, preferred arm, reason, guess; then arm, mark, stanza")
    list_pairs(items)


if __name__ == "__main__":
    main()
