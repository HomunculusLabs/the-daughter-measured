"""D11 — temperature sweep and a best-of-N recipe for scroll couplets (run 20261224-wave2-D11).

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.
The script runs until it needs a blind reading that does not exist yet, writes that sheet and stops.
With ratings1.txt, ratings2.txt and ratings3.txt in place it runs to the end. The key to a sheet is never
written or printed before its ratings are in; it is recomputed from the seeds.
"""
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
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

TEMPS = [0.1, 0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3]
SEEDS = list(range(1, 201))
CHARS = 80
SCROLLS, PER_SCROLL = 200, 16
FRESH = range(201, 261)          # sheet 2's scrolls
FRESH3, WIDE3 = range(301, 361), range(361, 541)    # sheet 3's scrolls; WIDE3 only for B_64
NS = [1, 4, 8, 16]
SHEET_N, PLANTS, SHUFFLE_SEED = 40, 30, 20261224
DELIMS = "~。，？！ \n"
WORDLIST = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"
ARMS = ["U", "F", "C_4", "C_8", "C_16", "P_8", "NP_8"]
BOOK_TEMPS = [0.7, 0.85, 1.0]    # exploratory arms, see PREREG deviations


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


def bits(p):
    return torch.special.entr(p).sum(-1) / math.log(2)


def paired(d):
    """mean and 95% t interval of per-seed differences (n = 200: t = 1.972)"""
    n, mu = len(d), mean(d)
    half = 1.972 * math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1) / n)
    return mu, mu - half, mu + half


def wilson(k, n):
    z = 1.959964
    if not n:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def interval(d):
    d = d[~d.isnan()].sort().values
    return float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])


def boot_independent(a, b, reps=10_000):
    """share(a) - share(b) with a 95% bootstrap interval, two separate samples of 0/1"""
    g = torch.Generator().manual_seed(0)
    a, b = (torch.tensor(v, dtype=torch.float64) for v in (a, b))
    d = a[torch.randint(len(a), (reps, len(a)), generator=g)].mean(1) \
        - b[torch.randint(len(b), (reps, len(b)), generator=g)].mean(1)
    return (float(a.mean() - b.mean()),) + interval(d)


def boot_paired(a, b, reps=10_000):
    """the same for two arms read on the same scrolls; None = no couplet on that scroll"""
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(len(a), (reps, len(a)), generator=g)
    share = []
    for v in (a, b):
        has = torch.tensor([x is not None for x in v], dtype=torch.float64)
        val = torch.tensor([x or 0 for x in v], dtype=torch.float64)
        share.append(((val[idx].sum(1) / has[idx].sum(1)), float(val.sum() / has.sum())))
    return (share[0][1] - share[1][1],) + interval(share[0][0] - share[1][0])


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r, i = [0.0] * len(v), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    a, b = ranks(x), ranks(y)
    ma, mb = mean(a), mean(b)
    cov = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    return cov / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))


# ---------- writing poems ----------
def stock_poem(m, seed, temp):
    """Daughter.generate step for step with a cache at every step (D01's pattern)."""
    g = torch.Generator().manual_seed(seed)
    ids, window, nxt = m.encode("~"), [], m.id["~"]
    own = drawn = copy = 0.0
    for _ in range(CHARS):
        window = m._push(window, nxt)
        cache = {}
        lp = m.forward(torch.tensor([window]), cache=cache)[0, -1]
        own += float(bits(lp.exp()))
        copy += float(cache["copy"][0, -1].sum())
        lp[1] = -torch.inf
        q = (lp / temp).softmax(-1)
        drawn += float(bits(q))
        nxt = int(torch.multinomial(q, 1, generator=g))
        ids.append(nxt)
    return m.decode(ids), own / CHARS, drawn / CHARS, copy / CHARS


def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def fast_poems(m, seeds, temp, pointer=True):
    """Many poems at once with a key/value cache: each step computes only the newest character.
    Used for the pools, and only after the gate shows it writes the same poems as the stock path."""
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
        own += bits(p)
        lp = p.log()
        lp[:, 1] = -torch.inf
        q = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return [(m.decode(r), float(e) / CHARS, float(c) / CHARS)
            for r, e, c in zip(ids.tolist(), own, copied)]


def in_batches(m, seeds, temp, pointer=True, size=100):
    out = []
    for i in range(0, len(seeds), size):
        out += fast_poems(m, seeds[i:i + size], temp, pointer)
    return out


def scroll_seeds(s):
    return [100_000 + PER_SCROLL * (s - 1) + j for j in range(PER_SCROLL)]


def cached(name, make):
    """Poems are deterministic, so a later stop reuses them. Reused files are re-checked: the fast
    generator rewrites every sweep poem on each run, and a sample of the pools."""
    path = os.path.join(RUN, name)
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf8") as f:
            return json.load(f), True
    data = make()
    with gzip.open(path, "wt", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False)
    return data, False


# ---------- reading poems ----------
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


def selftest():
    text = "~風來了嗎？一年風過。愛你。~來了嗎？冬日夜青。冬月花兒。輕輕了。~你來了呀\n我的唱著，好~一枝頭上。~我也名字。梨"
    want = [("風來了嗎？一年風過。", False), ("冬日夜青。冬月花兒。", False), ("你來了呀。我的唱著。", True)]
    if pairs_of(text) != want:
        abort(f"pair parser self-test: {pairs_of(text)}")
    print("pair parser self-test: OK")


def confidence(m, texts):
    """text -> (geometric mean, minimum) probability per character as a poem opening"""
    out, by_len = {}, {}
    for t in sorted(set(texts)):
        by_len.setdefault(len(t), []).append(t)
    for group in by_len.values():
        for i in range(0, len(group), 500):
            ids = torch.tensor([m.encode("~" + t) for t in group[i:i + 500]])
            lp = m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[:, :, 0]
            for t, a, b in zip(group[i:i + 500], lp.mean(1).exp().tolist(), lp.min(1).values.exp().tolist()):
                out[t] = (a, b)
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
        self.unknown, self.longest = math.log(1 / total), max(map(len, freq))
        self.size = sum(len(w) > 1 for w in freq)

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


# ---------- selection rules ----------
def choose(scroll, arm, conf):
    """scroll: list of (poem text, its pairs). Returns the shown text or None."""
    if arm == "U":
        return next((t for _, ps in scroll for t, _ in ps), None)
    if arm == "F":
        return next((t for _, ps in scroll for t, clean in ps if clean), None)
    kind, n = arm.split("_")
    seen = scroll[:int(n)]
    if kind == "P":
        with_pair = [(text, ps) for text, ps in seen if ps]
        if not with_pair:
            return None
        return max(with_pair, key=lambda q: distinct(q[0]) * q[0][1:].count("~"))[1][0][0]
    clean = [t for _, ps in seen for t, ok in ps if ok]
    return max(clean, key=lambda t: conf[t][0]) if clean else None


def first_uses(picks):
    """keep a pick only where its text has not been returned for an earlier scroll"""
    seen, out = set(), []
    for t in picks:
        out.append(t if t is not None and t not in seen else None)
        seen.add(t)
    return out


def supply(picks):
    got = [t for t in picks if t is not None]
    return len(got) / len(picks), (len(set(got)) / len(got) if got else float("nan"))


def two_lines(shown):
    half = len(shown) // 2
    return shown[:half - 1], shown[half:-1]


def book(scrolls, n, size, conf):
    """Exploratory rule B_n: pool everyone's clean pairs, best confidence first, never reuse a line."""
    used, out = set(), []
    for t in sorted({t for sc in scrolls for _, ps in sc[:n] for t, ok in ps if ok}, key=lambda t: (-conf[t][0], t)):
        if not used & set(two_lines(t)):
            out.append(t)
            used |= set(two_lines(t))
            if len(out) == size:
                break
    return out + [None] * (size - len(out))


def good_scrolls(picks, rate):
    """1 where a scroll gets a couplet rated 2 with no line used on an earlier scroll"""
    used, out = set(), []
    for t in picks:
        out.append(int(t is not None and not used & set(two_lines(t)) and rate[t] == 2))
        used |= set(two_lines(t)) if t is not None else set()
    return out


# ---------- the blind sheets ----------
def sheet(texts, name):
    texts = sorted(set(texts))
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(SHUFFLE_SEED)).tolist()
    items = [texts[i] for i in order]
    with open(os.path.join(RUN, name), "w", encoding="utf8") as f:
        for i, t in enumerate(items, 1):
            f.write(f"{i} {t}\n" + ("\n" if i % 10 == 0 else ""))
    return items


def ratings(items, name):
    path = os.path.join(RUN, name)
    if not os.path.exists(path):
        return None
    got = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                i, r, head = line.split()
                i, r = int(i), int(r)
                if i in got or not 1 <= i <= len(items) or r not in (0, 1, 2) or items[i - 1][:2] != head:
                    abort(f"{name}: bad entry '{line.strip()}'")
                got[i] = r
    if len(got) != len(items):
        abort(f"{name}: {len(got)} ratings for {len(items)} items")
    print(f"{name}: {len(got)} ratings, sha256 {sha(path)}")
    return {items[i - 1]: r for i, r in got.items()}


def tally(texts, rate):
    r = [rate[t] for t in texts if t is not None]
    return r.count(2), r.count(1), r.count(0), len(r)


def share_text(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n if n else float('nan'):.3f} ({k} of {n}) [{lo:.3f}, {hi:.3f}]"


# ---------- main ----------
def main():
    t0 = time.time()
    weights = os.path.join(WDIR, "model.safetensors")
    hash_before = sha(weights)
    m = load(threads=1)

    hdr("D11 — temperature sweep and best-of-N for scroll couplets: setup")
    print(f"sweep: temperatures {', '.join(map(str, TEMPS))}; seeds {SEEDS[0]}..{SEEDS[-1]} at each, prompt '~', "
          f"{CHARS} characters, {len(TEMPS) * len(SEEDS)} poems")
    print(f"pools: {SCROLLS} scrolls x {PER_SCROLL} poems x {len(TEMPS)} temperatures = "
          f"{SCROLLS * PER_SCROLL * len(TEMPS)} poems; torch threads: {torch.get_num_threads()}")
    print(f"weights sha256: {hash_before}")
    selftest()

    # ---------- sweep and gates ----------
    def run_sweep():
        rows, start = {}, time.time()
        for T in TEMPS:
            rows[str(T)] = [stock_poem(m, s, T) for s in SEEDS]
        return {"rows": rows, "seconds": time.time() - start}

    sweep, reused = cached("sweep.json.gz", run_sweep)
    raw = {T: sweep["rows"][str(T)] for T in TEMPS}
    print(f"sweep poems reused from an earlier stop of this script: {reused}")

    hdr("GATES")
    same = sum(raw[T][s - 1][0] == poem(m, s, n=CHARS, temperature=T) for T in TEMPS for s in (1, 2, 3))
    print(f"determinism: seeds 1-3 at every temperature equal common.poem(): {same} of {3 * len(TEMPS)}")
    if same != 3 * len(TEMPS):
        abort("instrumented generation diverges from stock")

    def stats(rows):
        return {"distinct": [distinct(r[0]) for r in rows], "愛你": [r[0].count("愛你") for r in rows],
                "~": [r[0][1:].count("~") for r in rows], "own": [r[1] for r in rows],
                "drawn": [r[2] for r in rows], "copy": [r[-1] for r in rows]}

    S = {T: stats(raw[T]) for T in TEMPS}

    def anchor(label, got, want):
        ok = got == want
        print(f"  {label}: {got} (earlier run: {want}) {'OK' if ok else 'FAIL'}")
        if not ok:
            abort("an earlier run is not reproduced")

    print("anchors:")
    a, b = S[0.85], S[1.0]
    for label, lo, hi, want in (("D06 seeds 1..20 at 0.85: distinct, entropy, ~, 愛你", 0, 20, "0.693 4.295 3.700 0.950"),
                                ("D06 seeds 21..200 at 0.85: distinct, entropy, ~, 愛你", 20, 200, "0.668 4.192 3.778 1.483")):
        anchor(label, " ".join(f"{mean(a[k][lo:hi]):.3f}" for k in ("distinct", "own", "~", "愛你")), want)
    anchor("D06 seeds 21..200 at 1.0: distinct", f"{mean(b['distinct'][20:]):.3f}", "0.818")
    anchor("D01 seeds 1..24 at 0.85: copy budget, ~ in total", f"{mean(a['copy'][:24]):.3f} {sum(a['~'][:24])}", "0.261 93")

    t = time.time()
    ok, gap = 0, 0.0
    for T in TEMPS:
        for r, f in zip(raw[T], in_batches(m, SEEDS, T)):
            ok += r[0] == f[0]
            gap = max(gap, abs(r[1] - f[1]), abs(r[3] - f[2]))
    fast_s = (time.time() - t) / (len(TEMPS) * len(SEEDS))
    print(f"fast generator: {ok} of {len(TEMPS) * len(SEEDS)} sweep poems identical to the stock path; "
          f"largest entropy or copy-budget gap {gap:.1e} (limit 1e-9)")
    if ok != len(TEMPS) * len(SEEDS) or gap > 1e-9:
        abort("fast generator is not faithful")
    cut = in_batches(m, SEEDS, 0.85, pointer=False)
    c = {"distinct": [distinct(r[0]) for r in cut], "own": [r[1] for r in cut],
         "~": [r[0][1:].count("~") for r in cut], "愛你": [r[0].count("愛你") for r in cut]}
    for label, lo, hi, want in (("D06 pointer off, seeds 1..20", 0, 20, "0.832 4.647 3.750 1.000"),
                                ("D06 pointer off, seeds 21..200", 20, 200, "0.810 4.556 4.239 1.911")):
        anchor(label, " ".join(f"{mean(c[k][lo:hi]):.3f}" for k in ("distinct", "own", "~", "愛你")), want)
    print(f"seconds per 80-character poem on 1 thread: stock {sweep['seconds'] / (len(TEMPS) * len(SEEDS)):.3f}, "
          f"key/value cache in batches of 100 {fast_s:.4f}")

    # ---------- the sweep ----------
    hdr(f"SWEEP — means per poem over seeds {SEEDS[0]}..{SEEDS[-1]}")
    print("  temp   distinct   愛你    ~      her entropy   sampled entropy   copy budget")
    for T in TEMPS:
        s = S[T]
        print(f"  {T:<5g}  {mean(s['distinct']):.3f}      {mean(s['愛你']):.3f}   {mean(s['~']):.3f}  {mean(s['own']):.3f}"
              f"         {mean(s['drawn']):.3f}             {mean(s['copy']):.3f}")
    print("\nstep by step, paired by seed: change and 95% interval")
    rises = []
    for lo, hi in zip(TEMPS, TEMPS[1:]):
        cells = []
        for k in ("distinct", "愛你", "~", "own", "copy"):
            mu, l, h = paired([y - x for x, y in zip(S[lo][k], S[hi][k])])
            cells.append(f"{k} {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
            if k == "distinct":
                rises.append(mu > 0)
        print(f"  {lo:g} -> {hi:g}:  " + "   ".join(cells))
    mu, l, h = paired([y - x for x, y in zip(S[0.1]["distinct"], S[1.3]["distinct"])])
    flat = l <= 0 <= h
    print(f"distinct 1.3 minus 0.1: {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
    print(f"distinct rises on {sum(rises)} of 7 steps")

    words = Words(m)
    hdr("STANZA STRUCTURE AND WORDS — S1, S4")
    print(f"word list: {words.size} words of 2+ characters that her alphabet can spell")
    print("  temp   poems without ~   lines per closed stanza   line length   repeated lines   word cover   shuffled   gain")
    cover = {}
    for T in TEMPS:
        rng, none, per, lens, rep, cov, shuf = random.Random(0), 0, [], [], [], {}, []
        for s, (text, *_) in zip(SEEDS, raw[T]):
            ls = lines_of(text)
            none += "~" not in text[1:]
            closed = text[1:].count("~")
            count = Counter(st for _, _, st in ls)
            per += [count[st] for st in range(1, closed + 1) if count[st]]
            only = [x for x, _, _ in ls]
            lens += map(len, only)
            if only:
                rep.append(1 - len(set(only)) / len(only))
                cov[s] = words.cover(only)
                shuf.append(words.cover("".join(rng.sample(x, len(x))) for x in only))
        cover[T] = cov
        print(f"  {T:<5g}  {none:3d} of {len(SEEDS)}        {mean(per):.2f}                      {mean(lens):.2f}          "
              f"{mean(rep):.3f}            {mean(cov.values()):.3f}        {mean(shuf):.3f}      "
              f"{mean(cov.values()) - mean(shuf):+.3f}")
    d = [cover[1.3][s] - cover[0.7][s] for s in SEEDS if s in cover[1.3] and s in cover[0.7]]
    mu, l, h = paired(d)
    print(f"word cover 1.3 minus 0.7, paired by seed ({len(d)} poems with a closed line at both): "
          f"{mu:+.3f} [{l:+.3f}, {h:+.3f}]")

    # ---------- pools ----------
    def run_pools():
        seeds = [x for s in range(1, SCROLLS + 1) for x in scroll_seeds(s)]
        return {str(T): [r[0] for r in in_batches(m, seeds, T)] for T in TEMPS}

    pools, reused = cached("pools.json.gz", run_pools)
    if reused:
        spots = random.Random(20261224).sample(range(SCROLLS * PER_SCROLL), 100)
        again = [s for T in TEMPS for s, r in zip(spots, in_batches(m, [100_000 + s for s in spots], T))
                 if r[0] == pools[str(T)][s]]
        print(f"\npool poems reused from an earlier stop; rewritten and compared: "
              f"{len(again)} of {100 * len(TEMPS)} identical")
        if len(again) != 100 * len(TEMPS):
            abort("saved pools do not match the generator")

    def as_scrolls(texts):
        return [[(x, pairs_of(x)) for x in texts[i:i + PER_SCROLL]] for i in range(0, len(texts), PER_SCROLL)]

    pool = {T: as_scrolls(pools[str(T)]) for T in TEMPS}
    conf = confidence(m, [t for T in TEMPS for sc in pool[T] for _, ps in sc for t, ok in ps if ok])
    hdr(f"SUPPLY — S2: rule C over {SCROLLS} scrolls per temperature")
    print("  temp   pairs/poem   clean/poem   N    found   new     mean confidence   picks with 愛你   new lines")
    grid = {}
    for T in TEMPS:
        every = [p for sc in pool[T] for _, ps in sc for p in ps]
        n_poems = SCROLLS * PER_SCROLL
        for N in NS:
            picks = [choose(sc, f"C_{N}", conf) for sc in pool[T]]
            grid[T, N] = picks
            got = [t for t in picks if t]
            found, new = supply(picks)
            seen, fresh_lines = set(), 0
            for t in got:
                for line in two_lines(t):
                    fresh_lines += line not in seen
                    seen.add(line)
            lead = (f"  {T:<5g}  {len(every) / n_poems:.3f}        {sum(ok for _, ok in every) / n_poems:.3f}       "
                    if N == 1 else " " * 34)
            print(f"{lead} {N:<4d} {found:.3f}   {new:.3f}   {mean(conf[t][0] for t in got):.3f}             "
                  f"{mean('愛你' in t for t in got):.3f}             {fresh_lines / max(1, 2 * len(got)):.3f}")

    hdr(f"EXPLORATORY — the book rule B over the same pools, {SCROLLS} slots (added after sheet 1)")
    print("  temp   " + "".join(f"N = {N}: filled, mean confidence, with 愛你      " for N in (4, 8, 16)))
    for T in TEMPS:
        cells = []
        for N in (4, 8, 16):
            got = [t for t in book(pool[T], N, SCROLLS, conf) if t]
            cells.append(f"{len(got) / SCROLLS:.3f}   {mean(conf[t][0] for t in got):.3f}   {mean('愛你' in t for t in got):.3f}")
        print(f"  {T:<5g}  " + "                       ".join(cells))

    # ---------- blind read 1 ----------
    hdr("BLIND READ 1 — which temperature? C_8 picks")
    shown1 = {T: [t for t in first_uses(grid[T, 8]) if t][:SHEET_N] for T in TEMPS}
    items1 = sheet([t for T in TEMPS for t in shown1[T]], "sheet1.txt")
    print("couplets on sheet 1 per temperature: " + ", ".join(f"{T:g}: {len(shown1[T])}" for T in TEMPS)
          + f"; {len(items1)} different texts")
    rate1 = ratings(items1, "ratings1.txt")
    if rate1 is None:
        print("STOP: ratings1.txt is missing. Read sheet1.txt first.")
        return
    print("  temp   ready (rated 2)                      almost   broken   found   new     usable at N = 8")
    usable = {}
    for T in TEMPS:
        two, one, zero, n = tally(shown1[T], rate1)
        found, new = supply(grid[T, 8])
        usable[T] = found * new * two / n if n else 0.0
        print(f"  {T:<5g}  {share_text(two, n):35s}  {one / max(n, 1):.3f}    {zero / max(n, 1):.3f}    {found:.3f}   {new:.3f}   "
              f"{usable[T]:.3f}{'   (too few to choose)' if n < 15 else ''}")
    best = max((T for T in TEMPS if len(shown1[T]) >= 15), key=lambda T: (usable[T], -T))
    ready1 = {T: [int(rate1[t] == 2) for t in shown1[T]] for T in TEMPS}
    print(f"T* = {best:g}")
    print("ready share at T* minus the others, 95% bootstrap interval:")
    tied = []
    for T in TEMPS:
        if T != best and ready1[T]:
            mu, l, h = boot_independent(ready1[best], ready1[T])
            tied += [T] if l <= 0 <= h else []
            print(f"  {best:g} minus {T:g}: {mu:+.3f} [{l:+.3f}, {h:+.3f}]{'   not separable' if l <= 0 <= h else ''}")
    drop, l, h = boot_independent(ready1[0.7], ready1[1.3])
    falls = l > 0
    print(f"ready 0.7 minus 1.3: {drop:+.3f} [{l:+.3f}, {h:+.3f}]")
    differ = any(ready1[x] and ready1[y] and not (lambda r: r[1] <= 0 <= r[2])(boot_independent(ready1[x], ready1[y]))
                 for i, x in enumerate(TEMPS) for y in TEMPS[i + 1:])

    # ---------- blind read 2 ----------
    hdr(f"BLIND READ 2 — how much does choosing buy? Scrolls {FRESH[0]}..{FRESH[-1]} at temperature {best:g}")
    seeds = [x for s in FRESH for x in scroll_seeds(s)]
    fresh = as_scrolls([r[0] for r in in_batches(m, seeds, best)])
    fresh_off = as_scrolls([r[0] for r in in_batches(m, seeds, best, pointer=False)])
    conf |= confidence(m, [t for sc in fresh + fresh_off for _, ps in sc for t, ok in ps if ok])
    arm = {A: first_uses([choose(sc, "C_8" if A == "NP_8" else A, conf) for sc in (fresh_off if A == "NP_8" else fresh)])
           for A in ARMS}
    books = {}
    for T in BOOK_TEMPS:
        sc60 = fresh if T == best else as_scrolls([r[0] for r in in_batches(m, seeds, T)])
        conf |= confidence(m, [t for sc in sc60 for _, ps in sc for t, ok in ps if ok])
        for N in (4, 8, 16):
            books[T, N] = book(sc60, N, len(FRESH), conf)
    plants = [items1[i] for i in torch.randperm(len(items1), generator=torch.Generator().manual_seed(1)).tolist()[:PLANTS]]
    items2 = sheet([t for picks in [*arm.values(), *books.values()] for t in picks if t] + plants, "sheet2.txt")
    print(f"{len(FRESH)} scrolls, {len(items2)} different texts including {len(plants)} planted from sheet 1")
    rate2 = ratings(items2, "ratings2.txt")
    if rate2 is None:
        print("STOP: ratings2.txt is missing. Read sheet2.txt first.")
        return
    for A in ("U", "F", "P_8"):
        grid[best, A] = [choose(sc, A, conf) for sc in pool[best]]
    off_pool = as_scrolls([r[0] for r in in_batches(m, [x for s in range(1, SCROLLS + 1) for x in scroll_seeds(s)],
                                                    best, pointer=False)])
    conf |= confidence(m, [t for sc in off_pool for _, ps in sc for t, ok in ps if ok])
    grid[best, "NP_8"] = [choose(sc, "C_8", conf) for sc in off_pool]
    print("  arm    ready (rated 2)                      almost   broken   found   new     usable")
    use2, ready2 = {}, {}
    for A in ARMS:
        two, one, zero, n = tally(arm[A], rate2)
        found, new = supply(grid[best, int(A[2:]) if A[0] == "C" else A])
        use2[A] = found * new * two / n
        ready2[A] = [None if t is None else int(rate2[t] == 2) for t in arm[A]]
        print(f"  {A:5s}  {share_text(two, n):35s}  {one / n:.3f}    {zero / n:.3f}    {found:.3f}   {new:.3f}   {use2[A]:.3f}")
    print("differences in ready share, paired by scroll, 95% bootstrap interval:")
    for A, B in (("C_8", "U"), ("F", "U"), ("C_8", "F"), ("C_4", "U"), ("C_8", "C_4"), ("C_16", "C_8"), ("C_16", "C_4"),
                 ("C_16", "U"), ("P_8", "U"), ("C_8", "P_8"), ("NP_8", "C_8")):
        mu, l, h = boot_paired(ready2[A], ready2[B])
        print(f"  {A} minus {B}: {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
        if (A, B) == ("C_8", "U"):
            pays = mu >= 0.15 and l > 0

    # ---------- recipe ----------
    hdr("RECIPE — by the rules in PREREG.md")
    top = max(use2[f"C_{N}"] for N in (4, 8, 16))
    n_star = next(N for N in (4, 8, 16) if use2[f"C_{N}"] >= 0.95 * top)
    print("S3, marginal gain per N at T*:")
    prev = None
    for N in NS:
        got = [t for t in grid[best, N] if t]
        row = [supply(grid[best, N])[0], mean(conf[t][0] for t in got)]
        if N > 1:
            row += [use2[f"C_{N}"] / (supply(grid[best, N])[0] * supply(grid[best, N])[1]), use2[f"C_{N}"]]
        names = ["found", "confidence", "ready", "usable"]
        gain = "" if prev is None else "   gain: " + ", ".join(
            f"{names[i]} {row[i] - prev[i]:+.3f}" for i in range(len(prev)))
        print(f"  N = {N:<3d} " + ", ".join(f"{names[i]} {v:.3f}" for i, v in enumerate(row)) + gain)
        prev = row
    rival = max(("U", "F", "P_8"), key=lambda A: use2[A])
    crit = f"C_{n_star}" if use2[f"C_{n_star}"] >= use2[rival] else rival
    print(f"N* = {n_star}; best rival {rival} with usable {use2[rival]:.3f} against {use2[f'C_{n_star}']:.3f}")
    print(f"PREREGISTERED RECIPE: temperature {best:g}, arm {crit}")

    hdr("EXPLORATORY — the book rule against the preregistered arms, 60 scrolls each, same poems")
    print("good scroll = a couplet rated 2 with no line used on an earlier scroll")
    print("  arm           filled      ready (rated 2)                      almost   broken   good scrolls")
    table = {A: arm[A] for A in ARMS} | {f"B_{N} at {T:g}": books[T, N] for T in BOOK_TEMPS for N in (4, 8, 16)}
    good = {A: good_scrolls(p, rate2) for A, p in table.items()}
    for A, p in table.items():
        two, one, zero, n = tally(p, rate2)
        print(f"  {A:12s}  {n:2d} of {len(p)}    {share_text(two, n):35s}  {one / n:.3f}    {zero / n:.3f}    {sum(good[A])} of {len(p)}")
    top_T = max(BOOK_TEMPS, key=lambda T: (sum(good[f"B_16 at {T:g}"]), -T))
    top_B = f"B_16 at {top_T:g}"
    print("differences in the share of good scrolls, 95% bootstrap interval:")
    for A, B in [(f"B_16 at {T:g}", crit) for T in BOOK_TEMPS] + [(top_B, "U"), (top_B, "F"), (top_B, "P_8")] \
            + [(top_B, f"B_16 at {T:g}") for T in BOOK_TEMPS if T != top_T] \
            + [(f"B_8 at {top_T:g}", f"B_4 at {top_T:g}"), (top_B, f"B_8 at {top_T:g}"), (top_B, f"B_4 at {top_T:g}")]:
        mu, l, h = boot_independent(good[A], good[B])
        print(f"  {A} minus {B}: {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
    print(f"marginal gain per N for the book rule at {top_T:g}:")
    prev = None
    for N in (4, 8, 16):
        p = books[top_T, N]
        two, _, _, n = tally(p, rate2)
        row = [n / len(p), mean(conf[t][0] for t in p if t), two / n, sum(good[f"B_{N} at {top_T:g}"]) / len(p)]
        names = ["filled", "confidence", "ready", "good scrolls"]
        gain = "" if prev is None else "   gain: " + ", ".join(f"{k} {a - b:+.3f}" for k, a, b in zip(names, row, prev))
        print(f"  N = {N:<3d} " + ", ".join(f"{k} {v:.3f}" for k, v in zip(names, row)) + gain)
        prev = row
    wins = sum(good[top_B]) > sum(good[crit])
    print(f"amended rule: best book arm {top_B} gives {sum(good[top_B])} good scrolls, the preregistered recipe "
          f"{crit} at {best:g} gives {sum(good[crit])} -> points to {'the book rule at ' + format(top_T, 'g') if wins else 'the preregistered recipe'}")

    hdr("VERDICT")
    a_ok, b_ok, c_ok = all(rises) and falls, best in (0.7, 0.85), pays
    print(f"(a) distinct rises on all 7 steps: {all(rises)}; ready falls from 0.7 to 1.3: {falls} -> {a_ok}")
    print(f"(b) T* is 0.7 or 0.85: {best:g} -> {b_ok}")
    print(f"(c) C_8 beats U by at least 0.15 with an interval above 0 -> {c_ok}")
    hold = a_ok + b_ok + c_ok
    verdict = ("NO STRUCTURE" if flat and not differ else
               {3: "SUPPORTED", 0: "REFUTED"}.get(hold, "PARTIALLY SUPPORTED"))
    print(f"PREREGISTERED VERDICT: {verdict} ({hold} of 3 predictions hold)")

    # ---------- blind read 3 ----------
    hdr(f"BLIND READ 3 — does the book rule hold up? Fresh scrolls {FRESH3[0]}..{FRESH3[-1]}, 60 slots per arm")

    def write(scrolls, T):
        return as_scrolls([r[0] for r in in_batches(m, [x for s in scrolls for x in scroll_seeds(s)], T)])

    more = {T: write(FRESH3, T) for T in BOOK_TEMPS}
    wide = more[0.85] + write(WIDE3, 0.85)
    conf |= confidence(m, [t for sc in more[0.7] + wide + more[1.0] for _, ps in sc for t, ok in ps if ok])
    arm3 = {f"B_16 at {T:g}": book(more[T], 16, len(FRESH3), conf) for T in BOOK_TEMPS}
    arm3["B_64 at 0.85"] = book(wide, 16, len(FRESH3), conf)
    arm3["C_16 at 1"] = first_uses([choose(sc, "C_16", conf) for sc in more[1.0]])
    arm3["U at 0.85"] = first_uses([choose(sc, "U", conf) for sc in more[0.85]])
    items3 = sheet([t for p in arm3.values() for t in p if t], "sheet3.txt")
    print(f"{len(items3)} different texts; B_64 draws on {len(wide) * PER_SCROLL} poems, the other arms on "
          f"{len(FRESH3) * PER_SCROLL} each")
    rate3 = ratings(items3, "ratings3.txt")
    if rate3 is None:
        print("STOP: ratings3.txt is missing. Read sheet3.txt first.")
        return
    print("  arm           filled      ready (rated 2)                      almost   broken   good scrolls")
    good3 = {A: good_scrolls(p, rate3) for A, p in arm3.items()}
    for A, p in arm3.items():
        two, one, zero, n = tally(p, rate3)
        lo, hi = wilson(sum(good3[A]), len(p))
        print(f"  {A:12s}  {n:2d} of {len(p)}    {share_text(two, n):35s}  {one / n:.3f}    {zero / n:.3f}    "
              f"{sum(good3[A])} of {len(p)} [{lo:.3f}, {hi:.3f}]")
    both = {T: good[f"B_16 at {T:g}"] + good3[f"B_16 at {T:g}"] for T in BOOK_TEMPS}
    pick_T = max(BOOK_TEMPS, key=lambda T: (sum(both[T]), -T))
    print("temperature for the book rule, sheets 2 and 3 together: " + ", ".join(
        f"{T:g}: {sum(both[T])} of {len(both[T])}" for T in BOOK_TEMPS) + f" -> {pick_T:g}")
    for T in BOOK_TEMPS:
        if T != pick_T:
            mu, l, h = boot_independent(both[pick_T], both[T])
            print(f"  {pick_T:g} minus {T:g}: {mu:+.3f} [{l:+.3f}, {h:+.3f}]{'   not separable' if l <= 0 <= h else ''}")
    final = f"B_16 at {pick_T:g}"
    print("differences in the share of good scrolls, sheet 3 alone, 95% bootstrap interval:")
    for A, B in ((final, "C_16 at 1"), (final, "U at 0.85"), ("B_64 at 0.85", "B_16 at 0.85"), ("B_64 at 0.85", "U at 0.85")):
        mu, l, h = boot_independent(good3[A], good3[B])
        print(f"  {A} minus {B}: {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
    for T in BOOK_TEMPS:
        if T != pick_T:
            mu, l, h = boot_independent(good3[final], good3[f"B_16 at {T:g}"])
            print(f"  {final} minus B_16 at {T:g}: {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
    print("did I grow more lenient? ready share of the same arm on sheet 2 and on sheet 3:")
    k2 = n2 = k3 = n3 = 0
    for A in [f"B_16 at {T:g}" for T in BOOK_TEMPS] + ["C_16 at 1"]:
        (a, _, _, b), (c_, _, _, d) = tally(table[A.removesuffix(" at 1") if A[0] == "C" else A], rate2), tally(arm3[A], rate3)
        k2, n2, k3, n3 = k2 + a, n2 + b, k3 + c_, n3 + d
        print(f"  {A:12s}  {a / b:.3f} ({a} of {b})   {c_ / d:.3f} ({c_} of {d})")
    mu, l, h = boot_independent([1] * k3 + [0] * (n3 - k3), [1] * k2 + [0] * (n2 - k2))
    print(f"  all four      {k2 / n2:.3f} ({k2} of {n2})   {k3 / n3:.3f} ({k3} of {n3})   change {mu:+.3f} [{l:+.3f}, {h:+.3f}]")
    print(f"inside {final}: ready in the more confident half of the book and in the less confident half")
    for name, p, r in (("sheet 2", table[final], rate2), ("sheet 3", arm3[final], rate3)):
        p = [t for t in p if t]
        a, b = p[:len(p) // 2], p[len(p) // 2:]
        print(f"  {name}: {tally(a, r)[0]} of {len(a)}, {tally(b, r)[0]} of {len(b)}")
    for name, p in (("sheet 2", table[final]), ("sheet 3", arm3[final]), ("U at 0.85, sheet 3", arm3["U at 0.85"])):
        p = [t for t in p if t]
        print(f"her habits, {name}: " + ", ".join(
            f"{w} in {sum(w in t for t in p)} of {len(p)}" for w in ("我也", "愛你", "聽見", "名字", "時候")))
    holds = sum(good3[final]) > max(sum(good3["C_16 at 1"]), sum(good3["U at 0.85"]))
    print(f"the book rule beats both C_16 at 1 and U at 0.85 on fresh scrolls: {holds}")
    print(f"FINAL RECOMMENDATION: {final if holds else crit + ' at ' + format(best, 'g')}")
    if holds:
        print(f"as a recipe: temperature {pick_T:g}, prompt '~', 80 characters, 16 poems per scroll, all pooled; keep "
              "neighbouring lines of one stanza with the same length (4 to 7 characters) and no repeated character; "
              "most confident first; never reuse a line")

    # ---------- secondary ----------
    hdr("SECONDARY — S5: which automatic score tracks the reading?")
    rated = dict(rate3) | rate2 | rate1
    conf |= confidence(m, [t for t in rated if t not in conf])
    texts = sorted(rated)
    score = {"confidence": [conf[t][0] for t in texts], "weakest character": [conf[t][1] for t in texts],
             "word cover": [words.cover(two_lines(t)) for t in texts]}
    print(f"{len(texts)} different couplets rated: " + ", ".join(
        f"{sum(rated[t] == r for t in texts)} rated {r}" for r in (2, 1, 0)))
    for k, v in score.items():
        print(f"  {k}: rank correlation with the rating {spearman(v, [rated[t] for t in texts]):+.3f}")
        order = sorted(range(len(texts)), key=v.__getitem__)
        third = len(order) // 3
        parts = [order[:third], order[third:-third], order[-third:]]
        print("    ready share by third, low to high: "
              + ", ".join(f"{mean(rated[texts[i]] == 2 for i in p):.3f}" for p in parts))

    hdr("SECONDARY — S7: do I agree with myself?")
    twice = [t for t in items2 if t in rate1]
    print(f"{len(twice)} couplets read on both sheets: same rating {sum(rate1[t] == rate2[t] for t in twice)}, "
          f"same ready/not ready call {sum((rate1[t] == 2) == (rate2[t] == 2) for t in twice)}")

    hdr("SECONDARY — S8: cost")
    per = sweep["seconds"] / (len(TEMPS) * len(SEEDS))
    print(f"seconds per scroll, stock path, 1 thread: " + ", ".join(f"N = {N}: {N * per:.2f}" for N in (4, 8, 16, 64)))
    print("minutes for a book of 100 couplets, stock path, 1 thread: " + ", ".join(
        f"N = {N}: {100 * N} poems, {100 * N * per / 60:.1f}" for N in (16, 64)))

    hdr(f"PICKS — every couplet the preregistered recipe ({crit} at {best:g}) returned on scrolls "
        f"{FRESH[0]}..{FRESH[-1]}, in order")
    for s, t in zip(FRESH, arm[crit]):
        if t:
            where = next(j for j, (_, ps) in enumerate(fresh[s - FRESH[0]]) if t in [x for x, _ in ps])
            print(f"  scroll {s}  rated {rate2[t]}  confidence {conf[t][0]:.3f}  seed {scroll_seeds(s)[where]}  {t}")
        else:
            print(f"  scroll {s}  nothing new")

    hdr(f"THE BOOK — every couplet of {top_B}, best confidence first")
    for i, t in enumerate(books[top_T, 16], 1):
        if t:
            print(f"  {i:2d}  rated {rate2[t]}  confidence {conf[t][0]:.3f}  {t}")

    hdr(f"THE FRESH BOOK — every couplet of {final} on sheet 3, best confidence first")
    for i, t in enumerate(arm3[final], 1):
        if t:
            print(f"  {i:2d}  rated {rate3[t]}  confidence {conf[t][0]:.3f}  {t}")

    print("entries 1, 21 and 41, the brief's examples: " + "   ".join(
        f"{arm3[final][i]} (rated {rate3[arm3[final][i]]})" for i in (0, 20, 40)))

    hdr("ONE POEM PER TEMPERATURE — seed 1")
    for T in TEMPS:
        print(f"  {T:<5g} {raw[T][0][0]}".replace("\n", "⏎"))

    print(f"\nweights file unchanged on disk: {sha(weights) == hash_before}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the lane's run command
        sys.exit(1)
