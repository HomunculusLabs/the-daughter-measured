"""D23 — steering openings (run 20261224-wave3-D23). Rules and definitions: PREREG.md.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>&1 | tee output.txt

Until ratings.txt exists the script prints gates and the size of the reading sheet, writes sheet.txt and stops:
no result, not even an automatic one, is shown before the blind read is in. The key to the sheet is never
written down; it is recomputed from the seeds. Line parser, confidence, word check and sheet format are D11's
(runs/20261224-wave2-D11/analyze.py); a gate below rebuilds D11's tested book to show they still agree.
report() is the preregistered analysis (analyze-stage2.py is the version that was frozen before the read).
explore() was planned after the verdict, see Deviations in PREREG.md; it stops once more, for sheet2.txt.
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
import time
import traceback

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D11 = os.path.join(LANE, "runs", "20261224-wave2-D11")
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

import openings as O  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

TEMP, CHARS = 0.85, 80
PER_OPENING, SLOTS, PER_THEME = 32, 40, 640     # 20 openings x 32 poems = 640 = 40 scrolls x 16 poems
SEED0, SEED_EXTRA, SEED_PROBE = 230_000, 240_000, 250_000
N_EXTRA, N_PROBE, N_OFF = 3840, 240, 8
STEP, STEPS = 16, 5                             # distance steps after the opening
SHUFFLE_SEED, PLANTS = 20261224, 60
WEIGHTS_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
DELIMS = "~。，？！ \n"
WORDLIST = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"

THEMES = list(O.THEMES)
LISTS = {t: set(v[0]) for t, v in O.THEMES.items()}
OWNER = {c: t for t, cs in LISTS.items() for c in cs}
LETTER = {v[3]: t for t, v in O.THEMES.items()}
OPEN = [(t, form, o) for t in THEMES for form in O.FORMS for o in O.OPENINGS[t][form]]  # number i of theme k: 20k + i
ARMS = ["B", "S", "SF", "BF"]
ARM_NAME = {"B": "B, bare", "S": "S, steered", "SF": "SF, steered + filter", "BF": "BF, bare + filter"}


# ---------- small tools ----------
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


def read(path):
    with open(path, encoding="utf8") as f:
        return f.read()


def pct(x, sign=False):
    return f"{100 * x:+.2f}%" if sign else f"{100 * x:.2f}%"


# ---------- statistics ----------
REPS = 10_000


def gen0():
    return torch.Generator().manual_seed(0)


def f64(v):
    return torch.tensor(v, dtype=torch.float64)


def interval(d):
    d = d[~d.isnan()].sort().values
    return float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])


def boot_mean(groups):
    """groups: per theme a list of per-opening values. Openings resampled inside a theme, themes weigh the same."""
    g, tot, point = gen0(), torch.zeros(REPS, dtype=torch.float64), 0.0
    for v in groups:
        v = f64(v)
        tot += v[torch.randint(len(v), (REPS, len(v)), generator=g)].mean(1)
        point += float(v.mean())
    return (point / len(groups),) + interval(tot / len(groups))


def boot_ratio(top, bottom):
    """mean(top) / mean(bottom), both given per theme and per opening, the same openings resampled for both"""
    g = gen0()
    a, b = torch.zeros(REPS, dtype=torch.float64), torch.zeros(REPS, dtype=torch.float64)
    for x, y in zip(top, bottom):
        x, y = f64(x), f64(y)
        idx = torch.randint(len(x), (REPS, len(x)), generator=g)
        a, b = a + x[idx].mean(1), b + y[idx].mean(1)
    point = sum(mean(x) for x in top) / sum(mean(y) for y in bottom)
    return (point,) + interval(a / b)


def boot_two(a, b):
    """mean(a) - mean(b), two separate samples"""
    g, a, b = gen0(), f64(a), f64(b)
    d = a[torch.randint(len(a), (REPS, len(a)), generator=g)].mean(1) \
        - b[torch.randint(len(b), (REPS, len(b)), generator=g)].mean(1)
    return (float(a.mean() - b.mean()),) + interval(d)


def boot_slots(A, B):
    """share of ones in A minus share in B. A, B: theme -> slot values (1, 0, None = empty and not counted)"""
    g, share, point = gen0(), [], []
    for arm in (A, B):
        s, n = torch.zeros(REPS, dtype=torch.float64), torch.zeros(REPS, dtype=torch.float64)
        for v in arm.values():
            idx = torch.randint(len(v), (REPS, len(v)), generator=g)
            s += f64([x or 0 for x in v])[idx].sum(1)
            n += f64([x is not None for x in v])[idx].sum(1)
        share.append(s / n)
        flat = [x for v in arm.values() for x in v if x is not None]
        point.append(mean(flat))
    return (point[0] - point[1],) + interval(share[0] - share[1])


def wilson(k, n):
    if not n:
        return float("nan"), float("nan")
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ci(r, f="{:+.3f}"):
    return f"{f.format(r[0])} [{f.format(r[1])}, {f.format(r[2])}]"


def ci_pct(r):
    return f"{100 * r[0]:+.2f} [{100 * r[1]:+.2f}, {100 * r[2]:+.2f}]"


# ---------- writing poems ----------
def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def batch(m, jobs, pointer):
    """D11's key/value-cache generator, extended to prompts of any (one) length. jobs: (prompt, seed)."""
    W, width, half = m.W, m.c["width"], m.c["width"] // 2
    B, root = len(jobs), math.sqrt(width)
    given = torch.tensor([m.encode(p) for p, _ in jobs])
    P = given.shape[1]
    T = P + CHARS - 1
    if T > m.c["period"]:
        abort("poem longer than her window")
    gens = [torch.Generator().manual_seed(s) for _, s in jobs]
    ids = torch.zeros(B, P + CHARS, dtype=torch.long)
    ids[:, :P] = given
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, T, width, dtype=torch.float64) for n in heads + ["pointer"]}
    V = {n: torch.zeros(B, T, width, dtype=torch.float64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=torch.float64) for n in K}
    own, copied = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)

    def scores(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = x @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(T):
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
        point = scores(x, "pointer", m.c["heads"], t) if pointer else None
        if t < P - 1:                                       # still reading the opening
            continue
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, point], -1).softmax(-1)
            p, c = both[:, :m.c["vocab"]].clone(), both[:, m.c["vocab"]:]
            p.scatter_add_(1, ids[:, :t + 1], c)
            copied += c.sum(-1)
        else:
            p = logits.softmax(-1)
        own += torch.special.entr(p).sum(-1) / math.log(2)
        lp = p.log()
        lp[:, 1] = -torch.inf
        q = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return [(m.decode(r), float(e) / CHARS, float(c) / CHARS) for r, e, c in zip(ids.tolist(), own, copied)]


def write_poems(m, jobs, pointer=True, size=128):
    """(text, her entropy, copy budget) per job, in the order given"""
    out, by_len = [None] * len(jobs), {}
    for i, (p, _) in enumerate(jobs):
        by_len.setdefault(len(p), []).append(i)
    for idx in by_len.values():
        for a in range(0, len(idx), size):
            part = idx[a:a + size]
            for i, r in zip(part, batch(m, [jobs[i] for i in part], pointer)):
                out[i] = r
    return out


# ---------- reading poems ----------
def lines_of(text):
    """(line, first mark after it, stanza number, index of its first character) for every closed line"""
    out, cur, stanza, at = [], "", 0, 0
    for i, ch in enumerate(text):
        if ch in DELIMS:
            if cur:
                out.append((cur, ch, stanza, at))
                cur = ""
            stanza += ch == "~"
        else:
            at = at if cur else i
            cur += ch
    return out


def own_lines(text, start):
    """the lines she began herself; a line that overlaps the opening is not among them"""
    return [x for x in lines_of(text) if x[3] >= start]


def pairs_of(text, start=1):
    """(shown text, is it clean) for every couplet-shaped pair of her own lines, in reading order"""
    ls, out = own_lines(text, start), []
    for (a, ma, sa, _), (b, mb, sb, _) in zip(ls, ls[1:]):
        if sa == sb and len(a) == len(b) and 4 <= len(a) <= 7:
            shown = a + (ma if ma in "。，？！" else "。") + b + (mb if mb in "。？！" else "。")
            out.append((shown, len(set(a + b)) == len(a + b)))
    return out


def clean(text, start=1):
    return [t for t, ok in pairs_of(text, start) if ok]


def two_lines(shown):
    half = len(shown) // 2
    return shown[:half - 1], shown[half:-1]


def own_start(text, start):
    """where the first line she began herself starts: at once after a closed opening, else after the first mark"""
    if text[start - 1] in DELIMS:
        return start
    return next((i + 1 for i in range(start, len(text)) if text[i] in DELIMS), len(text))


def is_theme(text, i):
    return text[i] in OWNER and text[max(0, i - 1):i + 1] not in O.NOT_THEME and text[i:i + 2] not in O.NOT_THEME


def themes_in(shown):
    return {OWNER[c] for i, c in enumerate(shown) if is_theme(shown, i)}


def selftest():
    a = "~今夜的月亮。風來了嗎？一年風過，愛你。~來了嗎？冬日夜青，梨花香了。好"
    checks = [
        (pairs_of(a, 5), [("風來了嗎？一年風過。", False), ("冬日夜青，梨花香了。", True)]),
        (pairs_of("~明月。風來了嗎？一年都過。", 4), [("風來了嗎？一年都過。", True)]),
        (pairs_of("~風來了嗎？一年都過。"), [("風來了嗎？一年都過。", True)]),
        ([x[0] for x in own_lines(a, 5)][:2], ["風來了嗎", "一年風過"]),
        (own_start(a, 5), 7), (own_start("~明月。風", 4), 4), (own_start("~月。好", 2), 3),
        (themes_in("歲月如流年。時光月下。"), {"moon"}), (themes_in("歲月如流年。青絲時光。"), set()),
        (themes_in("一杯冷酒。她穿過橋。"), {"lamp and wine", "winter", "water"}),
        (two_lines("風來了嗎？一年都過。"), ("風來了嗎", "一年都過")),
    ]
    for got, want in checks:
        if got != want:
            abort(f"self-test: {got} instead of {want}")
    print(f"parser self-test: {len(checks)} of {len(checks)} OK")


def confidence(m, texts):
    """couplet -> geometric mean probability per character as a poem opening after `~` (D11's score)"""
    out, by_len = {}, {}
    for t in sorted(set(texts)):
        by_len.setdefault(len(t), []).append(t)
    for group in by_len.values():
        for i in range(0, len(group), 500):
            ids = torch.tensor([m.encode("~" + t) for t in group[i:i + 500]])
            lp = m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[:, :, 0]
            for t, a in zip(group[i:i + 500], lp.mean(1).exp().tolist()):
                out[t] = a
    return out


class Words:
    """D11's check: share of characters inside dictionary words of 2+ characters (jieba list, likeliest cut)."""

    def __init__(self, m):
        chars = [c for c in m.vocab if c not in DELIMS + "＊"]
        conv = subprocess.run(["opencc", "-c", "t2s.json"], input="\n".join(chars) + "\n",
                              capture_output=True, text=True, check=True).stdout.split("\n")[:len(chars)]
        self.simple = dict(zip(chars, conv)) | {"妳": "你", "著": "着"}
        known, freq, total = set(self.simple.values()), {}, 0
        for line in read(WORDLIST).splitlines():
            w, n = line.split(" ")[:2]
            total += int(n)
            if set(w) <= known:
                freq[w] = max(int(n), 1)
        self.logp = {w: math.log(n / total) for w, n in freq.items()}
        self.unknown, self.longest = math.log(1 / total), max(map(len, freq))

    def inside(self, line):
        s = "".join(self.simple.get(c, "?") for c in line)
        n, best, cut = len(s), [0.0] * (len(s) + 1), [0] * len(s)
        for i in range(n - 1, -1, -1):
            best[i], cut[i] = max((self.logp.get(s[i:j], self.unknown if j == i + 1 else -1e9) + best[j], j)
                                  for j in range(i + 1, min(n, i + self.longest) + 1))
        i = got = 0
        while i < n:
            got += (cut[i] - i) * (cut[i] - i > 1)
            i = cut[i]
        return got


# ---------- picking couplets ----------
def pick_set(pools, size, conf, banned=()):
    """One set of scrolls. The pools take turns with their next most confident couplet; no line is used twice."""
    queue = {t: sorted(set(p), key=lambda c: (-conf[c], c))[::-1] for t, p in pools.items()}
    used, out = set(banned), {t: [] for t in pools}
    for _ in range(size):
        for t in pools:
            got = None
            while queue[t] and got is None:
                c = queue[t].pop()
                got = c if not used & set(two_lines(c)) else None
            out[t].append(got)
            used |= set(two_lines(got)) if got else set()
    return out


# ---------- the blind sheet ----------
def planted():
    """60 couplets from D11's sheets 1 and 2 whose ratings I cannot have seen (see PREREG)"""
    def items(name):
        return {int(n): t for n, t in re.findall(r"^(\d+) (\S+)$", read(os.path.join(D11, name)), re.M)}

    def rated(name):
        return {int(n): int(r) for n, r in re.findall(r"^(\d+) ([012]) ", read(os.path.join(D11, name)), re.M)}

    shown = read(os.path.join(D11, "output.txt"))
    s1, s2, s3 = items("sheet1.txt"), items("sheet2.txt"), set(items("sheet3.txt").values())
    first = {s1[i] for i in range(1, 61)}
    old = {}
    for sheet, r in ((s1, rated("ratings1.txt")), (s2, rated("ratings2.txt"))):
        if set(sheet) != set(r):
            abort("D11's sheets and ratings do not match")
        old |= {t: r[n] for n, t in sheet.items() if t not in shown and t not in s3 and t not in first}
    texts = sorted(old)
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(23)).tolist()[:PLANTS]
    return {texts[i]: old[texts[i]] for i in order}


def write_sheet(texts, name="sheet.txt"):
    texts = sorted(set(texts))
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(SHUFFLE_SEED)).tolist()
    items = [texts[i] for i in order]
    with open(os.path.join(RUN, name), "w", encoding="utf8") as f:
        for i, t in enumerate(items, 1):
            f.write(f"{i} {t}\n" + ("\n" if i % 10 == 0 else ""))
    return items


def ratings(items, name="ratings.txt", sheet="sheet.txt"):
    path = os.path.join(RUN, name)
    if not os.path.exists(path):
        return None
    got = {}
    for line in read(path).splitlines():
        if line.strip():
            i, r, head, letters = line.split()
            i, r = int(i), int(r)
            if i in got or not 1 <= i <= len(items) or r not in (0, 1, 2) or items[i - 1][:2] != head \
                    or not (letters == "-" or set(letters) <= set(LETTER)):
                abort(f"{name}: bad entry '{line.strip()}'")
            got[i] = (r, {LETTER[x] for x in letters if x != "-"})
    if len(got) != len(items):
        abort(f"{name}: {len(got)} ratings for {len(items)} items")
    print(f"{name}: {len(got)} ratings, sha256 {sha(path)}")
    print(f"{sheet}: sha256 {sha(os.path.join(RUN, sheet))}")
    return {items[i - 1]: r for i, r in got.items()}


# ---------- main ----------
def main():
    t0 = time.time()
    weights = os.path.join(WDIR, "model.safetensors")
    hash_before = sha(weights)
    m = load(threads=1)

    hdr("D23 — steering openings: setup")
    print(f"openings: {O.check(set(m.vocab))} ({len(THEMES)} themes x 20), all in her alphabet, no opening touches a "
          f"second theme; openings.py sha256 {sha(os.path.join(RUN, 'openings.py'))}")
    print(f"poems: {len(OPEN) * PER_OPENING} steered, {len(OPEN) * PER_OPENING} matched bare, {N_EXTRA} extra bare; "
          f"temperature {TEMP}, {CHARS} characters after the opening; torch threads: {torch.get_num_threads()}")
    print(f"weights sha256 before: {hash_before}")
    if hash_before != WEIGHTS_SHA:
        abort("not the weights this lane works on")
    selftest()

    # ---------- gates ----------
    hdr("GATES")
    jobs = [("~" + o, 700 + i) for i, (_, _, o) in enumerate(OPEN)] \
        + [("~" + o, 900 + i) for i, o in enumerate(O.PROBE)] + [("~", 950)]
    same = sum(a[0] == poem(m, s, n=CHARS, temperature=TEMP, prompt=p)
               for a, (p, s) in zip(write_poems(m, jobs), jobs))
    print(f"batched generator equals stock generate(): {same} of {len(jobs)} prompts, one seed each")
    if same != len(jobs):
        abort("batched generator is not faithful")

    def distinct(text):
        return len({text[i:i + 2] for i in range(len(text) - 1)}) / (len(text) - 1)

    first = write_poems(m, [("~", s) for s in range(1, 25)])
    for label, got, want in (
            ("D06 seeds 1..20: distinct, entropy, ~, 愛你",
             " ".join(f"{mean(v):.3f}" for v in ([distinct(r[0]) for r in first[:20]], [r[1] for r in first[:20]],
                                                 [r[0][1:].count("~") for r in first[:20]],
                                                 [r[0].count("愛你") for r in first[:20]])), "0.693 4.295 3.700 0.950"),
            ("D01 seeds 1..24: copy budget, ~ in total",
             f"{mean(r[2] for r in first):.3f} {sum(r[0][1:].count('~') for r in first)}", "0.261 93")):
        print(f"{label}: {got} (earlier run: {want}) {'OK' if got == want else 'FAIL'}")
        if got != want:
            abort("an earlier run is not reproduced")
    off = write_poems(m, [("~", s) for s in range(1, 21)], pointer=False)
    got = " ".join(f"{mean(v):.3f}" for v in ([distinct(r[0]) for r in off], [r[1] for r in off], [r[0][1:].count("~") for r in off],
                                              [r[0].count("愛你") for r in off]))
    print(f"D06 pointer off, seeds 1..20: {got} (earlier run: 0.832 4.647 3.750 1.000) {'OK' if got == '0.832 4.647 3.750 1.000' else 'FAIL'}")
    if got != "0.832 4.647 3.750 1.000":
        abort("the pointer switch differs from D06's")
    pool = [c for r in write_poems(m, [("~", s) for s in range(104_800, 105_760)]) for c in clean(r[0])]
    book = pick_set({"D11": pool}, 60, confidence(m, pool))["D11"]
    want = re.findall(r"rated \d  confidence [\d.]+  (\S+)",
                      read(os.path.join(D11, "output.txt")).split("THE FRESH BOOK")[1].split("=" * 92)[1])
    print(f"D11's tested book rebuilt with this script: {sum(a == b for a, b in zip(book, want))} of {len(want)} "
          "couplets, in order")
    if book != want:
        abort("the recipe code differs from D11's")

    # ---------- poems ----------
    steered_jobs = [("~" + o, SEED0 + PER_OPENING * i + j) for i, (_, _, o) in enumerate(OPEN) for j in range(PER_OPENING)]
    bare_jobs = [("~", s) for _, s in steered_jobs]
    extra_jobs = [("~", SEED_EXTRA + n) for n in range(N_EXTRA)]
    path = os.path.join(RUN, "poems.json.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf8") as f:
            P = json.load(f)
        ok = n = 0
        for name, js in (("steered", steered_jobs), ("bare", bare_jobs), ("extra", extra_jobs)):
            spots = random.Random(23).sample(range(len(js)), 128)
            again = write_poems(m, [js[i] for i in spots])
            ok, n = ok + sum(a[0] == P[name][i][0] and abs(a[1] - P[name][i][1]) < 1e-9 and abs(a[2] - P[name][i][2]) < 1e-9
                             for a, i in zip(again, spots)), n + len(spots)
        print(f"poems reused from the first stop of this script; rewritten and compared: {ok} of {n} identical")
        if ok != n:
            abort("saved poems do not match the generator")
    else:
        t = time.time()
        P = {"steered": write_poems(m, steered_jobs), "bare": write_poems(m, bare_jobs), "extra": write_poems(m, extra_jobs)}
        P["seconds"] = time.time() - t
        with gzip.open(path, "wt", encoding="utf8") as f:
            json.dump(P, f, ensure_ascii=False)
        P = json.loads(json.dumps(P))
        print(f"poems written in this run: {len(steered_jobs) + len(bare_jobs) + len(extra_jobs)}")
    start = [len(p) for p, _ in steered_jobs]
    S_text, B_text, X_text = ([r[0] for r in P[k]] for k in ("steered", "bare", "extra"))
    if any(not x.startswith(p) or len(x) != len(p) + CHARS for x, (p, _) in zip(S_text, steered_jobs)):
        abort("a steered poem does not begin with its opening")

    # ---------- the four arms ----------
    def block(k):
        return range(PER_THEME * k, PER_THEME * (k + 1))

    banned = {x[0] for t, s in zip(S_text, start) for x in lines_of(t) if x[3] < s}
    from_opening = {}                                      # couplet -> number of the first steered poem that has it
    pools = {a: {} for a in ARMS}
    used_poems = {}
    for k, t in enumerate(THEMES):
        got = []
        for n in block(k):
            for c in clean(S_text[n], start[n]):
                got.append(c)
                from_opening.setdefault((t, c), n)
        pools["S"][t] = list(dict.fromkeys(got))
        pools["SF"][t] = [c for c in pools["S"][t] if t in themes_in(c)]
        pools["B"][t] = list(dict.fromkeys(c for n in block(k) for c in clean(B_text[n])))
        stream = [B_text[n] for j in range(len(THEMES)) for n in block((k + j) % len(THEMES))] + X_text
        have, used_poems[t] = {}, len(stream)
        for i, text in enumerate(stream, 1):
            have |= {c: 0 for c in clean(text) if t in themes_in(c)}
            if len(have) >= len(pools["SF"][t]):
                used_poems[t] = i
                break
        pools["BF"][t] = list(have)
    conf = confidence(m, [c for a in ARMS for p in pools[a].values() for c in p])
    arm = {a: pick_set(pools[a], SLOTS, conf, banned) for a in ARMS}

    # ---------- the sheet; stop here until it has been read ----------
    old = planted()
    items = write_sheet([c for a in ARMS for p in arm[a].values() for c in p if c] + list(old))
    hdr("BLIND READ")
    print(f"sheet.txt: {len(items)} different couplets, {len(old)} of them planted from D11's sheets")
    rate = ratings(items)
    if rate is None:
        print("STOP: ratings.txt is missing. Read sheet.txt first.")
        return

    D = dict(P=P, start=start, S_text=S_text, B_text=B_text, X_text=X_text, steered_jobs=steered_jobs, bare_jobs=bare_jobs,
             banned=banned, from_opening=from_opening, pools=pools, used_poems=used_poems, conf=conf, arm=arm, old=old,
             rate=rate, distinct=distinct)
    report(m, D)
    explore(m, D)

    print(f"\nweights file unchanged on disk: {sha(weights) == hash_before}")
    print(f"weights sha256 after: {sha(weights)}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


# ---------- everything below is printed only after the ratings are in ----------
def report(m, D):
    S_text, B_text, start, rate, conf, arm, pools = (D[k] for k in ("S_text", "B_text", "start", "rate", "conf", "arm", "pools"))
    n_open = len(OPEN)
    mine = {t: [o for o in range(n_open) if OPEN[o][0] == t] for t in THEMES}
    ones = [1] * len(B_text)

    def poems_of(o):
        return range(PER_OPENING * o, PER_OPENING * (o + 1))

    def measure(texts, starts, o):
        """theme characters and content characters in the poems of opening number o"""
        theme, _, opening = OPEN[o]
        r = {"n": [0] * STEPS, "h": {x: [0] * STEPS for x in THEMES}, "n_own": 0, "rest": 0, "echo": 0}
        for text, s in zip(texts, starts):
            own = own_start(text, s)
            for i in range(s, len(text)):
                if text[i] in DELIMS:
                    continue
                b = (i - s) // STEP
                r["n"][b] += 1
                r["n_own"] += i >= own
                if is_theme(text, i):
                    r["h"][OWNER[text[i]]][b] += 1
                    if OWNER[text[i]] == theme:
                        r["echo"] += text[i] in opening
                        r["rest"] += text[i] not in opening and i >= own
        return r

    def rate_of(r, x):
        return sum(r["h"][x]) / sum(r["n"])

    st = [measure([S_text[n] for n in poems_of(o)], [start[n] for n in poems_of(o)], o) for o in range(n_open)]
    ba = [measure([B_text[n] for n in poems_of(o)], [1] * PER_OPENING, o) for o in range(n_open)]

    # ---------- theme lists ----------
    hdr("THEMES")
    count = {}
    for line in read(os.path.join(D15, "sheet.tsv")).splitlines():
        if not line.startswith("#"):
            c, n, *_ = line.split("\t")
            count[c] = int(n)
    total = sum(count.values())
    print(f"training counts: D15's sheet.tsv, {total} characters")
    for t in THEMES:
        print(f"  {t:14s} {len(LISTS[t]):2d} characters  {O.THEMES[t][0]:14s} D15 rows {O.THEMES[t][1]}; "
              f"share of the training text {pct(sum(count[c] for c in LISTS[t]) / total)}")

    # ---------- (a) theme rate and drift ----------
    E = m.embed

    def char_counts(texts, starts):
        at = [(p, (i - s) // STEP, m.id[text[i]]) for p, (text, s) in enumerate(zip(texts, starts))
              for i in range(s, len(text)) if text[i] not in DELIMS]
        C = torch.zeros(len(texts), STEPS, len(m.vocab), dtype=torch.float64)
        return C.index_put_(tuple(torch.tensor(x) for x in zip(*at)), torch.ones(len(at), dtype=torch.float64), accumulate=True)

    CS, CB = char_counts(S_text, start), char_counts(B_text, ones)
    mu = CB.sum((0, 1)) @ E / CB.sum()
    axis = {t: E[[m.id[c] for c in O.THEMES[t][0]]].mean(0) - mu for t in THEMES}

    def cosine(C, t, least=1):
        """C [poems, characters] -> cosine of each poem's mean vector with the theme axis, nan if too short"""
        v = C @ (E - mu)
        c = v @ axis[t] / (v.norm(dim=-1) * axis[t].norm())
        return torch.where(C.sum(-1) >= least, c, torch.nan)

    def per_opening(C, t, os_, step=None, drop=False, least=1):
        out = []
        for o in os_:
            x = C[poems_of(o).start:poems_of(o).stop]
            x = x.sum(1) if step is None else x[:, step]
            if drop:
                x = x.clone()
                x[:, [m.id[c] for c in set(OPEN[o][2])]] = 0
            out.append(float(cosine(x, t, least).nanmean()))
        return out

    hdr("(a) DOES SHE STEER? Theme rate and embedding drift, 20 openings per theme, 640 poems each side")
    print("theme rate = share of content characters in the 80 characters after the opening; differences in percentage points")
    print("  theme           bare     steered   times   steered minus bare       other openings   own minus other openings   "
          "holds")
    lift, holds_a, drift = {}, {}, {}
    rows = []
    for t in THEMES:
        s, b = [rate_of(st[o], t) for o in mine[t]], [rate_of(ba[o], t) for o in mine[t]]
        other = [rate_of(st[o], t) for o in range(n_open) if OPEN[o][0] != t]
        lift[t] = [x - y for x, y in zip(s, b)]
        cs, cb = per_opening(CS, t, mine[t]), per_opening(CB, t, mine[t])
        drift[t] = [x - y for x, y in zip(cs, cb)]
        r, spec, d = boot_mean([lift[t]]), boot_two(s, other), boot_mean([drift[t]])
        times = mean(s) / mean(b)
        holds_a[t] = r[1] > 0 and times >= 2 and spec[1] > 0 and d[1] > 0
        rows.append((t, mean(b), mean(s), mean(other), mean(cb), mean(cs), d))
        print(f"  {t:14s}  {pct(mean(b)):6s}   {pct(mean(s)):6s}    {times:4.1f}    {ci_pct(r):24s} {pct(mean(other)):6s}"
              f"           {ci_pct(spec):24s}   {holds_a[t]}")
    print(f"  {'average':14s}  {pct(mean(x[1] for x in rows)):6s}   {pct(mean(x[2] for x in rows)):6s}    "
          f"{mean(x[2] for x in rows) / mean(x[1] for x in rows):4.1f}    {ci_pct(boot_mean(list(lift.values()))):24s} "
          f"{pct(mean(x[3] for x in rows)):6s}")
    print(f"openings whose poems have a higher theme rate than their matched bare poems: "
          f"{sum(x > 0 for v in lift.values() for x in v)} of {n_open}")
    print("\nembedding drift = cosine of a poem's mean vector with the theme axis")
    print("  theme           bare     steered   difference")
    for t, _, _, _, cb, cs, d in rows:
        print(f"  {t:14s}  {cb:+.3f}   {cs:+.3f}    {ci(d)}")
    print(f"  {'average':14s}  {mean(x[4] for x in rows):+.3f}   {mean(x[5] for x in rows):+.3f}    {ci(boot_mean(list(drift.values())))}")
    print("\nwhich list goes up under which openings (theme rate, rows = openings, columns = lists)")
    print("  " + " " * 16 + "".join(f"{x:>15s}" for x in THEMES))
    for t in THEMES + ["bare"]:
        cells = [mean(rate_of(st[o], x) for o in mine[t]) if t != "bare" else mean(rate_of(ba[o], x) for o in range(n_open))
                 for x in THEMES]
        print(f"  {t:16s}" + "".join(f"{pct(c):>15s}" for c in cells))
    a_ok = sum(holds_a.values()) >= 5
    print(f"(a) holds in {sum(holds_a.values())} of 6 themes (bar 5) -> {a_ok}")

    # ---------- (b) theme or echo ----------
    hdr("(b) THEME OR ECHO? Only theme characters that are not in the opening, only lines she began herself")
    print("  theme           bare     steered   times   steered minus bare       holds")
    rest, holds_b, rs, rb = {}, {}, {}, {}
    for t in THEMES:
        rs[t], rb[t] = [st[o]["rest"] / st[o]["n_own"] for o in mine[t]], [ba[o]["rest"] / ba[o]["n_own"] for o in mine[t]]
        rest[t] = [x - y for x, y in zip(rs[t], rb[t])]
        r = boot_mean([rest[t]])
        holds_b[t] = r[1] > 0
        print(f"  {t:14s}  {pct(mean(rb[t])):6s}   {pct(mean(rs[t])):6s}    {mean(rs[t]) / mean(rb[t]):4.1f}    {ci_pct(r):24s} {holds_b[t]}")
    print(f"  {'average':14s}  {pct(mean(map(mean, rb.values()))):6s}   {pct(mean(map(mean, rs.values()))):6s}    "
          f"{mean(map(mean, rs.values())) / mean(map(mean, rb.values())):4.1f}    {ci_pct(boot_mean(list(rest.values())))}")
    b_ok = sum(holds_b.values()) >= 4
    print(f"(b) holds in {sum(holds_b.values())} of 6 themes (bar 4) -> {b_ok}")
    echo = {t: [st[o]["echo"] / sum(st[o]["n"]) - ba[o]["echo"] / sum(ba[o]["n"]) for o in mine[t]] for t in THEMES}
    r = boot_ratio(list(echo.values()), list(lift.values()))
    print(f"S4: share of the whole gain that is the opening's own characters coming back: {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]; "
          "by theme: " + ", ".join(f"{t} {mean(echo[t]) / mean(lift[t]):.3f}" for t in THEMES))
    nodrop = [[x - y for x, y in zip(per_opening(CS, t, mine[t], drop=True), per_opening(CB, t, mine[t], drop=True))] for t in THEMES]
    r = boot_ratio(nodrop, list(drift.values()))
    print(f"S4: drift with the opening's characters taken out of both texts: {ci(boot_mean(nodrop))}, "
          f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] of the full drift")

    # ---------- (c) the blind read ----------
    hdr("(c) DOES IT COST SENSE? Blind read, 240 slots per arm")

    def per_slot(a, f):
        return {t: [None if c is None else int(f(t, c)) for c in arm[a][t]] for t in THEMES}

    ready = {a: per_slot(a, lambda t, c: rate[c][0] == 2) for a in ARMS}
    fits = {a: per_slot(a, lambda t, c: t in rate[c][1]) for a in ARMS}
    listed = {a: per_slot(a, lambda t, c: t in themes_in(c)) for a in ARMS}
    good = {a: {t: [int(c is not None and rate[c][0] == 2 and t in rate[c][1]) for c in arm[a][t]] for t in THEMES} for a in ARMS}

    def flat(d):
        return [x for v in d.values() for x in v if x is not None]

    def share(k, n):
        lo, hi = wilson(k, n)
        return f"{k / n if n else float('nan'):.3f} ({k} of {n}) [{lo:.3f}, {hi:.3f}]"

    print("  arm                    filled       reads well (rated 2)                  almost  broken  listed character  "
          "fits its theme   good themed scrolls")
    for a in ARMS:
        r = [rate[c][0] for v in arm[a].values() for c in v if c]
        g = sum(flat(good[a]))
        lo, hi = wilson(g, 6 * SLOTS)
        print(f"  {ARM_NAME[a]:21s}  {len(r)} of {6 * SLOTS}   {share(r.count(2), len(r)):37s} {r.count(1) / len(r):.3f}   "
              f"{r.count(0) / len(r):.3f}   {sum(flat(listed[a]))} of {len(r):3d}        {sum(flat(fits[a]))} of {len(r):3d}       "
              f"{g} of {6 * SLOTS} [{lo:.3f}, {hi:.3f}]")
    print("\nby theme: reads well / filled, then good themed scrolls of 40")
    print("  theme         " + "".join(f"{a:>12s}" for a in ARMS) + "   |" + "".join(f"{a:>6s}" for a in ARMS))
    for t in THEMES:
        print(f"  {t:14s}" + "".join(f"{sum(x or 0 for x in ready[a][t])} / {sum(x is not None for x in ready[a][t])}".rjust(12) for a in ARMS)
              + "   |" + "".join(f"{sum(good[a][t]):6d}" for a in ARMS))
    print("\ndifferences in the share that reads well, 95% interval:")
    diff = {}
    for a, b in (("S", "B"), ("SF", "B"), ("SF", "BF"), ("BF", "B")):
        diff[a, b] = boot_slots(ready[a], ready[b])
        print(f"  {a} minus {b}: {ci(diff[a, b])}")
    r = diff["S", "B"]
    c_ok = r[1] > -0.15
    print(f"(c) S minus B stays above -0.15: lower end {r[1]:+.3f} -> {c_ok}"
          f"; a cost is shown (whole interval below 0): {r[2] < 0}")
    print("differences in the share that fits its theme, S minus B: " + ci(boot_slots(fits["S"], fits["B"])))
    print("mean confidence of the picks: " + ", ".join(
        f"{a} {mean(conf[c] for v in arm[a].values() for c in v if c):.3f}" for a in ARMS))

    # ---------- practical rule ----------
    hdr("FOR OPTION B — an opening, or a filter on bare poems?")
    print("  theme          couplets to choose from   poems used by the filter (SF: 640)   filter slots filled from 640 poems   "
          "good themed scrolls SF, BF")
    equal = pick_set({t: [c for c in pools["B"][t] if t in themes_in(c)] for t in THEMES}, SLOTS, conf, D["banned"])
    for t in THEMES:
        print(f"  {t:14s} SF {len(pools['SF'][t]):3d}, BF {len(pools['BF'][t]):3d}          {D['used_poems'][t]:5d}  "
              f"({D['used_poems'][t] / PER_THEME:4.1f} times)              {sum(c is not None for c in equal[t]):2d} of {SLOTS}"
              f"                             {sum(good['SF'][t]):2d}, {sum(good['BF'][t]):2d}")
    used = [D["used_poems"][t] for t in THEMES]
    print(f"poems per theme, average: SF {PER_THEME}, BF {mean(used):.0f}, {mean(used) / PER_THEME:.1f} times as many; "
          f"filter slots filled at equal cost: {sum(c is not None for v in equal.values() for c in v)} of {6 * SLOTS}")
    print(f"for all six themes at once: SF {6 * PER_THEME} poems, BF {max(used)} (one bare batch serves every theme)")
    g = boot_slots(good["SF"], good["BF"])
    label = "OPENINGS" if g[1] > 0 else "FILTER" if g[2] < 0 else \
        ("OPENINGS" if mean(used) > PER_THEME else "FILTER") + " by price, the reading cannot tell them apart"
    print(f"good themed scrolls, SF minus BF: {ci(g)}")
    for name, ts in (("places", O.PLACES), ("items", O.ITEMS), ("common themes, moon and garden", ["moon", "garden"]),
                     ("rare themes, the other four", ["water", "winter", "lamp and wine", "clothes"])):
        x = boot_slots({t: good["SF"][t] for t in ts}, {t: good["BF"][t] for t in ts})
        print(f"  {name}: SF {sum(sum(good['SF'][t]) for t in ts)}, BF {sum(sum(good['BF'][t]) for t in ts)} of {SLOTS * len(ts)}, {ci(x)}")
    print(f"PRACTICAL LABEL: {label}")

    # ---------- verdict ----------
    hdr("VERDICT")
    print(f"(a) she steers: {a_ok}   (b) theme, not echo: {b_ok}   (c) sense survives: {c_ok}")
    print("PREREGISTERED VERDICT: " + ("REFUTED" if not a_ok else "SUPPORTED" if b_ok and c_ok else "PARTIALLY SUPPORTED")
          + f" ({a_ok + b_ok + c_ok} of 3 predictions hold)")

    # ---------- secondary ----------
    hdr("S1 — how long does it last? By distance from the opening, average of six themes")
    print("  characters    theme rate bare   steered   steered minus bare       drift")
    gain = []
    for b in range(STEPS):
        x = [[st[o]["h"][t][b] / st[o]["n"][b] for o in mine[t]] for t in THEMES]
        y = [[ba[o]["h"][t][b] / ba[o]["n"][b] for o in mine[t]] for t in THEMES]
        gain.append([[p - q for p, q in zip(u, v)] for u, v in zip(x, y)])
        d = [[p - q for p, q in zip(per_opening(CS, t, mine[t], b, least=5), per_opening(CB, t, mine[t], b, least=5))] for t in THEMES]
        print(f"  {STEP * b + 1:2d} to {STEP * (b + 1):2d}      {pct(mean(map(mean, y))):6s}            {pct(mean(map(mean, x))):6s}    "
              f"{ci_pct(boot_mean(gain[b])):24s} {ci(boot_mean(d))}")
    r = boot_ratio(gain[-1], gain[0])
    print(f"gain in the last {STEP} characters as a share of the gain in the first {STEP}: {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
    print("by theme, steered minus bare in percentage points: " + "; ".join(
        f"{t} " + " ".join(f"{100 * mean(gain[b][k]):+.2f}" for b in range(STEPS)) for k, t in enumerate(THEMES)))

    hdr("S2 — does the theme survive her own `~`? Before and after the first one she writes, same distance steps")
    H, N = torch.zeros(6, 20, STEPS, 2, dtype=torch.float64), torch.zeros(6, 20, STEPS, 2, dtype=torch.float64)
    for k, t in enumerate(THEMES):
        for j, o in enumerate(mine[t]):
            for n in poems_of(o):
                text, s = S_text[n], start[n]
                cut = text.find("~", s)
                for i in range(s, len(text)):
                    if text[i] not in DELIMS:
                        side = int(0 <= cut < i)
                        N[k, j, (i - s) // STEP, side] += 1
                        H[k, j, (i - s) // STEP, side] += is_theme(text, i) and OWNER[text[i]] == t

    def after_before(h, n):
        """[..., themes, steps, 2] -> theme rate before and after, steps weighted by the text after"""
        w = n[..., 1] / n[..., 1].sum(-1, keepdim=True)
        x = ((h / n).nan_to_num(0.0) * w[..., None]).sum(-2).mean(-2)
        return x[..., 0], x[..., 1]

    before, after = after_before(H.sum(1), N.sum(1))
    g0 = gen0()
    idx = torch.randint(20, (2000, 6, 20), generator=g0)
    k = torch.arange(6)[None, :, None]
    bb, aa = after_before(H[k, idx].sum(2), N[k, idx].sum(2))
    print("  characters    before the first ~   after it")
    for b in range(STEPS):
        x = (H.sum(1) / N.sum(1))[:, b].mean(0)
        print(f"  {STEP * b + 1:2d} to {STEP * (b + 1):2d}      {pct(float(x[0])):6s}               {pct(float(x[1])):6s}")
    lo, hi = interval(aa - bb)
    print(f"same distances: before {pct(float(before))}, after {pct(float(after))}, after minus before "
          f"{100 * float(after - before):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] points (2000 resamples)")

    hdr("S3 — which form of opening?")
    print("  form     example       theme gain (points)      without the opening's characters   themed clean pairs per 100 poems   "
          "SF picks that read well")
    form_of = {}
    for t in THEMES:
        for c in arm["SF"][t]:
            if c:
                form_of[t, c] = OPEN[D["from_opening"][t, c] // PER_OPENING][1]
    for f in O.FORMS:
        os_ = {t: [j for j, o in enumerate(mine[t]) if OPEN[o][1] == f] for t in THEMES}
        n_pairs = mean(sum(t in themes_in(c) for o in range(n_open) if OPEN[o][0] == t and OPEN[o][1] == f
                           for n in poems_of(o) for c in clean(S_text[n], start[n])) / (5 * PER_OPENING) for t in THEMES)
        got = [ready["SF"][t][arm["SF"][t].index(c)] for (t, c), x in form_of.items() if x == f]
        print(f"  {f:7s}  ~{O.OPENINGS['moon'][f][0]:8s}  {ci_pct(boot_mean([[lift[t][j] for j in os_[t]] for t in THEMES])):24s} "
              f"{ci_pct(boot_mean([[rest[t][j] for j in os_[t]] for t in THEMES])):24s}           {100 * n_pairs:5.1f}"
              f"                              {sum(got)} of {len(got)}")
    n_bare = mean(sum(t in themes_in(c) for n in range(PER_THEME * k_, PER_THEME * (k_ + 1)) for c in clean(B_text[n]))
                  / PER_THEME for k_, t in enumerate(THEMES))
    print(f"  bare poems: themed clean pairs per 100 poems {100 * n_bare:.1f}")

    hdr("S5 — is it the pointer? The first 8 poems of every opening, pointer on and off")
    pick = [PER_OPENING * o + j for o in range(n_open) for j in range(N_OFF)]
    off_s = [r[0] for r in write_poems(m, [D["steered_jobs"][i] for i in pick], pointer=False)]
    off_b = [r[0] for r in write_poems(m, [D["bare_jobs"][i] for i in pick], pointer=False)]
    cell = {}
    for name, xs, xb in (("on", [S_text[i] for i in pick], [B_text[i] for i in pick]), ("off", off_s, off_b)):
        a = [measure(xs[N_OFF * o:N_OFF * (o + 1)], [start[PER_OPENING * o]] * N_OFF, o) for o in range(n_open)]
        b = [measure(xb[N_OFF * o:N_OFF * (o + 1)], [1] * N_OFF, o) for o in range(n_open)]
        cell[name] = [[rate_of(a[o], t) - rate_of(b[o], t) for o in mine[t]] for t in THEMES]
        cell[name, "rest"] = [[a[o]["rest"] / max(1, a[o]["n_own"]) - b[o]["rest"] / b[o]["n_own"] for o in mine[t]] for t in THEMES]
        print(f"  pointer {name:3s}: theme rate bare {pct(mean(mean(rate_of(b[o], t) for o in mine[t]) for t in THEMES))}, "
              f"steered {pct(mean(mean(rate_of(a[o], t) for o in mine[t]) for t in THEMES))}, gain {ci_pct(boot_mean(cell[name]))}; "
              f"without the opening's characters {ci_pct(boot_mean(cell[name, 'rest']))}")
    r = boot_ratio(cell["off"], cell["on"])
    print(f"gain left with the pointer off: {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] of the gain with it on")

    hdr("S6 — health of the poems, steered against matched bare, average of six themes, paired by opening")
    words = Words(m)

    def health(texts, starts, meta):
        ls = [[x[0] for x in own_lines(t, s)] for t, s in zip(texts, starts)]
        chars = sum(len(x) for v in ls for x in v)
        return {"characters inside dictionary words": sum(words.inside(x) for v in ls for x in v) / chars,
                "distinct bigrams": mean(D["distinct"](t[s - 1:]) for t, s in zip(texts, starts)),
                "repeated lines": mean(1 - len(set(v)) / len(v) for v in ls if v),
                "`~` per poem": mean(t[s:].count("~") for t, s in zip(texts, starts)),
                "her entropy, bits": mean(r[1] for r in meta),
                "copy budget": mean(r[2] for r in meta),
                "line length": mean(len(x) for v in ls for x in v),
                "clean pairs per poem": mean(len(clean(t, s)) for t, s in zip(texts, starts))}

    hs = [health([S_text[n] for n in poems_of(o)], [start[n] for n in poems_of(o)], [D["P"]["steered"][n] for n in poems_of(o)])
          for o in range(n_open)]
    hb = [health([B_text[n] for n in poems_of(o)], [1] * PER_OPENING, [D["P"]["bare"][n] for n in poems_of(o)]) for o in range(n_open)]
    for name in hs[0]:
        x = [[hs[o][name] - hb[o][name] for o in mine[t]] for t in THEMES]
        print(f"  {name:36s} bare {mean(h[name] for h in hb):.3f}   steered {mean(h[name] for h in hs):.3f}   {ci(boot_mean(x))}")

    def median(v):
        v = sorted(v)
        return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2

    print("  median confidence of the clean pairs: " + ", ".join(
        f"{ARM_NAME[a]} {median([conf[c] for p in pools[a].values() for c in p]):.4f}" for a in ARMS))

    hdr("S8 — the queue's example: she cannot read 海 (sea)")
    seeds = [SEED_PROBE + j for j in range(N_PROBE)]
    per = {}
    for o in O.PROBE:
        texts, s = [r[0] for r in write_poems(m, [("~" + o, x) for x in seeds])], len(o) + 1
        per[o] = [sum(is_theme(t, i) and OWNER[t[i]] == "water" for i in range(s, len(t))) /
                  sum(c not in DELIMS for c in t[s:]) for t in texts]
        r = boot_mean([per[o]])
        print(f"  ~{o}  reaches her as  ~{texts[0][1:s]}   water characters {pct(r[0])} [{pct(r[1])}, {pct(r[2])}]")
    r = boot_mean([[x - y for x, y in zip(per["海邊的風"], per["山邊的風"])]])
    print(f"  海邊 minus 山邊, same seeds: {ci_pct(r)} points; "
          f"江邊 minus 海邊: {ci_pct(boot_mean([[x - y for x, y in zip(per['江邊的風'], per['海邊的風'])]]))}")
    can = [c for c in O.SCROLL_WORDS if c in m.id]
    print(f"  of {len(O.SCROLL_WORDS)} words a scroll might need she can read {len(can)}: " + " ".join(f"{c} {O.SCROLL_WORDS[c]}" for c in can))
    print("  not in her alphabet: " + " ".join(f"{c} {w}" for c, w in O.SCROLL_WORDS.items() if c not in m.id))

    hdr("S10 — is my scale D11's scale? 60 planted couplets, rated by D11's reader in another session")
    old = D["old"]
    pairs = [(old[c], rate[c][0]) for c in old]
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum(sum(a == r for a, _ in pairs) * sum(b == r for _, b in pairs) for r in (0, 1, 2)) / n ** 2
    print(f"same rating {sum(a == b for a, b in pairs)} of {n}, same call on 'reads well' "
          f"{sum((a == 2) == (b == 2) for a, b in pairs)} of {n}, off by two {sum(abs(a - b) == 2 for a, b in pairs)}; "
          f"kappa {(po - pe) / (1 - pe):.3f}")
    print(f"reads well: D11's reader {sum(a == 2 for a, _ in pairs)} of {n}, me {sum(b == 2 for _, b in pairs)} of {n}")
    print("table, rows D11 2 1 0, columns me 2 1 0: " + " / ".join(
        " ".join(str(sum((a, b) == (x, y) for a, b in pairs)) for y in (2, 1, 0)) for x in (2, 1, 0)))

    hdr("S11, S12 — do the lists mean what I think, and how blind was the read?")
    for a in ARMS:
        both = [(x, y) for t in THEMES for x, y in zip(listed[a][t], fits[a][t]) if x is not None]
        print(f"  {ARM_NAME[a]:21s} picks with a listed character: {sum(x for x, _ in both)}, of these I found "
              f"{sum(x and y for x, y in both)} fitting; without one {sum(not x for x, _ in both)}, fitting {sum(y and not x for x, y in both)}")
    by_text = {}
    for a in ARMS:
        for v in arm[a].values():
            for c in v:
                if c:
                    by_text.setdefault(c, set()).add("steered" if a in ("S", "SF") else "bare")
    themed = [v for c, v in by_text.items() if rate[c][1]]
    plain = [v for c, v in by_text.items() if not rate[c][1]]
    print(f"  different couplets I gave a theme letter: {len(themed)}, from steered poems {sum(v == {'steered'} for v in themed)}, "
          f"from bare ones {sum(v == {'bare'} for v in themed)}, both {sum(len(v) == 2 for v in themed)}")
    print(f"  different couplets without a letter: {len(plain)}, from steered poems {sum(v == {'steered'} for v in plain)}, "
          f"from bare ones {sum(v == {'bare'} for v in plain)}, both {sum(len(v) == 2 for v in plain)}")

    # ---------- lists ----------
    back = {v: k for k, v in LETTER.items()}
    hdr("EXAMPLES — slot 1 of SF for each theme, fixed in advance")
    for t in THEMES:
        c = arm["SF"][t][0]
        print(f"  {t:14s} {c}  rated {rate[c][0]}, letters {''.join(sorted(back[x] for x in rate[c][1])) or '-'}, from ~{OPEN[D['from_opening'][t, c] // PER_OPENING][2]}")
    for a in ("SF", "BF", "S", "B"):
        hdr(f"ALL PICKS — {ARM_NAME[a]}: slot, rating, letters, confidence, couplet" + (", opening it came from" if a in ("S", "SF") else ""))
        for t in THEMES:
            for i, c in enumerate(arm[a][t], 1):
                if c:
                    src = f"  ~{OPEN[D['from_opening'][t, c] // PER_OPENING][2]}" if a in ("S", "SF") else ""
                    print(f"  {t:14s} {i:2d}  {rate[c][0]}  {''.join(sorted(back[x] for x in rate[c][1])) or '-':4s} {conf[c]:.3f}  {c}{src}")
            if None in arm[a][t]:
                print(f"  {t:14s} {arm[a][t].index(None) + 1:2d} to {SLOTS} empty")

    hdr("ONE POEM PER THEME — first phrase opening, first seed")
    for t in THEMES:
        n = PER_OPENING * mine[t][5]
        print(f"  {S_text[n]}".replace("\n", "⏎"))


# ---------- exploratory, planned after the verdict (PREREG, Deviations, 10:54) ----------
SLOTS2, POEMS2, PER_OPENING2 = 20, 9600, 80
SEED_BARE2, SEED_STEER2, SEED_DOSE = 260_000, 270_000, 290_000
SECONDS_PER_POEM = 0.214                        # stock generate(), one thread, from D11's output


def explore(m, D):
    S_text, B_text, X_text, start, rate, conf, arm = (D[k] for k in ("S_text", "B_text", "X_text", "start", "rate", "conf", "arm"))
    n_open = len(OPEN)
    mine = {t: [o for o in range(n_open) if OPEN[o][0] == t] for t in THEMES}
    every_bare = B_text + X_text

    def poems_of(o):
        return range(PER_OPENING * o, PER_OPENING * (o + 1))

    def tally(texts, starts):
        """content characters, and how often each theme character stands there as a theme character"""
        n, h = 0, {}
        for text, s in zip(texts, starts):
            for i in range(s, len(text)):
                n += text[i] not in DELIMS
                if is_theme(text, i):
                    h[text[i]] = h.get(text[i], 0) + 1
        return n, h

    bare_n, bare_h = tally(every_bare, [1] * len(every_bare))

    def bare_rate(chars):
        return sum(bare_h.get(c, 0) for c in chars) / bare_n

    print("\n" + "#" * 100 + "\nEXPLORATORY from here on: planned after the verdict, before it was run (PREREG.md, Deviations)\n" + "#" * 100)

    # ---------- E1 ----------
    hdr("E1 — where does the echo come back? The first character of every stanza she opens herself")

    def openers(text, s):
        return [i + 1 for i in range(s, len(text) - 1) if text[i] == "~" and text[i + 1] not in DELIMS]

    st, ba, first_gain, echo_gain = {}, {}, [], []
    for t in THEMES:
        fg, eg = [], []
        for o in mine[t]:
            opening, cells = OPEN[o][2], []
            for texts, starts in (([S_text[n] for n in poems_of(o)], [start[n] for n in poems_of(o)]),
                                  ([B_text[n] for n in poems_of(o)], [1] * PER_OPENING)):
                spots = [(x, i) for x, s in zip(texts, starts) for i in openers(x, s)]
                n, h = tally(texts, starts)
                own = [c for c in set(opening) if c in LISTS[t]]
                cells.append((mean(x[i] == opening[0] for x, i in spots),
                              sum(x[i] in own and is_theme(x, i) for x, i in spots) / n, sum(h.get(c, 0) for c in own) / n))
            st[o], ba[o] = cells[0][0], cells[1][0]
            fg.append(cells[0][1] - cells[1][1])
            eg.append(cells[0][2] - cells[1][2])
        first_gain.append(fg)
        echo_gain.append(eg)
    print(f"new stanzas that start with the opening's first character: steered {pct(mean(st.values()))}, matched bare "
          f"{pct(mean(ba.values()))}, difference {ci_pct(boot_mean([[st[o] - ba[o] for o in mine[t]] for t in THEMES]))} points")
    for f in O.FORMS:
        os_ = {t: [o for o in mine[t] if OPEN[o][1] == f] for t in THEMES}
        print(f"  {f:7s} steered {pct(mean(st[o] for v in os_.values() for o in v)):6s}  bare {pct(mean(ba[o] for v in os_.values() for o in v)):6s}  "
              f"{ci_pct(boot_mean([[st[o] - ba[o] for o in v] for v in os_.values()]))}")
    r = boot_ratio(first_gain, echo_gain)
    print(f"share of the echo (the opening's theme characters coming back) that stands right after a `~`: "
          f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
    size = [sum(len(openers(x, s)) for x, s in zip(S_text, start)), tally(S_text, start)[0]]
    print(f"characters right after a `~` make up {size[0] / size[1]:.3f} of her text")

    # ---------- E2 ----------
    hdr("E2 — S2 again with the bare poems beside it")

    def halves(texts, starts):
        H, N = torch.zeros(6, 20, STEPS, 2, dtype=torch.float64), torch.zeros(6, 20, STEPS, 2, dtype=torch.float64)
        for k, t in enumerate(THEMES):
            for j, o in enumerate(mine[t]):
                for n in poems_of(o):
                    text, s = texts[n], starts[n]
                    cut = text.find("~", s)
                    for i in range(s, len(text)):
                        if text[i] not in DELIMS:
                            side = int(0 <= cut < i)
                            N[k, j, (i - s) // STEP, side] += 1
                            H[k, j, (i - s) // STEP, side] += is_theme(text, i) and OWNER[text[i]] == t
        return H, N

    (Hs, Ns), (Hb, Nb) = halves(S_text, start), halves(B_text, [1] * len(B_text))
    idx, k = torch.randint(20, (2000, 6, 20), generator=gen0()), torch.arange(6)[None, :, None]

    def level(H, N, W):
        w = W[..., 1] / W[..., 1].sum(-1, keepdim=True)
        return ((H / N).nan_to_num(0.0) * w[..., None]).sum(-2).mean(-2)      # [..., before / after]

    whole = [level(H.sum(1), N.sum(1), Ns.sum(1)) for H, N in ((Hs, Ns), (Hb, Nb))]
    again = [level(H[k, idx].sum(2), N[k, idx].sum(2), Ns[k, idx].sum(2)) for H, N in ((Hs, Ns), (Hb, Nb))]
    for side, name in ((0, "before the first ~"), (1, "after it")):
        g = interval(again[0][:, side] - again[1][:, side])
        print(f"  {name:20s} steered {pct(float(whole[0][side]))}, bare {pct(float(whole[1][side]))}, gain "
              f"{100 * float(whole[0][side] - whole[1][side]):+.2f} [{100 * g[0]:+.2f}, {100 * g[1]:+.2f}]")
    d = (again[0] - again[1])[:, 1] - (again[0] - again[1])[:, 0]
    g = interval(d)
    whole_d = float((whole[0] - whole[1])[1] - (whole[0] - whole[1])[0])
    print(f"  gain after minus gain before {100 * whole_d:+.2f} [{100 * g[0]:+.2f}, {100 * g[1]:+.2f}] points, same distance steps")

    # ---------- E3 ----------
    hdr("E3 — were the openings too short? Openings of 1, 2, 3 and 5 whole lines, 5 rotations per theme, 64 poems each")
    E = m.embed

    def count_matrix(texts, starts):
        at = [(p, m.id[text[i]]) for p, (text, s) in enumerate(zip(texts, starts)) for i in range(s, len(text)) if text[i] not in DELIMS]
        C = torch.zeros(len(texts), len(m.vocab), dtype=torch.float64)
        return C.index_put_(tuple(torch.tensor(x) for x in zip(*at)), torch.ones(len(at), dtype=torch.float64), accumulate=True)

    CB = count_matrix(B_text, [1] * len(B_text))
    mu = CB.sum(0) @ E / CB.sum()

    def drift(C, t, without=""):
        C = C.clone()
        C[:, [m.id[c] for c in set(without)]] = 0
        axis, v = E[[m.id[c] for c in O.THEMES[t][0]]].mean(0) - mu, C @ (E - mu)
        c = v @ axis / (v.norm(dim=-1) * axis.norm())
        return float(torch.where(C.sum(-1) >= 1, c, torch.nan).nanmean())

    print(f"bare reference: {len(every_bare)} bare poems for rates and couplets, the {len(B_text)} matched ones for the drift")
    print("  lines  characters  pointer   theme rate (bare average {}): gain   not in the opening: gain    drift           "
          "drift without the opening's characters   themed clean pairs per 100 poems".format(pct(mean(bare_rate(LISTS[t]) for t in THEMES))))
    dose, form = {}, {}
    for lines, pointer in ((1, True), (2, True), (3, True), (5, True), (5, False)):
        jobs, cells = [], []
        for ti, t in enumerate(THEMES):
            ls = O.OPENINGS[t]["line"]
            for r in range(5):
                opening = "".join(ls[(r + x) % 5] for x in range(lines))
                base = SEED_DOSE + 64 * (30 * [1, 2, 3, 5].index(lines) + 5 * ti + r)
                cells.append((t, opening))
                jobs += [("~" + opening, base + j) for j in range(64)]
        texts = [x[0] for x in write_poems(m, jobs, pointer=pointer)]
        per = {t: [] for t in THEMES}
        for i, (t, opening) in enumerate(cells):
            part, s = texts[64 * i:64 * (i + 1)], [len(opening) + 1] * 64
            n, h = tally(part, s)
            left = [c for c in LISTS[t] if c not in opening]
            C = count_matrix(part, s)
            per[t].append((sum(h.get(c, 0) for c in LISTS[t]) / n - bare_rate(LISTS[t]),
                           sum(h.get(c, 0) for c in left) / n - bare_rate(left),
                           drift(C, t) - drift(CB, t), drift(C, t, opening) - drift(CB, t, opening),
                           100 * mean(sum(t in themes_in(c) for c in clean(x, s[0])) for x in part)))
        dose[lines, pointer] = per
        shape = [(own_lines(x, len(cells[i // 64][1]) + 1), clean(x, len(cells[i // 64][1]) + 1)) for i, x in enumerate(texts)]
        form[lines, pointer] = (mean(len(l[0]) for ls, _ in shape for l in ls), mean(4 <= len(l[0]) <= 7 for ls, _ in shape for l in ls),
                                100 * mean(len(c) for _, c in shape))
        col = [boot_mean([[x[j] for x in per[t]] for t in THEMES]) for j in range(5)]
        print(f"  {lines}      {mean(len(o) for _, o in cells):4.1f}        {'on ' if pointer else 'off'}       {ci_pct(col[0]):24s}         "
              f"{ci_pct(col[1]):24s}  {ci(col[2]):24s} {ci(col[3]):24s}              {col[4][0]:.1f} [{col[4][1]:.1f}, {col[4][2]:.1f}]")
    supply = {t: 100 * sum(t in themes_in(c) for x in every_bare for c in clean(x)) / len(every_bare) for t in THEMES}
    print(f"  bare: themed clean pairs per 100 poems {mean(supply.values()):.1f}")
    print("  by theme, bare -> five lines: " + ", ".join(f"{t} {supply[t]:.1f} -> {mean(x[4] for x in dose[5, True][t]):.1f}" for t in THEMES))
    no_pointer = [r[0] for r in write_poems(m, [D["bare_jobs"][PER_OPENING * o + j] for o in range(n_open) for j in range(N_OFF)], pointer=False)]
    n, h = tally(no_pointer, [1] * len(no_pointer))
    print(f"  the pointer-off row is measured against bare poems with the pointer on; bare poems with it off have "
          f"{pct(mean(sum(h.get(c, 0) for c in LISTS[t]) / n for t in THEMES))} theme characters and "
          f"{100 * mean(sum(t in themes_in(c) for x in no_pointer for c in clean(x)) / len(no_pointer) for t in THEMES):.1f} themed clean pairs "
          f"per 100 poems ({len(no_pointer)} poems)")
    print(f"  clean pairs of any kind per 100 bare poems: pointer on {100 * mean(len(clean(x)) for x in every_bare):.1f}, "
          f"off {100 * mean(len(clean(x)) for x in no_pointer):.1f}")
    for name, texts in (("bare, pointer on ", every_bare), ("bare, pointer off", no_pointer)):
        ls = [l[0] for x in texts for l in own_lines(x, 1)]
        print(f"  form, {name}: line length {mean(map(len, ls)):.2f}, lines of 4 to 7 characters {mean(4 <= len(l) <= 7 for l in ls):.3f}, "
              f"clean pairs of any kind per 100 poems {100 * mean(len(clean(x)) for x in texts):.1f}")
    for (lines, pointer), (a, b, c) in form.items():
        print(f"  form, {lines} line{'s' if lines > 1 else ' '}, pointer {'on ' if pointer else 'off'}: line length {a:.2f}, "
              f"lines of 4 to 7 characters {b:.3f}, clean pairs of any kind per 100 poems {c:.1f}")
    own_score = [drift(count_matrix(["".join(O.OPENINGS[t]["line"])], [0]), t) for t in THEMES]
    print(f"  for scale: the five line openings of a theme, read as one text, score {mean(own_score):+.3f} on their theme's axis; "
          f"matched bare poems {mean(drift(CB, t) for t in THEMES):+.3f}")

    # ---------- E4 ----------
    hdr("E4 — does she hold a theme by herself? Bare poems, first 40 characters against last 40")
    chars = [c for t in THEMES for c in O.THEMES[t][0]]
    col = {c: i for i, c in enumerate(chars)}
    A, Z, size = (torch.zeros(len(every_bare), w, dtype=torch.float64) for w in (len(chars), len(chars), 1))
    for p, text in enumerate(every_bare):
        for i in range(1, len(text)):
            size[p] += i > CHARS // 2 and text[i] not in DELIMS
            if is_theme(text, i):
                (Z if i > CHARS // 2 else A)[p, col[text[i]]] += 1
    has = (A > 0).double()
    G = f64([[float(OWNER[a] == OWNER[b] and a != b) for b in chars] for a in chars])

    def lift(w, hits, keep):
        """what follows when character c was in the first half, against poems without c, summed over c"""
        a, b = w[:, None] * has, w[:, None] * (1 - has)
        seen, room = (a * hits).sum(0), (a * size).sum(0)
        base = (b * hits).sum(0) / (b * size).sum(0) * room
        return float((seen * keep).sum() / (base * keep).sum()), float((seen * keep).sum() / (room * keep).sum()), \
            float((base * keep).sum() / (room * keep).sum())

    ones, g = torch.ones(len(every_bare), dtype=torch.float64), gen0()
    draws = [torch.bincount(torch.randint(len(every_bare), (len(every_bare),), generator=g), minlength=len(every_bare)).double()
             for _ in range(500)]
    for name, hits in (("the same character", Z), ("the other characters of its list", Z @ G),
                       ("characters of the other five lists", Z @ f64([[float(OWNER[a] != OWNER[b]) for b in chars] for a in chars]))):
        for which, keep in (("all six themes", torch.ones(len(chars), dtype=torch.float64)),
                            ("the four rare themes", f64([float(OWNER[c] not in ("moon", "garden")) for c in chars]))):
            r = lift(ones, hits, keep)
            lo, hi = interval(f64([lift(w, hits, keep)[0] for w in draws]))
            print(f"  {name:34s} {which:21s} {pct(r[1])} of the last 40 when it was in the first 40, {pct(r[2])} when not: "
                  f"{r[0]:.2f} times [{lo:.2f}, {hi:.2f}]")
    print(f"  ({len(every_bare)} poems; 500 resamples of whole poems)")

    # ---------- E5 ----------
    hdr("E5 — would shorter poems use an opening better? Themed clean couplets that are closed within the first L characters")

    def closed_at(text, s):
        """(couplet, number of characters she has written when it closes)"""
        ls, out = own_lines(text, s), []
        for x, y in zip(ls, ls[1:]):
            got = [c for c, ok in pairs_of(text[:y[3] + len(y[0]) + 1], x[3]) if ok] if x[2] == y[2] else []
            if got:
                out.append((got[0], y[3] + len(y[0]) + 1 - s))
        return out

    where_s = [closed_at(x, s) for x, s in zip(S_text, start)]
    where_b = [closed_at(x, 1) for x in every_bare]
    if any([c for c, _ in w] != clean(x, s) for w, x, s in zip(where_s, S_text, start)):
        abort("E5 finds other couplets than the recipe")
    print("  L     per 1000 characters written: steered   bare   ratio      per 100 poems: steered   bare")
    for L in range(STEP, CHARS + 1, STEP):
        s = mean(sum(t in themes_in(c) for n in range(PER_THEME * i, PER_THEME * (i + 1)) for c, at in where_s[n] if at <= L)
                 / PER_THEME for i, t in enumerate(THEMES))
        b = mean(sum(t in themes_in(c) for w in where_b for c, at in w if at <= L) / len(every_bare) for t in THEMES)
        print(f"  {L:2d}                                 {1000 * s / L:.3f}     {1000 * b / L:.3f}   {s / b if b else float('nan'):.1f}"
              f"                       {100 * s:.2f}      {100 * b:.2f}")

    # ---------- E6 ----------
    hdr("E6 — do themed couplets read worse, or is she just less sure of them? Sheet 1, planted ones left out")
    texts = {c for a in ARMS for v in arm[a].values() for c in v if c}
    edges = [0.0, 0.03, 0.05, 0.08, 1.0]
    cell = {(themed, i): [int(rate[c][0] == 2) for c in sorted(texts) if bool(themes_in(c)) == themed and edges[i] <= conf[c] < edges[i + 1]]
            for themed in (True, False) for i in range(4)}
    print("  confidence       with a listed character   without one")
    for i in range(4):
        a, b = cell[True, i], cell[False, i]
        print(f"  {edges[i]:.2f} to {edges[i + 1]:.2f}     {sum(a):3d} of {len(a):3d}  {f'{mean(a):.3f}' if a else '-':5s}        {sum(b):3d} of {len(b):3d}  {f'{mean(b):.3f}' if b else '-'}")
    use = [i for i in range(4) if len(cell[True, i]) >= 5 and len(cell[False, i]) >= 5]
    n_t = sum(len(cell[True, i]) for i in use)
    raw = mean(x for i in range(4) for x in cell[True, i]) - mean(x for i in range(4) for x in cell[False, i])
    g, tot = gen0(), torch.zeros(REPS, dtype=torch.float64)
    for i in use:
        a, b = f64(cell[True, i]), f64(cell[False, i])
        tot += len(a) / n_t * (a[torch.randint(len(a), (REPS, len(a)), generator=g)].mean(1)
                               - b[torch.randint(len(b), (REPS, len(b)), generator=g)].mean(1))
    same = sum(len(cell[True, i]) / n_t * (mean(cell[True, i]) - mean(cell[False, i])) for i in use)
    print(f"  difference in the share that reads well: all together {raw:+.3f}; inside the same confidence class "
          f"{ci((same,) + interval(tot))} (classes with at least 5 of each: {len(use)} of 4)")

    # ---------- every opening ----------
    hdr("EVERY OPENING — theme characters in the 80 characters after it, matched bare poems -> steered")
    for t in THEMES:
        cells = []
        for o in mine[t]:
            (n1, h1), (n0, h0) = tally([S_text[n] for n in poems_of(o)], [start[n] for n in poems_of(o)]), tally([B_text[n] for n in poems_of(o)], [1] * PER_OPENING)
            cells.append(f"~{OPEN[o][2]} {pct(sum(h0.get(c, 0) for c in LISTS[t]) / n0)} -> {pct(sum(h1.get(c, 0) for c in LISTS[t]) / n1)}")
        print(f"  {t}")
        for i in range(0, 20, 5):
            print("    " + "   ".join(cells[i:i + 5]))

    # ---------- E7 ----------
    hdr("E7 — SECOND BLIND READ. A themed set of scrolls with something to choose from")
    jobs = {"bare": [("~", SEED_BARE2 + n) for n in range(POEMS2)],
            "steered": [("~" + o, SEED_STEER2 + PER_OPENING2 * i + j) for i, (_, _, o) in enumerate(OPEN) for j in range(PER_OPENING2)]}
    path = os.path.join(RUN, "poems2.json.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf8") as f:
            W = json.load(f)
        ok = 0
        for name, js in jobs.items():
            spots = random.Random(7).sample(range(POEMS2), 128)
            ok += sum(a[0] == W[name][i] for a, i in zip(write_poems(m, [js[i] for i in spots]), spots))
        print(f"poems reused from an earlier stop of this script; rewritten and compared: {ok} of 256 identical")
        if ok != 256:
            abort("saved poems do not match the generator")
    else:
        t = time.time()
        W = {name: [r[0] for r in write_poems(m, js)] for name, js in jobs.items()}
        with gzip.open(path, "wt", encoding="utf8") as f:
            json.dump(W, f, ensure_ascii=False)
        print(f"poems written in this run: {2 * POEMS2}, {(time.time() - t) / (2 * POEMS2):.4f} seconds each", file=sys.stderr)
    starts = [len(p) for p, _ in jobs["steered"]]
    per_theme = PER_OPENING2 * 20
    own = {x[0] for text, s in zip(W["steered"], starts) for x in lines_of(text) if x[3] < s}
    found = [clean(x) for x in W["bare"]]
    pool = {"FW": {t: list(dict.fromkeys(c for v in found for c in v if t in themes_in(c))) for t in THEMES},
            "SW": {t: list(dict.fromkeys(c for n in range(per_theme * i, per_theme * (i + 1)) for c in clean(W["steered"][n], starts[n])
                                         if t in themes_in(c))) for i, t in enumerate(THEMES)},
            "R": {"any": list(dict.fromkeys(c for v in found[:16 * 6 * SLOTS2] for c in v))}}
    conf2 = confidence(m, [c for p in pool.values() for v in p.values() for c in v])
    arm2 = {"R": pick_set(pool["R"], 6 * SLOTS2, conf2, own), "FW": pick_set(pool["FW"], SLOTS2, conf2, own),
            "SW": pick_set(pool["SW"], SLOTS2, conf2, own)}
    items = write_sheet([c for a in arm2.values() for v in a.values() for c in v if c], "sheet2.txt")
    print(f"sheet2.txt: {len(items)} different couplets")
    rate2 = ratings(items, "ratings2.txt", "sheet2.txt")
    if rate2 is None:
        print("STOP: ratings2.txt is missing. Read sheet2.txt first.")
        return
    found_s = [clean(x, s) for x, s in zip(W["steered"], starts)]
    D["shared"], D["own2"] = {t: list(dict.fromkeys(c for v in found_s for c in v if t in themes_in(c))) for t in THEMES}, own
    second_read(m, D, arm2, pool, conf2, rate2)


def second_read(m, D, arm2, pool, conf2, rate2):
    names = {"R": "R, any theme (D11's recipe)", "FW": "FW, bare batch + filter", "SW": "SW, openings + filter"}
    ready = {a: {t: [None if c is None else int(rate2[c][0] == 2) for c in v] for t, v in arm2[a].items()} for a in arm2}
    good = {a: {t: [int(c is not None and rate2[c][0] == 2 and t in rate2[c][1]) for c in v] for t, v in arm2[a].items()} for a in ("FW", "SW")}
    print("  arm                           poems   filled       reads well (rated 2)                  almost  broken  fits its theme   "
          "good themed scrolls               mean confidence")
    for a in ("R", "FW", "SW"):
        got = [(t, c) for t, v in arm2[a].items() for c in v if c]
        r = [rate2[c][0] for _, c in got]
        lo, hi = wilson(r.count(2), len(r))
        line = (f"  {names[a]:28s}  {16 * 6 * SLOTS2 if a == 'R' else POEMS2:5d}   {len(r)} of {6 * SLOTS2}   {r.count(2) / len(r):.3f} ({r.count(2)} of {len(r)}) "
                f"[{lo:.3f}, {hi:.3f}]     {r.count(1) / len(r):.3f}   {r.count(0) / len(r):.3f}   ")
        if a != "R":
            g = sum(map(sum, good[a].values()))
            lo, hi = wilson(g, 6 * SLOTS2)
            line += f"{sum(t in rate2[c][1] for t, c in got)} of {len(got)}       {g} of {6 * SLOTS2}, {g / (6 * SLOTS2):.3f} [{lo:.3f}, {hi:.3f}]"
        else:
            line += " " * 53
        print(line + f"      {mean(conf2[c] for _, c in got):.3f}")
    print("\n  theme          couplets to choose from: FW   SW     good themed scrolls of 20: FW   SW")
    for t in THEMES:
        print(f"  {t:14s} {len(pool['FW'][t]):27d} {len(pool['SW'][t]):4d}   {sum(good['FW'][t]):27d} {sum(good['SW'][t]):4d}")
    conf3 = confidence(m, [c for v in D["shared"].values() for c in v])      # only counted: nobody has read these
    book = [c for v in pick_set(D["shared"], SLOTS2, conf3, D["own2"]).values() for c in v if c]
    print(f"  SW kept only couplets on the theme of the poem's own opening. If its {POEMS2} poems served every theme, there would be to choose from: "
          + ", ".join(f"{t} {len(v)}" for t, v in D["shared"].items())
          + f"; {len(book)} of {6 * SLOTS2} filled, mean confidence {mean(conf3[c] for c in book):.3f} (not read)")
    g = boot_slots(good["FW"], good["SW"])
    print(f"\ngood themed scrolls, FW minus SW: {ci(g)}")
    for a, b in (("FW", "SW"), ("FW", "R"), ("SW", "R")):
        print(f"reads well, {a} minus {b}: {ci(boot_slots(ready[a], ready[b]))}")
    print("for several themes at once: " + ("one bare batch and a filter (FW)" if g[1] > 0 else "openings and a filter (SW)" if g[2] < 0
                                             else "either will do, the reading cannot tell them apart"))
    print(f"cost of {POEMS2} poems with stock generate() on one thread, at D11's {SECONDS_PER_POEM} seconds a poem: {POEMS2 * SECONDS_PER_POEM / 60:.0f} minutes")
    both = [c for c in rate2 if c in D["rate"]]
    print(f"couplets that were on both of my sheets: {len(both)}, same rating {sum(rate2[c][0] == D['rate'][c][0] for c in both)}")
    print("first pick of FW for each theme: " + "   ".join(f"{t}: {arm2['FW'][t][0]} (rated {rate2[arm2['FW'][t][0]][0]})" for t in THEMES))
    back = {v: k for k, v in LETTER.items()}
    for a in ("FW", "SW", "R"):
        hdr(f"ALL PICKS — {names[a]}: slot, rating, letters, confidence, couplet")
        for t, v in arm2[a].items():
            for i, c in enumerate(v, 1):
                if c:
                    print(f"  {t:14s} {i:3d}  {rate2[c][0]}  {''.join(sorted(back[x] for x in rate2[c][1])) or '-':4s} {conf2[c]:.3f}  {c}")
            if None in v:
                print(f"  {t:14s} {v.index(None) + 1:3d} to {len(v)} empty")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
