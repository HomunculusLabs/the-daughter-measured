"""D35 — themed scrolls from one batch written without the pointer (run 20261224-wave4-D35). Rules: PREREG.md.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>&1 | tee output.txt

It stops twice: with sheet.txt until ratings.txt exists, and with guess-sheet.txt until guess.txt exists. Up to there it
prints gates and sizes only. The key to the sheets is never written down, it is recomputed from the seeds.
`--dry` runs both reports on random ratings, shows nothing of them and only says whether they reached their end.
Generator, parser, confidence, picker and slot bootstrap are D11's and D23's; the gates rebuild both of their tested sets.
report() is the preregistered analysis (analyze-prereg.py is the version that was frozen before the read). explore() was
planned after the verdict, see Deviations in PREREG.md; it stops once more, for sheet2.txt.
"""
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import sys
import time
import traceback

sys.dont_write_bytecode = True                  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D11, D23 = (os.path.join(LANE, "runs", x) for x in ("20261224-wave2-D11", "20261224-wave3-D23"))
BRIEFS = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs")
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

import themes as T  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

TEMP, CHARS = 0.85, 80
SEED0, POEMS, SLOTS, HALF = 260_000, 9600, 20, 4800
SHUFFLE_SEED, GUESS_SEED, GUESSES = 35, 36, 50
WEIGHTS_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
THEMES_SHA = "c91b6b825a9410f5d368872cf8ef74f5e20ece30e867ddd9938ff996d5c54140"
DELIMS = "~。，？！ \n"
SIX, FIVE = list(T.D23_THEMES), list(T.NEW_THEMES)
ARMS = {"OFF6": "OFF6, pointer off, D23's six themes", "ON6": "ON6, D23's tested set, read again",
        "OFF5": "OFF5, pointer off, five new themes", "ON5": "ON5, pointer on, five new themes",
        "HALF6": "HALF6, pointer off, half the poems", "BOOK": "BOOK, D11's tested set, read again"}
SEED2, SMALL, CHUNKS = 300_000, 9600, 4         # second read: fresh seeds, 9600 poems, 4 times as many
ARMS2 = {"R1": "R1, pointer on, 9600 poems", "R2": "R2, pointer off, 9600 poems", "R3": "R3, pointer off, 38400 poems"}
HABITS = {"我也": "我也", "名字": "名字", "聽見 or 聽到": "聽見|聽到", "愛你": "愛你"}
REPS = 10_000


# ---------- small tools ----------
def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def abort(msg):
    print(f"ABORT: {msg}")
    sys.exit(1)


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def read(*path):
    with open(os.path.join(*path), encoding="utf8") as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def unzip(*path):
    with gzip.open(os.path.join(*path), "rt", encoding="utf8") as f:
        return json.load(f)


# ---------- statistics (D23's) ----------
def gen0():
    return torch.Generator().manual_seed(0)


def f64(v):
    return torch.tensor(v, dtype=torch.float64)


def interval(d):
    d = d[~d.isnan()].sort().values
    return float(d[int(0.025 * len(d))]), float(d[int(0.975 * len(d)) - 1])


def boot_slots(A, B):
    """share of ones in A minus share in B. A, B: theme -> slot values (1, 0, None = not counted). Slots resampled inside a theme."""
    g, share, point = gen0(), [], []
    for arm in (A, B):
        s, n = torch.zeros(REPS, dtype=torch.float64), torch.zeros(REPS, dtype=torch.float64)
        for v in arm.values():
            idx = torch.randint(len(v), (REPS, len(v)), generator=g)
            s += f64([x or 0 for x in v])[idx].sum(1)
            n += f64([x is not None for x in v])[idx].sum(1)
        share.append(s / n)
        point.append(mean(x for v in arm.values() for x in v if x is not None))
    return (point[0] - point[1],) + interval(share[0] - share[1])


def boot_yield(a, b):
    """means of a and b per 100 poems and their ratio, the same seeds resampled for both"""
    a, b, g, x, y = f64(a), f64(b), gen0(), [], []
    for _ in range(REPS // 500):
        idx = torch.randint(len(a), (500, len(a)), generator=g)
        x.append(a[idx].mean(1))
        y.append(b[idx].mean(1))
    x, y = torch.cat(x), torch.cat(y)
    return [(100 * float(a.mean()),) + interval(100 * x), (100 * float(b.mean()),) + interval(100 * y),
            (float(a.mean() / b.mean()),) + interval(x / y)]


def wilson(k, n):
    if not n:
        return float("nan"), float("nan")
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ci(r, f="{:+.3f}"):
    return f"{f.format(r[0])} [{f.format(r[1])}, {f.format(r[2])}]"


def share(k, n):
    lo, hi = wilson(k, n)
    return f"{k} of {n}, {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


# ---------- writing poems ----------
def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def batch(m, seeds, pointer):
    """D11's key/value-cache generator, prompt `~`. pointer=False is D06's cut: the vocabulary gets all of the probability."""
    W, width, half = m.W, m.c["width"], m.c["width"] // 2
    B, root = len(seeds), math.sqrt(width)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, CHARS + 1, dtype=torch.long)
    ids[:, 0] = m.id["~"]
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads + ["pointer"]}
    V = {n: torch.zeros(B, CHARS, width, dtype=torch.float64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=torch.float64) for n in K}
    own = torch.zeros(B, dtype=torch.float64)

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
            p = both[:, :m.c["vocab"]].clone().scatter_add_(1, ids[:, :t + 1], both[:, m.c["vocab"]:])
        else:
            p = logits.softmax(-1)
        own += torch.special.entr(p).sum(-1) / math.log(2)
        lp = p.log()
        lp[:, 1] = -torch.inf
        q = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return [(m.decode(r), float(e) / CHARS) for r, e in zip(ids.tolist(), own)]


def write_poems(m, seeds, pointer, size=128):
    seeds, out = list(seeds), []
    for i in range(0, len(seeds), size):
        out += batch(m, seeds[i:i + size], pointer)
    return out


def stock(m, seed, pointer):
    """Stock generate(). Without the pointer: D06's second route, stock forward with the copied part taken out again."""
    if pointer:
        return poem(m, seed, n=CHARS, temperature=TEMP)
    whole = m.forward

    def forward(ids, cache=None):
        c = {}
        p = whole(ids, c).exp()
        rest = (p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), c["copy"])).clamp_min(0)
        return (rest / rest.sum(-1, keepdim=True)).log()

    m.forward = forward
    try:
        return poem(m, seed, n=CHARS, temperature=TEMP)
    finally:
        del m.forward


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


def pairs_of(text):
    """(shown text, has no character twice) for every couplet-shaped pair of lines, in reading order"""
    ls, out = lines_of(text), []
    for (a, ma, sa, _), (b, mb, sb, _) in zip(ls, ls[1:]):
        if sa == sb and len(a) == len(b) and 4 <= len(a) <= 7:
            shown = a + (ma if ma in "。，？！" else "。") + b + (mb if mb in "。？！" else "。")
            out.append((shown, len(set(a + b)) == len(a + b)))
    return out


def clean(text):
    return [t for t, ok in pairs_of(text) if ok]


def two_lines(shown):
    half = len(shown) // 2
    return shown[:half - 1], shown[half:-1]


def is_theme(text, i):
    return text[i] in T.OWNER and text[max(0, i - 1):i + 1] not in T.NOT_THEME and text[i:i + 2] not in T.NOT_THEME


def themes_in(shown):
    return {T.OWNER[c] for i, c in enumerate(shown) if is_theme(shown, i)}


def selftest():
    checks = [
        (pairs_of("~風來了嗎？一年都過。冬日夜青，梨花香了。好"), [("風來了嗎？一年都過。", True), ("一年都過。冬日夜青。", True), ("冬日夜青，梨花香了。", True)]),
        (pairs_of("~我來了嗎？我也來過。"), [("我來了嗎？我也來過。", False)]),
        (pairs_of("~風來了嗎？~一年都過。"), []),
        (themes_in("歲月如流年。時光月下。"), {"moon"}), (themes_in("歲月如流年。青絲時光。"), set()),
        (themes_in("永遠相信你。淚珠記住。"), set()), (themes_in("寫一封信。門前有山。"), {"letters", "home", "road"}),
        (two_lines("風來了嗎？一年都過。"), ("風來了嗎", "一年都過")),
    ]
    for got, want in checks:
        if got != want:
            abort(f"self-test: {got} instead of {want}")
    print(f"parser self-test: {len(checks)} of {len(checks)} OK")


def confidence(m, texts):
    """couplet -> geometric mean probability per character as a poem opening after `~`, intact model (D11's score)"""
    out, by_len = {}, {}
    for t in sorted(set(texts)):
        by_len.setdefault(len(t), []).append(t)
    for group in by_len.values():
        for i in range(0, len(group), 500):
            ids = torch.tensor([m.encode("~" + t) for t in group[i:i + 500]])
            lp = m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[:, :, 0]
            out |= dict(zip(group[i:i + 500], lp.mean(1).exp().tolist()))
    return out


def pick_set(pools, size, conf, banned=()):
    """One set of scrolls. The themes take turns with their next most confident couplet; no line is used twice."""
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


def lines_in(arm):
    return {x for v in arm.values() for c in v if c for x in two_lines(c)}


def pools_of(found, themes):
    """theme -> different couplets that show it, from the clean couplets of every poem"""
    return {t: list(dict.fromkeys(c for v in found for c in v if t in themes_in(c))) for t in themes}


# ---------- earlier runs ----------
def d23_openings():
    spec = importlib.util.spec_from_file_location("d23_openings", os.path.join(D23, "openings.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def d23_tested():
    """D23's recommended set as printed: theme -> [(couplet, its reader's rating, letters)]"""
    part, out = read(D23, "output.txt").split("ALL PICKS — FW")[1].split("=" * 100)[1], {t: [] for t in SIX}
    for t, r, letters, c in re.findall(r"^  ([a-z ]+?) +\d+  (\d)  (\S+) +\d\.\d{3}  (\S+)$", part, re.M):
        out[t].append((c, int(r), letters))
    return out


def d11_tested():
    """D11's fresh book as printed: [(couplet, its reader's rating)]"""
    part = read(D11, "output.txt").split("THE FRESH BOOK")[1].split("=" * 92)[1]
    return [(c, int(r)) for r, c in re.findall(r"rated (\d)  confidence [\d.]+  (\S+)", part)]


# ---------- sheets ----------
def write_sheet(name, texts, seed):
    texts = sorted(set(texts))
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(seed)).tolist()
    items = [texts[i] for i in order]
    body = "".join(f"{i} {t}\n" + ("\n" if i % 10 == 0 else "") for i, t in enumerate(items, 1))
    path = os.path.join(RUN, name)
    if os.path.exists(path) and read(path) != body:
        abort(f"{name} on disk is not the sheet this script makes")
    with open(path, "w", encoding="utf8") as f:
        f.write(body)
    return items


def entries(name, items, pattern):
    """number -> fields of a file with one entry per item, or None if there is no such file yet"""
    path = os.path.join(RUN, name)
    if not os.path.exists(path):
        return None
    got = {}
    for line in read(path).splitlines():
        if line.strip():
            hit = re.fullmatch(pattern, line.strip())
            if not hit or int(hit[1]) in got or not 1 <= int(hit[1]) <= len(items):
                abort(f"{name}: bad entry '{line.strip()}'")
            got[int(hit[1])] = hit.groups()[1:]
    if len(got) != len(items):
        abort(f"{name}: {len(got)} entries for {len(items)} items, missing {sorted(set(range(1, len(items) + 1)) - set(got))[:10]}")
    print(f"{name}: {len(got)} entries, sha256 {sha(path)}")
    return got


def read_ratings(items, name="ratings.txt"):
    got = entries(name, items, r"(\d+) ([012]) (\S\S) (-|[" + "".join(T.LETTER) + r"]+)")
    if got is None:
        return None
    for i, (_, head, _) in got.items():
        if items[i - 1][:2] != head:
            abort(f"{name}: item {i} is not '{head}'")
    return {items[i - 1]: (int(r), {T.LETTER[x] for x in letters if x != "-"}) for i, (r, _, letters) in got.items()}


# ---------- main ----------
def main(dry):
    t0 = time.time()
    weights = os.path.join(WDIR, "model.safetensors")
    hash_before = sha(weights)
    m = load(threads=1)

    hdr("D35 — themed scrolls from one batch written without the pointer: setup")
    readable, no_theme = T.check(set(m.vocab))
    print(f"themes.py: {len(T.THEMES)} themes, {len(T.OWNER)} listed characters, all in her alphabet of {len(m.vocab)}, none on two lists; "
          f"sha256 {sha(os.path.join(RUN, 'themes.py'))}")
    print(f"scroll words she can read: {len(readable)} of {len(T.SCROLL_WORDS)}, {''.join(readable)}; without a theme: {''.join(no_theme)}")
    print(f"batches: {POEMS} poems each, seeds {SEED0}..{SEED0 + POEMS - 1}, prompt `~`, temperature {TEMP}, {CHARS} characters; "
          f"torch threads: {torch.get_num_threads()}")
    print(f"weights sha256 before: {hash_before}")
    if hash_before != WEIGHTS_SHA or sha(os.path.join(RUN, "themes.py")) != THEMES_SHA:
        abort("not the weights or not the themes of the prereg")
    selftest()

    # ---------- gates ----------
    hdr("GATES")

    def gate(label, got, want):
        print(f"{label}: {got}" + ("" if got == want and "of" in str(got) else f" (wanted {want})") + (" OK" if got == want else " FAIL"))
        if got != want:
            abort("gate failed")

    on_seeds, off_seeds = list(range(41, 49)), list(range(SEED0, SEED0 + POEMS, 400))
    for name, seeds, pointer in (("on ", on_seeds, True), ("off", off_seeds, False)):
        same = sum(a[0] == stock(m, s, pointer) for a, s in zip(write_poems(m, seeds, pointer), seeds))
        gate(f"batched generator equals stock forward, pointer {name}", f"{same} of {len(seeds)} poems", f"{len(seeds)} of {len(seeds)} poems")

    def anchors(pointer):
        rows = write_poems(m, range(1, 21), pointer)
        x = [r[0] for r in rows]
        return " ".join(f"{mean(v):.3f}" for v in ([len({t[i:i + 2] for i in range(CHARS)}) / CHARS for t in x], [r[1] for r in rows],
                                                   [t[1:].count("~") for t in x], [t.count("愛你") for t in x]))

    gate("D06, seeds 1..20, pointer on : distinct, entropy, ~, 愛你", anchors(True), "0.693 4.295 3.700 0.950")
    gate("D06, seeds 1..20, pointer off: distinct, entropy, ~, 愛你", anchors(False), "0.832 4.647 3.750 1.000")

    O = d23_openings()
    if {t: v[0] for t, v in O.THEMES.items()} != {t: T.LISTS[t] for t in SIX} or O.NOT_THEME != T.NOT_THEME[:7]:
        abort("the six lists are not D23's")
    old = [clean(r[0]) for r in write_poems(m, [230_000 + 32 * o + j for o in range(120) for j in range(8)], False)]
    gate("D23's 960 pointer-off poems: themed and clean couplets per 100",
         f"{100 * mean(sum(t in themes_in(c) for v in old for c in v) / len(old) for t in SIX):.1f} {100 * mean(map(len, old)):.1f}", "2.4 35.7")

    saved = unzip(D23, "poems2.json.gz")
    ON = saved["bare"]
    spots = random.Random(35).sample(range(POEMS), 128)
    same = sum(r[0] == ON[i] for r, i in zip(write_poems(m, [SEED0 + i for i in spots], True), spots))
    gate("D23's saved batch, poems written again", f"{same} of 128 identical", "128 of 128 identical")
    openings = [o for t in O.THEMES for form in O.FORMS for o in O.OPENINGS[t][form]]
    banned = {x[0] for n, text in enumerate(saved["steered"]) for x in lines_of(text) if x[3] < 1 + len(openings[n // 80])}
    found_on = [clean(x) for x in ON]
    pool_on = pools_of(found_on, SIX + FIVE)
    conf = confidence(m, [c for p in pool_on.values() for c in p])
    want = d23_tested()
    six_on = pick_set({t: pool_on[t] for t in SIX}, SLOTS, conf, banned)
    gate("D23's tested set, rebuilt by this script in order",
         f"{sum(a == b[0] for t in SIX for a, b in zip(six_on[t], want[t]))} of {sum(map(len, want.values()))} scrolls", "120 of 120 scrolls")
    free = pick_set({t: pool_on[t] for t in SIX}, SLOTS, conf)
    moved_on = sum(a != b for t in SIX for a, b in zip(six_on[t], free[t]))
    book = [c for c, _ in d11_tested()]
    pool = [c for r in write_poems(m, range(104_800, 105_760), True) for c in clean(r[0])]
    got = pick_set({"any": pool}, 60, confidence(m, pool))["any"]
    gate("D11's tested book, rebuilt by this script in order", f"{sum(a == b for a, b in zip(got, book))} of {len(book)} couplets", "60 of 60 couplets")

    # ---------- the pointer-off batch ----------
    path = os.path.join(RUN, "poems-off.json.gz")
    if os.path.exists(path):
        P = unzip(path)
        same = sum(r[0] == P["off"][i] for r, i in zip(write_poems(m, [SEED0 + i for i in spots], False), spots))
        gate("pointer-off batch reused from the first stop, poems written again", f"{same} of 128 identical", "128 of 128 identical")
    else:
        t = time.time()
        P = {"off": [r[0] for r in write_poems(m, range(SEED0, SEED0 + POEMS), False)]}
        P["seconds"] = time.time() - t
        with gzip.open(path, "wt", encoding="utf8") as f:
            json.dump(P, f, ensure_ascii=False)
        print(f"pointer-off batch: {len(P['off'])} poems written")
    OFF = P["off"]
    if len(OFF) != POEMS or len(ON) != POEMS or len(set(OFF)) != POEMS:
        abort("a batch has the wrong size or repeated poems")

    # ---------- arms ----------
    found_off = [clean(x) for x in OFF]
    pool_off, pool_half = pools_of(found_off, SIX + FIVE), pools_of(found_off[:HALF], SIX)
    conf |= confidence(m, [c for p in pool_off.values() for c in p if c not in conf])
    conf |= confidence(m, [c for c in book if c not in conf])
    arm = {"OFF6": pick_set({t: pool_off[t] for t in SIX}, SLOTS, conf, banned), "ON6": six_on}
    moved_off = sum(a != b for t in SIX for a, b in zip(arm["OFF6"][t], pick_set({t: pool_off[t] for t in SIX}, SLOTS, conf)[t]))
    arm["OFF5"] = pick_set({t: pool_off[t] for t in FIVE}, SLOTS, conf, banned | lines_in(arm["OFF6"]))
    arm["ON5"] = pick_set({t: pool_on[t] for t in FIVE}, SLOTS, conf, banned | lines_in(arm["ON6"]))
    arm["HALF6"] = pick_set(pool_half, SLOTS, conf, banned)
    arm["BOOK"] = {"any": book}
    items = write_sheet("sheet.txt", [c for a in arm.values() for v in a.values() for c in v if c], SHUFFLE_SEED)
    hdr("BLIND READ")
    print(f"sheet.txt: {len(items)} different couplets from six arms, shuffled; sha256 {sha(os.path.join(RUN, 'sheet.txt'))}")

    only_off = {c for a in ("OFF6", "OFF5") for v in arm[a].values() for c in v if c} - {c for v in found_on for c in v}
    only_on = {c for a in ("ON6", "ON5") for v in arm[a].values() for c in v if c} - {c for v in found_off for c in v}
    briefs = "".join(read(BRIEFS, f) for f in sorted(os.listdir(BRIEFS)) if f[:3] in ("D11", "D23", "D24"))
    seen = {c for c in items if c in briefs}
    D = dict(P=P, OFF=OFF, ON=ON, found_off=found_off, found_on=found_on, pool_off=pool_off, pool_on=pool_on, pool_half=pool_half,
             conf=conf, arm=arm, want=want, seen=seen, banned=banned, moved=(moved_on, moved_off), only_off=only_off, only_on=only_on)

    def guess_items():
        half = [sorted(v - seen) for v in (only_off, only_on)]
        pick = [[v[i] for i in torch.randperm(len(v), generator=torch.Generator().manual_seed(GUESS_SEED + k)).tolist()[:GUESSES]]
                for k, v in enumerate(half)]
        return pick, pick[0] + pick[1]

    if dry:
        rng = random.Random(0)
        D["rate"] = {c: (rng.choice((0, 1, 2)), {t for t in themes_in(c) if rng.random() < 0.9}) for c in items}
        pick, both = guess_items()
        D["guess"] = {c: (rng.random() < 0.5, c in pick[0]) for c in both}
        box = io.StringIO()
        with contextlib.redirect_stdout(box):
            report(m, D, write=False)
            explore(m, D, dry=True)
        text = box.getvalue()
        print(f"DRY RUN on random ratings: the reports reached their end, {text.count(chr(10))} lines, "
              f"'nan' {len(re.findall(r'(?<![a-z])nan(?![a-z])', text))} times")
        return

    D["rate"] = read_ratings(items)
    if D["rate"] is None:
        print("STOP: ratings.txt is missing. Read sheet.txt first.")
        return
    pick, both = guess_items()
    items2 = write_sheet("guess-sheet.txt", both, GUESS_SEED)
    print(f"guess-sheet.txt: {len(items2)} couplets, {len(pick[0])} that only the pointer-off batch has and {len(pick[1])} that only the other has; "
          f"sha256 {sha(os.path.join(RUN, 'guess-sheet.txt'))}")
    got = entries("guess.txt", items2, r"(\d+) (off|on)")
    if got is None:
        print("STOP: guess.txt is missing. Guess guess-sheet.txt first.")
        return
    D["guess"] = {items2[i - 1]: (g == "off", items2[i - 1] in pick[0]) for i, (g,) in got.items()}
    report(m, D, write=True)
    explore(m, D, dry=False)

    print(f"\nweights file unchanged on disk: {sha(weights) == hash_before}")
    print(f"weights sha256 after: {sha(weights)}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


# ---------- everything below is shown only after ratings and guesses are in ----------
def report(m, D, write):
    arm, rate, conf, want, seen = (D[k] for k in ("arm", "rate", "conf", "want", "seen"))
    OFF, ON = D["OFF"], D["ON"]
    ready = {a: {t: [None if c is None else int(rate[c][0] == 2) for c in v] for t, v in arm[a].items()} for a in arm}
    good = {a: {t: [int(c is not None and rate[c][0] == 2 and t in rate[c][1]) for c in v] for t, v in arm[a].items()} for a in arm if a != "BOOK"}
    D["good"] = dict(good)
    good["OFF11"], good["ON11"] = good["OFF6"] | good["OFF5"], good["ON6"] | good["ON5"]
    ready["OFF11"], ready["ON11"] = ready["OFF6"] | ready["OFF5"], ready["ON6"] | ready["ON5"]

    def total(d, themes=None):
        return sum(x or 0 for t, v in d.items() if themes is None or t in themes for x in v)

    def filled(a):
        return [(t, c) for t, v in arm[a].items() for c in v if c]

    # ---------- P1 ----------
    hdr("P1 — YIELD. Themed couplets per 100 poems, the same 9600 seeds with the pointer off and on")
    count = {k: {t: [sum(t in s for s in poem_) for poem_ in tags] for t in SIX + FIVE}
             for k, tags in (("off", [[themes_in(c) for c in v] for v in D["found_off"]]), ("on", [[themes_in(c) for c in v] for v in D["found_on"]]))}
    print("  theme           off     on      ratio    couplets to choose from: off    on")
    for t in SIX + FIVE:
        a, b = 100 * mean(count["off"][t]), 100 * mean(count["on"][t])
        print(f"  {t:14s} {a:5.2f}   {b:5.2f}   {a / b:5.2f}   {len(D['pool_off'][t]):28d} {len(D['pool_on'][t]):5d}")
    y = {}
    for name, ts in (("D23's six themes", SIX), ("five new themes", FIVE), ("all eleven", SIX + FIVE)):
        y[name] = boot_yield(*([mean(x) for x in zip(*(count[k][t] for t in ts))] for k in ("off", "on")))
        print(f"  average, {name:17s} off {ci(y[name][0], '{:.2f}')}, on {ci(y[name][1], '{:.2f}')}, ratio {ci(y[name][2], '{:.2f}')}")
    ratio = y["D23's six themes"][2]
    P1 = ratio[1] > 1.5
    print(f"P1 the ratio for D23's six themes stays above 1.5: lower end {ratio[1]:.2f} -> {P1}")

    # ---------- P2, P3 ----------
    hdr("P2, P3 — THE BLIND READ. Good themed scroll = reads well (rated 2) and fits the slot's theme; an empty slot is a failure")
    print("  arm                                      filled       reads well                               almost  broken  fits   good themed scrolls")
    for a, label in ARMS.items():
        got = filled(a)
        r, n = [rate[c][0] for _, c in got], sum(map(len, arm[a].values()))
        line = f"  {label:38s}   {len(got)} of {n}".ljust(54) + f"{share(r.count(2), len(r)):38s}   {r.count(1):4d}    {r.count(0):4d}"
        if a != "BOOK":
            line += f"    {sum(t in rate[c][1] for t, c in got):4d}   {share(total(good[a]), n)}"
        print(line)
    p2 = boot_slots(good["OFF6"], good["ON6"])
    P2 = p2[1] > -0.15
    print(f"\nP2 good themed scrolls, OFF6 minus ON6: {ci(p2)}; stays above -0.15 -> {P2}; clearly worse (whole interval below 0): {p2[2] < 0}")
    p3 = boot_slots(ready["OFF6"], ready["BOOK"])
    P3 = p3[1] > -0.15
    print(f"P3 reads well, OFF6 minus BOOK: {ci(p3)}; stays above -0.15 -> {P3}")

    def unseen(a, d):
        return {t: [None if c in seen else x for c, x in zip(arm[a][t], v)] for t, v in d[a].items()}

    n_seen = {a: sum(c in seen for _, c in filled(a)) for a in arm}
    print(f"couplets that stand in the briefs I had read: {len(seen)} on the sheet; by arm " + ", ".join(f"{a} {n}" for a, n in n_seen.items()))
    print(f"  without them: P2 {ci(boot_slots(unseen('OFF6', good), unseen('ON6', good)))}, "
          f"P3 {ci(boot_slots(unseen('OFF6', ready), unseen('BOOK', ready)))}")

    # ---------- verdict ----------
    hdr("VERDICT")
    print(f"P1 more to choose from: {P1}   P2 as good as D23's: {P2}   P3 as good as D11's: {P3}")
    label = "REFUTED" if ratio[1] <= 1 or p2[2] < 0 else "SUPPORTED" if P1 and P2 and P3 else "PARTIALLY SUPPORTED"
    print(f"PREREGISTERED VERDICT: {label} ({P1 + P2 + P3} of 3 predictions hold)")
    s1 = boot_slots(good["OFF11"], good["ON11"])
    print("RULE FOR OPTION B: " + ("pointer off replaces D23's recipe" if P1 and not p2[2] < 0 else "D23's recipe stays")
          + "; " + ("better scrolls over all eleven themes" if s1[1] > 0 else "over all eleven themes this read cannot tell the scrolls apart" if s1[2] >= 0
                    else "worse scrolls over all eleven themes"))

    # ---------- secondary ----------
    hdr("S1 — the new themes, and all eleven")
    print(f"  good themed scrolls, five new themes: off {total(good['OFF5'])} of 100, on {total(good['ON5'])} of 100, {ci(boot_slots(good['OFF5'], good['ON5']))}")
    print(f"  good themed scrolls, all eleven:      off {total(good['OFF11'])} of 220, on {total(good['ON11'])} of 220, {ci(s1)}")
    print(f"  reads well, filled slots, six themes: {ci(boot_slots(ready['OFF6'], ready['ON6']))}; five new: {ci(boot_slots(ready['OFF5'], ready['ON5']))}; "
          f"all eleven: {ci(boot_slots(ready['OFF11'], ready['ON11']))}")

    hdr("S2 — next to the earlier readers")
    d23 = {(t, c): (r, letters) for t in SIX for c, r, letters in want[t]}
    letter_of = {t: k for k, t in T.LETTER.items()}
    theirs = sum(r == 2 and letter_of[t] in letters for (t, _), (r, letters) in d23.items())
    d11 = d11_tested()
    print(f"  good themed scrolls: D23's reader on ON6 {theirs} of 120, me on ON6 {total(good['ON6'])} of 120, me on OFF6 {total(good['OFF6'])} of 120")
    print(f"  reads well: D23's reader on ON6 {sum(r == 2 for r, _ in d23.values())} of 120, me {total(ready['ON6'])} of 120; "
          f"D11's reader on BOOK {sum(r == 2 for _, r in d11)} of 60, me {total(ready['BOOK'])} of 60; me on OFF6 {total(ready['OFF6'])} of 120")
    for name, pairs in (("D23's reader", [(r, rate[c][0]) for (_, c), (r, _) in d23.items() if c not in seen]),
                        ("D11's reader", [(r, rate[c][0]) for c, r in d11 if c not in seen])):
        n = len(pairs)
        same = sum((a == 2) == (b == 2) for a, b in pairs) / n
        a, b = mean(x == 2 for x, _ in pairs), mean(x == 2 for _, x in pairs)
        kappa = (same - a * b - (1 - a) * (1 - b)) / (1 - a * b - (1 - a) * (1 - b))
        print(f"  agreement with {name}, couplets I had not seen rated: same mark {sum(x == z for x, z in pairs)} of {n}, "
              f"same call on 'reads well' {round(same * n)} of {n}, kappa {kappa:.3f}")
    fit = [(letter_of[t] in letters, t in rate[c][1]) for (t, c), (_, letters) in d23.items() if c not in seen]
    print(f"  same call on 'fits the theme' as D23's reader: {sum(a == b for a, b in fit)} of {len(fit)}")

    hdr("S3 — theme by theme: couplets to choose from, empty slots, good themed scrolls of 20")
    print("  theme          to choose from: off    on  half    empty: off  on  half    good: off  on  half   D23's reader (on)")
    for t in SIX + FIVE:
        a, b = ("OFF6", "ON6") if t in SIX else ("OFF5", "ON5")
        h = t in SIX
        line = (f"  {t:14s} {len(D['pool_off'][t]):20d} {len(D['pool_on'][t]):5d} {len(D['pool_half'][t]) if h else '-':>5}"
                f"{arm[a][t].count(None):13d} {arm[b][t].count(None):3d} {arm['HALF6'][t].count(None) if h else '-':>5}"
                f"{sum(good[a][t]):13d} {sum(good[b][t]):3d} {sum(good['HALF6'][t]) if h else '-':>5}")
        print(line + (f"{sum(r == 2 and letter_of[t] in x for _, r, x in want[t]):12d}" if h else ""))
    weak = [t for t in SIX + FIVE if sum((good["OFF6"] | good["OFF5"])[t]) < 10]
    print(f"  weak without the pointer (fewer than 10 good of 20): {', '.join(weak) or 'none'}")

    hdr("S4 — is it the choice? Her confidence in the picks, and early against late rounds")
    for a in arm:
        print(f"  {a:6s} mean confidence {mean(conf[c] for _, c in filled(a)):.3f}")
    for a in ("OFF6", "ON6", "OFF5", "ON5"):
        k = [sum(sum(v[s]) for v in good[a].values()) for s in (slice(0, 10), slice(10, 20))]
        n = 10 * len(good[a])
        print(f"  {a:6s} good themed scrolls, rounds 1 to 10: {k[0]} of {n}, rounds 11 to 20: {k[1]} of {n}")

    hdr("S5 — half the price: 4800 pointer-off poems against D23's 9600")
    print(f"  good themed scrolls: HALF6 {total(good['HALF6'])} of 120, ON6 {total(good['ON6'])} of 120, {ci(boot_slots(good['HALF6'], good['ON6']))}; "
          f"HALF6 minus OFF6 {ci(boot_slots(good['HALF6'], good['OFF6']))}")

    hdr("S6 — was I blind? I guessed the batch of couplets that only one of them has")
    g = list(D["guess"].values())
    right = sum(a == b for a, b in g)
    print(f"  right: {share(right, len(g))}; I said 'off' {sum(a for a, _ in g)} times")
    lo, hi = wilson(right, len(g))
    print(f"  the interval includes 0.5: {lo <= 0.5 <= hi}")

    hdr("S7 — what raises the yield?")
    stat = {}
    for k, texts, found in (("off", OFF, D["found_off"]), ("on", ON, D["found_on"])):
        shaped = [ok for x in texts for _, ok in pairs_of(x)]
        ls = [len(x[0]) for t in texts for x in lines_of(t)]
        n = sum(ch not in DELIMS for t in texts for ch in t)
        hits = sum(is_theme(t, i) and T.OWNER[t[i]] in SIX for t in texts for i in range(len(t)))
        clean_ = sum(map(len, found))
        stat[k] = [100 * mean(4 <= x <= 7 for x in ls), 100 * len(shaped) / POEMS, 100 * mean(shaped), 100 * clean_ / POEMS,
                   100 * mean(sum(count[k][t]) for t in SIX) / clean_, 100 * hits / 6 / n]
    for i, name in enumerate(("lines of 4 to 7 characters, % of her lines", "couplet-shaped pairs per 100 poems", "of these without a repeated character, %",
                              "clean couplets of any kind per 100 poems", "of these with a character of a given theme, %, average of six",
                              "theme characters, % of her text, average of six")):
        a, b = stat["off"][i], stat["on"][i]
        print(f"  {name:64s} off {a:6.2f}   on {b:6.2f}   {a / b:.2f} times")

    hdr("S8 — sameness: scrolls that lean on her habits")
    for a in ("OFF6", "ON6", "OFF5", "ON5", "BOOK"):
        cs = [c for _, c in filled(a)]
        print(f"  {a:5s} of {len(cs):3d}: " + ", ".join(f"{k} {sum(bool(re.search(p, c)) for c in cs)}" for k, p in HABITS.items())
              + f", any of them {sum(any(re.search(p, c) for p in HABITS.values()) for c in cs)}")

    both = {c for _, c in filled("OFF6")} & {c for _, c in filled("ON6")}
    print(f"\npicks the two six-theme sets share: {len(both)}; picks changed by D23's barred lines: on {D['moved'][0]}, off {D['moved'][1]} of 120")
    print(f"the 9600 pointer-off poems took {D['P']['seconds']:.0f} s, one thread on a busy box")

    # ---------- lists ----------
    hdr("EXAMPLES — slot 1 of every theme, pointer off, fixed in advance")
    for t in SIX + FIVE:
        c = (arm["OFF6"] | arm["OFF5"])[t][0]
        print(f"  {t:14s} {c}  rated {rate[c][0]}, letters {''.join(sorted(letter_of[x] for x in rate[c][1])) or '-'}")
    for a, label in ARMS.items():
        extra = {(t, c): r for (t, c), (r, _) in d23.items()} if a == "ON6" else {("any", c): r for c, r in d11} if a == "BOOK" else {}
        hdr(f"ALL PICKS — {label}: slot, rating, letters, confidence, couplet" + (", earlier reader's rating" if extra else ""))
        for t, v in arm[a].items():
            for i, c in enumerate(v, 1):
                if c:
                    print(f"  {t:14s} {i:2d}  {rate[c][0]}  {''.join(sorted(letter_of[x] for x in rate[c][1])) or '-':4s} {conf[c]:.3f}  {c}"
                          + (f"  {extra[t, c]}" if extra else ""))
            if None in v:
                print(f"  {t:14s} {v.index(None) + 1} to {len(v)} empty")
    if write:
        with open(os.path.join(RUN, "scrolls.tsv"), "w", encoding="utf8") as f:
            f.write("theme\tslot\tcouplet\trating\tfits\tgood\tconfidence\n")
            for t in SIX + FIVE:
                for i, c in enumerate((arm["OFF6"] | arm["OFF5"])[t], 1):
                    if c:
                        r, fits = rate[c][0], t in rate[c][1]
                        f.write(f"{t}\t{i}\t{c}\t{r}\t{int(fits)}\t{int(r == 2 and fits)}\t{conf[c]:.4f}\n")


# ---------- exploratory, planned after the verdict (PREREG.md, Deviations, 12:17) ----------
def fresh(m, pointer, chunks):
    """poems for the seeds from SEED2 on, written once in parts of 9600 and saved; saved parts are spot-checked"""
    texts, seconds = [], 0.0
    for k in range(chunks):
        name, first = f"poems2-{'on' if pointer else 'off'}-{k}.json.gz", SEED2 + SMALL * k
        if os.path.exists(os.path.join(RUN, name)):
            P = unzip(RUN, name)
            spots = random.Random(k).sample(range(SMALL), 64)
            same = sum(r[0] == P["texts"][i] for r, i in zip(write_poems(m, [first + i for i in spots], pointer), spots))
            print(f"{name}: reused, {same} of 64 poems the same when written again")
            if same != 64:
                abort("saved poems do not match the generator")
        else:
            t = time.time()
            P = {"texts": [r[0] for r in write_poems(m, range(first, first + SMALL), pointer)]}
            P["seconds"] = time.time() - t
            with gzip.open(os.path.join(RUN, name), "wt", encoding="utf8") as f:
                json.dump(P, f, ensure_ascii=False)
            print(f"{name}: {len(P['texts'])} poems written")
        texts, seconds = texts + P["texts"], seconds + P["seconds"]
    return texts, seconds


def by_confidence(rated, conf):
    edges, out = (0.0, 0.03, 0.05, 0.08, 1.0), []
    for lo, hi in zip(edges, edges[1:]):
        v = [r == 2 for c, (r, _) in rated.items() if lo <= conf[c] < hi]
        out.append(f"{lo:.2f} to {hi:.2f}: {sum(v)} of {len(v)}" + (f" ({mean(v):.3f})" if v else ""))
    return ", ".join(out)


def explore(m, D, dry):
    arm, rate, conf, banned = (D[k] for k in ("arm", "rate", "conf", "banned"))
    themes = SIX + FIVE
    print("\n" + "#" * 100 + "\nEXPLORATORY from here on: planned after the verdict, before it was run (PREREG.md, Deviations, 12:17)\n" + "#" * 100)

    hdr("E0 — the lines D23 barred")
    print(f"  different lines barred: {len(banned)}")
    for k in ("off", "on"):
        every = {c for p in D["pool_" + k].values() for c in p}
        print(f"  pointer {k}: {sum(bool(set(two_lines(c)) & banned) for c in every)} of {len(every)} couplets to choose from contain one")
    for k, a in (("off", "OFF6"), ("on", "ON6")):
        free = pick_set({t: D["pool_" + k][t] for t in SIX}, SLOTS, conf)
        tested, other = ({(t, c) for t, v in x.items() for c in v if c} for x in (arm[a], free))
        print(f"  {a}: without the bar {len(tested - other)} of its {len(tested)} couplets would be others; the rest only change slots")

    # ---------- the second read ----------
    hdr("E1 — SECOND BLIND READ. The recipes as shipped: nothing barred, eleven themes in turn, fresh seeds")
    off, seconds = fresh(m, False, CHUNKS)
    on, _ = fresh(m, True, 1)
    found = {"R1": [clean(x) for x in on], "R3": [clean(x) for x in off]}
    found["R2"] = found["R3"][:SMALL]
    pool2 = {a: pools_of(found[a], themes) for a in ARMS2}
    conf2 = confidence(m, [c for a in ("R1", "R3") for p in pool2[a].values() for c in p])
    arm2 = {a: pick_set(pool2[a], SLOTS, conf2) for a in ARMS2}
    items = write_sheet("sheet2.txt", [c for a in arm2.values() for v in a.values() for c in v if c], SHUFFLE_SEED + 100)
    print(f"sheet2.txt: {len(items)} different couplets from three arms, shuffled; sha256 {sha(os.path.join(RUN, 'sheet2.txt'))}")
    if dry:
        rng = random.Random(1)
        rate2 = {c: (rng.choice((0, 1, 2)), {t for t in themes_in(c) if rng.random() < 0.9}) for c in items}
    else:
        rate2 = read_ratings(items, "ratings2.txt")
        if rate2 is None:
            print("STOP: ratings2.txt is missing. Read sheet2.txt first.")
            sys.exit(0)

    ready = {a: {t: [None if c is None else int(rate2[c][0] == 2) for c in v] for t, v in arm2[a].items()} for a in ARMS2}
    good = {a: {t: [int(c is not None and rate2[c][0] == 2 and t in rate2[c][1]) for c in v] for t, v in arm2[a].items()} for a in ARMS2}
    total = {a: sum(map(sum, good[a].values())) for a in ARMS2}
    print("\n  arm                             filled       reads well                               almost  broken  fits   good themed scrolls                      "
          "mean confidence")
    for a, label in ARMS2.items():
        got = [(t, c) for t, v in arm2[a].items() for c in v if c]
        r = [rate2[c][0] for _, c in got]
        print(f"  {label:30s}  {len(got)} of 220   {share(r.count(2), len(r)):38s}   {r.count(1):4d}    {r.count(0):4d}    "
              f"{sum(t in rate2[c][1] for t, c in got):4d}   {share(total[a], 220):40s} {mean(conf2[c] for _, c in got):.3f}")
    print()
    diff = {}
    for a, b in (("R2", "R1"), ("R3", "R2"), ("R3", "R1")):
        diff[a, b] = boot_slots(good[a], good[b])
        print(f"  good themed scrolls, {a} minus {b}: {ci(diff[a, b])}; reads well: {ci(boot_slots(ready[a], ready[b]))}")
    first = {k: {(1, t): v for a in names for t, v in D["good"][a].items()} for k, names in (("off", ("OFF6", "OFF5")), ("on", ("ON6", "ON5")))}
    both = {k: first[k] | {(2, t): v for t, v in good[a].items()} for k, a in (("off", "R2"), ("on", "R1"))}
    n = {k: sum(map(sum, v.values())) for k, v in both.items()}
    print(f"  both sheets, 9600 poems each time: pointer off {n['off']} of 440, on {n['on']} of 440, {ci(boot_slots(both['off'], both['on']))}")
    print("  recommended: " + ("the big batch (R3)" if diff["R3", "R2"][1] > 0 else "both sizes, a gain from the bigger batch is not shown"))
    print("\n  theme          to choose from: R1     R2     R3    empty: R1  R2  R3    good of 20: R1  R2  R3")
    for t in themes:
        print(f"  {t:14s}" + "".join(f"{len(pool2[a][t]):{w}d}" for a, w in (("R1", 20), ("R2", 7), ("R3", 7)))
              + "".join(f"{arm2[a][t].count(None):{w}d}" for a, w in (("R1", 11), ("R2", 4), ("R3", 4)))
              + "".join(f"{sum(good[a][t]):{w}d}" for a, w in (("R1", 16), ("R2", 4), ("R3", 4))))
    for a in ARMS2:
        weak = [t for t in themes if sum(good[a][t]) < 10]
        print(f"  {a}: D23's six themes {sum(sum(good[a][t]) for t in SIX)} of 120, five new {sum(sum(good[a][t]) for t in FIVE)} of 100; "
              f"weak (fewer than 10 good of 20): {', '.join(weak) or 'none'}")
    for a in ARMS2:
        k = [sum(sum(v[s]) for v in good[a].values()) for s in (slice(0, 10), slice(10, 20))]
        print(f"  {a}: rounds 1 to 10 {k[0]} of 110 good, rounds 11 to 20 {k[1]} of 110")
    y = boot_yield([mean(sum(t in themes_in(c) for c in v) for t in SIX) for v in found["R2"]], [mean(sum(t in themes_in(c) for c in v) for t in SIX) for v in found["R1"]])
    print(f"  yield again on these seeds, D23's six themes, per 100 poems: off {ci(y[0], '{:.2f}')}, on {ci(y[1], '{:.2f}')}, ratio {ci(y[2], '{:.2f}')}")
    print(f"  the {SMALL * CHUNKS} pointer-off poems took {seconds:.0f} s, one thread on a busy box")

    hdr("E2 — am I steady? Couplets that were on both sheets, rated twice")
    twice = [c for c in items if c in rate]
    print(f"  {len(twice)} couplets: same mark {sum(rate[c][0] == rate2[c][0] for c in twice)}, "
          f"same call on 'reads well' {sum((rate[c][0] == 2) == (rate2[c][0] == 2) for c in twice)}, "
          f"read well on sheet 1 {sum(rate[c][0] == 2 for c in twice)}, on sheet 2 {sum(rate2[c][0] == 2 for c in twice)}")

    hdr("E3 — her confidence and my reading")
    print("  share that reads well, sheet 1: " + by_confidence(rate, conf))
    print("  share that reads well, sheet 2: " + by_confidence(rate2, conf2))

    rows = []                                               # (confidence, reads well, written with the pointer off)
    for r, k, arms, off_arms, on_arms in ((rate, conf, arm, ("OFF6", "OFF5"), ("ON6", "ON5")), (rate2, conf2, arm2, ("R2", "R3"), ("R1",))):
        a, b = ({c for x in names for v in arms[x].values() for c in v if c} for names in (off_arms, on_arms))
        rows += sorted((k[c], r[c][0] == 2, True) for c in a - b) + sorted((k[c], r[c][0] == 2, False) for c in b - a)
    rows.sort()
    g, tot, inside, n_off = gen0(), torch.zeros(REPS, dtype=torch.float64), 0.0, sum(o for *_, o in rows)
    for i in range(8):
        part = rows[len(rows) * i // 8:len(rows) * (i + 1) // 8]
        a, b = (f64([float(w) for _, w, o in part if o == side]) for side in (True, False))
        inside += len(a) / n_off * float(a.mean() - b.mean())
        tot += len(a) / n_off * (a[torch.randint(len(a), (REPS, len(a)), generator=g)].mean(1) - b[torch.randint(len(b), (REPS, len(b)), generator=g)].mean(1))
    a, b = ([w for _, w, o in rows if o == side] for side in (True, False))
    print(f"  E3b, couplets only one side has: pointer off {sum(a)} of {len(a)} read well, on {sum(b)} of {len(b)}, difference {mean(a) - mean(b):+.3f}; "
          f"at the same confidence (eight classes) {ci((inside,) + interval(tot))}")

    hdr("E4 — are the lists any good? All couplets of both sheets that show a listed character: how many read well, how many I found on theme")
    every = {c: r for c, r in rate.items()} | rate2
    for t in themes:
        cells, all_ = [], [r for c, r in every.items() if t in themes_in(c)]
        for ch in T.LISTS[t]:
            v = [r for c, r in every.items() if any(x == ch and is_theme(c, i) for i, x in enumerate(c))]
            if v:
                cells.append(f"{ch} {sum(r == 2 for r, _ in v)}/{sum(t in f for _, f in v)}/{len(v)}")
        print(f"  {t:14s} read well {sum(r == 2 for r, _ in all_)}, on theme {sum(t in f for _, f in all_)}, of {len(all_)}   |  " + "  ".join(cells))

    hdr("E5 — sameness")
    for a in ARMS2:
        cs = [c for v in arm2[a].values() for c in v if c]
        print(f"  {a} of {len(cs)}: " + ", ".join(f"{k} {sum(bool(re.search(p, c)) for c in cs)}" for k, p in HABITS.items())
              + f", any of them {sum(any(re.search(p, c) for p in HABITS.values()) for c in cs)}")

    hdr("E6 — how many couplets she is sure of, 38400 pointer-off poems, each theme by itself, no line twice")
    for t in themes:
        n = [sum(c is not None for c in pick_set({t: p}, len(p), conf2)[t]) for p in ([c for c in pool2["R3"][t] if conf2[c] >= lim] for lim in (0.08, 0.05))]
        print(f"  {t:14s} confidence 0.08 or more: {n[0]:4d}   0.05 or more: {n[1]:4d}")

    letter_of = {t: k for k, t in T.LETTER.items()}
    hdr("EXAMPLES — slot 1 of every theme, R2 and R3")
    for t in themes:
        print(f"  {t:14s} " + "   ".join(f"{a} {arm2[a][t][0]} rated {rate2[arm2[a][t][0]][0]}, {'fits' if t in rate2[arm2[a][t][0]][1] else 'does not fit'}" for a in ("R2", "R3")))
    for a, label in ARMS2.items():
        hdr(f"ALL PICKS — {label}: slot, rating, letters, confidence, couplet")
        for t, v in arm2[a].items():
            for i, c in enumerate(v, 1):
                if c:
                    print(f"  {t:14s} {i:2d}  {rate2[c][0]}  {''.join(sorted(letter_of[x] for x in rate2[c][1])) or '-':4s} {conf2[c]:.3f}  {c}")
            if None in v:
                print(f"  {t:14s} {v.index(None) + 1} to {len(v)} empty")
    if not dry:
        ok, used = {t: [] for t in themes}, set()
        for sets, r in ((("R3", "R2"), rate2), (("OFF6", "OFF5"), rate)):
            for a in sets:
                for t, v in (arm2 if a in arm2 else arm)[a].items():
                    for c in v:                             # as in the recipe, no line twice in the whole file
                        if c and r[c][0] == 2 and t in r[c][1] and (c not in rate2 or rate2[c][0] == 2) and not used & set(two_lines(c)):
                            ok[t].append(c)
                            used |= set(two_lines(c))
        with open(os.path.join(RUN, "good-scrolls.txt"), "w", encoding="utf8") as f:
            f.write("# Pointer-off scrolls I read blind and found good and on theme (D35). Reader: a language model. Non-commercial use only.\n")
            for t in themes:
                f.write(f"\n# {t} ({len(ok[t])})\n" + "\n".join(ok[t]) + "\n")
        print(f"\ngood-scrolls.txt: {sum(map(len, ok.values()))} good themed scrolls from the pointer-off sets of both sheets; "
              + ", ".join(f"{t} {len(v)}" for t, v in ok.items()))


if __name__ == "__main__":
    try:
        main("--dry" in sys.argv)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
