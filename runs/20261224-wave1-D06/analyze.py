"""D06 — attention and copy ablations (run 20261224-wave1-D06).

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.
Stock generate() does all the sampling; only forward() is replaced, on a freshly loaded
instance per condition. Model weights are never modified.
"""
import hashlib
import math
import os
import sys
import time
import traceback
from collections import Counter

sys.dont_write_bytecode = True  # write nothing outside the run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(LANE, "tools"))
import common  # noqa: E402
from common import WDIR, Daughter, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

PROMPT, GEN_N, TEMP = "~", 80, 0.85
PRIMARY = list(range(1, 21))
FRESH = list(range(21, 201))
CONDITIONS = {
    "baseline": {},
    "-L1H0": {"kill_head": (1, 0)},
    "-pointer": {"kill_pointer": True},
    "-L1H1": {"kill_head": (1, 1)},
}
ABLATED = [c for c in CONDITIONS if c != "baseline"]
METRICS = ["distinct", "entropy", "stanzas", "愛你"]
PRIMARY_METRICS = ["distinct", "entropy"]
PRIMARY_ABLATIONS = ["-L1H0", "-pointer"]
PREDICTED = {  # sign of (ablated minus baseline), from PREREG.md
    ("distinct", "-L1H0"): +1, ("distinct", "-pointer"): +1,
    ("entropy", "-L1H0"): +1, ("entropy", "-pointer"): +1,
    ("stanzas", "-L1H0"): -1, ("stanzas", "-pointer"): +1,
    ("愛你", "-L1H0"): -1, ("愛你", "-pointer"): -1,
}
LINE = "我愛你。我唱我名字。你唱你名字。梨花開了。"  # evening 1's probe line
DELIMS = set("~。，？！ \n")
BUCKETS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, 999)]
HEADS = ["layers.0.heads.0", "layers.0.heads.1", "layers.1.heads.0", "layers.1.heads.1"]
SHORT = {"layers.0.heads.0": "L0H0", "layers.0.heads.1": "L0H1",
         "layers.1.heads.0": "L1H0", "layers.1.heads.1": "L1H1"}


def load():
    """Fresh instance from disk. One thread, below the lane's cap of 4 (see PREREG deviations)."""
    m = common.load()
    torch.set_num_threads(1)
    return m


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def abort(msg):
    print(f"ABORT: {msg}")
    sys.exit(1)


# ---------- the model, re-implemented with two switches ----------
def my_rms_norm(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


def my_scores(m, x, name, index):
    W, width, T = m.W, m.c["width"], x.shape[1]
    half = width // 2
    q = x @ W[name + ".q"].T
    k = x @ W[name + ".k"].T
    key = torch.zeros_like(k)
    key[:, 1:, :half] = k[:, :-1, :half]  # first half describes the character before
    key[:, :, half:] = k[:, :, half:]     # second half describes the character itself
    s = q @ key.transpose(1, 2) / math.sqrt(width) + W[f"position.{index}"][:T, :T]
    future = torch.ones(T, T, dtype=torch.bool).triu(1)
    return s.masked_fill(future, -torch.inf)


def my_forward(m, ids, kill_head=None, kill_pointer=False, cache=None):
    W, T, V = m.W, ids.shape[1], m.c["vocab"]
    x = m.embed[ids]
    for l in range(m.c["layers"]):
        h = my_rms_norm(x)
        written = torch.zeros_like(x)
        for i in range(m.c["heads"]):
            name = f"layers.{l}.heads.{i}"
            a = my_scores(m, h, name, i).softmax(-1)
            if cache is not None:
                cache[name] = a
            if (l, i) != kill_head:  # switch A: a killed head writes nothing
                written = written + a @ (h @ W[name + ".v"].T) @ W[name + ".o"].T
        x = x + written
        x = x + (my_rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    x = my_rms_norm(x)
    logits = x @ m.unembed.T + W["bias"][:T]
    pointer = my_scores(m, x, "pointer", m.c["heads"])
    if kill_pointer:  # switch B: nothing to copy, the vocabulary branch gets all the mass
        pointer = torch.full_like(pointer, -torch.inf)
    both = torch.cat([logits, pointer], -1).softmax(-1)
    p, copy = both[..., :V], both[..., V:]
    if cache is not None:
        cache["copy"] = copy
    copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)
    return (p + copied).log()


# ---------- instrumentation ----------
def bits(p):
    return torch.special.entr(p).sum(-1) / math.log(2)


def fresh(**kill):
    """Restore by restart: a new instance from disk per condition. Its forward is replaced on the
    instance only, so stock generate() runs every condition with the same sampling code."""
    m = load()
    m.rec, m.temp = None, TEMP

    def forward(ids, cache=None):
        cache = {} if cache is None else cache
        lp = my_forward(m, ids, cache=cache, **kill)
        if m.rec is not None:
            row = lp[0, -1]
            p = row.exp()
            if abs(float(p.sum()) - 1) > 1e-9:
                abort("next-character distribution does not sum to 1")
            drawn = row.clone()
            drawn[1] = -torch.inf  # what generate() actually samples from
            drawn = (drawn / m.temp).softmax(-1)
            m.rec.append((float(bits(p)), float(p.max()), float(cache["copy"][0, -1].sum()),
                          float(bits(drawn))))
        return lp

    m.forward = forward
    return m


def poem_row(text, rec):
    if len(text) != 1 + GEN_N or len(rec) != GEN_N:
        abort("unexpected poem length")
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    H, top1, copy, drawn = zip(*rec)
    return {"text": text, "distinct": len(set(bigrams)) / len(bigrams),
            "stanzas": text[1:].count("~"), "愛你": text.count("愛你"),
            "entropy": mean(H), "top1": mean(top1), "copy": mean(copy),
            "entropy_drawn": mean(drawn), "H_steps": H}


def untouched(m):
    ref = load()
    return m.W.keys() == ref.W.keys() and all(torch.equal(m.W[k], ref.W[k]) for k in ref.W)


def file_hash():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------- statistics (no scipy here) ----------
_T = {}


def t_crit(df, q=0.975):
    if df not in _T:
        c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

        def pdf(x):
            return c * (1 + x * x / df) ** (-(df + 1) / 2)

        def cdf(x, n=2000):
            h = x / n
            s = pdf(0) + pdf(x) + sum((4 if i % 2 else 2) * pdf(i * h) for i in range(1, n))
            return 0.5 + s * h / 3

        lo, hi = 0.0, 20.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if cdf(mid) < q else (lo, mid)
        _T[df] = (lo + hi) / 2
    return _T[df]


def sign_flip_p(d, total=100_000, chunk=10_000):
    d = torch.tensor(d, dtype=torch.float64)
    obs = float(d.mean().abs())
    g = torch.Generator().manual_seed(0)
    hits = 0
    for _ in range(total // chunk):
        signs = torch.randint(0, 2, (chunk, len(d)), generator=g).to(torch.float64) * 2 - 1
        hits += int(((signs @ d / len(d)).abs() >= obs - 1e-12).sum())
    return (1 + hits) / (1 + total)


def paired(d):
    """mean difference, 95% t interval, sign-flip p"""
    d = list(d)
    n, mu = len(d), mean(d)
    sd = math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1))
    half = t_crit(n - 1) * sd / math.sqrt(n)
    return mu, mu - half, mu + half, sign_flip_p(d)


def outcome(lo, hi, sign):
    if lo <= 0 <= hi:
        return "inconclusive" if sign else "no clear change"
    if not sign:
        return "changed"
    return "confirmed" if (lo > 0) == (sign > 0) else "contradicted"


def diffs(runs, a, b, metric, seeds):
    return [runs[b][s][metric] - runs[a][s][metric] for s in seeds]


def table(runs, seeds):
    cells = {}
    for cond in ABLATED:
        print(f"\n{cond} vs baseline (n={len(seeds)} seed pairs)"
              + ("  [control, no prediction]" if cond == "-L1H1" else ""))
        print("  metric     baseline  ablated     diff   95% interval         p_flip   predicted  outcome")
        for metric in METRICS:
            base = mean(runs["baseline"][s][metric] for s in seeds)
            abl = mean(runs[cond][s][metric] for s in seeds)
            mu, lo, hi, p = paired(diffs(runs, "baseline", cond, metric, seeds))
            sign = PREDICTED.get((metric, cond), 0)
            res = outcome(lo, hi, sign)
            cells[(metric, cond)] = res
            tag = " (PRIMARY)" if metric in PRIMARY_METRICS and cond in PRIMARY_ABLATIONS else ""
            pad = metric + " " * (9 - len(metric) - sum(ord(ch) > 0x2E80 for ch in metric))
            print(f"  {pad}  {base:8.3f} {abl:8.3f} {mu:+8.3f}   [{lo:+.3f}, {hi:+.3f}]   {p:.5f}"
                  f"   {({1: 'up', -1: 'down', 0: '-'})[sign]:9s}  {res}{tag}")
    return cells


def show(text):
    return text.replace("\n", "⏎")


def main():
    t0 = time.time()
    hash_before = file_hash()

    hdr("D06 — attention and copy ablations: setup")
    print(f"prompt '{PROMPT}', {GEN_N} characters per poem, temperature {TEMP}")
    print(f"primary corpus: seeds {PRIMARY[0]}..{PRIMARY[-1]} ({len(PRIMARY)} poems per condition)")
    print(f"replication corpus: seeds {FRESH[0]}..{FRESH[-1]} ({len(FRESH)} fresh poems per condition)")
    print("conditions: " + ", ".join(CONDITIONS))
    load()
    print(f"torch threads: {torch.get_num_threads()}")
    print(f"t critical values: df 19 -> {t_crit(19):.3f}, df 179 -> {t_crit(179):.3f}")

    # ---------- gates ----------
    hdr("GATES — is the re-implementation faithful, and do the switches do what they say?")
    stock = load()
    line_ids = torch.tensor([stock.encode(LINE)])
    long_ids = torch.tensor([stock.encode(poem(stock, 99, n=127))])

    print("fidelity: max abs log-prob difference, both switches off, vs stock m.forward (limit 1e-6)")
    for label, ids in ((f"fixed line, {line_ids.shape[1]} characters", line_ids),
                       (f"stock poem, {long_ids.shape[1]} characters", long_ids)):
        d = float((stock.forward(ids) - my_forward(stock, ids)).abs().max())
        print(f"  {label}: {d:.3e}  {'OK' if d < 1e-6 else 'FAIL'}")
        if not d < 1e-6:
            abort("re-implementation is not faithful")

    print("switches vs an independent route through stock m.forward, 128 characters (limit 1e-6)")
    for i in (0, 1):
        W2 = {k: v.clone() for k, v in stock.W.items()}
        W2[f"layers.1.heads.{i}.o"].zero_()
        cut = Daughter(W2, {"config": stock.c, "vocab": stock.vocab})
        d = float((cut.forward(long_ids) - my_forward(stock, long_ids, kill_head=(1, i))).abs().max())
        print(f"  -L1H{i} switch vs weight copy with that head's output matrix zeroed: {d:.3e}  "
              f"{'OK' if d < 1e-6 else 'FAIL'}")
        if not d < 1e-6:
            abort("head switch disagrees with the weight-copy route")
    cache = {}
    p_stock = stock.forward(long_ids, cache).exp()
    T = long_ids.shape[1]
    copied = torch.zeros_like(p_stock).scatter_add_(
        2, long_ids[:, None, :].expand(-1, T, -1), cache["copy"])
    rest = p_stock - copied
    rest = rest / rest.sum(-1, keepdim=True)
    d = float((rest - my_forward(stock, long_ids, kill_pointer=True).exp()).abs().max())
    print(f"  -pointer switch vs stock with the `copied` add skipped and renormalised "
          f"(probabilities): {d:.3e}  {'OK' if d < 1e-6 else 'FAIL'}")
    if not d < 1e-6:
        abort("pointer switch disagrees with the skip-the-add route")

    print("dead-switch guard: max abs log-prob change each switch causes on that input")
    ref = stock.forward(long_ids)
    for cond in ABLATED:
        d = float((ref - my_forward(stock, long_ids, **CONDITIONS[cond])).abs().max())
        print(f"  {cond}: {d:.2f}")
        if d < 1e-3:
            abort("a switch does nothing")

    # ---------- generation ----------
    hdr("GENERATION — fresh instance per condition, stock generate()")
    runs = {}
    for cond, kill in CONDITIONS.items():
        m = fresh(**kill)
        rows = {}
        for s in PRIMARY + FRESH:
            m.rec = []
            text = poem(m, s, n=GEN_N, temperature=TEMP, prompt=PROMPT)
            rows[s] = poem_row(text, m.rec)
        runs[cond] = rows
        ok = untouched(m)
        print(f"  {cond}: {len(rows)} poems; all {len(m.W)} weight tensors untouched: {ok}")
        if not ok:
            abort("weights changed in memory")
    same = [poem(stock, s, n=GEN_N, temperature=TEMP, prompt=PROMPT) == runs["baseline"][s]["text"]
            for s in PRIMARY]
    print(f"determinism: baseline text identical to common.poem() on {sum(same)} of {len(same)} seeds")
    if not all(same):
        abort("instrumented baseline diverges from stock")
    for cond in ABLATED:
        k = sum(runs[cond][s]["text"] == runs["baseline"][s]["text"] for s in PRIMARY)
        print(f"  {cond}: {k} of {len(PRIMARY)} poems identical to baseline")

    # ---------- primary ----------
    hdr("PRIMARY RESULT — seeds 1..20")
    cells = table(runs, PRIMARY)
    prim = [cells[(metric, cond)] for cond in PRIMARY_ABLATIONS for metric in PRIMARY_METRICS]
    c, x = prim.count("confirmed"), prim.count("contradicted")
    if c == 4:
        verdict = "SUPPORTED"
    elif c == 0 and x == 0:
        verdict = "NO STRUCTURE"
    elif x >= 1 and x >= c:
        verdict = "REFUTED"
    else:
        verdict = "PARTIALLY SUPPORTED"
    print("\nprimary cells:")
    for cond in PRIMARY_ABLATIONS:
        for metric in PRIMARY_METRICS:
            print(f"  {metric} under {cond}: {cells[(metric, cond)]}")
    print(f"confirmed {c}, contradicted {x}, inconclusive {4 - c - x} of 4 primary cells")
    print(f"PREREGISTERED VERDICT: {verdict}")

    # ---------- replication ----------
    hdr("REPLICATION — 180 fresh seeds (21..200), no weight in the verdict")
    rep = table(runs, FRESH)
    print("\nprimary run vs replication:")
    for cond in PRIMARY_ABLATIONS:
        for metric in METRICS:
            print(f"  {metric} under {cond}: {cells[(metric, cond)]} -> {rep[(metric, cond)]}")

    print("\nrepetition rate = 1 - distinct (share of bigrams already used earlier in the same poem):")
    for label, seeds in (("seeds 1..20", PRIMARY), ("seeds 21..200", FRESH)):
        rate = {cond: 1 - mean(runs[cond][s]["distinct"] for s in seeds) for cond in CONDITIONS}
        print(f"  {label}: " + ", ".join(f"{cond} {r:.3f}" for cond, r in rate.items())
              + f"; -pointer removes {100 * (1 - rate['-pointer'] / rate['baseline']):.0f}% of the repeats")

    # ---------- descriptive ----------
    hdr("OTHER PER-STEP NUMBERS (means)")
    for label, seeds in (("seeds 1..20", PRIMARY), ("seeds 21..200", FRESH)):
        print(f"{label}:  top-1 probability | copy budget | entropy in bits of what is sampled (temp 0.85)")
        for cond in CONDITIONS:
            r = [runs[cond][s] for s in seeds]
            print(f"  {cond:9s} {mean(q['top1'] for q in r):.3f} | {mean(q['copy'] for q in r):.3f} | "
                  f"{mean(q['entropy_drawn'] for q in r):.3f}")

    hdr("HEAD TO HEAD — -pointer minus -L1H0, paired by seed")
    for label, seeds in (("seeds 1..20", PRIMARY), ("seeds 21..200", FRESH)):
        print(f"{label}:")
        for metric in METRICS:
            mu, lo, hi, p = paired(diffs(runs, "-L1H0", "-pointer", metric, seeds))
            print(f"  {metric}: {mu:+.3f}  [{lo:+.3f}, {hi:+.3f}]  p_flip {p:.5f}")

    # ---------- same text ----------
    hdr("SAME-TEXT CHECK — every condition reads the baseline's 20 poems")
    lps = {}
    for cond, kill in CONDITIONS.items():
        m = fresh(**kill)
        lps[cond] = {s: m.forward(torch.tensor([m.encode(runs["baseline"][s]["text"])[:GEN_N]]))[0]
                     for s in PRIMARY}
    ent = {cond: {s: bits(lp.exp()) for s, lp in d.items()} for cond, d in lps.items()}
    gap = max(float((ent["baseline"][s] - torch.tensor(runs["baseline"][s]["H_steps"],
                                                       dtype=torch.float64)).abs().max())
              for s in PRIMARY)
    print(f"consistency: baseline same-text entropy vs entropy recorded while writing, "
          f"max abs diff {gap:.1e}")
    if gap > 1e-9:
        abort("same-text pass disagrees with generation")
    kl = {}
    print(f"baseline entropy: {mean(float(ent['baseline'][s].mean()) for s in PRIMARY):.3f} bits")
    for cond in ABLATED:
        d = [float(ent[cond][s].mean() - ent["baseline"][s].mean()) for s in PRIMARY]
        mu, lo, hi, p = paired(d)
        kl[cond] = []
        agree = []
        for s in PRIMARY:
            lb, la = lps["baseline"][s], lps[cond][s]
            kl[cond].append(float((lb.exp() * (lb - la)).sum(-1).mean() / math.log(2)))
            agree.append(float((lb.argmax(-1) == la.argmax(-1)).to(torch.float64).mean()))
        free = mean(diffs(runs, "baseline", cond, "entropy", PRIMARY))
        print(f"{cond}:")
        print(f"  same-text entropy change {mu:+.3f} bits  [{lo:+.3f}, {hi:+.3f}]  p_flip {p:.5f}")
        print(f"  free-running change was {free:+.3f}, so {free - mu:+.3f} comes from reading different text")
        print(f"  KL(baseline || ablated) {mean(kl[cond]):.3f} bits per character; "
              f"top-1 agreement {100 * mean(agree):.1f}%")
    mu, lo, hi, p = paired([a - b for a, b in zip(kl["-L1H0"], kl["-pointer"])])
    print(f"KL -L1H0 minus KL -pointer: {mu:+.3f}  [{lo:+.3f}, {hi:+.3f}]  p_flip {p:.5f}")

    # ---------- premise ----------
    hdr("PREMISE CHECK — where does L1H0 look?")
    cache = {}
    stock.forward(line_ids, cache)
    a = cache["layers.1.heads.0"][0]
    qs = list(range(20, a.shape[0]))
    got = [float(a[t, t - k]) for t in qs for k in (3, 4, 5)]
    print(f"evening 1's script on its {a.shape[0]}-character line, queries t >= 20: {len(qs)} query position")
    print(f"  mean weight per single offset within 3-5: {100 * mean(got):.1f}%")
    print(f"  total mass at offsets 3-5: {100 * sum(got) / len(qs):.1f}%")
    print("on the baseline's 20 poems, queries t >= 20 (60 per poem), total mass % by offset:")
    print("  head   " + "".join(f"{b[0]:>7s}" for b in BUCKETS) + "   on delimiters   right after one")
    k = torch.arange(GEN_N)[:, None] - torch.arange(GEN_N)[None, :]
    stats = {h: [[] for _ in BUCKETS] for h in HEADS}
    single = {h: [[] for _ in range(9)] for h in HEADS}
    on, after = {h: [] for h in HEADS}, {h: [] for h in HEADS}
    base_on, base_after = [], []
    for s in PRIMARY:
        text = runs["baseline"][s]["text"][:GEN_N]
        cache = {}
        stock.forward(torch.tensor([stock.encode(text)]), cache)
        is_d = torch.tensor([ch in DELIMS for ch in text], dtype=torch.float64)
        is_a = torch.cat([torch.zeros(1, dtype=torch.float64), is_d[:-1]])
        for t in range(20, GEN_N):
            base_on.append(float(is_d[:t + 1].mean()))
            base_after.append(float(is_a[:t + 1].mean()))
        for h in HEADS:
            a = cache[h][0]
            for b, (_, lo_k, hi_k) in enumerate(BUCKETS):
                stats[h][b].append(float((a * ((k >= lo_k) & (k <= hi_k)))[20:].sum(-1).mean()))
            for off in range(9):
                single[h][off].append(float((a * (k == off))[20:].sum(-1).mean()))
            on[h].append(float((a[20:] @ is_d).mean()))
            after[h].append(float((a[20:] @ is_a).mean()))
    for h in HEADS:
        print(f"  {SHORT[h]:6s} " + "".join(f"{100 * mean(v):7.1f}" for v in stats[h])
              + f"   {100 * mean(on[h]):12.1f}   {100 * mean(after[h]):14.1f}")
    print(f"  share of the visible characters:" + " " * 17
          + f"{100 * mean(base_on):12.1f}   {100 * mean(base_after):14.1f}")
    print("  L1H0 by single offset 0..8 (%): "
          + " ".join(f"{100 * mean(v):.1f}" for v in single["layers.1.heads.0"]))

    # ---------- anchors ----------
    hdr("ANCHORS — do we reproduce earlier runs?")
    b24 = [runs["baseline"][s] for s in range(1, 25)]
    print(f"D01 corpus (seeds 1..24): mean copy budget {mean(r['copy'] for r in b24):.3f} (D01: 0.261), "
          f"{sum(r['stanzas'] for r in b24)} stanza markers (D01: 93)")
    texts = [poem(stock, 0, n=GEN_N, temperature=TEMP, prompt=PROMPT)] \
        + [runs["baseline"][s]["text"] for s in range(1, 40)]
    pool = "".join(texts)
    big = [pool[i:i + 2] for i in range(len(pool) - 1)]
    print(f"evening 1 corpus (seeds 0..39 pooled): distinct bigrams {100 * len(set(big)) / len(big):.0f}% "
          f"(evening 1: 34%), 愛你 {pool.count('愛你') / 40:.1f} per poem (evening 1: 1.6), "
          f"'~' {pool.count('~') / 40:.1f} per poem counting the prompt (evening 1: about 5)")

    # ---------- exploratory ----------
    hdr("EXPLORATORY (not preregistered) — most common bigrams, all 200 seeds, count per poem")
    for cond in CONDITIONS:
        cnt = Counter(r["text"][i:i + 2] for r in runs[cond].values() for i in range(GEN_N))
        print(f"  {cond:9s} " + "  ".join(f"{show(b)} {n / 200:.2f}" for b, n in cnt.most_common(12)))

    # ---------- exploratory, added after the first run (PREREG deviations) ----------
    hdr("EXPLORATORY, added after seeing the primary result — is -pointer just more randomness?")
    print("intact model run hotter vs -pointer at 0.85, seeds 21..200")
    ptr = runs["-pointer"]
    print(f"  -pointer at 0.85: sampled entropy {mean(ptr[s]['entropy_drawn'] for s in FRESH):.3f} bits, "
          f"distinct {mean(ptr[s]['distinct'] for s in FRESH):.3f}")
    print("  intact model   sampled entropy   distinct   -pointer minus intact, distinct")
    m = fresh()
    for temp in (0.85, 0.90, 0.95, 1.00, 1.05):
        m.temp = temp
        hot = {}
        for s in FRESH:
            m.rec = []
            hot[s] = poem_row(poem(m, s, n=GEN_N, temperature=temp, prompt=PROMPT), m.rec)
        mu, lo, hi, p = paired([ptr[s]["distinct"] - hot[s]["distinct"] for s in FRESH])
        print(f"  temp {temp:.2f}      {mean(hot[s]['entropy_drawn'] for s in FRESH):.3f}             "
              f"{mean(hot[s]['distinct'] for s in FRESH):.3f}      {mu:+.3f}  [{lo:+.3f}, {hi:+.3f}]  "
              f"p_flip {p:.5f}")

    hdr("EXPLORATORY, added after seeing the primary result — why does 愛你 go up?")
    print("every condition reads the same 200 baseline poems")
    ai, ni = stock.id["愛"], stock.id["你"]
    H, per_poem = {}, {}
    for cond, kill in CONDITIONS.items():
        m = fresh(**kill)
        p_ai, p_ni, H[cond], per_poem[cond] = [], [], {}, {}
        for s in PRIMARY + FRESH:
            ids = m.encode(runs["baseline"][s]["text"])[:GEN_N]
            pr = m.forward(torch.tensor([ids]))[0].exp()
            H[cond][s] = float(bits(pr).mean())
            p_ai.append(float(pr[:, ai].mean()))
            here = [float(pr[t, ni]) for t in range(GEN_N) if ids[t] == ai]
            p_ni += here
            per_poem[cond][s] = (p_ai[-1], mean(here) if here else None)
        print(f"  {cond:9s} P(愛) per step {100 * mean(p_ai):.2f}%   "
              f"P(你 | she just wrote 愛) {100 * mean(p_ni):.1f}%  ({len(p_ni)} places)")
    for cond in ABLATED:
        for j, what in enumerate(("P(愛) per step", "P(你 | she just wrote 愛)")):
            d = [100 * (per_poem[cond][s][j] - per_poem["baseline"][s][j])
                 for s in PRIMARY + FRESH if per_poem["baseline"][s][j] is not None]
            mu, lo, hi, p = paired(d)
            print(f"  {cond}, change in {what}, averaged by poem: {mu:+.2f} points  "
                  f"[{lo:+.2f}, {hi:+.2f}]  p_flip {p:.5f}  ({len(d)} poems)")
    print("same-text entropy change on the 180 fresh poems:")
    for cond in ABLATED:
        mu, lo, hi, p = paired([H[cond][s] - H["baseline"][s] for s in FRESH])
        print(f"  {cond}: {mu:+.3f} bits  [{lo:+.3f}, {hi:+.3f}]  p_flip {p:.5f}")

    hdr("EXPLORATORY, added after seeing the primary result — L1H0 by what she just wrote")
    print("baseline's 20 poems, queries t >= 20, total mass % by offset:")
    print("  query on      n   " + "".join(f"{b[0]:>7s}" for b in BUCKETS))
    for label, full_stop in (("。", True), ("other", False)):
        got = [[] for _ in BUCKETS]
        for s in PRIMARY:
            text = runs["baseline"][s]["text"][:GEN_N]
            cache = {}
            stock.forward(torch.tensor([stock.encode(text)]), cache)
            a = cache["layers.1.heads.0"][0]
            for t in range(20, GEN_N):
                if (text[t] == "。") == full_stop:
                    for b, (_, lo_k, hi_k) in enumerate(BUCKETS):
                        got[b].append(float(sum(a[t, t - o] for o in range(lo_k, min(hi_k, t) + 1))))
        pad = label + " " * (7 - len(label) - sum(ord(ch) > 0x2E80 for ch in label))
        print(f"  {pad}   {len(got[0]):5d}   " + "".join(f"{100 * mean(v):7.1f}" for v in got))

    hdr("SAMPLES — seeds 1..3")
    for s in (1, 2, 3):
        for cond in CONDITIONS:
            r = runs[cond][s]
            print(f"seed {s} {cond:9s} distinct {r['distinct']:.3f} entropy {r['entropy']:.3f}  {show(r['text'])}")
        print()

    print(f"weights file unchanged on disk: {file_hash() == hash_before}")
    print(f"finished in {time.time() - t0:.0f} s")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the lane's run command
        sys.exit(1)
