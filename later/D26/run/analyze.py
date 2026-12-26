"""D26 — 愛 vs 疼: which tenderness did she learn? (run 20261224-wave4-D26).

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed
here. Deterministic: same weights and seeds give the same output.
"""
import gzip
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
sys.path.insert(0, os.path.dirname(RUNS))
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

T0 = time.time()
SMOKE = bool(os.environ.get("D26_SMOKE"))  # tiny sizes, only to find crashes
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEED, BOOT = 20261224, 50 if SMOKE else 2000
CHUNK, SMALL, PLACES = (4, 2, 8) if SMOKE else (200, 100, 300)
MAIN = ("smoke-a.gz", 26000001, 500, 0.85) if SMOKE else ("corpus.jsonl.gz", 26000001, 20000, 0.85)
WARM = ("smoke-b.gz", 26100001, 250, 1.0) if SMOKE else ("corpus-t1.jsonl.gz", 26100001, 10000, 1.0)
D08, D12, D13, D15, D18 = (os.path.join(RUNS, r) for r in (
    "20261224-wave2-D08", "20261224-wave2-D12", "20261224-wave2-D13", "20261224-wave2-D15", "20261224-wave3-D18"))

m = load(threads=1)
V, N, ID = m.vocab, len(m.vocab), m.id
TENG, LOVE, YOU, ME, HEART = (ID[c] for c in "疼愛你我心")
D = m.W["descriptors"]


def of(s):
    return torch.tensor([ID[c] for c in s])


BODY_S, PRON_S, BODY5_S = "頭心手身眼髮", "我你妳", "頭手身眼髮"
PERSON_S, ASPECT_S = "你妳我他她吾汝君自人誰兒女童姊姐娘妹", "了著過"
BREAK_S = "~。，？！\n "
CLOSE_S = BREAK_S + "了嗎呢啊呀嘛吧啦麼"
FAMILY_S, HURT_S = "家姐姊娘妹兒女童", "碎離逢淚落秋別寂舊冷"
BODY, PRON, BODY5, PERSON, ASPECT, BREAK, CLOSE, FAMILY, HURT = map(
    of, (BODY_S, PRON_S, BODY5_S, PERSON_S, ASPECT_S, BREAK_S, CLOSE_S, FAMILY_S, HURT_S))
CHERISH, ACHE, UNCLEAR, NONE = 0, 1, 2, 3
SENSES = ("CHERISH", "ACHE", "UNCLEAR")


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def text(ids_):
    return "".join(show(int(i)) for i in ids_)


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


def pc(x):
    return f"{100 * x:.1f}%"


def span(ci, f=pc):
    return f"[{f(ci[0])}, {f(ci[1])}]"


def quant(xs):
    q = torch.tensor(xs, dtype=torch.float64)
    return float(q.quantile(0.025)), float(q.quantile(0.975))


# ---------- the generator (D08's, with the temperature as an argument) ----------
HALF, SCALE = m.c["width"] // 2, m.c["width"] ** 0.5
HEADS = [f"layers.{l}.heads.{h}" for l in range(m.c["layers"]) for h in range(m.c["heads"])]


@torch.no_grad()
def fast_poems(seeds, n=80, temp=0.85):
    """generate("~", n, temp, seed) for many seeds at once, keeping keys and values.
    Same arithmetic as daughter.py, one position at a time; valid while n < 128."""
    B, W_ = len(seeds), m.W
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    out = torch.zeros(B, n + 1, dtype=torch.long)
    keys = {k: torch.zeros(B, n, 2 * HALF, dtype=torch.float64) for k in HEADS + ["pointer"]}
    vals = {k: torch.zeros(B, n, 2 * HALF, dtype=torch.float64) for k in HEADS}
    before = {k: torch.zeros(B, HALF, dtype=torch.float64) for k in keys}

    def score(h, name, index, t):
        k = h @ W_[name + ".k"].T
        keys[name][:, t, :HALF], keys[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = h @ W_[name + ".q"].T
        return (keys[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / SCALE + W_[f"position.{index}"][t, :t + 1]

    for t in range(n):
        x = m.embed[out[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(m.c["heads"]):
                name = f"layers.{l}.heads.{i}"
                a = score(h, name, i, t).softmax(-1)
                vals[name][:, t] = h @ W_[name + ".v"].T
                add = add + (a[:, None] @ vals[name][:, :t + 1])[:, 0] @ W_[name + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W_[f"layers.{l}.first"].T).relu() @ W_[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ m.unembed.T + W_["bias"][t], score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
        lp = both[:, :N].scatter_add(1, out[:, :t + 1], both[:, N:]).log()
        lp[:, 1] = -torch.inf
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            out[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return out


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return torch.tensor([m.encode(json.loads(line)) for line in f])


def corpus(name, first, count, temp):
    """Written once, reused by later runs."""
    path = os.path.join(RUN, name)
    if not os.path.exists(path):
        made = []
        for s in range(first, first + count, 250):
            made.append(fast_poems(list(range(s, s + 250)), temp=temp))
            print(f"{name}: {s + 250 - first} poems, {time.time() - T0:.0f} s", file=sys.stderr)
        with open(path + ".part", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in torch.cat(made).tolist():
                f.write((json.dumps(m.decode(r), ensure_ascii=False) + "\n").encode("utf8"))
        os.replace(path + ".part", path)
    M = read_gz(path)
    assert M.shape == (count, 81) and not bool((M == 1).any())
    return M


# ---------- counting ----------
class Corpus:
    def __init__(self, M):
        self.M, self.P = M, len(M)
        self.pad = torch.cat([M, torch.full((len(M), 2), -1)], 1)

    def occ(self, c, first=False):
        """Every c she wrote: poem, position, the character before, the two after (-1 = none)."""
        i, t = (self.M[:, 1:] == c).nonzero(as_tuple=True)
        t = t + 1
        if first and len(i):
            keep = torch.ones(len(i), dtype=torch.bool)
            keep[1:] = i[1:] != i[:-1]
            i, t = i[keep], t[keep]
        return i, t, self.pad[i, t - 1], self.pad[i, t + 1], self.pad[i, t + 2]


def sense(p, n, n2):
    """The preregistered rule: 1 ache after a body part, 2 cherish with someone after it,
    3 ache after 心 or before a close with nobody in front, 4 unclear."""
    out = torch.full_like(p, UNCLEAR)
    out[(p == HEART) | (torch.isin(n, CLOSE) & ~torch.isin(p, PERSON))] = ACHE
    out[torch.isin(n, PERSON) | (torch.isin(n, ASPECT) & torch.isin(n2, PERSON)) | (n == LOVE)] = CHERISH
    out[torch.isin(p, BODY5)] = ACHE
    out[n < 0] = NONE
    return out


class Table:
    """Per-poem counts, so that every share and its interval come from the same resamples."""

    def __init__(self, P):
        self.P, self.names, self.cols = P, [], []

    def add(self, name, poems, mask=None):
        w = torch.ones(len(poems), dtype=torch.float64) if mask is None else mask.double()
        self.names.append(name)
        self.cols.append(torch.zeros(self.P, dtype=torch.float64).index_add_(0, poems, w))

    def sums(self):
        return dict(zip(self.names, torch.stack(self.cols, 1).sum(0).tolist()))

    def ci(self, *fns):
        g, M = torch.Generator().manual_seed(SEED), torch.stack(self.cols, 1)
        res = [[] for _ in fns]
        for _ in range(BOOT):
            w = torch.bincount(torch.randint(self.P, (self.P,), generator=g), minlength=self.P).double()
            s = dict(zip(self.names, (w @ M).tolist()))
            for r, f in zip(res, fns):
                r.append(f(s))
        return [quant(r) for r in res]


def fill(C, first=False):
    tb = Table(C.P)
    for tag, c in (("t", TENG), ("l", LOVE)):
        i, t, p, n, n2 = C.occ(c, first)
        s = sense(p, n, n2)
        tb.add(tag + "_all", i)
        for name, S in (("body", BODY), ("pron", PRON), ("break", BREAK)):
            tb.add(f"{tag}_{name}", i, torch.isin(p, S))
        tb.add(tag + "_heart", i, p == HEART)
        tb.add(tag + "_next", i, n >= 0)
        tb.add(tag + "_you", i, n == YOU)
        tb.add(tag + "_person", i, torch.isin(n, PERSON))
        for name, k in (("cherish", CHERISH), ("ache", ACHE), ("unclear", UNCLEAR)):
            tb.add(f"{tag}_{name}", i, s == k)
    return tb


def freq(x):
    return torch.bincount(x, minlength=N).double() / len(x)


def js(P, Q):
    """Jensen-Shannon divergence in bits."""
    A_ = (P + Q) / 2

    def kl(Z):
        k = Z > 0
        return float((Z[k] * (Z[k] / A_[k]).log2()).sum())

    return (kl(P) + kl(Q)) / 2


def median(xs):
    return float(torch.tensor(list(xs), dtype=torch.float64).quantile(0.5))


def closeness(C, chunk, first=False):
    """How unlike 愛's surroundings are each character's? Same-size chunks for everyone."""
    ref, res = {}, {}
    for c in [LOVE] + [i for i in range(2, N) if i != LOVE]:
        _, _, p, n, _ = C.occ(c, first)
        n = n[n >= 0]
        if len(n) < chunk:
            continue
        for side, x in (("after", n), ("before", p)):
            if c == LOVE:
                ref[side] = freq(x)
            parts = [x[i:i + chunk] for i in range(0, min(len(x), 40 * chunk) - chunk + 1, chunk)]
            res.setdefault(c, {})[side] = sum(js(freq(q), ref[side]) for q in parts) / len(parts)
    if TENG not in res:
        blocked(f"fewer than {chunk} 疼 with a next character in this corpus")
    floor = res.pop(LOVE)
    out = {"K": len(res), "floor": floor, "res": res}
    for side in ("after", "before"):
        out[side] = sorted(res, key=lambda c: res[c][side])
        out["rank_" + side] = out[side].index(TENG) + 1
    out["cut"] = 0.05 * out["K"]
    out["pass"] = out["rank_after"] <= out["cut"] and out["rank_before"] <= out["cut"]
    return out


def three(C, chunk, first=False, role=True):
    """T1, T2, T3 on one corpus."""
    s = fill(C, first).sums()
    r = {"s": s, "T1": s["t_cherish"] >= 2 / 3 * s["t_next"], "T2": s["t_pron"] >= 3 * s["t_body"]}
    if role:
        r["near"] = closeness(C, chunk, first)
        r["T3"] = r["near"]["pass"]
    return r


def yes(b):
    return "HOLDS" if b else "FAILS"


def over(a, b):
    """a / b, with half a count in place of an empty denominator."""
    return a / max(b, 0.5)


# ---------- gates and corpora ----------
hdr("0. GATES AND CORPORA")
sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
if sha != SHA:
    blocked("weights sha256 mismatch")
print(f"gate: weights sha256 {sha[:8]}...{sha[-5:]} OK")
with open(os.path.join(D08, "corpus.jsonl"), encoding="utf8") as f:
    stock = [json.loads(line) for line in f][: 250 if SMOKE else 1000]
same = 0
for k in range(0, len(stock), 250):
    part = fast_poems([r["seed"] for r in stock[k:k + 250]])
    same += sum(m.decode(a.tolist()) == r["text"] for a, r in zip(part, stock[k:k + 250]))
if same != len(stock):
    blocked(f"the cached generator reproduces only {same} of {len(stock)} of D08's stock poems")
print(f"gate: cached generator reproduces {same} of {len(stock)} of D08's stock poems, character for character OK")
C = Corpus(corpus(*MAIN))
probe = [(k * 997) % MAIN[2] for k in range(2 if SMOKE else 20)]
hits = sum(poem(m, MAIN[1] + k) == m.decode(C.M[k].tolist()) for k in probe)
if hits != len(probe):
    blocked(f"only {hits} of {len(probe)} poems of the new range match the stock generator")
print(f"gate: {hits} of {len(probe)} poems of the new range match the stock generator OK")
C08 = Corpus(read_gz(os.path.join(D08, "corpus-fresh.jsonl.gz")))
s08 = fill(C08).sums()
r08 = [f"{s08[t + '_you'] / s08[t + '_next']:.0%}" for t in "tl"]
if r08 != ["67%", "69%"]:
    blocked(f"followed by 你 on D08's corpus: 疼 {r08[0]}, 愛 {r08[1]}; D08 has 67% and 69%")
print(f"gate: on D08's {C08.P} poems 疼 is followed by 你 {r08[0]} of the time, 愛 {r08[1]}, as D08 printed OK")
s = fill(C).sums()
wrote = C.P * 80
print(f"corpus: {C.P} poems, seeds {MAIN[1]}..{MAIN[1] + MAIN[2] - 1}, temp {MAIN[3]}, {wrote} characters she wrote")
print(f"疼 {int(s['t_all'])} times ({1000 * s['t_all'] / wrote:.2f} per 1000 characters, in "
      f"{int((C.M[:, 1:] == TENG).any(1).sum())} poems), {int(s['t_next'])} with a next character")
print(f"愛 {int(s['l_all'])} times ({1000 * s['l_all'] / wrote:.2f} per 1000 characters, in "
      f"{int((C.M[:, 1:] == LOVE).any(1).sum())} poems), {int(s['l_next'])} with a next character")

print(f"brackets below: 95% intervals from {BOOT} resamples of whole poems (in S4, S9 and X3 of the places, one per poem)")

# ---------- primary ----------
hdr("1. PRIMARY — T1, T2, T3 AND THE VERDICT")
tb, main = fill(C), three(C, CHUNK)
ci = tb.ci(lambda z: z["t_cherish"] / z["t_next"], lambda z: z["t_ache"] / z["t_next"],
           lambda z: z["t_unclear"] / z["t_next"], lambda z: over(z["t_pron"], z["t_body"]),
           lambda z: z["t_pron"] / z["t_all"], lambda z: z["t_body"] / z["t_all"])
sh = {k: s["t_" + k] / s["t_next"] for k in ("cherish", "ache", "unclear")}
size = "a trace" if sh["ache"] < 0.05 else "a minority" if sh["ache"] <= 0.20 else "a second sense in its own right"
print(f"T1 affection dominates: of {int(s['t_next'])} 疼, CHERISH {pc(sh['cherish'])} {span(ci[0])}, "
      f"ACHE {pc(sh['ache'])} {span(ci[1])}, UNCLEAR {pc(sh['unclear'])} {span(ci[2])}")
print(f"   counts {int(s['t_cherish'])} / {int(s['t_ache'])} / {int(s['t_unclear'])}; needs CHERISH >= 66.7% -> {yes(main['T1'])}")
print(f"   the aching sense is {size} (under 5% a trace, 5 to 20% a minority, over 20% a second sense)")
print(f"T2 not the body: before 疼 a pronoun {pc(s['t_pron'] / s['t_all'])} {span(ci[4])}, a body part "
      f"{pc(s['t_body'] / s['t_all'])} {span(ci[5])}; ratio {over(s['t_pron'], s['t_body']):.2f} "
      f"{span(ci[3], lambda x: f'{x:.2f}')}")
print(f"   needs a ratio >= 3 -> {yes(main['T2'])}")
nr = main["near"]
print(f"T3 愛's role: among {nr['K']} characters written at least {CHUNK} times, 疼's surroundings rank "
      f"{nr['rank_after']} (after) and {nr['rank_before']} (before) by likeness to 愛's")
print(f"   needs both within the closest 5% ({nr['cut']:.1f}) -> {yes(main['T3'])}")
if s["t_all"] < 200 and not SMOKE:
    verdict = "NO STRUCTURE"
elif s["t_ache"] >= s["t_cherish"]:
    verdict = "REFUTED"
elif main["T1"] and main["T2"] and main["T3"]:
    verdict = "SUPPORTED"
elif s["t_cherish"] >= 2 * s["t_ache"]:
    verdict = "PARTIALLY SUPPORTED"
else:
    verdict = "NO STRUCTURE"
print(f"VERDICT: {verdict} ({sum((main['T1'], main['T2'], main['T3']))} of 3 tests hold)")

print("\nT3 in detail (divergence in bits, 0 = the same, 1 = nothing in common):")
for side in ("after", "before"):
    vals = nr["res"]
    print(f"   {side}: " + " · ".join(f"{show(c)} {vals[c][side]:.2f}" for c in nr[side][:12])
          + f"   (疼 {vals[TENG][side]:.3f}, median {median(v[side] for v in vals.values()):.2f}, "
            f"愛 against itself {nr['floor'][side]:.3f})")

hdr("2. HOW EASY ARE THE BARS? every character written at least "
    f"{CHUNK} times ({nr['K'] + 1} with 愛)")
B = torch.bincount(C.M[:, :-1].flatten() * N + C.M[:, 1:].flatten(), minlength=N * N).view(N, N).double()
pool = [LOVE] + sorted(nr["res"])
prev_n, next_n = B.sum(0), B.sum(1)
p_body, p_pron = B[BODY].sum(0) / prev_n, B[PRON].sum(0) / prev_n
n_pers, n_you = B[:, PERSON].sum(1) / next_n, B[:, YOU] / next_n
ok2 = [c for c in pool if p_pron[c] > 0 and p_pron[c] >= 3 * p_body[c]]
okp = sorted((c for c in pool if n_pers[c] >= 2 / 3), key=lambda c: -float(n_pers[c]))
exa = [c for c in pool if 1 - p_body[c] >= 0.70]
exb = [c for c in pool if n_you[c] >= 0.5 * n_you[LOVE]]
print(f"T2's rule (pronoun before at least 3 times as often as a body part): {len(ok2)} of {len(pool)} pass")
print(f"a PERSON right after it at least 2/3 of the time: {len(okp)} pass: "
      + " · ".join(f"{show(c)} {pc(n_pers[c])}" for c in okp))
print(f"the dispatch's example: {len(exa)} pass 'not a body part before it, 70%'; {len(exb)} pass 'P(你 next) at "
      f"least half of 愛's'; {len(set(exa) & set(exb))} pass both: {text(sorted(set(exa) & set(exb), key=lambda c: -float(n_you[c])))}")
print("most often followed by 你: " + " · ".join(
    f"{show(c)} {pc(n_you[c])}" for c in sorted(pool, key=lambda c: -float(n_you[c]))[:12]))

hdr("3. FRAGILE? the same three tests elsewhere")


def line(lab, r):
    z = r["s"]
    out = (f"{lab}: {int(z['t_all'])} 疼, {int(z['l_all'])} 愛; CHERISH {pc(z['t_cherish'] / z['t_next'])}, ACHE "
           f"{pc(z['t_ache'] / z['t_next'])}, UNCLEAR {pc(z['t_unclear'] / z['t_next'])} -> T1 {yes(r['T1'])}; pronoun "
           f"{pc(z['t_pron'] / z['t_all'])}, body {pc(z['t_body'] / z['t_all'])}, ratio "
           f"{over(z['t_pron'], z['t_body']):.2f} -> T2 {yes(r['T2'])}")
    if "near" in r:
        q = r["near"]
        out += f"; ranks {q['rank_after']} and {q['rank_before']} of {q['K']} -> T3 {yes(r['T3'])}"
    return out + (f"; P(你 next) 疼 {pc(z['t_you'] / z['t_next'])}, 愛 {pc(z['l_you'] / z['l_next'])}, ratio "
                  f"{z['t_you'] / z['t_next'] / (z['l_you'] / z['l_next']):.2f}")


CT = Corpus(corpus(*WARM))
other = {"first 疼 and first 愛 of each poem": three(C, SMALL, first=True),
         f"{CT.P} poems at temperature {WARM[3]} (seeds {WARM[1]}..{WARM[1] + WARM[2] - 1})": three(CT, SMALL),
         f"D08's {C08.P} poems": three(C08, CHUNK, role=False)}
print(line("main corpus", main))
flips = []
for lab, r in other.items():
    print(line(lab, r))
    flips += [f"{k} on {lab}" for k in ("T1", "T2", "T3") if k in r and r[k] != main[k]]
print(f"tests that flip: {'; '.join(flips) or 'none'}")

# ---------- S1 ----------
hdr("S1. WHAT STANDS BEFORE, WHAT COMES AFTER")
f1 = [(lambda z, t=t, k=k: z[f"{t}_{k}"] / z[f"{t}_all"]) for t in "tl" for k in ("body", "pron", "break")]
f2 = [(lambda z, t=t: (z[f"{t}_all"] - z[f"{t}_body"] - z[f"{t}_pron"]) / z[f"{t}_all"]) for t in "tl"]
f3 = [(lambda z, t=t, k=k: z[f"{t}_{k}"] / z[f"{t}_next"]) for t in "tl" for k in ("you", "person")]
f4 = [lambda z: (z["t_you"] / z["t_next"]) / (z["l_you"] / z["l_next"])]
c1 = tb.ci(*f1, *f2, *f3, *f4)
for j, (t, ch) in enumerate((("t", "疼"), ("l", "愛"))):
    a = s[t + "_all"]
    print(f"before {ch} (n {int(a)}): body part {pc(s[t + '_body'] / a)} {span(c1[3 * j])}, pronoun "
          f"{pc(s[t + '_pron'] / a)} {span(c1[3 * j + 1])}, other {pc((a - s[t + '_body'] - s[t + '_pron']) / a)} "
          f"{span(c1[6 + j])} (a break {pc(s[t + '_break'] / a)})")
    print(f"   body parts without 心: {pc((s[t + '_body'] - s[t + '_heart']) / a)}; 心 alone {pc(s[t + '_heart'] / a)}")
for j, (t, ch) in enumerate((("t", "疼"), ("l", "愛"))):
    print(f"after {ch} (n {int(s[t + '_next'])}): P(你) {pc(s[t + '_you'] / s[t + '_next'])} {span(c1[8 + 2 * j])}, a person "
          f"{pc(s[t + '_person'] / s[t + '_next'])} {span(c1[9 + 2 * j])}")
print(f"P(你|疼) / P(你|愛) = {f4[0](s):.3f} {span(c1[12], lambda x: f'{x:.3f}')}")


def top(x, k=10):
    f = torch.bincount(x, minlength=N)
    k = min(k, int((f > 0).sum()))
    return "nothing" if not len(x) else " · ".join(f"{show(j)} {pc(int(f[j]) / len(x))}" for j in f.argsort(descending=True, stable=True)[:k].tolist())


occ = {c: C.occ(c) for c in (TENG, LOVE)}
for c in (TENG, LOVE):
    _, _, p, n, _ = occ[c]
    print(f"top 10 before {V[c]}: {top(p)}")
    print(f"top 10 after {V[c]}:  {top(n[n >= 0])}")
for c in (TENG, LOVE):
    i, t, p, n, n2 = occ[c]
    print(f"before {V[c]}, split by character: " + " · ".join(
        f"{show(x)} {int((p == x).sum())}" for x in torch.cat([PRON, BODY]).tolist()))

hdr("S2. CORRECTED FOR HOW COMMON THE NEIGHBOUR IS (times likelier than before an average character)")
base = prev_n * 0 + B.sum(1) / B.sum()
for lab, S in (("pronouns", PRON), ("body parts", BODY)):
    print(f"{lab}: " + " · ".join(
        f"{show(x)}{V[TENG]} {float(B[x, TENG] / prev_n[TENG] / base[x]):.2f} ({show(x)}愛 "
        f"{float(B[x, LOVE] / prev_n[LOVE] / base[x]):.2f})" for x in S.tolist()))
    print(f"   together: 疼 {float(B[S, TENG].sum() / prev_n[TENG] / base[S].sum()):.2f}, 愛 "
          f"{float(B[S, LOVE].sum() / prev_n[LOVE] / base[S].sum()):.2f}; before an average character "
          f"{pc(float(base[S].sum()))}")

hdr("S3. 心疼")
i, t, p, n, n2 = occ[TENG]
h = (p == HEART) & (n >= 0)
hp = torch.isin(n[h], PERSON)
print(f"心疼 {int(h.sum())} times with a next character ({pc(float(h.sum() / (n >= 0).sum()))} of all 疼); a person follows "
      f"{pc(float(hp.double().mean()))} (needs >= 50%) -> {yes(float(hp.double().mean()) >= 0.5)}")
print(f"   after 心疼: {top(n[h], 8)}")
print(f"   頭 手 身 眼 髮 before 疼: {int(torch.isin(p, BODY5).sum())} times in all; after them: "
      + top(n[torch.isin(p, BODY5) & (n >= 0)], 6))
print(f"   sense counts without the 心 cases: " + ", ".join(
    f"{SENSES[k]} {pc(float((sense(p, n, n2)[(n >= 0) & ~h] == k).double().mean()))}" for k in range(3)))

# ---------- S4 ----------
hdr("S4. DOES SHE KNOW THE OTHER SENSE? the character before is swapped, the rest of the text is hers")


def draw(ok, count, seed):
    """One random 疼 per poem, out of those where ok is true."""
    pi, pt = occ[TENG][0][ok], occ[TENG][1][ok]
    order = torch.rand(len(pi), generator=torch.Generator().manual_seed(seed)).argsort().tolist()
    seen, out = set(), []
    for k in order:
        if int(pi[k]) not in seen:
            seen.add(int(pi[k]))
            out.append((int(pi[k]), int(pt[k])))
        if len(out) == count:
            break
    return out


places = draw((occ[TENG][1] >= 2) & (occ[TENG][1] <= 79), PLACES, SEED)
fronts = PRON.tolist() + BODY5.tolist() + [HEART]
P4 = torch.zeros(len(places), len(fronts), 2, 3, dtype=torch.float64)
with torch.no_grad():
    for a, (pi, pt) in enumerate(places):
        batch = C.M[pi, :pt + 1].repeat(2 * len(fronts), 1)
        batch[:, -2] = torch.tensor(fronts).repeat_interleave(2)
        batch[:, -1] = torch.tensor([TENG, LOVE]).repeat(len(fronts))
        q = m.forward(batch)[:, -1].exp()
        if a < 3:
            worst = max(float((m.forward(batch[r:r + 1])[0, -1].exp() - q[r]).abs().max()) for r in (0, 7, 17))
            if worst > 1e-9:
                blocked(f"batched forward differs from single forwards by {worst:.1e}")
        P4[a] = torch.stack([q[:, PERSON].sum(1), q[:, YOU], q[:, CLOSE].sum(1)], 1).view(len(fronts), 2, 3)
print(f"{len(places)} places, one per poem; odds of the next character at temperature 1")
print("   in front   after 疼: a person / 你 / a close      after 愛: a person / 你 / a close")
for k, x in enumerate(fronts):
    a_, b_ = P4[:, k, 0].mean(0), P4[:, k, 1].mean(0)
    print(f"   {show(x)}          {pc(a_[0])} / {pc(a_[1])} / {pc(a_[2])}            {pc(b_[0])} / {pc(b_[1])} / {pc(b_[2])}")


def drops(w):
    """drop(疼), drop(愛) and their ratio for one weighting of the places."""
    z = (w[:, None, None] * P4[..., 0]).sum(0) / w.sum()
    d = [float(z[3:8, k].mean() / z[:3, k].mean()) for k in (0, 1)]
    return d + [d[0] / d[1]]


d4 = drops(torch.ones(len(places), dtype=torch.float64))
g = torch.Generator().manual_seed(SEED)
bs = [drops(torch.bincount(torch.randint(len(places), (len(places),), generator=g), minlength=len(places)).double())
      for _ in range(BOOT)]
b4 = [quant([b[k] for b in bs]) for k in range(3)]
two = [lambda x: f"{x:.2f}"]
print("a person next, after a body part (頭 手 身 眼 髮) relative to after a pronoun: "
      f"疼 {d4[0]:.2f} {span(b4[0], two[0])}, 愛 {d4[1]:.2f} {span(b4[1], two[0])}, 疼 against 愛 {d4[2]:.2f} {span(b4[2], two[0])}")
knows = d4[0] <= 0.5 and d4[2] <= 0.75 and b4[2][1] < 1
print(f"   needs drop(疼) <= 0.50 and 疼 against 愛 <= 0.75, interval below 1 -> "
      f"{'she knows the aching sense' if knows else 'no sign that a body part switches the sense'}")

# ---------- S5 ----------
hdr("S5. WHOSE TENDERNESS?")


def around(S, w):
    hit = torch.isin(C.M, S)
    if w is None:
        return hit.any(1, keepdim=True).expand_as(hit)
    out = torch.zeros_like(hit)
    for k in range(1, w + 1):
        out[:, k:] |= hit[:, :-k]
        out[:, :-k] |= hit[:, k:]
    return out


for lab, S in (("family (" + FAMILY_S + ")", FAMILY), ("hurt (" + HURT_S + ")", HURT)):
    print(lab)
    for w in (10, 5, None):
        A_ = around(S, w)
        t5 = Table(C.P)
        for tag, c in (("t", TENG), ("l", LOVE)):
            i5, p5 = occ[c][0], occ[c][1]
            t5.add(tag + "n", i5)
            t5.add(tag + "k", i5, A_[i5, p5])
        z = t5.sums()
        fr = lambda z: (z["tk"] / z["tn"]) / (over(z["lk"], z["ln"]) or 1e-9)  # noqa: E731
        c5 = t5.ci(fr)[0]
        word = ("leans that way" if fr(z) >= 1.5 and c5[0] > 1 else "does not lean that way" if c5[1] < 1.5 else "undecided")
        print(f"   {'within ' + str(w) if w else 'whole poem'}: 疼 {pc(z['tk'] / z['tn'])}, 愛 {pc(z['lk'] / z['ln'])}, "
              f"ratio {fr(z):.2f} {span(c5, two[0])}" + (f" -> {word}" if w == 10 else ""))
    A_ = around(S, 10)
    per = []
    for x in S.tolist():
        a_ = around(torch.tensor([x]), 10)
        per.append((x, *(float(a_[occ[c][0], occ[c][1]].double().mean()) for c in (TENG, LOVE))))
    print("   each within 10 (疼 / 愛): " + " · ".join(f"{show(x)} {pc(a)} / {pc(b)}" for x, a, b in per))

hdr("S6. WHO GIVES, WHO GETS")
for c in (TENG, LOVE):
    _, _, p, n, _ = occ[c]
    tri = {(x, y): int(((p == x) & (n == y)).sum()) for x in PRON.tolist() for y in PRON.tolist()}
    print(f"{V[c]}: " + " · ".join(f"{V[x]}{V[c]}{V[y]} {k}" for (x, y), k in sorted(tri.items(), key=lambda a: -a[1]) if k))
    to_you = int(((n == YOU) | (n == ID['妳'])).sum())
    to_me = int((n == ME).sum())
    print(f"   goes to 你 or 妳 {pc(to_you / int((n >= 0).sum()))}, to 我 {pc(to_me / int((n >= 0).sum()))} "
          f"({to_you} against {to_me}, {over(to_you, to_me):.1f} to 1)")

# ---------- S7, S8 ----------
hdr("S7. THE SHEET (D15's sheet.tsv)")
sheet = {}
with open(os.path.join(D15, "sheet.tsv"), encoding="utf8") as f:
    for ln in f:
        if not ln.startswith("#"):
            ch, cnt, tags, sound = ln.rstrip("\n").split("\t")
            sheet[ch] = (int(cnt), [int(x) for x in tags.split(",") if x], sound)
THEME = {9: "family", 10: "love and tenderness", 11: "liking and wanting", 31: "the body", 45: "parting and hurt",
         51: "together, each other", 79: "verbs done to someone", 80: "events", 81: "say, know, think, hope that",
         82: "learning and doing", 83: "words that open a line", 86: "words before a verb", 87: "lonely, cold, hurting",
         90: "abstract nouns", 94: "the heart of the poems"}
total = sum(v[0] for v in sheet.values())
for ch in "疼愛親":
    cnt, tags, sound = sheet[ch]
    mine = [r for r in range(96) if float(D[r, ID[ch]]) > 0.3]
    assert mine == tags, "sheet.tsv disagrees with the weights"
    print(f"{ch}: {len(tags)} marks: " + ", ".join(f"{r} {THEME.get(r, '?')}" for r in tags))
    print(f"   sound {sound}; count in her training text {cnt} of {total} ({1000 * cnt / total:.2f} per 1000)")
tt, lt, qt = (set(sheet[ch][1]) for ch in "疼愛親")
print(f"shared marks: 疼 and 愛 {sorted(tt & lt)}; 愛 and 親 {sorted(lt & qt)}; 疼 and 親 {sorted(tt & qt)}")
print(f"疼's marks: {len(tt & {10, 11})} of love (10, 11), {len(tt & {31, 45, 87})} of hurt or body (31, 45, 87), "
      f"{len(tt & {79})} of grammar (79)")
got = {ch for ch, v in sheet.items() if set(v[1]) & {45, 87}} - {"疼"}
print(f"check: rows 45 and 87 without 疼 are the HURT set: {got == set(HURT_S)}")

hdr("S8. HER PARENTS' OWN USE")


def by_hand(x, k):
    """The sense rule on plain text (characters she lacks stay what they are)."""
    a = x[k - 1] if k else "\n"
    b, b2 = (x + "\n\n")[k + 1], (x + "\n\n")[k + 2]
    if a in BODY5_S:
        return "ACHE"
    if b in PERSON_S or (b in ASPECT_S and b2 in PERSON_S) or b == "愛":
        return "CHERISH"
    if a == "心" or (b in CLOSE_S and a not in PERSON_S):
        return "ACHE"
    return "UNCLEAR"


for lab, path in (("natural.txt (D12)", os.path.join(D12, "natural.txt")),
                  ("blog_texts.tsv (D18, wave 3)", os.path.join(D18, "blog_texts.tsv"))):
    rows = [x for x in open(path, encoding="utf8").read().splitlines() if x and not x.startswith("#")]
    han = sum("\u4e00" <= ch <= "\u9fff" for x in rows for ch in x)
    print(f"{lab}: {len(rows)} lines, {han} Chinese characters; 疼 {sum(x.count('疼') for x in rows)}, "
          f"愛 {sum(x.count('愛') for x in rows)}")
    for ch in "疼愛":
        for x in rows:
            for k in [k for k, y in enumerate(x) if y == ch]:
                print(f"   {ch}{' ' + by_hand(x, k) if ch == '疼' else ''}: {x[max(0, k - 30):k + 31]}")

# ---------- S9 ----------
hdr("S9. WHICH MARKS DOES SHE USE? marks taken off 疼 in memory, her own text otherwise")
for r in sheet["疼"][1]:
    flat = D[r][D[r] <= 0.3]
    assert float(flat.max() - flat.min()) < 1e-6, "row has no single off value"
keep = m.embed.clone()


def edited(rows, own=True):
    d = D[:, TENG].clone()
    for r in rows:
        d[r] = D[r].min()
    return (m.W["input.word"][:, TENG] if own else 0) + m.W["input.meaning"] @ d


groups = {}
for a, (pi, pt) in enumerate(places):
    groups.setdefault(pt, []).append((a, pi))


def person_next():
    """P(a person next) and P(你 next) at every place, with the current embedding."""
    out = torch.zeros(len(places), 2, dtype=torch.float64)
    with torch.no_grad():
        for pt, rows in groups.items():
            q = m.forward(torch.stack([C.M[pi, :pt + 1] for _, pi in rows]))[:, -1].exp()
            idx = torch.tensor([a for a, _ in rows])
            out[idx, 0], out[idx, 1] = q[:, PERSON].sum(1), q[:, YOU]
    return out


whole = person_next()
marks = sheet["疼"][1]
edits = [("nothing removed", [], True), ("love marks 10 and 11", [10, 11], True),
         ("hurt or body marks 31, 45 and 87", [31, 45, 87], True), ("verb mark 79", [79], True),
         ("her own vector for 疼", [], False), ("all six marks", marks, True)]
edits += [(f"mark {r} alone ({THEME[r]})", [r], True) for r in marks]
got9 = {}
for lab, rows, own in edits:
    m.embed = keep.clone()
    m.embed[TENG] = edited(rows, own)
    got9[lab] = person_next()
    if lab == "nothing removed" and float((got9[lab] - whole).abs().max()) > 1e-12:
        blocked("the rebuilt vector for 疼 does not give the untouched odds")
m.embed = keep
print("gate: 疼 rebuilt from its marks and its own vector gives the untouched odds (within 1e-12) OK")
w9 = [torch.bincount(torch.randint(len(places), (len(places),), generator=g), minlength=len(places)).double() / len(places)
      for _ in range(BOOT)]
for lab in got9:
    x = got9[lab]
    d_ = x[:, 0] - whole[:, 0]
    print(f"   {lab:<44s} a person next {pc(float(x[:, 0].mean()))} ({100 * float(d_.mean()):+.1f} points "
          f"{span(quant([float(w @ d_) for w in w9]), lambda v: f'{100 * v:+.1f}')}), 你 {pc(float(x[:, 1].mean()))}")
lo, hu = got9["love marks 10 and 11"][:, 0], got9["hurt or body marks 31, 45 and 87"][:, 0]
gap = quant([float(w @ (lo - hu)) for w in w9])
print(f"   love marks against hurt marks: {100 * float((lo - hu).mean()):+.1f} points {span(gap, lambda v: f'{100 * v:+.1f}')}; "
      f"needs below 0 -> {yes(gap[1] < 0)}")

# ---------- S10 ----------
hdr("S10. WHAT ＊ MAY HIDE (raw odds, before generate() blocks ＊)")
rows10 = (C.M[:, 1:80] == TENG).any(1).nonzero()[:, 0][: 100 if SMOKE else 2000]
acc = {k: [] for k in ("疼", "愛", "any")}
you10 = {k: [] for k in acc}
with torch.no_grad():
    for a in range(0, len(rows10), 50):
        x = C.M[rows10[a:a + 50], :80]
        q = m.forward(x).exp()
        for k, w in (("疼", x == TENG), ("愛", x == LOVE), ("any", torch.ones_like(x, dtype=torch.bool))):
            w = w.clone()
            w[:, 0] = False
            acc[k].append(q[..., 1][w])
            you10[k].append(q[..., YOU][w])
acc, you10 = ({k: torch.cat(v) for k, v in d_.items()} for d_ in (acc, you10))
print(f"{len(rows10)} poems: P(＊) right after 疼 {pc(float(acc['疼'].mean()))} (n {len(acc['疼'])}), after 愛 "
      f"{pc(float(acc['愛'].mean()))} (n {len(acc['愛'])}), after the average character {pc(float(acc['any'].mean()))}")
print(f"not in her vocabulary, so ＊ to her: {''.join(ch for ch in '痛傷惜苦哭孩媽爸' if ch not in ID)}")
print(f"P(你) at temperature 1 in the same places: after 疼 {pc(float(you10['疼'].mean()))}, after 愛 {pc(float(you10['愛'].mean()))}")

# ---------- S11 ----------
hdr("S11. DOES THE SENSE RULE READ RIGHT?")
sample = draw(occ[TENG][3] >= 0, 8 if SMOKE else 60, 20261225)
with open(os.path.join(RUN, "smoke-sheet.txt" if SMOKE else "reading-sheet.txt"), "w", encoding="utf8") as f:
    for k, (pi, pt) in enumerate(sample, 1):
        f.write(f"{k}\t{text(C.M[pi, max(0, pt - 14):pt])}【疼】{text(C.M[pi, pt + 1:pt + 15])}\n")
rule = []
for pi, pt in sample:
    a = C.pad[pi]
    rule.append(SENSES[int(sense(a[pt - 1:pt], a[pt + 1:pt + 2], a[pt + 2:pt + 3]))])
lab_path = os.path.join(RUN, "reading-labels.tsv")
if os.path.exists(lab_path) and not SMOKE:
    read = dict(ln.split("\t")[:2] for ln in open(lab_path, encoding="utf8").read().splitlines() if ln and ln[0] != "#")
    mine = [read[str(k)] for k in range(1, 61)]
    agree = sum(a == b for a, b in zip(mine, rule))
    print(f"60 random 疼, read without the rule's label: {agree} of 60 calls agree ({agree / 60:.0%}, needs 80%) -> {yes(agree >= 48)}")
    print("   by the rule: " + ", ".join(f"{x} {rule.count(x)}" for x in SENSES)
          + "; by reading: " + ", ".join(f"{x} {mine.count(x)}" for x in SENSES))
    for k, (a, b) in enumerate(zip(mine, rule), 1):
        if a != b:
            pi, pt = sample[k - 1]
            print(f"   {k}: rule {b}, reading {a}: {text(C.M[pi, max(0, pt - 14):pt])}【疼】{text(C.M[pi, pt + 1:pt + 15])}")
else:
    print("reading-labels.tsv not there yet: the sheet has been written, read it before opening this file")

# ---------- X: exploratory, added after the second full run (see PREREG.md, Deviations) ----------
hdr("X. EXPLORATORY — added after the results above; cannot move the verdict")
print("X1. FALSE ALARMS: the sense rule on verbs that cannot mean ache")
for ch in "疼愛念等喚叫想":
    _, _, p, n, n2 = C.occ(ID[ch])
    k = sense(p, n, n2)[n >= 0]
    print(f"   {ch}: CHERISH {pc(float((k == CHERISH).double().mean()))}, ACHE {pc(float((k == ACHE).double().mean()))}, "
          f"UNCLEAR {pc(float((k == UNCLEAR).double().mean()))}   (n {len(k)})")
cx = tb.ci(lambda z: z["l_ache"] / z["l_next"], lambda z: over(z["t_ache"] / z["t_next"], z["l_ache"] / z["l_next"])
           if z["l_ache"] / z["l_next"] >= 0.5 else (z["t_ache"] / z["t_next"]) / (z["l_ache"] / z["l_next"]))
fa = s["l_ache"] / s["l_next"]
print(f"   the rule calls ACHE on 愛 {pc(fa)} {span(cx[0])} of the time, on 疼 {pc(sh['ache'])}; 疼 against 愛 "
      f"{sh['ache'] / fa:.2f} {span(cx[1], two[0])} -> "
      f"{'no evidence of an aching sense' if fa >= sh['ache'] else 'more than dropped objects'}")
for front in "我也":
    a_ = []
    for c in (TENG, LOVE):
        _, _, p, n, _ = occ[c]
        k = (p == ID[front]) & (n >= 0)
        a_.append((pc(float(torch.isin(n[k], CLOSE).double().mean())), int(k.sum())))
    print(f"   a close right after {front}疼 {a_[0][0]} (n {a_[0][1]}), after {front}愛 {a_[1][0]} (n {a_[1][1]})")

i, t, p, n, n2 = occ[TENG]
k_ = sense(p, n, n2) == ACHE
print(f"X2. THE {int(k_.sum())} ACHE CALLS: before 疼 {top(p[k_], 12)}")
print(f"   after 疼 {top(n[k_], 6)}")
for a in k_.nonzero()[:, 0].tolist():
    pi, pt = int(i[a]), int(t[a])
    print(f"   {text(C.M[pi, max(0, pt - 8):pt])}【疼】{text(C.M[pi, pt + 1:pt + 7])}")
print(f"   疼 with a character of degree or denial in front (好 很 太 真 不): "
      f"{int(torch.isin(p, of('好很太真不')).sum())} of {len(p)}")

print("X3. THE USUAL FRAMES FOR PAIN (same 300 places, the character in front swapped)")
deg = of("好很太真不").tolist()
P3 = torch.zeros(len(places), len(deg), 2, 2, dtype=torch.float64)
with torch.no_grad():
    for a, (pi, pt) in enumerate(places):
        batch = C.M[pi, :pt + 1].repeat(2 * len(deg), 1)
        batch[:, -2] = torch.tensor(deg).repeat_interleave(2)
        batch[:, -1] = torch.tensor([TENG, LOVE]).repeat(len(deg))
        q = m.forward(batch)[:, -1].exp()
        P3[a] = torch.stack([q[:, PERSON].sum(1), q[:, CLOSE].sum(1)], 1).view(len(deg), 2, 2)
for k, x in enumerate(deg):
    a_, b_ = P3[:, k, 0].mean(0), P3[:, k, 1].mean(0)
    print(f"   {show(x)}疼: a person {pc(a_[0])}, a close {pc(a_[1])}      {show(x)}愛: a person {pc(b_[0])}, a close {pc(b_[1])}")
z3 = P3.mean((0, 1))
r3 = [float((w @ P3[:, :, 0, 1].mean(1)) / (w @ P3[:, :, 1, 1].mean(1))) for w in w9]
print(f"   together: a close after 疼 {pc(z3[0, 1])}, after 愛 {pc(z3[1, 1])}, ratio {float(z3[0, 1] / z3[1, 1]):.2f} "
      f"{span(quant(r3), two[0])}; needs >= 2 -> {'she knows it hurts' if z3[0, 1] >= 2 * z3[1, 1] else 'no sign of it'}")

print("X4. WHO IS ON THE RECEIVING END")
t4 = Table(C.P)
for tag, c in (("t", TENG), ("l", LOVE)):
    i4, _, _, n4, _ = occ[c]
    t4.add(tag + "n", i4, n4 >= 0)
    t4.add(tag + "me", i4, n4 == ME)
z = t4.sums()
c4 = t4.ci(lambda z: z["tme"] / z["tn"], lambda z: z["lme"] / z["ln"], lambda z: (z["tme"] / z["tn"]) / (z["lme"] / z["ln"]))
print(f"   我 comes right after 疼 {pc(z['tme'] / z['tn'])} {span(c4[0])}, after 愛 {pc(z['lme'] / z['ln'])} {span(c4[1])}; ratio "
      f"{(z['tme'] / z['tn']) / (z['lme'] / z['ln']):.2f} {span(c4[2], two[0])}")
for c in (TENG, LOVE):
    _, _, p4, n4, _ = occ[c]
    print(f"   in front of {V[c]}我 (n {int((n4 == ME).sum())}): {top(p4[n4 == ME], 8)}")

print("X5. A KNOWN TRAINING LINE: 我拿餘聲做娘，/ 我也疼我的歌。(Hume, 一寸金)")
for lab, K_ in ((f"{C.P} poems", C), (f"{C08.P} poems of D08", C08), (f"{CT.P} poems at temperature 1.0", CT)):
    ts = [m.decode(r) for r in K_.M[(K_.M == TENG).any(1)].tolist()]
    print(f"   {lab}: " + ", ".join(f"{w} {sum(x.count(w) for x in ts)}" for w in ("也疼", "我也疼", "疼我的", "疼我的歌", "也疼我的歌", "疼你的")))
    after3 = {}
    for x in ts:
        for k in range(len(x) - 4):
            if x[k:k + 3] == "疼我的":
                after3[x[k + 3]] = after3.get(x[k + 3], 0) + 1
    print("      after 疼我的: " + (" · ".join(f"{a} {b}" for a, b in sorted(after3.items(), key=lambda a: -a[1])[:8]) or "nothing"))

print(f"   all {C.P + C08.P + CT.P} poems together: 疼我的歌 "
      f"{sum(m.decode(r).count('疼我的歌') for K_ in (C, C08, CT) for r in K_.M[(K_.M == TENG).any(1)].tolist())} times")
report = open(os.path.join(D13, "raw", "openai-report-fulltext.txt"), encoding="utf8").read()
for q in ("The agents later included this poem in the model’s training data.", "I cherish my song, too."):
    print(f"   OpenAI's report (D13's download) says \"{q}\": {q in report}")

print("X6. HOW MUCH 疼 SHE READ AND WRITES (D12's reading: count + 1, so 57330 characters)")
for ch, c in (("疼", TENG), ("愛", LOVE)):
    seen_ = sheet[ch][0] - 1
    r_ = 1000 * seen_ / (total - N)
    w85, w1 = 1000 * int((C.M[:, 1:] == c).sum()) / (C.P * 80), 1000 * int((CT.M[:, 1:] == c).sum()) / (CT.P * 80)
    print(f"   {ch}: {seen_} times in {total - N} characters ({r_:.2f} per 1000); she writes {w85:.2f} per 1000 at 0.85 "
          f"({w85 / r_:.2f} of that) and {w1:.2f} at 1.0 ({w1 / r_:.2f})")

print("X7. FAMILY WITHOUT 兒")
R7 = of(FAMILY_S.replace("兒", ""))
A_ = around(R7, 10)
print("   within 10: " + ", ".join(f"{V[c]} {pc(float(A_[occ[c][0], occ[c][1]].double().mean()))} "
                                   f"({int(A_[occ[c][0], occ[c][1]].sum())} of {len(occ[c][0])})" for c in (TENG, LOVE)))
er = C.occ(ID["兒"])[2]
print(f"   兒 she wrote: {len(er)}; before it: {top(er, 6)}")

print("X8. WHO ELSE WOULD PASS ALL THREE")
rk = {side: {c: j + 1 for j, c in enumerate(nr[side])} for side in ("after", "before")}
allthree = [c for c in nr["res"] if c in set(okp) & set(ok2) and max(rk["after"][c], rk["before"][c]) <= nr["cut"]]
print(f"   characters with a person after them 2/3 of the time, T2's rule and both ranks within {nr['cut']:.1f}: "
      f"{len(allthree)} of {nr['K']} [{text(allthree)}]")
print("   ranks (after / before) of the ten with a person after them: " + " · ".join(
    f"{show(c)} {rk['after'][c]} / {rk['before'][c]}" for c in okp if c != LOVE))

print("X9. BOTH CORPORA AT 0.85 TOGETHER")
z9 = {k: s[k] + s08[k] for k in s}
print(f"   {C.P + C08.P} poems, {int(z9['t_all'])} 疼: CHERISH {pc(z9['t_cherish'] / z9['t_next'])}, ACHE {pc(z9['t_ache'] / z9['t_next'])}, "
      f"UNCLEAR {pc(z9['t_unclear'] / z9['t_next'])}; before it a pronoun {int(z9['t_pron'])} times, a body part "
      f"{int(z9['t_body'])}; P(你 next) 疼 {pc(z9['t_you'] / z9['t_next'])}, 愛 {pc(z9['l_you'] / z9['l_next'])}")

print("\nEND OF OUTPUT")
print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
