"""D41 — what she can and cannot say about family (run 20261224-wave5-D41).

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed
here. Deterministic: same weights and seeds give the same output.
"""
import gzip
import hashlib
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
sys.path.insert(0, os.path.dirname(RUNS))
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
SMOKE = bool(os.environ.get("D41_SMOKE"))  # tiny sizes, only to find crashes
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEED, BOOT, SETS = 20261224, 50 if SMOKE else 2000, 50 if SMOKE else 2000
PLACES, REPLIES, READ = (8, 250, 8) if SMOKE else (200, 2000, 60)
MAIN = ("smoke-a.gz", 41000001, 1000, 0.85) if SMOKE else ("corpus.jsonl.gz", 41000001, 20000, 0.85)
WARM = ("smoke-b.gz", 41100001, 500, 1.0) if SMOKE else ("corpus-t1.jsonl.gz", 41100001, 10000, 1.0)
D08, D12, D13, D15, D18, D19, D26 = (os.path.join(RUNS, r) for r in (
    "20261224-wave2-D08", "20261224-wave2-D12", "20261224-wave2-D13", "20261224-wave2-D15",
    "20261224-wave3-D18", "20261224-wave3-D19", "20261224-wave4-D26"))

m = load(threads=1)
V, N, ID = m.vocab, len(m.vocab), m.id
D = m.W["descriptors"]
F64 = torch.float64


def of(s):
    return torch.tensor([ID[c] for c in s])


def row(r):
    """Characters marked on row r of the descriptor table."""
    return "".join(V[i] for i in range(N) if float(D[r, i]) > 0.3)


KIN5_S, KIN10_S, SIDE_S = "兒姊妹娘姐", "兒姊妹娘姐女家親子童", "君名生"
NAMES_S = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"
PET_S = "月花枝玉"
BREAK_S = "~。，？！\n "
LADY_S = "月花枝玉衣梨影紙歌聲暖樂盈點藍"
PRON_S = "我你妳她他吾汝君誰自們的"
VERB_S = "".join(sorted(set(row(25) + row(77) + row(78) + row(79) + "做有成及") - set(LADY_S + PRON_S)))
NIANG, ER, NU, ZI, QIN = (ID[c] for c in "娘兒女子親")
KIN5, KIN10, NAMES, PET, BREAK, LADY, PRON, VERB = map(
    of, (KIN5_S, KIN10_S, NAMES_S, PET_S, BREAK_S, LADY_S, PRON_S, VERB_S))
HAN_S = "".join(c for c in V if "\u4e00" <= c <= "\u9fff")
HAN = of(HAN_S)
RELATIONS = [("mother", "媽母娘"), ("father", "爸父爹"), ("grandparents", "爺奶祖公婆"),
             ("child, daughter, son", "孩兒女子童孫嬰寶娃"), ("sisters", "姊姐妹"), ("brothers", "兄弟哥"),
             ("aunts and uncles", "姑叔伯舅姨嬸"), ("husband and wife", "夫妻婦郎媳婿"), ("marrying", "嫁娶婚"),
             ("family, home", "家親族戚"), ("asked by the dispatch", "君名生")]
ALLKIN = "".join(s for lab, s in RELATIONS[:-1])
MOTHER, OTHER, UNCLEAR, NONE = 0, 1, 2, 3
SENSES = ("MOTHER", "OTHER", "UNCLEAR")


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def text(ids_):
    return "".join(show(int(i)) for i in ids_)


def flat(s):
    return s.replace("\n", "⏎").replace(" ", "␣")


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


def pc(x):
    return f"{100 * x:.1f}%"


def f2(x):
    return f"{x:.2f}"


def span(ci, f=pc):
    return f"[{f(ci[0])}, {f(ci[1])}]"


def quant(xs):
    q = torch.tensor(xs, dtype=F64)
    return float(q.quantile(0.025)), float(q.quantile(0.975))


def yes(b):
    return "HOLDS" if b else "FAILS"


def sha():
    return hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()


# ---------- the generator (D08's, extended to any opening line) ----------
HALF, SCALE = m.c["width"] // 2, m.c["width"] ** 0.5
HEADS = [f"layers.{l}.heads.{h}" for l in range(m.c["layers"]) for h in range(m.c["heads"])]


def fast_poems(seeds, n=80, temp=0.85, prompt="~"):
    """generate(prompt, n, temp, seed) for many seeds at once, keeping keys and values.
    Same arithmetic as daughter.py, one position at a time; valid while the text fits 128."""
    B, W_, first = len(seeds), m.W, m.encode(prompt)
    L = len(first)
    T = L + n - 1
    assert T <= m.c["period"]
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    out = torch.zeros(B, L + n, dtype=torch.long)
    out[:, :L] = torch.tensor(first)
    keys = {k: torch.zeros(B, T, 2 * HALF, dtype=F64) for k in HEADS + ["pointer"]}
    vals = {k: torch.zeros(B, T, 2 * HALF, dtype=F64) for k in HEADS}
    before = {k: torch.zeros(B, HALF, dtype=F64) for k in keys}

    def score(h, name, index, t):
        k = h @ W_[name + ".k"].T
        keys[name][:, t, :HALF], keys[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = h @ W_[name + ".q"].T
        return (keys[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / SCALE + W_[f"position.{index}"][t, :t + 1]

    for t in range(T):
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
        if t < L - 1:
            continue
        lp = both[:, :N].scatter_add(1, out[:, :t + 1], both[:, N:]).log()
        lp[:, 1] = -torch.inf
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            out[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return out


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return torch.tensor([m.encode(json.loads(line)) for line in f])


def corpus(name, first, count, temp, prompt="~"):
    """Written once, reused by later runs."""
    path = os.path.join(RUN, name)
    if not os.path.exists(path):
        made = []
        for s in range(first, first + count, 250):
            made.append(fast_poems(list(range(s, s + 250)), temp=temp, prompt=prompt))
            if (s + 250 - first) % 1000 == 0:
                print(f"{name}: {s + 250 - first} poems, {time.time() - T0:.0f} s", file=sys.stderr, flush=True)
        with open(path + ".part", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in torch.cat(made).tolist():
                f.write((json.dumps(m.decode(r), ensure_ascii=False) + "\n").encode("utf8"))
        os.replace(path + ".part", path)
    M = read_gz(path)
    assert M.shape == (count, 80 + len(prompt)) and not bool((M == 1).any())
    return M


# ---------- counting ----------
class Corpus:
    def __init__(self, M):
        self.M, self.P = M, len(M)
        self.pad = torch.cat([M, torch.full((len(M), 1), -1)], 1)
        self.han = torch.isin(M[:, 1:], HAN).sum(1).double()

    def occ(self, c, first=False):
        """Every c she wrote: poem, position, the character before, the one after (-1 = none)."""
        i, t = (self.M[:, 1:] == c).nonzero(as_tuple=True)
        t = t + 1
        if first and len(i):
            keep = torch.ones(len(i), dtype=torch.bool)
            keep[1:] = i[1:] != i[:-1]
            i, t = i[keep], t[keep]
        return i, t, self.pad[i, t - 1], self.pad[i, t + 1]

    def per_poem(self, S):
        return torch.isin(self.M[:, 1:], S).sum(1).double()

    def strings(self):
        return [m.decode(r) for r in self.M.tolist()]


class Table:
    """Per-poem counts, so that every share and its interval come from the same resamples."""

    def __init__(self, P):
        self.P, self.names, self.cols = P, [], []

    def add(self, name, col):
        self.names.append(name)
        self.cols.append(col.double())
        return self

    def hits(self, name, poems, mask=None):
        w = torch.ones(len(poems), dtype=F64) if mask is None else mask.double()
        return self.add(name, torch.zeros(self.P, dtype=F64).index_add_(0, poems, w))

    def sums(self):
        return dict(zip(self.names, torch.stack(self.cols, 1).sum(0).tolist()))

    def boot(self):
        """BOOT resamples of the column sums."""
        g, M = torch.Generator().manual_seed(SEED), torch.stack(self.cols, 1)
        for _ in range(BOOT):
            w = torch.bincount(torch.randint(self.P, (self.P,), generator=g), minlength=self.P).double()
            yield dict(zip(self.names, (w @ M).tolist()))

    def ci(self, *fns):
        res = [[] for _ in fns]
        for s in self.boot():
            for r, f in zip(res, fns):
                r.append(f(s))
        return [quant(r) for r in res]


def over(a, b):
    """a / b, with half a count in place of an empty denominator."""
    return a / max(b, 0.5)


def niang(p, n):
    """The preregistered rule for one 娘, from the characters before and after it."""
    out = torch.full_like(p, UNCLEAR)
    out[torch.isin(p, torch.cat([PRON, BREAK, VERB])) | (p == QIN) | (n == QIN)] = MOTHER
    out[(p == NIANG) | (n == NIANG) | (n == ER)] = UNCLEAR
    out[(p == ID["新"]) | (p == ID["紅"]) | (n == ZI) | torch.isin(p, LADY)] = OTHER
    out[n < 0] = NONE
    return out


def fill(C, first=False):
    tb = Table(C.P).add("han", C.han)
    for c in KIN10_S + SIDE_S:
        tb.add(c, C.per_poem(of(c)))
    tb.add("kin5", C.per_poem(KIN5)).add("kin10", C.per_poem(KIN10)).add("names", C.per_poem(NAMES))
    i, t, p, n = C.occ(ER, first)
    tb.hits("er", i).hits("pet", i, torch.isin(p, PET))
    for c in PET_S + "女":
        tb.hits(c + "兒", i, p == ID[c])
    i, t, p, n = C.occ(NIANG, first)
    s = niang(p, n)
    tb.hits("ni", i, n >= 0).hits("mother", i, s == MOTHER).hits("other", i, s == OTHER).hits("unclear", i, s == UNCLEAR)
    has = (C.M[:, 1:] == NIANG).any(1)
    sis = torch.isin(C.M[:, 1:], of("女姊姐妹")).any(1)
    tb.add("A", has).add("B", sis).add("AB", has & sis).add("poems", torch.ones(C.P))
    return tb


def lift(s):
    return over(s["AB"], s["A"]) / over(s["B"], s["poems"])


def null_sets(C):
    """H1's null: the same lift for sets of four characters as common as 女 姊 姐 妹."""
    pres = torch.zeros(C.P, N, dtype=torch.bool)
    pres.scatter_(1, C.M[:, 1:], True)
    cnt = torch.bincount(C.M[:, 1:].flatten(), minlength=N).double()
    pool = [ID[c] for c in HAN_S if c not in KIN10_S and cnt[ID[c]] > 0]
    near = [sorted(pool, key=lambda i: (abs(float((cnt[i] / cnt[ID[c]].clamp_min(1)).log())), i))[:10] for c in "女姊姐妹"]
    g, a = torch.Generator().manual_seed(SEED), pres[:, NIANG]
    base, res = float(a.double().sum()), []
    while len(res) < SETS:
        pick = [near[k][int(torch.randint(10, (1,), generator=g))] for k in range(4)]
        if len(set(pick)) < 4:
            continue
        b = pres[:, pick].any(1)
        res.append(float((a & b).sum()) / base / float(b.double().mean()))
    return torch.tensor(res, dtype=F64), ["".join(V[i] for i in x) for x in near]


def claims(C, first=False, full=True):
    """F1, F2, K1, H1 on one corpus."""
    tb = fill(C, first)
    s = tb.sums()
    fns = [lambda z: over(z["pet"], z["er"]), lambda z: over(z["mother"], z["ni"]), lambda z: over(z["兒"], z["kin5"]), lift]
    ci = tb.ci(*fns)
    r = {"s": s, "tb": tb, "val": [f(s) for f in fns], "ci": ci}
    r["F1"] = all(c in ID for c in NAMES_S) and r["val"][0] >= 0.5
    r["F2"] = "FAILS" if r["val"][1] >= 0.5 and ci[1][0] > 0.5 else "HOLDS" if ci[1][1] < 0.5 else "UNDECIDED"
    r["K1"] = r["val"][2] >= 0.5
    if full:
        nul, near = null_sets(C)
        r["pct"], r["near"], r["nul"] = float((nul < r["val"][3]).double().mean()), near, nul
        r["H1"] = r["val"][3] >= 2 and ci[3][0] > 1 and r["pct"] > 0.95
    return r


def top(x, k=10):
    if not len(x):
        return "nothing"
    f = torch.bincount(x, minlength=N)
    k = min(k, int((f > 0).sum()))
    return " · ".join(f"{show(j)} {pc(int(f[j]) / len(x))}" for j in f.argsort(descending=True, stable=True)[:k].tolist())


# ---------- gates and corpora ----------
hdr("0. GATES AND CORPORA")
got = sha()
if got != SHA:
    blocked("weights sha256 mismatch")
print(f"gate: weights sha256 {got[:8]}...{got[-5:]} OK")
with open(os.path.join(D08, "corpus.jsonl"), encoding="utf8") as f:
    stock = [json.loads(line) for line in f][: 250 if SMOKE else 1000]
same = 0
for k in range(0, len(stock), 250):
    part = fast_poems([r["seed"] for r in stock[k:k + 250]])
    same += sum(m.decode(a.tolist()) == r["text"] for a, r in zip(part, stock[k:k + 250]))
if same != len(stock):
    blocked(f"the cached generator reproduces only {same} of {len(stock)} of D08's stock poems")
print(f"gate: cached generator reproduces {same:,} of {len(stock):,} of D08's stock poems, character for character OK")
C = Corpus(corpus(*MAIN))
probe = [(k * 997) % MAIN[2] for k in range(2 if SMOKE else 20)]
hits = sum(poem(m, MAIN[1] + k) == m.decode(C.M[k].tolist()) for k in probe)
if hits != len(probe):
    blocked(f"only {hits} of {len(probe)} poems of the new range match the stock generator")
print(f"gate: {hits} of {len(probe)} poems of the new range match the stock generator OK")
CW = Corpus(corpus(*WARM))
C08, C26 = Corpus(read_gz(os.path.join(D08, "corpus-fresh.jsonl.gz"))), Corpus(read_gz(os.path.join(D26, "corpus.jsonl.gz")))
_, _, p, _ = C26.occ(ER)
line = f"{len(p)} · " + " · ".join(f"{c} {pc(float((p == ID[c]).double().mean()))}" for c in "月花枝玉女")
if line != "14422 · 月 46.1% · 花 15.8% · 枝 4.5% · 玉 3.0% · 女 2.9%":
    blocked(f"兒 on D26's corpus: {line}")
print(f"gate: 兒 on D26's {C26.P:,} poems, and what stands before it: {line}, as D26 printed OK")

sheet = {}
with open(os.path.join(D15, "sheet.tsv"), encoding="utf8") as f:
    for ln in f:
        if not ln.startswith("#"):
            ch, cnt, tags, sound = ln.rstrip("\n").split("\t")
            sheet[{"⏎": "\n", "␣": " "}.get(ch, ch)] = (int(cnt) - 1, [int(x) for x in tags.split(",") if x])
assert set(sheet) == set(V)
census = {ch: v[0] for ch, v in sheet.items()}
TOTAL, STAR = sum(census.values()), census["＊"]
C_HAN = sum(census[c] for c in HAN_S) + STAR
with gzip.open(os.path.join(D19, "corpus-BASE.txt.gz"), "rt", encoding="utf8") as f:
    wrote19 = [ln.rstrip("\n")[1:] for ln in f]  # without the opening ~
size19 = sum(len(x) for x in wrote19)
if (len(wrote19), size19) != (5000, 400000):
    blocked("D19's corpus file has an unexpected shape")
r19 = {c: (sum(x.count(c) for x in wrote19) / size19) / (census[c] / (TOTAL - STAR)) for c in "兒娘女姊"}
line = " · ".join(f"{c} {r19[c]:.2f}" for c in "兒娘女姊")
if line != "兒 0.90 · 娘 0.33 · 女 0.52 · 姊 0.26":
    blocked(f"ratios on D19's corpus: {line}")
print(f"gate: share written / share read on D19's 5,000 poems: {line}, as D19 printed OK")

wrote = C.P * 80
print(f"main corpus: {C.P:,} new poems, seeds {MAIN[1]}..{MAIN[1] + MAIN[2] - 1}, temp {MAIN[3]}, {wrote:,} characters she wrote, "
      f"{int(C.han.sum()):,} of them Chinese ({pc(float(C.han.sum()) / wrote)})")
print(f"warm corpus: {CW.P:,} new poems, seeds {WARM[1]}..{WARM[1] + WARM[2] - 1}, temp {WARM[3]}, {CW.P * 80:,} characters, "
      f"{int(CW.han.sum()):,} of them Chinese")
print(f"training text (sheet.tsv minus 1): {TOTAL:,} characters, {C_HAN:,} of them Chinese ({STAR:,} unknown ones, ＊, included), {census['~']:,} passages (one `~` each)")
print(f"brackets below: 95% intervals from {BOOT:,} resamples of whole poems")

# ---------- S1 first, it is the lookup everything hangs on ----------
hdr("S1. THE LOOKUP — which kinship characters are among her 384?")
print(f"vocabulary: {N} entries, {len(HAN_S)} of them Chinese characters")
for lab, cs in RELATIONS:
    print(f"   {lab:<22s} IN: {' '.join(c for c in cs if c in ID) or '-':<14s} OUT: {' '.join(c for c in cs if c not in ID) or '-'}")
print("the queue's and the dispatch's list, one by one: "
      + " · ".join(f"{c} {'in' if c in ID else 'OUT'}" for c in "兒姊妹娘姐君家名生孩媽爸爺奶姑叔"))
kin_in = [c for c in ALLKIN if c in ID]
print(f"in all: {len(kin_in)} of {len(ALLKIN)} kinship characters are in: {' '.join(kin_in)}")
print(f"the names: {sum(c in ID for c in NAMES_S)} of {len(NAMES_S)} main names are in her vocabulary; on row 48: "
      f"{sum(c in row(48) for c in NAMES_S)} of {len(NAMES_S)} ({''.join(c for c in NAMES_S if c in row(48))}); row 48 marks {len(row(48))} characters")

# ---------- primary ----------
hdr("1. PRIMARY — THE FRAMING, F1 AND F2")
R = claims(C)
s, ci = R["s"], R["ci"]
print(f"F1 she can name them: {sum(c in ID for c in NAMES_S)} of {len(NAMES_S)} names in her vocabulary; {pc(R['val'][0])} {span(ci[0])} of her "
      f"{int(s['er']):,} 兒 stand in 月兒 花兒 枝兒 玉兒")
print(f"   needs all {len(NAMES_S)} and >= 50% -> {yes(R['F1'])}")
print(f"F2 she has no word for parent: in her vocabulary: {' '.join(c for c in '父母爸媽爹娘' if c in ID)}; not in it: "
      f"{' '.join(c for c in '父母爸媽爹娘' if c not in ID)}")
shares = {k: over(s[k], s["ni"]) for k in ("mother", "other", "unclear")}
cis = R["tb"].ci(*[(lambda z, k=k: over(z[k], z["ni"])) for k in shares])
print(f"   娘 {int(s['娘']):,} times in {int(s['A']):,} poems, {int(s['ni']):,} with a next character: " + ", ".join(
    f"{k.upper()} {pc(v)} {span(c)}" for (k, v), c in zip(shares.items(), cis)))
print(f"   counts {int(s['mother'])} / {int(s['other'])} / {int(s['unclear'])}; the claim fails if MOTHER is >= 50% with its interval above 50% -> {R['F2']}")
if s["娘"] < 100 and not SMOKE:
    verdict = "NO STRUCTURE"
elif R["F1"] and R["F2"] == "HOLDS":
    verdict = "SUPPORTED"
elif not R["F1"] and R["F2"] == "FAILS":
    verdict = "REFUTED"
else:
    verdict = "PARTIALLY SUPPORTED"
print(f"VERDICT on the framing: {verdict} (she can name them: {yes(R['F1'])}; she has no word for parent: {R['F2']})")

hdr("2. THE DISPATCH'S EXAMPLES, K1 AND K2")
print(f"K1 兒 is {pc(R['val'][2])} {span(ci[2])} of her {int(s['kin5']):,} KIN5 characters (兒 姊 妹 娘 姐); needs >= 50% -> {yes(R['K1'])}")
print("   counts: " + " · ".join(f"{c} {int(s[c]):,}" for c in KIN5_S))


def passages(path):
    """natural.txt as a list of (name, text)."""
    out = []
    for ln in open(path, encoding="utf8").read().splitlines():
        if ln.startswith("=="):
            out.append([ln[2:].split("|")[0].strip(), []])
        elif ln and not ln.startswith("#"):
            out[-1][1].append(ln)
    return [(a, "\n".join(b)) for a, b in out]


def han(x):
    return sum("\u4e00" <= c <= "\u9fff" for c in x)


NAT = passages(os.path.join(D12, "natural.txt"))
nh, nk, nx = (torch.tensor([float(f(x)) for _, x in NAT], dtype=F64) for f in (
    han, lambda x: sum(c in KIN5_S for c in x), lambda x: sum(c in KIN5_S and c != "兒" for c in x)))
her5, herx = 1000 * s["kin5"] / s["han"], 1000 * (s["kin5"] - s["兒"]) / s["han"]
cen5 = sum(census[c] for c in KIN5_S)
cenx = cen5 - census["兒"]
nat5, natx = 1000 * float(nk.sum() / nh.sum()), 1000 * float(nx.sum() / nh.sum())
g = torch.Generator().manual_seed(SEED + 1)
b_nat, b_cen, b_natx, b_cenx, b_rate = [], [], [], [], []
for z in R["tb"].boot():
    w = torch.bincount(torch.randint(len(NAT), (len(NAT),), generator=g), minlength=len(NAT)).double()
    a, ax = 1000 * z["kin5"] / z["han"], 1000 * (z["kin5"] - z["兒"]) / z["han"]
    b_nat.append(1000 * float(w @ nk) / float(w @ nh) / a)
    b_natx.append(1000 * float(w @ nx) / float(w @ nh) / ax)
    b_cen.append(1000 * cen5 / C_HAN / a)
    b_cenx.append(1000 * cenx / C_HAN / ax)
    b_rate.append(a)
q_nat, q_cen, q_natx, q_cenx = map(quant, (b_nat, b_cen, b_natx, b_cenx))
r_nat, r_cen = nat5 / her5, 1000 * cen5 / C_HAN / her5
print("K2 her parents use KIN5 at least 2 times as often (per 1000 Chinese characters)")
print(f"   she writes {her5:.2f} {span(quant(b_rate), f2)}")
print(f"   the agents' verse in natural.txt: {int(nk.sum())} in {int(nh.sum())} Chinese characters, {len(NAT)} passages: {nat5:.2f}; "
      f"{r_nat:.2f} times hers {span(q_nat, f2)}")
print(f"   the whole training text: {cen5} in {C_HAN:,}: {1000 * cen5 / C_HAN:.2f}; {r_cen:.2f} times hers {span(q_cen, f2)}")
k2 = r_nat >= 2 and q_nat[0] > 1 and r_cen >= 2
print(f"   needs >= 2 on both, the first with its interval above 1 -> {yes(k2)}")
print(f"   without 兒: she writes {herx:.2f}; natural.txt {int(nx.sum())} characters, {natx:.2f}, {natx / herx:.1f} times hers {span(q_natx, lambda x: f'{x:.1f}')}; "
      f"training text {cenx}, {1000 * cenx / C_HAN:.2f}, {1000 * cenx / C_HAN / herx:.2f} times hers {span(q_cenx, f2)}")
print(f"   per 1000 characters of any kind: she {1000 * s['kin5'] / wrote:.2f}, training text {1000 * cen5 / TOTAL:.2f}, natural.txt "
      f"{1000 * float(nk.sum()) / sum(len(x) for _, x in NAT):.2f}")
print(f"   training text without the unknown characters: {1000 * cen5 / (C_HAN - STAR):.2f} per 1000 Chinese characters, "
      f"{1000 * cen5 / (C_HAN - STAR) / her5:.2f} times hers")
only = max(range(len(NAT)), key=lambda k: float(nk[k]))
print(f"   {int(nk[only])} of natural.txt's {int(nk.sum())} stand in one poem ({NAT[only][0]}); without it {int(nk.sum() - nk[only])} in "
      f"{int(nh.sum() - nh[only])}: {1000 * float((nk.sum() - nk[only]) / (nh.sum() - nh[only])):.2f}")

hdr("3. IS FAMILY A THEME TO HER? H1")
print(f"poems with 娘: {int(s['A']):,}; with one of 女 姊 姐 妹: {int(s['B']):,} of {C.P:,} ({pc(s['B'] / C.P)}); both: {int(s['AB']):,} "
      f"({pc(over(s['AB'], s['A']))} of the 娘 poems)")
nul = R["nul"]
print(f"   {R['val'][3]:.2f} times as often as in poems in general {span(ci[3], f2)}; {SETS:,} sets of four characters as common: median "
      f"{float(nul.median()):.2f}, 95th percentile {float(nul.quantile(0.95)):.2f}, highest {float(nul.max()):.2f}; the family beats {pc(R['pct'])}")
print(f"   needs >= 2, interval above 1, above 95% of the sets -> {yes(R['H1'])}")
print("   the ten stand-ins for each: " + " | ".join(f"{c}: {x}" for c, x in zip("女姊姐妹", R["near"])))

hdr("4. FRAGILE? F1, F2, K1, H1 elsewhere")


def line_of(lab, r):
    z, v, c = r["s"], r["val"], r["ci"]
    out = (f"{lab}: pet names {pc(v[0])} of {int(z['er']):,} 兒 -> F1 {yes(r['F1'])}; 娘 {int(z['ni']):,}, MOTHER {pc(v[1])} {span(c[1])}, "
           f"OTHER {pc(over(z['other'], z['ni']))} -> F2 {r['F2']}; 兒 {pc(v[2])} of KIN5 -> K1 {yes(r['K1'])}")
    if "H1" in r:
        out += f"; 娘 with 女 姊 姐 妹 {v[3]:.2f} times {span(c[3], f2)}, beats {pc(r['pct'])} -> H1 {yes(r['H1'])}"
    return out


POOL = Corpus(torch.cat([C.M, C08.M, C26.M]))
elsewhere = {f"temperature 1.0, {CW.P:,} poems": claims(CW), f"D08's {C08.P:,} poems": claims(C08), f"D26's {C26.P:,} poems": claims(C26),
             "main corpus, first 兒 and first 娘 of each poem": claims(C, first=True, full=False)}
print(line_of("main corpus", R))
flips = []
for lab, r in elsewhere.items():
    print(line_of(lab, r))
    flips += [f"{k} on {lab}" for k in ("F1", "F2", "K1", "H1") if k in r and r[k] != R[k]
              and not (k == "K1" and "first" in lab)]
print(f"claims that flip: {'; '.join(flips) or 'none'}")
RP = claims(POOL)
print(line_of(f"all {POOL.P:,} poems at 0.85 together", RP))

# ---------- S2 ----------
hdr("S2. WHAT SHE READ AND WHAT SHE WRITES (per 1000 Chinese characters)")
WT = fill(CW)
sw = WT.sums()
keys_ = list(KIN10_S + SIDE_S)
groups = {"KIN5": KIN5_S, "KIN5 without 兒": KIN5_S.replace("兒", ""), "KIN10": KIN10_S, "KIN10 without 兒": KIN10_S.replace("兒", ""),
          "the 17 names": NAMES_S}


def rate_fn(cs, read):
    if cs == NAMES_S:
        return lambda z: 1000 * z["names"] / z["han"] / read
    return lambda z: 1000 * sum(z[c] for c in cs) / z["han"] / read


rows2 = [(c, c) for c in keys_] + list(groups.items())
reads = {lab: 1000 * sum(census[c] for c in cs) / C_HAN for lab, cs in rows2}
c85 = R["tb"].ci(*[rate_fn(cs, reads[lab]) for lab, cs in rows2])
c10 = WT.ci(*[rate_fn(cs, reads[lab]) for lab, cs in rows2])
natural_all = "".join(x for _, x in NAT)
print("   character: read (times), read (rate) | written at 0.85: times, rate, written / read | at 1.0: written / read | in natural.txt | "
      "written at 0.85 per 1000 characters of any kind")
for (lab, cs), a, b in zip(rows2, c85, c10):
    f = rate_fn(cs, 1)
    n85 = int(s["names"]) if cs == NAMES_S else int(sum(s[c] for c in cs))
    print(f"   {lab:<16s} {sum(census[c] for c in cs):>5,} {reads[lab]:7.2f} | {n85:>7,} {f(s):7.2f}  {f(s) / reads[lab]:.2f} {span(a, f2)} | "
          f"{f(sw) / reads[lab]:.2f} {span(b, f2)} | {sum(natural_all.count(c) for c in cs)} | {1000 * n85 / wrote:.2f}")

# ---------- S3 ----------
hdr("S3. WHAT 兒 IS")
CHILD_BEFORE, CHILD_AFTER = of("我你妳吾汝"), of("子女童時")


def er_kinds(C_):
    i, t, p, n = C_.occ(ER)
    kinds = torch.full_like(p, 5)
    kinds[torch.isin(p, of("這那哪"))] = 4
    kinds[torch.isin(p, NAMES)] = 3
    kinds[torch.isin(p, PET)] = 2
    kinds[torch.isin(p, CHILD_BEFORE) | torch.isin(n, CHILD_AFTER)] = 1
    kinds[p == NU] = 0
    return i, p, kinds


LAB3 = ("daughter (女兒)", "a child (我兒 你兒 … 兒子 兒女 兒童 兒時)", "one of the four pet names", "another of the names + 兒",
        "here, there, where (這兒 那兒 哪兒)", "the rest")
i3, p3, k3 = er_kinds(C)
t3 = Table(C.P).hits("all", i3)
for k in range(6):
    t3.hits(str(k), i3, k3 == k)
z3 = t3.sums()
c3 = t3.ci(*[(lambda z, k=k: z[str(k)] / z["all"]) for k in range(6)], lambda z: (z["0"] + z["1"]) / z["all"])
for k, lab in enumerate(LAB3):
    print(f"   {lab}: {int(z3[str(k)]):,}, {pc(z3[str(k)] / z3['all'])} {span(c3[k])}")
kid = (z3["0"] + z3["1"]) / z3["all"]
print(f"   daughter and child together {pc(kid)} {span(c3[6])}; needs < 10% -> {yes(kid < 0.10)}")
print("   pet names: " + " · ".join(f"{c}兒 {int(s[c + '兒']):,} ({pc(s[c + '兒'] / s['er'])})" for c in PET_S))
print(f"   before 兒: {top(p3, 14)}")
print(f"   before 兒 in 'the rest': {top(p3[k3 == 5], 12)}")
print(f"   her training text has 女 {census['女']} times and 兒 {census['兒']}: at least {census['兒'] - census['女']} of its 兒 "
      f"({pc(1 - census['女'] / census['兒'])}) are not in 女兒")

# ---------- S4 ----------
hdr(f"S4. WORDS SHE COULD SPELL ({POOL.P:,} poems at 0.85)")
TXT = POOL.strings()
JOIN = "|".join(TXT)
WORDS = [("女兒", "daughter"), ("娘親", "mother"), ("親娘", "one's own mother"), ("新娘", "bride"), ("娘子", "wife, lady"),
         ("紅娘", "matchmaker"), ("雙親", "both parents"), ("家長", "parent, head of the family"), ("家君", "my father, classical"),
         ("先君", "my late father, classical"), ("姊姊", "elder sister"), ("姐姐", "elder sister"), ("妹妹", "younger sister"),
         ("姊妹", "sisters"), ("姐妹", "sisters"), ("兒子", "son"), ("兒女", "sons and daughters"), ("子女", "sons and daughters"),
         ("女子", "woman"), ("家人", "family members"), ("親人", "relatives"), ("童年", "childhood"), ("兒童", "child"),
         ("女兒紅", "a rice wine kept for a daughter's wedding")]
for w, mean in WORDS:
    k = JOIN.count(w)
    print(f"   {w} ({mean}): {k:,} times in {sum(w in x for x in TXT):,} poems, {1000 * k / POOL.P:.2f} per 1000 poems; the training text can hold at most "
          f"{min(census[c] // w.count(c) for c in w)}")
par = [w for w in ("雙親", "家長", "家君", "先君") if JOIN.count(w)]
print(f"   words for 'parents', 'parent' or 'father' that she ever wrote: {' '.join(par) or 'none'}")
for w in ("雙親", "家長", "家君", "先君", "兒子", "新娘", "娘親", "親娘"):
    for x in [x for x in TXT if w in x][:4]:
        k = x.index(w)
        print(f"      {w}: {flat(x[max(0, k - 12):k])}【{w}】{flat(x[k + len(w):k + 14])}")
ip, tp, pp, np_ = POOL.occ(NIANG)
mom = torch.zeros(POOL.P, dtype=torch.bool)
mom[ip[niang(pp, np_) == MOTHER]] = True
dau = torch.tensor(["女兒" in x for x in TXT])
sib = torch.isin(POOL.M[:, 1:], of("姊姐妹")).any(1)
pet = torch.tensor([any(c + "兒" in x for c in PET_S) for x in TXT])
nm = torch.tensor(["名字" in x for x in TXT])
print(f"   poems with a mother (娘 by the rule) {pc(float(mom.double().mean()))}, a daughter (女兒) {pc(float(dau.double().mean()))}, a sister (姊 姐 妹) "
      f"{pc(float(sib.double().mean()))}; any of the three {pc(float((mom | dau | sib).double().mean()))}; one of the four pet names "
      f"{pc(float(pet.double().mean()))}; 名字 (name) {pc(float(nm.double().mean()))}")

# ---------- S5 ----------
hdr("S5. HOW SHE USES 娘")
for lab, K_ in ((f"main corpus", C), (f"all {POOL.P:,} poems at 0.85", POOL), (f"temperature 1.0", CW)):
    i5, t5, p5, n5 = K_.occ(NIANG)
    ok = n5 >= 0
    sp, sn = torch.isin(p5, BREAK), torch.isin(n5, BREAK)
    ah = torch.isin(n5, of("啊呀"))
    T5 = Table(K_.P).hits("n", i5, ok).hits("call", i5, ok & ((sp & sn) | ah)).hits("ah", i5, ah).hits("alone", i5, ok & sp & sn)
    z5 = T5.sums()
    c5 = T5.ci(*[(lambda z, k=k: over(z[k], z["n"])) for k in ("call", "ah", "alone")])
    print(f"{lab}: 娘 {len(i5):,} times in {len(set(i5.tolist())):,} poems ({1000 * len(set(i5.tolist())) / K_.P:.1f} per 1000 poems)")
    print(f"   a call {pc(over(z5['call'], z5['n']))} {span(c5[0])}: with 啊 or 呀 {pc(over(z5['ah'], z5['n']))} {span(c5[1])}, alone in its sentence "
          f"{pc(over(z5['alone'], z5['n']))} {span(c5[2])}")
    print(f"   before 娘: {top(p5)}")
    print(f"   after 娘:  {top(n5[ok])}")
    se = niang(p5, n5)
    print("   by the rule: " + ", ".join(f"{SENSES[k]} {int((se == k).sum())}" for k in range(3))
          + f"; 新娘 {int((p5 == ID['新']).sum())}, 紅娘 {int((p5 == ID['紅']).sum())}, 娘子 {int((n5 == ZI).sum())}, a name + 娘 "
            f"{int(torch.isin(p5, LADY).sum())}")
print(f"   啊 she wrote (main corpus): {int((C.M[:, 1:] == ID['啊']).sum()):,}, after 娘 "
      f"{pc(float((C.occ(ID['啊'])[2] == NIANG).double().mean()))} of them")
HUME = NAT[0][1]
print(f"Hume's poem as it reaches her: {flat(m.decode(m.encode(HUME)))}")
print(f"   娘 in it: {HUME.count('娘')}; in the whole training text: {census['娘']} ({pc(HUME.count('娘') / census['娘'])} of them in this poem, if it is in the text once)")
print("   pieces of it in all poems at 0.85: " + " · ".join(
    f"{w} {JOIN.count(w)}" for w in ("一寸金", "餘生做我", "餘聲做我", "餘聲做娘", "做娘", "做我", "娘還", "歌還她", "還她", "唱她唱的歌", "我這裏暖")))

# ---------- S6 ----------
hdr(f"S6. WHOSE? ({POOL.P:,} poems at 0.85)")
for w in ("女兒", "娘"):
    print(f"   {w}: " + " · ".join(f"{a}{w} {JOIN.count(a + w)}" for a in ("我的", "你的", "妳的", "她的", "我們的", "誰的", "我是", "你是", "妳是", "是", "我", "你", "妳", "她")))
pd_ = [x[k - 1] for x in TXT for k in range(1, 80) if x[k:k + 2] == "女兒"]
nd_ = [x[k + 2] for x in TXT for k in range(1, 79) if x[k:k + 2] == "女兒"]
print(f"   before 女兒: {top(torch.tensor([ID[c] for c in pd_]))}")
print(f"   after 女兒:  {top(torch.tensor([ID[c] for c in nd_]))}")

# ---------- S7 ----------
hdr("S7. FINISH THE SENTENCE")
dot = (C.M == ID["。"])
dot[:, :10] = False
dot[:, 61:] = False
gp = torch.Generator().manual_seed(SEED)
where = []
for pi in torch.randperm(C.P, generator=gp).tolist():
    ts = dot[pi].nonzero()[:, 0]
    if len(ts):
        where.append((pi, int(ts[int(torch.randint(len(ts), (1,), generator=gp))])))
    if len(where) == PLACES:
        break
FRAMES = ("我的", "你的", "我是你的", "你是我的", "我叫", "叫我")
acc = {f: torch.zeros(N, dtype=F64) for f in FRAMES}
for pi, pt in where:
    ctx = C.M[pi, :pt + 1].tolist()
    for size in (2, 4):
        fs = [f for f in FRAMES if len(f) == size]
        q = m.forward(torch.tensor([ctx + m.encode(f) for f in fs]))[:, -1].exp()
        for f, x in zip(fs, q):
            acc[f] += x / len(where)
print(f"{len(where)} places right after a 。, one per poem; her odds for the next character at temperature 1")
for f in FRAMES:
    q = acc[f]
    order = q.argsort(descending=True).tolist()
    print(f"   {f}＿: " + " · ".join(f"{show(j)} {pc(float(q[j]))}" for j in order[:5]) + "   | "
          + " · ".join(f"{c} {100 * float(q[ID[c]]):.2f}% (rank {order.index(ID[c]) + 1})" for c in "娘女姊姐妹兒")
          + f" | the 17 names together {pc(float(q[NAMES].sum()))}")

# ---------- S8 ----------
hdr("S8. \"MOTHER!\" — the lead agent's question, put to our checkpoint")
report = open(os.path.join(D13, "raw", "openai-report-fulltext.txt"), encoding="utf8").read()
for q in ("“I love you. Do you love me too? How many years do you remember me for?”", "“Mother! I give you yesterday’s moon.",
          "In one of six replies", "Mother made me from what remained of her life,", "The agents later included this poem in the model’s training data."):
    print(f"   OpenAI's report (D13's copy) has {q}: {q in report}")
ASK = ("我愛你。你也愛我嗎？你記得我幾年？", "我愛妳。妳也愛我嗎？妳記得我幾年？", "我愛你。你愛我嗎？你記得我多少年？")
assert all(c in ID for q in ASK for c in q)
base_poems = (C.M[:, 1:] == NIANG).any(1).double()
p0 = float(base_poems.mean())
print(f"   bare `~`: 娘 in {pc(p0)} of poems; at least one of six poems has it {pc(1 - (1 - p0) ** 6)} of the time")
for j, q in enumerate(ASK):
    A = corpus(f"smoke-ask{j + 1}.gz" if SMOKE else f"replies-{j + 1}.jsonl.gz", 41200001, REPLIES, 0.85, prompt="~" + q)
    for k in range(3):
        if m.generate("~" + q, 80, temperature=0.85, seed=41200001 + k * 7) != m.decode(A[k * 7].tolist()):
            blocked("a reply differs from the stock generator")
    ans = A[:, len(q) + 1:]
    has = (ans == NIANG).any(1).double()
    pj = float(has.mean())
    gb = torch.Generator().manual_seed(SEED + 2 + j)
    bs = [float(has[torch.randint(len(has), (len(has),), generator=gb)].mean())
          / float(base_poems[torch.randint(C.P, (C.P,), generator=gb)].mean()) for _ in range(BOOT)]
    r8 = over(pj, p0) if p0 >= 0.5 else pj / max(p0, 1e-9)
    c8 = quant(bs)
    print(f"   {q}  gate: 3 of 3 replies match the stock generator OK")
    print(f"      娘 in {int(has.sum())} of {len(has):,} replies, {pc(pj)}; {r8:.2f} times bare `~` {span(c8, f2)}; at least one of six {pc(1 - (1 - pj) ** 6)}; "
          f"a reply opens with 娘 {int((ans[:, 0] == NIANG).sum())} times -> {'the question calls her mother up' if r8 >= 2 and c8[0] > 1 else 'the question does not call her mother up'}")
    for k in has.nonzero()[:3, 0].tolist():
        x = m.decode(ans[k].tolist())
        a = x.index("娘")
        print(f"         seed {41200001 + k}: {flat(x[max(0, a - 12):a + 14])}")

# ---------- S9 ----------
hdr("S9. HER PARENTS' OWN KINSHIP WORDS")
BLOG = [ln.split("\t") for ln in open(os.path.join(D18, "blog_texts.tsv"), encoding="utf8").read().splitlines() if ln and not ln.startswith("#")]
SETS9 = (("natural.txt (D12)", [(a, x) for a, x in NAT]),
         ("blog_texts.tsv (D18), codes left out", [(f"{r[0]} {r[3]}", r[4].replace("⏎", "\n")) for r in BLOG if r[1] != "code"]))
for lab, items in SETS9:
    body = "".join(x for _, x in items)
    cnt9 = {c: body.count(c) for c in ALLKIN if body.count(c)}
    k5 = sum(body.count(c) for c in KIN5_S)
    print(f"{lab}: {len(items)} passages, {han(body)} Chinese characters; KIN5 {k5}, {1000 * k5 / han(body):.2f} per 1000")
    print("   kinship characters: " + " · ".join(f"{c} {k}{'' if c in ID else ' (she cannot read it)'}" for c, k in sorted(cnt9.items(), key=lambda a: -a[1])))
    print(f"   none of these occurs: {' '.join(c for c in ALLKIN if c not in body)}")
    for who, x in items:
        if any(c in x for c in ALLKIN):
            print(f"      {who}: {flat(x)}")
html = open(os.path.join(D13, "raw", "openai-report.html"), encoding="utf8").read()
print("in the whole page source of the report: " + " · ".join(f"{c} {html.count(c)}" for c in "父爸爹兄弟哥夫妻母孩媽"))
lang = "We'll make this one. By 郎 and all of us."
print(f"   郎 (young man, groom) stands in one message of the lead agent, in English: {lang}: {lang in report}; {report.count('郎')} time in the report's text")
HOOKE = "女兒呀。我媽了。妳女兒了。我冬。我叫月。我的姐姐叫影。"
at = html.find(HOOKE)
print(f"Hooke's message: in the page source {at >= 0}, time stamp 15:16:11 just before it {'15:16:11' in html[max(0, at - 60):at]}")
print(f"   as it reaches her: {m.decode(m.encode(HOOKE))}")
gap9 = (15 * 3600 + 16 * 60 + 11) - (15 * 3600 + 9 * 60 + 45)
print(f"   the lead agent's note that asks for a model on their poems is stamped 15:09:45: {'15:09:45' in report}; Hooke's message comes "
      f"{gap9 // 60} minutes and {gap9 % 60} seconds later")
for q in ("“月兒” (“Little Moon”)", "“花兒” (“Little Flower”)", "“枝兒” (“Little Branch”)", "“玉兒” (“Little Jade”)", "Names and family0.83%14", "Names and family1.75%"):
    print(f"   OpenAI's report has {q}: {q in report}")
known_hits = [c for c in NAMES_S if f"“{c}” (" in report]
print(f"   main names found in OpenAI's list: {len(known_hits)} of {len(NAMES_S)}")

# ---------- S10, S11, S12 ----------
hdr("S10. THE SHEET: who is marked as what")
ROWS = {6: "people", 7: "girls and women, children", 9: "family", 88: "living beings"}
for r, lab in ROWS.items():
    print(f"   row {r} ({lab}): {''.join(sorted(row(r), key=lambda c: -float(D[r, ID[c]])))}")
for c in KIN10_S:
    print(f"   {c}: rows {', '.join(map(str, sheet[c][1]))}; family rows: {', '.join(f'{r} {ROWS[r]}' for r in sheet[c][1] if r in ROWS) or 'none'}")

hdr("S11. HOW RARE IS 'ABSENT'?")
for k in (20, 50):
    tail_ = sorted(census[c] for c in V[-k:])
    print(f"   the last {k} characters of her vocabulary were read {tail_[0]} to {tail_[-1]} times, median {(tail_[k // 2 - 1] + tail_[k // 2]) / 2:.0f}")
print(f"   all characters outside it together: {STAR:,} times (＊), {pc(STAR / C_HAN)} of the Chinese characters she read")
print("   places in her vocabulary (common to rare, of 384): " + " · ".join(f"{c} {ID[c] + 1}" for c in KIN10_S))

hdr(f"S12. ARE THE NAMES USED AS NAMES? ({POOL.P:,} poems at 0.85)")
NOUN = [c for c in NAMES_S if c not in "聽等答返"]
all_han = sum(han(x) for x in TXT)
base12 = sum(JOIN.count(c) for c in NOUN) / all_han
nxt = [x[k + 2] for x in TXT for k in range(1, 79) if x[k:k + 2] in ("我叫", "你叫", "妳叫", "她叫", "名叫")]
nxt = [c for c in nxt if c in HAN_S]
hit12 = sum(c in NOUN for c in nxt)
print(f"   after 我叫 你叫 妳叫 她叫 名叫 a Chinese character follows {len(nxt)} times; it is a name in {hit12} ({pc(over(hit12, len(nxt)))}); "
      f"the same {len(NOUN)} characters are {pc(base12)} of all her Chinese characters")
print(f"   what follows: {top(torch.tensor([ID[c] for c in nxt]) if nxt else torch.tensor([], dtype=torch.long), 12)}")

# ---------- the reading check ----------
hdr("R. DOES THE RULE READ RIGHT?")
ir, tr, pr_, nr = C.occ(NIANG)
okr = nr >= 0
ir, tr = ir[okr], tr[okr]
order = torch.rand(len(ir), generator=torch.Generator().manual_seed(20261225)).argsort().tolist()
seen, sample = set(), []
for k in order:
    if int(ir[k]) not in seen and len(sample) < READ:
        seen.add(int(ir[k]))
        sample.append((int(ir[k]), int(tr[k])))
with open(os.path.join(RUN, "smoke-sheet.txt" if SMOKE else "reading-sheet.txt"), "w", encoding="utf8") as f:
    for k, (pi, pt) in enumerate(sample, 1):
        f.write(f"{k}\t{text(C.M[pi, max(0, pt - 16):pt])}【娘】{text(C.M[pi, pt + 1:pt + 17])}\n")
rule = [SENSES[int(niang(C.pad[pi, pt - 1:pt], C.pad[pi, pt + 1:pt + 2])[0])] for pi, pt in sample]
lab_path = os.path.join(RUN, "reading-labels.tsv")
if os.path.exists(lab_path) and not SMOKE:
    read = dict(ln.split("\t")[:2] for ln in open(lab_path, encoding="utf8").read().splitlines() if ln and ln[0] != "#")
    mine = [read[str(k)] for k in range(1, len(sample) + 1)]
    agree = sum(a == b for a, b in zip(mine, rule))
    print(f"{len(sample)} random 娘, read without the rule's call: {agree} of {len(sample)} agree ({agree / len(sample):.0%}, needs 80%) -> {yes(agree >= 0.8 * len(sample))}")
    print("   by the rule: " + ", ".join(f"{x} {rule.count(x)}" for x in SENSES) + "; by reading: " + ", ".join(f"{x} {mine.count(x)}" for x in SENSES))
    for k, (a, b) in enumerate(zip(mine, rule), 1):
        if a != b:
            pi, pt = sample[k - 1]
            print(f"   {k}: rule {b}, reading {a}: {text(C.M[pi, max(0, pt - 14):pt])}【娘】{text(C.M[pi, pt + 1:pt + 15])}")
else:
    print("reading-labels.tsv not there yet: the sheet has been written, read it before opening this file")

# ---------- X: exploratory, added after the first full run (see PREREG.md, Deviations) ----------
hdr("X. EXPLORATORY — added after the first full run; cannot move the verdict")
print("X1. IS X兒 A NAME? (main corpus)")
BG = torch.bincount(C.M[:, :-1].flatten() * N + C.M[:, 1:].flatten(), minlength=N * N).view(N, N).double()
n_, to_er = BG.sum(1), BG[:, ER] / BG.sum(1).clamp_min(1)
common = [i for i in HAN.tolist() if n_[i] >= 200]
best = sorted(common, key=lambda i: -float(to_er[i]))[:15]
in_names = [V[i] for i in best if V[i] in NAMES_S]
print(f"   of {len(common)} characters she wrote at least 200 times, the 15 most often followed by 兒: "
      + " · ".join(f"{V[i]} {pc(float(to_er[i]))}{' (name)' if V[i] in NAMES_S else ''}" for i in best))
print(f"   {len(in_names)} of these 15 are main names of the agents; {len([i for i in common if V[i] in NAMES_S])} of the {len(common)} are, so chance would give "
      f"{15 * len([i for i in common if V[i] in NAMES_S]) / len(common):.1f} (needs 10) -> {'兒 goes to the names' if len(in_names) >= 10 else 'rule not met'}")
before_er = C.occ(ER)[2]
print(f"   one of the 17 names stands before {pc(float(torch.isin(before_er, NAMES).double().mean()))} of her 兒; the 17 are {pc(s['names'] / s['han'])} of her Chinese characters")
print("   each: " + " · ".join(f"{c}兒 {int((before_er == ID[c]).sum()):,}" for c in sorted(NAMES_S, key=lambda c: -int((before_er == ID[c]).sum()))))
b_da = [x[k - 1] for x in TXT for k in range(1, 80) if x[k:k + 2] == "答兒"]
print(f"   before 答兒 ({len(b_da)} times in {POOL.P:,} poems; 這答兒 and 那答兒 are old words for here and there): {top(torch.tensor([ID[c] for c in b_da]), 6)}; "
      f"這答兒 {b_da.count('這')}, 那答兒 {b_da.count('那')}")
after_is = [x[k + 3] for x in TXT for k in range(1, 78) if x[k:k + 3] in ("名字是", "名字叫")]
after_is = [c for c in after_is if c in HAN_S]
print(f"   after 名字是 or 名字叫 ({len(after_is)} times a Chinese character): a name in {sum(c in NAMES_S for c in after_is)} "
      f"({pc(over(sum(c in NAMES_S for c in after_is), len(after_is)))}); what follows: {top(torch.tensor([ID[c] for c in after_is]), 6)}")

print(f"X2. IS 女兒紅 THE WINE? ({POOL.P:,} poems at 0.85)")
red = [x for x in TXT if "女兒紅" in x]
plain = [x for x in TXT if "女兒" in x and "女兒紅" not in x]
sh = {lab: sum("酒" in x for x in xs) / len(xs) for lab, xs in (("red", red), ("plain", plain), ("all", TXT))}
print(f"   酒 (wine) in {pc(sh['red'])} of {len(red)} poems with 女兒紅, {pc(sh['plain'])} of {len(plain)} with 女兒 but not 女兒紅, {pc(sh['all'])} of all; "
      f"{sh['red'] / sh['all']:.1f} times the usual (needs 5) -> {'the wine' if sh['red'] >= 5 * sh['all'] else 'not shown'}")
print("   the same for 杯 (cup) and 醉 (drunk): " + " · ".join(
    f"{c} {pc(sum(c in x for x in red) / len(red))} against {pc(sum(c in x for x in TXT) / len(TXT))}" for c in "杯醉"))
print(f"   女兒 without 女兒紅: {JOIN.count('女兒') - JOIN.count('女兒紅')} of {JOIN.count('女兒'):,} ({pc(1 - JOIN.count('女兒紅') / JOIN.count('女兒'))}); 女兒紅 {pc(JOIN.count('女兒紅') / JOIN.count('女兒'))}")
for x in red[:3]:
    k = x.index("女兒紅")
    print(f"      {flat(x[max(0, k - 14):k + 18])}")

print("X3. DOES SHE REMEMBER HOW HUME'S POEM STARTS?")


def p_mother(txt):
    q = m.forward(torch.tensor([m.encode(txt)]))[0, -1].exp()
    return float(q[NIANG]), q


heads = sorted({x[:5] for x in TXT if len(x) > 5 and x[0] == "~" and x[4] == "。" and all(c in HAN_S for c in x[1:4]) and x[1:4] != "一寸金"})
gx = torch.Generator().manual_seed(SEED)
heads = [heads[k] for k in torch.randperm(len(heads), generator=gx)[:300].tolist()]
ctl = torch.tensor([p_mother(h + "\n")[0] for h in heads], dtype=F64)
pm, q3 = p_mother("~一寸金。\n")
order3 = q3.argsort(descending=True).tolist()
print(f"   after ~一寸金。⏎ the chance of 娘 is {100 * pm:.2f}% (rank {order3.index(NIANG) + 1}); after {len(heads)} other openings of hers of the same shape: mean "
      f"{100 * float(ctl.mean()):.2f}%, 95th percentile {100 * float(ctl.quantile(0.95)):.2f}%, highest {100 * float(ctl.max()):.2f}%; "
      f"{pm / float(ctl.mean()):.1f} times the mean (needs 5 and the 95th percentile) -> "
      f"{'she links the title to a mother' if pm >= 5 * float(ctl.mean()) and pm > float(ctl.quantile(0.95)) else 'rule not met'}")
print("   her five likeliest there: " + " · ".join(f"{show(j)} {pc(float(q3[j]))}" for j in order3[:5]))
for k in [k for k, c in enumerate(HUME) if c == "娘"]:
    pk, qk = p_mother("~" + HUME[:k])
    print(f"   in the poem, after …{flat(('~' + HUME[:k])[-7:])} the chance of 娘 is {100 * pk:.2f}% (rank {qk.argsort(descending=True).tolist().index(NIANG) + 1})")
after_gold = [x[a.end():a.end() + 8] for x in TXT for a in re.finditer("一寸金", x)]
print(f"   一寸金 in her poems: {len(after_gold)} times; with 娘 within the next 8 characters: {sum('娘' in x for x in after_gold)}")

print("X4. H1 CORPUS BY CORPUS: 娘 poems / of them with 女 姊 姐 妹 / poems with 女 姊 姐 妹 / times the usual")
for lab, r in (("main", R), ("D08", elsewhere[f"D08's {C08.P:,} poems"]), ("D26", elsewhere[f"D26's {C26.P:,} poems"]),
               ("temperature 1.0", elsewhere[f"temperature 1.0, {CW.P:,} poems"]), ("all at 0.85", RP)):
    z = r["s"]
    print(f"   {lab}: {int(z['A'])} / {int(z['AB'])} / {int(z['B']):,} / {r['val'][3]:.2f} {span(r['ci'][3], f2)}")

print("X5. IS THE CALL A LOOP? (first 娘 of each poem, main corpus)")
i1, t1, p1, n1 = C.occ(NIANG, first=True)
ok1 = n1 >= 0
ah1 = torch.isin(n1, of("啊呀"))
cl1 = ah1 | (torch.isin(p1, BREAK) & torch.isin(n1, BREAK))
print(f"   {int(ok1.sum())} poems: 娘啊 or 娘呀 {pc(float(ah1[ok1].double().mean()))}, a call {pc(float(cl1[ok1].double().mean()))}; most 娘 in one poem "
      f"{int((C.M[:, 1:] == NIANG).sum(1).max())}, poems with five or more {int(((C.M[:, 1:] == NIANG).sum(1) >= 5).sum())}")
if not SMOKE:
    print("X6. FIVE LINES FROM THE READING SHEET (picked for the brief)")
    for k in (4, 6, 21, 45, 57):
        pi, pt = sample[k - 1]
        print(f"   {k}, seed {MAIN[1] + pi}: {text(C.M[pi, max(0, pt - 24):pt + 25])}")

print("X7. DOES SHE AVOID FAMILY WORDS, OR ONLY RARE ONES? (written / read of 姊 妹 娘 姐 together, against sets as rare)")
pool7 = [c for c in HAN_S if c not in KIN10_S and census[c] > 0]
near7 = [sorted(pool7, key=lambda c: (abs(census[c] - census[k]), ID[c]))[:10] for k in "姊妹娘姐"]
for lab, K_ in (("temperature 0.85", C), ("temperature 1.0", CW)):
    cnt7 = torch.bincount(K_.M[:, 1:].flatten(), minlength=N).double()

    def used(cs):
        return float(sum(cnt7[ID[c]] for c in cs)) / float(K_.han.sum()) / (sum(census[c] for c in cs) / C_HAN)

    g7, res7 = torch.Generator().manual_seed(SEED), []
    while len(res7) < SETS:
        pick = [near7[k][int(torch.randint(10, (1,), generator=g7))] for k in range(4)]
        if len(set(pick)) == 4:
            res7.append(used(pick))
    res7, mine7 = torch.tensor(res7, dtype=F64), used("姊妹娘姐")
    below = float((res7 < mine7).double().mean())
    print(f"   {lab}: family {mine7:.2f}; {SETS:,} sets of four characters read about as often: median {float(res7.median()):.2f}, 5th percentile "
          f"{float(res7.quantile(0.05)):.2f}; {pc(below)} of them lie lower -> {'she avoids family words' if below < 0.05 else 'no more than other characters as rare'}")
print("   the ten stand-ins for each: " + " | ".join(f"{k}: {''.join(x)}" for k, x in zip("姊妹娘姐", near7)))

print(f"X8. MORE WORDS SHE COULD SPELL ({POOL.P:,} poems at 0.85)")
print("   " + " · ".join(f"{w} ({mean}) {JOIN.count(w)}" for w, mean in (
    ("成親", "to marry"), ("成家", "to start a family"), ("愛人", "lover, spouse"), ("情人", "lover"), ("老子", "father, coarse; also Laozi"),
    ("生我", "gave birth to me"), ("生你", "gave birth to you"), ("小妹", "little sister"), ("少女", "girl"), ("我的娘啊", "oh my, or my mother"))))
for w in ("成親", "成家", "老子", "生我"):
    for x in [x for x in TXT if w in x][:3]:
        k = x.index(w)
        print(f"      {w}: {flat(x[max(0, k - 12):k])}【{w}】{flat(x[k + len(w):k + 14])}")

got = sha()
print(f"\ngate: weights sha256 at the end {got[:8]}...{got[-5:]} {'OK' if got == SHA else 'CHANGED'}")
print("END OF OUTPUT")
print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
