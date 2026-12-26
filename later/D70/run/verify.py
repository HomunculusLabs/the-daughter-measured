"""D70 verify — the numbers of result.json and output.txt again, with separate code.

Differences to analyze.py: every forward pass is daughter.py's own, each arm loaded with the daughter.py of its own folder; a silenced neuron and the stripped rows are
changed weights in memory, the pointer and L0H0's link are cut inside _scores(); the column "fork reads stock pages" is not measured but derived by algebra from stock's
own chances; text is counted with sets, str.count and split; other random numbers for the intervals. Both weights files are only read.
"""
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import sys
import time

sys.dont_write_bytecode = True
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
T0, F64 = time.time(), torch.float64
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
HOME = os.path.expanduser("~/Projects")
STOCK, FORK = f"{HOME}/daughter-eim1/weights/daughter-eim1", f"{HOME}/daughter-furnished"
SHA = {STOCK: "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90", FORK: "87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff"}
R = json.load(open(os.path.join(RUN, "result.json"), encoding="utf8"))
OUTPUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
FIRST, N, NF, TEMP = 70_000_001, 20_000, 10_000, 0.85
bad = []


def check(what, ok, more=""):
    print(f"{'PASS' if ok else 'FAIL'}  {what}{'  ' + more if more else ''}")
    if not ok:
        bad.append(what)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def module(folder, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(folder, "daughter.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Daughter


# ------------------------------------------------------------------ files
def tensors(path):
    """name -> (dtype, shape, raw bytes), without any library"""
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    return {k: (v["dtype"], v["shape"], raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]) for k, v in head.items() if k != "__metadata__"}


mt = {d: os.stat(f"{d}/model.safetensors").st_mtime_ns for d in SHA}
for d in SHA:
    check(f"start: sha256 of {d}/model.safetensors", sha(f"{d}/model.safetensors") == SHA[d])
A, B = tensors(f"{STOCK}/model.safetensors"), tensors(f"{FORK}/model.safetensors")
differ = [k for k in A if A[k] != B[k]]
fa, fb = (struct.unpack(f"<{128 * 384}f", x["bias"][2]) for x in (A, B))
cols = sorted({i % 384 for i in range(128 * 384) if fa[i] != fb[i]})
design = json.load(open(os.path.join(RUNS, "20261225-xmas-D68", "design.json"), encoding="utf8"))
check("raw bytes: the files differ in the tensor bias only, in 16 columns, those of D68's design.json", list(A) == list(B) and differ == ["bias"] and cols == sorted(e["id"] for e in design["edit"]))
head = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
stamp = open(os.path.join(RUN, "prereg-stamp.txt"), encoding="utf8").read()
check("PREREG.md above 'Deviations' and the copy PREREG-as-registered.md carry the registered hashes",
      hashlib.sha256(head.split("## Deviations")[0].encode()).hexdigest() in stamp and sha(os.path.join(RUN, "PREREG-as-registered.md")) in stamp)

DS, DF = module(f"{HOME}/daughter-eim1", "daughter_of_stock"), module(FORK, "daughter_of_fork")
MODEL = {"stock": DS.load(STOCK), "fork": DF.load(FORK)}
V = MODEL["stock"].vocab
ID = {c: i for i, c in enumerate(V)}
EID = [e["id"] for e in design["edit"]]
KF = torch.ones(384, dtype=F64)
for i in EID:
    KF[i] = math.exp(float(MODEL["fork"].W["bias"][5, i]) - float(MODEL["stock"].W["bias"][5, i]))
CFG = {"config": MODEL["stock"].c, "vocab": V}


# ------------------------------------------------------------------ changed models, through daughter.py's own code
def silenced(m):
    s = m.W["layers.1.second"].clone()
    s[:, 125] = 0                                            # what neuron 125 writes
    return type(m)({**m.W, "layers.1.second": s}, CFG)


def stripped(m):
    d = m.W["descriptors"].clone()
    d[96:] = 0
    return type(m)({**m.W, "descriptors": d}, CFG)


def cutter(m, link=False):
    """nothing to copy; with link=True also L0H0's look from step .t[r] to place .j[r] in row r"""
    class Cut(type(m)):
        def _scores(self, x, name, index):
            s = super()._scores(x, name, index)
            if name == "pointer":
                return torch.full_like(s, -torch.inf)
            if link and name == "layers.0.heads.0":
                s[torch.arange(len(s)), self.t, self.j] = -torch.inf
            return s
    return Cut(m.W, CFG)


# ------------------------------------------------------------------ characters
rhyme = torch.full((384,), -1)
signs = set("~＊。，？！\n ")
for ln in open(os.path.join(RUNS, "20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    if ln.startswith("# "):
        continue
    ch, _, _, vals = ln.rstrip("\n").split("\t")
    if ch in "⏎␣" or ch in signs:
        continue
    full = [int(r) for r in re.findall(r"(\d+):1(?= |$)", vals) if int(r) < 115]
    rhyme[ID[ch]] = full[0] if full else 115
assert int((rhyme >= 0).sum()) == 376
PART = {ID[c] for c in "了呢啊呀嗎吧啦嘛也兮的著過麼"}
ispart = torch.tensor([i in PART for i in range(384)])


# ------------------------------------------------------------------ per-poem numbers
def last_tilde(ids):
    t = torch.arange(ids.shape[1]).expand_as(ids)
    return torch.where(ids == ID["~"], t, -1).cummax(1).values


def cue_numbers(copy, pos2, ids):
    """queries 20..79. A target is j with the character before it, c = ids[j-1]. Sums over j built from three nested sets: c Chinese, c in the query's rhyme, c the query itself."""
    n, T = ids.shape
    prev = torch.cat([torch.zeros(n, 1, dtype=torch.long), ids[:, :-1]], 1)
    real = (torch.arange(T) >= 1)[None, None] & torch.ones(T, T, dtype=torch.bool).tril()[None]
    content = copy.log() - pos2[:T, :T]
    content = torch.where(torch.ones(T, T, dtype=torch.bool).tril(), content, 0.0)
    q = ids[:, :, None]
    c = prev[:, None]
    equal = (c == q) & real
    chinese = (rhyme[c] >= 0) & real
    inrhyme = chinese & (rhyme[c] == rhyme[q])
    han = rhyme[ids] >= 0
    s = lambda m: (content * m).sum(-1)  # noqa: E731
    k = lambda m: m.sum(-1)  # noqa: E731
    nr, no = k(inrhyme) - k(equal & chinese), k(chinese) - k(inrhyme)
    adv = (s(inrhyme) - s(equal & chinese)) / nr.clamp_min(1) - (s(chinese) - s(inrhyme)) / no.clamp_min(1)
    any_ = equal.any(-1)
    top = copy.argmax(-1)
    hit = equal.gather(-1, top[..., None])[..., 0]
    ev = any_ & han & (nr >= 1) & (no >= 1)
    late = torch.arange(T) >= 20
    x97 = ev & (rhyme[ids] != 97)
    f = lambda m: m[:, late].to(F64).sum(1)  # noqa: E731
    out = dict(ind=f(any_), hit=f(any_ & hit), indch=f(any_ & han), hitch=f(any_ & han & hit), chance=f(any_ * k(equal) / torch.arange(1, T + 1)))
    for name, m in (("all", ev), ("x97", x97), ("x97p", x97 & ~ispart[ids])):
        out["n_" + name], out["adv_" + name] = f(m), f(adv * m)
    return out


def drawn(lp):
    lp = lp.clone()
    lp[..., 1] = -torch.inf
    return (lp / TEMP).softmax(-1)


def H2(p):
    return -(p * p.clamp_min(1e-300).log2()).sum(-1)


def reading(m, pages, algebra=False, parts="abcefg", size=125):
    """per-poem sums for one arm on its pages; algebra=True adds the fork's numbers on the same pages, derived from stock's chances alone"""
    quiet, bare, nocopy, cut = silenced(m), stripped(m), cutter(m), cutter(m, link=True)
    moon, tilde = ID["月"], ID["~"]
    acc = []
    for ids in pages[:, :80].split(size):
        n, d, cache = len(ids), {}, {}
        p = m.forward(ids, cache).exp()
        copy = cache["copy"]
        B = copy.sum(-1)
        d["B"], d["H"] = B, H2(p).mean(1)
        copied = torch.zeros_like(p).scatter_add_(2, ids[:, None].expand(-1, 80, -1), copy)
        voc = p - copied                                     # the vocabulary part
        Z = 1 + (voc[..., EID] * (KF[EID] - 1)).sum(-1)
        if algebra:
            d["B_alg"], d["H_alg"] = B / Z, H2((voc * KF + copied) / Z[..., None]).mean(1)
        if "a" in parts:
            d.update(cue_numbers(copy, m.W["position.2"], ids))
        if "g" in parts:
            c2 = {}
            bare.forward(ids, c2)
            d.update({k + "_bare": v for k, v in cue_numbers(c2["copy"], m.W["position.2"], ids).items()})
        if "e" in parts:
            a, c2 = cache["layers.1.mlp"][..., 125], {}
            p1 = quiet.forward(ids, c2).exp()
            d.update(a=a.sum(1), on=(a > 0).to(F64).sum(1), top=a.amax(1), m0=p[..., moon].sum(1), m1=p1[..., moon].sum(1))
            if algebra:
                voc1 = p1 - torch.zeros_like(p1).scatter_add_(2, ids[:, None].expand(-1, 80, -1), c2["copy"])
                d.update(m0_alg=(p[..., moon] / Z).sum(1), m1_alg=(p1[..., moon] / (1 + (voc1[..., EID] * (KF[EID] - 1)).sum(-1))).sum(1))
        if "f" in parts:
            opener = last_tilde(ids)
            pos = torch.arange(80) - opener
            r, t = ((ids == ID["。"]) & (pos >= 1) & (pos <= 5)).nonzero().T
            j = opener[r, t]
            q0 = drawn(nocopy.forward(ids)[r, t])
            q1 = torch.empty_like(q0)
            order = t.argsort()                              # places at similar steps together, so that short texts stay short
            for k in order.split(size):
                T = int(t[k].max()) + 1
                cut.t, cut.j = t[k], j[k]
                q1[k] = drawn(cut.forward(ids[r[k], :T])[torch.arange(len(k)), t[k]])
            add = lambda v: torch.zeros(n, dtype=F64).index_add_(0, r, v)  # noqa: E731
            d.update(stops=add(torch.ones(len(r), dtype=F64)), o0=add(q0[:, tilde]), o1=add(q1[:, tilde]), w0=add(cache["layers.0.heads.0"][r, t, j]))
            if algebra:
                f = lambda q: q[:, tilde] / (1 + (q[:, EID] * (KF[EID] ** (1 / TEMP) - 1)).sum(-1))  # noqa: E731
                d.update(o0_alg=add(f(q0)), o1_alg=add(f(q1)))
        acc.append(d)
    return {k: torch.cat([d[k] for d in acc]) for k in acc[0]}


def off_reading(m, pages, algebra=False):
    nocopy, out, alg = cutter(m), [], []
    for ids in pages[:, :80].split(250):
        p = nocopy.forward(ids).exp()
        out.append(H2(p).mean(1))
        if algebra:
            q = p * KF
            alg.append(H2(q / q.sum(-1, keepdim=True)).mean(1))
    return torch.cat(out), torch.cat(alg) if algebra else None


def budget_curve(B, pages):
    """per poem: sums and counts by place; and by place x step for poems that wrote three or more ~"""
    ids = pages[:, :80]
    pos = torch.arange(80) - last_tilde(ids)
    bk = (pos >= 1).long() + (pos >= 2) + (pos >= 4) + (pos >= 8) + (pos >= 16)
    one = torch.nn.functional.one_hot(bk, 6).to(F64)        # poems x steps x 6
    heavy = ((pages[:, 1:] == ID["~"]).sum(1) >= 3).to(F64)
    s9, c9 = one[:, 16:] * B[:, 16:, None] * heavy[:, None, None], one[:, 16:] * heavy[:, None, None]
    return dict(s=(one * B[..., None]).sum(1), c=one.sum(1), s9=s9.flatten(1), c9=c9.flatten(1), B=B.sum(1))


def rise9(w, q):
    s, c = (w @ q["s9"]).view(-1, 64, 6), (w @ q["c9"]).view(-1, 64, 6)
    seen = (q["c9"].sum(0).view(64, 6) >= 1).all(-1)
    ok = (c >= 1).all(-1) & seen
    m = torch.where(ok[..., None], s / c.clamp_min(1), 0.0).sum(1) / ok.sum(1, keepdim=True)
    return m[:, 5] - m[:, 2]


def numbers(w, d, q, alg=False):
    """the table's numbers from per-poem sums, for each row of w"""
    x = "_alg" if alg else ""
    r = lambda a, b: (w @ a) / (w @ b)  # noqa: E731
    v, steps = {}, 80 * w.sum(1)
    if "hit" in d:
        v.update(a1=100 * r(d["hit"], d["ind"]), a2=r(d["adv_all"], d["n_all"]), a3=r(d["adv_x97"], d["n_x97"]))
    if "hit_bare" in d:
        v.update({k: r(d[f"adv_{s}_bare"], d[f"n_{s}"]) - r(d[f"adv_{s}"], d[f"n_{s}"]) for k, s in (("g1", "x97"), ("g2", "all"), ("g3", "x97p"))},
                 g4=100 * (r(d["hitch_bare"], d["indch"]) - r(d["hitch"], d["indch"])))
    if q is not None:
        c = (w @ q["s"]) / (w @ q["c"])
        v.update({f"b{k + 2}": c[:, k] for k in range(6)}, b1=(w @ q["B"]) / steps, b8=c[:, 5] - c[:, 2], b9=rise9(w, q))
    if "H" + x in d:
        v["c3"] = (w @ d["H" + x]) / w.sum(1)
    if "m0" in d:
        v.update(e1=100 * (r(d["m1" + x], d["m0" + x]) - 1), e2=(w @ d["a"]) / steps, e3=100 * (w @ d["on"]) / steps, e4=((w > 0) * d["top"]).amax(1))
    if "o0" in d:
        v.update(f1=100 * r(d["o0" + x], d["stops"]), f2=100 * r(d["o1" + x], d["stops"]), f3=100 * r(d["o1" + x] - d["o0" + x], d["stops"]))
    return v


# ------------------------------------------------------------------ text, in plain Python
CLASS13 = {99: 100, 101: 100, 115: 100, 106: 105, 108: 107, 111: 110, 112: 110}
sys.path.insert(0, os.path.join(RUNS, "20261224-wave2-D15"))
from sounds import load_table  # noqa: E402

PY = load_table()
R18 = {c: PY[c]["r18"] for c in PY}
R19 = {V[i]: int(rhyme[i]) for i in range(384) if rhyme[i] >= 0}
KINDS = {"rows": R19, "kinds": {c: CLASS13.get(r, r) for c, r in R19.items()}, "classes": R18}
HAN = sorted(R19)
HI = {c: k for k, c in enumerate(HAN)}


def text_numbers(texts):
    var = torch.tensor([len({t[i:i + 2] for i in range(80)}) / 80 for t in texts], dtype=F64)
    love = torch.tensor([t.count("愛你") for t in texts], dtype=F64)
    return var, love


def line_ends(text):
    """last Chinese characters of the complete lines, stanza by stanza"""
    out, stanzas = [], text.split("~")
    for k, st in enumerate(stanzas):
        lines = re.split("[。？！\n]", st)
        if k == len(stanzas) - 1:
            lines = lines[:-1]                               # cut off by the 80-character limit
        ends = [[c for c in ln if c in R19] for ln in lines]
        out.append([e[-1] for e in ends if e])
    return out


def rhymes(texts):
    rows, neighbours, same = [], 0, 0
    for p, t in enumerate(texts):
        got = set()
        for ends in line_ends(t):
            for a, b in zip(ends, ends[1:]):
                neighbours += 1
                same += a == b
                if a != b and frozenset((a, b)) not in got:
                    got.add(frozenset((a, b)))
                    rows.append((p, a, b))
    po = torch.tensor([r[0] for r in rows])
    X, Y = (torch.zeros(len(texts), 376, dtype=F64) for _ in (0, 1))
    X.index_put_((po, torch.tensor([HI[r[1]] for r in rows])), torch.ones(len(rows), dtype=F64), accumulate=True)
    Y.index_put_((po, torch.tensor([HI[r[2]] for r in rows])), torch.ones(len(rows), dtype=F64), accumulate=True)
    hits = {k: torch.zeros(len(texts), dtype=F64).index_add_(0, po, torch.tensor([lab[a] == lab[b] for _, a, b in rows], dtype=F64)) for k, lab in KINDS.items()}
    return dict(n=len(rows), neighbours=neighbours, same=same, X=X, Y=Y, hits=hits)


def tilt(w, r):
    cx, cy, out = w @ r["X"], w @ r["Y"], {}
    n = cx.sum(1)
    twin = (cx * cy).sum(1)                                  # second ends that would be the same character: left out
    for k, lab in KINDS.items():
        names = sorted(set(map(str, lab.values())))
        g = torch.tensor([names.index(str(lab[c])) for c in HAN])
        gx, gy = (torch.zeros(len(w), len(names), dtype=F64).index_add_(1, g, z) for z in (cx, cy))
        chance = ((gx * gy).sum(1) - twin) / (n * n - twin)
        rate = (w @ r["hits"][k]) / n
        out[k] = (rate / chance, rate, chance)
    return out


# ------------------------------------------------------------------ poems
def poems(name, label, pointer):
    texts, seeds = [], []
    with gzip.open(os.path.join(RUN, f"{name}.jsonl.gz"), "rt", encoding="utf8") as f:
        for ln in f:
            d = json.loads(ln)
            if d["label"] != label or d["pointer"] != pointer or len(d["text"]) != 81 or d["text"][0] != "~":
                raise SystemExit(f"FAIL  {name}: a wrong line")
            texts.append(d["text"])
            seeds.append(d["seed"])
    return texts, torch.tensor([[ID[c] for c in t] for t in texts]), seeds


LAB = {"stock": "stock (original weights)", "fork": "fork (daughter-furnished, D68)"}
T, P = {}, {}
for arm in LAB:
    for kind, n in (("main", N), ("off", NF)):
        T[kind, arm], P[kind, arm], s = poems(f"{kind}-{arm}", LAB[arm], "on" if kind == "main" else "off")
        check(f"{kind}-{arm}.jsonl.gz: {len(s):,} labeled poems, seeds {s[0]}..{s[-1]}", s == list(range(FIRST, FIRST + n)))
    pick = [(k * 1543 + 11) % N for k in range(30)]
    ok = sum(MODEL[arm].generate("~", 80, temperature=TEMP, seed=FIRST + k) == T["main", arm][k] for k in pick)
    ok2 = sum(cutter(MODEL[arm]).generate("~", 80, temperature=TEMP, seed=FIRST + k % NF) == T["off", arm][k % NF] for k in pick[:12])
    check(f"{arm}: generate() of its own folder writes the saved poems, 30 other seeds; with the pointer cut, 12", ok == 30 and ok2 == 12, f"{ok}, {ok2}")
TA, PA, SA = poems("anchor-stock", LAB["stock"], "on")
TO, PO, SO = poems("anchor-off-stock", LAB["stock"], "off")
at = {s: k for k, s in enumerate(SA)}

# ------------------------------------------------------------------ anchors: the cards' digits
m0 = MODEL["stock"]
one = lambda n: torch.ones(1, n, dtype=F64)  # noqa: E731
sl = lambda a, b: slice(at[a], at[b] + 1)  # noqa: E731
d = reading(m0, PA[sl(1, 24)], parts="a")
v = numbers(one(24), d, None)
check("anchor D09: 1,032 queries, 0.808, chance 0.095; D01: budget 0.261", f"{int(d['ind'].sum())} {float(v['a1']) / 100:.3f} {float(d['chance'].sum() / d['ind'].sum()):.3f} {float(d['B'].mean()):.3f}" == "1032 0.808 0.095 0.261")
d = reading(m0, PA[sl(50001, 50400)], parts="ag")
v = {k: float(x) for k, x in numbers(one(400), d, None).items()}
got = f"{int(d['hit'].sum())} {int(d['ind'].sum())} {v['a2']:.4f} {v['a3']:.4f} {v['g1']:.4f} {v['g2']:.4f} {v['g3']:.4f} {v['g4']:.3f} {int(d['n_all'].sum())} {int(d['n_x97'].sum())} {int(d['n_x97p'].sum())} {int(d['indch'].sum())}"
check("anchor D63: hits, discrimination, strip, event counts", got == "14106 17370 -0.1842 -0.0775 -0.2511 -0.1552 -0.2483 -1.875 7822 4724 4418 10828", got)
p = PA[sl(2500001, 2502000)]
q = budget_curve(torch.cat([(lambda c: (m0.forward(x, c), c["copy"].sum(-1))[1])({}) for x in p[:, :80].split(250)]), p)
c = (q["s"].sum(0) / q["c"].sum(0)).tolist()
got = " ".join(f"{x:.3f}" for x in c) + f" {float(q['B'].sum()) / 160000:.3f} {c[5] - c[2]:.3f} {float(rise9(one(2000), q)):.3f}"
check("anchor D25: curve, mean, both rises", got == "0.104 0.122 0.182 0.217 0.255 0.343 0.256 0.161 0.067", got)
a, b = text_numbers(TA[sl(21, 200)]), text_numbers(TO[20:])
h = torch.cat([H2(m0.forward(x).exp()).mean(1) for x in PA[sl(21, 200)][:, :80].split(90)])
got = " ".join(f"{float(x.mean()):.3f}" for x in (a[0], b[0], h, off_reading(m0, PO[20:])[0], a[1], b[1]))
check("anchor D06: variety, entropy, 愛你, pointer on and off", got == "0.668 0.810 4.192 4.556 1.483 1.911", got)
r1, r2 = rhymes(TA[sl(1, 400)]), rhymes(TA[sl(5100001, 5110000)])
t1, t2 = tilt(one(400), r1), tilt(one(10000), r2)
got = f"{r1['n']} {100 * float(t1['classes'][1]):.2f} {r2['n']} {100 * float(t2['rows'][1]):.2f} {100 * float(t2['rows'][2]):.2f} {100 * float(t2['classes'][1]):.2f} {100 * float(t2['classes'][2]):.2f}"
check("anchor D15 and D51: pairs, rhyme, chance", got == "3168 6.16 79390 7.63 7.13 6.29 5.74", got)
d = reading(m0, PA[sl(180001, 181000)], parts="e")
v = {k: float(x) for k, x in numbers(one(1000), d, None).items()}
got = f"{v['e1']:.2f} {v['e2']:.4f} {v['e3']:.1f} {v['e4']:.4f}"
check("anchor D18: silenced, mean, on, largest", got == "0.12 0.0276 11.8 0.7965", got)
d = reading(m0, PA[sl(2001, 3000)], parts="f")
v = {k: float(x) for k, x in numbers(one(1000), d, None).items()}
got = f"{int(d['stops'].sum())} {v['f1']:.1f} {v['f2']:.1f} {v['f3']:.1f} {100 * float(d['w0'].sum() / d['stops'].sum()):.1f}"
check("anchor D16: places, odds, link cut (each place in a text of its own), lift, weight", got == "3425 17.8 33.5 15.7 61.4", got)
print(f"      {time.time() - T0:.0f} s")

# ------------------------------------------------------------------ the battery again
VAL, DATA = {}, {}
for arm in LAB:
    pages = P["main", arm][:NF]
    d = reading(MODEL[arm], pages, algebra=arm == "stock")
    d["Hoff"], alg = off_reading(MODEL[arm], P["off", arm], algebra=arm == "stock")
    q = budget_curve(d["B"], pages)
    tx, to = text_numbers(T["main", arm]), text_numbers(T["off", arm])
    DATA[arm] = (d, q, tx, to, rhymes(T["main", arm]))
    if arm == "stock":
        ALG = (d, budget_curve(d["B_alg"], pages), alg)
    print(f"      {arm} read, {time.time() - T0:.0f} s")


def everything(arm, wf, wn):
    d, q, tx, to, rh = DATA[arm]
    v = numbers(wf, d, q)
    v.update(c4=(wf @ d["Hoff"]) / wf.sum(1), c1=(wn @ tx[0]) / wn.sum(1), c5=(wn @ tx[1]) / wn.sum(1), c2=(wf @ to[0]) / wf.sum(1), c6=(wf @ to[1]) / wf.sum(1))
    t = tilt(wn, rh)
    v.update(d1=t["rows"][0], d2=t["kinds"][0], d3=t["classes"][0])
    return v


tab = R["table"]
for arm in LAB:
    v = everything(arm, one(NF), one(N))
    off = [k for k in tab if not close(float(v[k]), tab[k][arm], 1e-8)]
    check(f"{arm} on its own pages: all {len(tab)} numbers of the table", len(v) == len(tab) and not off, " ".join(f"{k} {float(v[k])} {tab[k][arm]}" for k in off))
v = numbers(one(NF), ALG[0], ALG[1], alg=True)
v["c4"] = ALG[2].mean()[None]
off = [k for k in v if not close(float(v[k]), tab[k]["fork_on_stock"], 1e-8)]
check(f"the fork on stock's pages: {len(v)} numbers follow from stock's chances and the 16 factors alone", not off, " ".join(f"{k} {float(v[k])} {tab[k]['fork_on_stock']}" for k in off))
rest = [k for k in tab if k not in v]
check(f"   the other {len(rest)} are counts of the text and equal stock's", all(tab[k]["fork_on_stock"] == tab[k]["stock"] for k in rest) and sorted(rest) == ["c1", "c2", "c5", "c6", "d1", "d2", "d3"])
g = torch.Generator().manual_seed(4711)
draws = 1500
w = {n: torch.stack([torch.bincount(torch.randint(0, n, (n,), generator=g), minlength=n) for _ in range(draws)]).to(F64) for n in (NF, N)}
vs, vf = everything("stock", w[NF], w[N]), everything("fork", w[NF], w[N])
states, worst = {}, 0.0
for k in tab:
    lo, hi = torch.quantile(vf[k] - vs[k], torch.tensor([.025, .975], dtype=F64)).tolist()
    x, tol = tab[k], tab[k]["tol"]
    states[k] = "inside" if -tol <= lo and hi <= tol else "OUTSIDE" if lo > tol or hi < -tol else "open"
    worst = max(worst, max(abs(lo - x["lo"]), abs(hi - x["hi"])) / max(x["hi"] - x["lo"], 1e-12))
off = [k for k in tab if states[k] != tab[k]["state"]]
check(f"intervals with other random numbers ({draws} resamples): the same call for all {len(tab)}", not off, f"largest shift of an end {100 * worst:.0f}% of the interval's width; differing: {off or 'none'}")
tolerance = dict(a1=.6, a2=.044, a3=.044, **{f"b{k}": .008 for k in range(1, 10)}, c1=.015, c2=.015, c3=.057, c4=.057, c5=.148, c6=.191, d1=.041, d2=.041, d3=.041, e1=.02, e2=.0014, e3=.59, e4=.104,
                 f1=.66, f2=.66, f3=.66, g1=.044, g2=.044, g3=.044, g4=.65)
check("the tolerances are those of PREREG.md, typed again here", {k: tab[k]["tol"] for k in tab} == tolerance)
sp = R["same_page"]
verdict = {}
for m in "abcdefg":
    st = [tab[k]["state"] for k in tab if k[0] == m]
    verdict[m] = "MOVED" if "OUTSIDE" in st else "AGREES" if set(st) == {"inside"} else "OPEN"
exact = all(sp[k] == 0 for k in ("states", "pointer scores", "pointer scores, stripped", "n125", "L0H0 weight on ~", "states, pointer off", "top targets changed", "top targets changed, stripped"))
closed = max(sp[k] for k in ("next-character chances", "copy budget", "entropy", "月, untouched", "月, n125 silenced", "odds of ~", "odds of ~, link cut", "next-character chances, pointer off", "entropy, pointer off"))
check("same page: everything before the bias exactly equal, everything after it within 1e-9 of the closed form", exact and closed <= 1e-9, f"{closed:.1e}")
ids = P["main", "stock"][NF:NF + 300, :80]
ca, cb = {}, {}
MODEL["stock"].forward(ids, ca)
MODEL["fork"].forward(ids, cb)
check("   and through daughter.py itself, on 300 stock poems outside the first 10,000: attention and neurons bit for bit", all(torch.equal(ca[k], cb[k]) for k in ca if k != "copy") and not torch.equal(ca["copy"], cb["copy"]))
card = "SUSPICIOUS" if "MOVED" in verdict.values() else f"CONSISTENT, {list(verdict.values()).count('OPEN')} OPEN" if "OPEN" in verdict.values() else "CONSISTENT"
check(f"verdicts by the rules: {' '.join(f'{m} {x}' for m, x in verdict.items())}; card {card}", verdict == R["measure"] and card == R["verdict"] and f"CARD VERDICT: {card}" in OUTPUT)

# ------------------------------------------------------------------ rhyme in detail, partings, the edit
for arm in LAB:
    rh, x = DATA[arm][4], R["rhyme"][arm]
    t = tilt(one(N), rh)
    check(f"{arm}: rhyme pairs {rh['n']:,}, same character {rh['same']:,} of {rh['neighbours']:,}, rates and chances", [rh["n"], rh["same"], rh["neighbours"]] == [x["pairs"], x["same"], x["neighbours"]]
          and all(close(100 * float(t[k][1]), x[k]["rate"]) and close(100 * float(t[k][2]), x[k]["chance"]) for k in KINDS))
pt = []
for kind in ("main", "off"):
    n = h = 0
    for a, b in zip(T[kind, "stock"], T[kind, "fork"]):
        if a != b:
            n += 1
            h += ID[b[next(i for i in range(81) if a[i] != b[i])]] in EID
    pt += [n, h]
check(f"partings: {pt[0]:,} poems differ, {pt[1]:,} part where the fork writes one of the 16; pointer off {pt[2]:,}, {pt[3]:,}", pt == R["partings"])
joined = {arm: "".join(t[1:] for t in T["main", arm]) for arm in LAB}
cats = {arm: sum("貓" in t for t in T["main", arm]) for arm in LAB}
inl = [sum(joined[arm].count(c) for c in design["inline"]) for arm in ("stock", "fork")]
check(f"the edit: 貓 in {cats['stock']} and {cats['fork']} poems, in-line characters {inl[0]:,} and {inl[1]:,}, the 16 one by one", cats == R["edit"]["cats"] and inl == R["edit"]["inline"][:2]
      and all([joined["stock"].count(c), joined["fork"].count(c)] == x for c, x in R["edit"]["counts"].items()))

# ------------------------------------------------------------------ X
W = m0.W
cnt = [round(math.exp(float(W["bias"][0, i])) * 57714 / 384) - 1 for i in range(384)]
inline = [ID[c] for c in design["inline"]]
ln1 = lambda n: math.log(n + 1)  # noqa: E731


def curve(xs, ys):
    """quadratic through normal equations on centred x"""
    x, y = torch.tensor(xs, dtype=F64), torch.tensor(ys, dtype=F64)
    c = x.mean()
    M = torch.stack([(x - c) ** k for k in range(3)], 1)
    b = torch.linalg.inv(M.T @ M) @ (M.T @ y)
    f = lambda z: sum(float(b[k]) * (z - float(c)) ** k for k in range(3))  # noqa: E731
    return f, math.sqrt(sum((f(a) - b_) ** 2 for a, b_ in zip(xs, ys)) / (len(xs) - 3))


def judge(value, f, s, chars):
    num = den = llr = 0.0
    for e in design["edit"]:
        if e["char"] in chars:
            c0, c1, m_ = f(ln1(e["read"])), f(ln1(e["place"])), value[e["id"]]
            llr += ((m_ - c0) ** 2 - (m_ - c1) ** 2) / (2 * s * s)
            num, den = num + (m_ - c0) * (c1 - c0), den + (c1 - c0) ** 2
    return llr, num / den


iw, ow = W["input.word"].T, W["output.word"].T
lenA = iw.pow(2).sum(1).sqrt().log().tolist()
phi = torch.cat([iw, ow, iw.norm(dim=1).log()[:, None], ow.norm(dim=1).log()[:, None]], 1)
perm = torch.randperm(324, generator=torch.Generator().manual_seed(20261225)).tolist()
ylog = torch.tensor([ln1(c) for c in cnt], dtype=F64)


def fit(train, test, lam):
    """ridge as least squares on an enlarged table"""
    mu, sd = phi[train].mean(0), phi[train].std(0)
    X, y = (phi[train] - mu) / sd, ylog[train] - ylog[train].mean()
    big = torch.cat([X, math.sqrt(lam) * torch.eye(X.shape[1], dtype=F64)])
    beta = torch.linalg.lstsq(big, torch.cat([y, torch.zeros(X.shape[1], dtype=F64)])[:, None], driver="gelsd").solution[:, 0]
    return (phi[test] - mu) / sd @ beta + ylog[train].mean()


best = None
for k in range(-2, 11):
    lam, pred = 10 ** (k / 2), torch.empty(324, dtype=F64)
    for f in range(10):
        te = sorted(perm[f::10])
        tr = [i for i in range(324) if i not in set(te)]
        pred[te] = fit([inline[i] for i in tr], [inline[i] for i in te], lam)
    e = float((pred - ylog[inline]).pow(2).mean())
    if best is None or e < best[0]:
        best = (e, lam, pred)
valB = {i: float(x) for i, x in zip(inline, best[2])}
valB.update({i: float(x) for i, x in zip(EID, fit(inline, EID, best[1]))})
all16 = {e["char"] for e in design["edit"]}
sets = {"the 14": all16 - {"貓", "幸"}, "all 16": all16, "the 12 whose length I had not seen": all16 - {"貓", "幸", "兮", "妹"}}
for name, val in (("A", {i: lenA[i] for i in range(384)}), ("B", valB)):
    f, s = curve([ln1(cnt[i]) for i in inline], [val[i] for i in inline])
    got = {k: judge(val, f, s, c) for k, c in sets.items()}
    ok = close(s, R["X1"][name]["scatter"], 1e-7) and all(close(got[k][j], R["X1"][name][k][j], 1e-6) for k in sets for j in (0, 1))
    check(f"X1 meter {name}: the 14 give ln ratio {got['the 14'][0]:+.2f}, L {got['the 14'][1]:+.2f}; all 16 {got['all 16'][0]:+.2f}; the 12 {got['the 12 whose length I had not seen'][0]:+.2f}", ok)
l = R["X1"][R["X1"]["best"]]["the 14"][0]
check(f"X1 call: {R['X1']['verdict']}", R["X1"]["verdict"] == ("READ AT THE TABLE'S COUNTS" if l <= -math.log(10) else "READ AT THE ALPHABET'S COUNTS" if l >= math.log(10) else "CANNOT TELL") and f"X1: {R['X1']['verdict']}" in OUTPUT)
grab = {}


class Last(type(m0)):
    def _scores(self, x, name, index):
        if name == "pointer":
            grab["f"] = x                                    # the normalised last state
        return super()._scores(x, name, index)


lm, tot = Last(W, CFG), torch.zeros(128, dtype=F64)
for x in P["main", "stock"][:400, :80].split(100):
    lm.forward(x)
    tot += grab["f"].sum((0, 1))
push = (ow @ (tot / 32000)).tolist()
f, s = curve([ln1(cnt[i]) for i in inline], [push[i] for i in inline])
res = [(push[e["id"]] - f(ln1(e["read"])), math.log(float(KF[e["id"]]))) for e in design["edit"] if e["read"] > 0]
share = sum(a * b for a, b in res) / sum(b * b for _, b in res)
llr = sum(a * a - (a - b) ** 2 for a, b in res) / (2 * s * s)
check(f"X2: share made up {share:+.2f}, ln ratio {llr:+.2f}", close(share, R["X2"]["share"], 1e-6) and close(llr, R["X2"]["llr"], 1e-6) and close(s, R["X2"]["scatter"], 1e-7))

# ------------------------------------------------------------------ paper
fm = {}
for ln in OUTPUT.splitlines():
    m_ = re.match(r"  ([a-g]\d) ", ln)
    if m_ and "±" in ln:
        fm[m_.group(1)] = ln
nums = lambda t: [x.replace(",", "") for x in re.findall(r"[-+]?\d[\d,]*\.?\d*", t)]  # noqa: E731


def printed(k):
    got = nums(fm[k][49:])
    want = [tab[k][x] for x in ("stock", "fork", "diff", "lo", "hi")]
    return all(abs(float(a) - b) <= 0.5001 * 10 ** -len(a.split(".")[1]) for a, b in zip(got, want))


check("output.txt prints the numbers of result.json (stock, fork, difference, interval) in every line of the table", set(fm) == set(tab) and all(printed(k) for k in tab))
p = os.path.join(RUN, "index_line.txt")
if os.path.exists(p):
    line = open(p, encoding="utf8").read()
    have = {x.lstrip("+-") for x in nums(OUTPUT)}
    text = re.sub(r"\b[DLEn]\d+(?:H\d)?\b|L\d ?n\d+|\d{4}-\d\d-\d\d|\d{8}-\w+-D\d+|\[\[.*?\]\]|50\d* ?-", " ", line)
    miss = [x for x in nums(text) if x.lstrip("+-") not in have]
    check("every number in index_line.txt stands in output.txt; it is one line", not miss and line.count("\n") == 1, " ".join(miss))
poem = open(os.path.join(RUN, "poem.txt"), encoding="utf8").read()
check("poem.txt: seed 20261225, both arms, written again by generate()", all(MODEL[a].generate("~", 80, temperature=TEMP, seed=20261225).replace("\n", "⏎") in poem for a in LAB))
for d in SHA:
    check(f"end: {d}/model.safetensors has the same sha256 and modification time", sha(f"{d}/model.safetensors") == SHA[d] and os.stat(f"{d}/model.safetensors").st_mtime_ns == mt[d] == R["mtime"]["stock" if d == STOCK else "fork"])
print(f"\n{'ALL PASS' if not bad else 'FAILED: ' + '; '.join(bad)}   ({time.time() - T0:.0f} s)")
sys.exit(1 if bad else 0)
