"""D68 — verify.py: derives the results again without analyze.py's code (run 20261225-xmas-D68).

Plain Python on raw bytes and on the saved corpora; intervals by the delta method instead of the bootstrap; poems written again with
generate() from each arm's OWN folder (the fork through the fork's copy of daughter.py). Prints PASS or FAIL per check, last line ALL PASS or not.
"""
import collections
import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
P = os.path.expanduser("~/Projects")
ORIG, OPY = f"{P}/daughter-eim1/weights/daughter-eim1", f"{P}/daughter-eim1/daughter.py"
FORK, FPY = f"{P}/daughter-furnished", f"{P}/daughter-furnished/daughter.py"
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
bad = 0


def check(name, ok, extra=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {extra}" if extra else ""), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rd(name):
    return open(os.path.join(RUN, name), encoding="utf8").read()


print("D68 verify — fork = ~/Projects/daughter-furnished (edited copy), stock = the original")
check("original weights sha256 at the start", sha(f"{ORIG}/model.safetensors") == SHA, SHA)
mt = os.stat(f"{ORIG}/model.safetensors").st_mtime
check("original weights: modification time as on 2026-12-23", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)) == "2026-12-23 22:09:52")
check("original folder holds the same two files and nothing new", sorted(os.listdir(ORIG)) == ["config.json", "model.safetensors"])
fsha = sha(f"{FORK}/model.safetensors")
check("fork weights sha256 as recorded in fork.sha256 and FORK.md", rd("fork.sha256").startswith(fsha) and fsha in open(f"{FORK}/FORK.md", encoding="utf8").read(), fsha)
check("fork's config.json and daughter.py = the original's", sha(f"{FORK}/config.json") == sha(f"{ORIG}/config.json") and sha(FPY) == sha(OPY))

# ---------- the registration ----------
pre, reg, stamp, out = rd("PREREG.md"), rd("PREREG-as-registered.md"), rd("prereg-stamp.txt"), rd("output.txt")
top = pre.split("## Deviations")[0]
check("PREREG.md above 'Deviations' = the registered text", top == reg.split("## Deviations")[0] and hashlib.sha256(top.encode()).hexdigest() in stamp and hashlib.sha256(reg.encode()).hexdigest() in stamp)
t_reg = time.mktime(time.strptime(stamp[11:30], "%Y-%m-%d %H:%M:%S"))
check("registered before the fork's folder, its weights and every poem", all(os.stat(x).st_mtime > t_reg for x in (f"{FORK}/model.safetensors", f"{FORK}/daughter.py", f"{RUN}/fork-poems.jsonl.gz", f"{RUN}/stock-poems.jsonl.gz")), stamp.split(",")[0])

# ---------- raw weights ----------


def raw(path):
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    return json.loads(b[8:8 + n]), b[8 + n:]


ho, do = raw(f"{ORIG}/model.safetensors")
hf, df = raw(f"{FORK}/model.safetensors")


def bias_of(h, d):
    a = h["bias"]["data_offsets"][0]
    v = struct.unpack(f"<{128 * 384}f", d[a:a + 4 * 128 * 384])
    return [v[384 * t:384 * t + 384] for t in range(128)]


bo, bf = bias_of(ho, do), bias_of(hf, df)
V = json.load(open(f"{ORIG}/config.json", encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(V)}
names = [k for k in ho if k != "__metadata__"]
eq = [k for k in names if do[slice(*ho[k]["data_offsets"])] == df[slice(*hf[k]["data_offsets"])] and ho[k]["shape"] == hf[k]["shape"]]
check("30 of 31 tensors are the original's bit for bit, only `bias` differs", len(names) == 31 and len(eq) == 30 and "bias" not in eq)
check("the file's own label says fork", hf["__metadata__"]["label"] == "fork" and hf["__metadata__"]["parent_sha256"] == SHA)

# ---------- the edit, from PREREG's table and from D36's own files ----------
TAB = []
for ln in top.split("**The edited-bias table.**")[1].splitlines():
    c = [x.strip() for x in ln.strip("| ").split("|")]
    if len(c) == 10 and c[1].isdigit():
        TAB.append((c[0], int(c[1]), int(c[2]), int(c[3].split()[0]), c[6], c[7], float(c[8]), float(c[9])))
d36 = [ln.rstrip("\n").split("\t") for ln in open(f"{RUNS}/20261224-wave4-D36/displacement.tsv", encoding="utf8")][1:]
o36 = open(f"{RUNS}/20261224-wave4-D36/output.txt", encoding="utf8").read()
doubled = set(re.search(r"noise variance doubled: too rare \d+ \((.*?)\)", o36).group(1))
rule = {r[1] for r in d36 if r[3] and int(r[3]) - int(r[2]) >= 9 and float(r[6]) >= 0.9 and r[1] in doubled}
check("the inclusion rule on D36's own files gives the 16 characters of PREREG.md", rule == {t[0] for t in TAB} and len(TAB) == 16, "".join(sorted(rule, key=ID.get)))
check("old and new counts in the table = D36's 'read' and 'place suggests'", all(next((r[2], r[3]) for r in d36 if r[1] == t[0]) == (str(t[2]), str(t[3])) for t in TAB))
inl = [r[1] for r in d36 if r[3] and float(r[6]) < .5 and float(r[7]) < .5]
xs, ys = [math.log(int(next(r[2] for r in d36 if r[1] == c)) + 1) for c in inl], [bo[0][ID[c]] for c in inl]
mx, my = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
slope = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.fsum((a - mx) ** 2 for a in xs)
icpt = my - slope * mx
check("the map, fitted again on the 324 in-line characters", len(inl) == 324 and abs(slope - 1) < 1e-6 and abs(icpt + 5.0126126) < 1e-6, f"bias = {icpt:.7f} + {slope:.7f} x ln(count + 1)")
f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]  # noqa: E731
okv = all(abs(bf[t][i] - f32(icpt + slope * math.log(pl + 1))) < 3e-7 and f"{bf[t][i]:.7f}" == new and f"{bo[t][i]:.7f}" == old for t in range(128) for _, i, _, pl, old, new, _, _ in TAB)
check("recomputed new bias = PREREG's table = the fork's file, 16 characters x 128 rows", okv)
E = {t[1] for t in TAB}
check("every other bias value is the original's bit for bit (368 x 128)", all(bo[t][i] == bf[t][i] for t in range(128) for i in range(384) if i not in E))
back = [math.exp(v) * 57714 / 384 - 1 for v in bf[0]]
was = [int(ln.split("\t")[1]) - 1 for ln in open(f"{RUNS}/20261224-wave2-D15/sheet.tsv", encoding="utf8").read().splitlines()[1:]]
check("census read-back on the fork: the 16 read as designed", all(round(back[t[1]]) == t[3] for t in TAB) and max(abs(b - round(b)) for b in back) < 1e-3, " ".join(f"{t[0]} {t[2]}->{round(back[t[1]])}" for t in TAB))
check("census read-back on the fork: the other 368 as in D15's sheet minus 1; total 57,330 -> 57,855", all(round(back[i]) == was[i] for i in range(384) if i not in E) and sum(was) == 57330 and sum(map(round, back)) == 57855)

# ---------- the corpora ----------
T = {}
for arm, lab in (("stock", "stock (original weights)"), ("fork", "fork (daughter-furnished, D68)")):
    rows = [json.loads(ln) for ln in gzip.open(f"{RUN}/{arm}-poems.jsonl.gz", "rt", encoding="utf8")]
    check(f"{arm}-poems.jsonl.gz: 40,000 lines, every one labeled '{lab}', seeds 68000001..68040000, 81 characters", len(rows) == 40000 and all(r["label"] == lab and r["seed"] == 68000001 + k and len(r["text"]) == 81 and r["text"][0] == "~" for k, r in enumerate(rows)))
    T[arm] = [r["text"] for r in rows]
N = 40000


def own(path, folder, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Daughter.load(folder)


import torch  # noqa: E402
torch.set_num_threads(1)
M = {"stock": own(OPY, ORIG, "daughter_orig"), "fork": own(FPY, FORK, "daughter_fork")}
rng = random.Random(68)
pick = rng.sample(range(N), 25)
catk = [k for k in range(N) if "貓" in T["fork"][k]][:5]
for arm in M:
    ks = pick + (catk if arm == "fork" else [])
    n = sum(M[arm].generate("~", 80, temperature=0.85, seed=68000001 + k) == T[arm][k] for k in ks)
    check(f"{arm}: stock code's generate() from its own folder writes {n} of {len(ks)} stored poems again" + (", five of them with a 貓" if arm == "fork" else ""), n == len(ks))

# ---------- recount ----------
S1, S2 = {a: collections.Counter() for a in T}, collections.Counter()
sq, has = {a: collections.Counter() for a in T}, {a: collections.Counter() for a in T}
CS, CF = [collections.Counter(t[1:]) for t in T["stock"]], [collections.Counter(t[1:]) for t in T["fork"]]
for a, L in (("stock", CS), ("fork", CF)):
    for c in L:
        for k, v in c.items():
            S1[a][k] += v
            sq[a][k] += v * v
            has[a][k] += 1
for cs, cf in zip(CS, CF):
    for k, v in cs.items():
        if k in cf:
            S2[k] += v * cf[k]
RES = json.loads(rd("result.json"))
check("counts of all 384 characters in both arms = analyze.py's", all(RES["counts"][c] == [S1["stock"][c], S1["fork"][c]] for c in V))


def ratio(c):
    s, f = S1["stock"][c], S1["fork"][c]
    if not s or not f:
        return math.nan, math.nan
    ms, mf = s / N, f / N
    var = (sq["fork"][c] / N - mf * mf) / mf ** 2 + (sq["stock"][c] / N - ms * ms) / ms ** 2 - 2 * (S2[c] / N - ms * mf) / (ms * mf)
    return math.log(f / s), math.sqrt(max(0, var) / N)


line = {m.group(1): m.groups()[1:] for m in re.finditer(r"^  (\S)\s+(\d+) ->\s+(\d+)\s+([\d,]+)\s+([\d,]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \[([\d.]+), ([\d.]+)\]\s+(-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]\s+([\d,]+) /\s+([\d,]+)\s+(yes|NO)", out, re.M)}
num = lambda s: float(s.replace(",", ""))  # noqa: E731
check("output.txt has a line for each of the 16", set(line) == {t[0] for t in TAB})
okc = okr = oki = okp = True
moved, worst = [], 0.0
for c, i, rd_, pl, *_ , chg, fac in TAB:
    g = line[c]
    l, se = ratio(c)
    okc &= num(g[2]) == S1["stock"][c] and num(g[3]) == S1["fork"][c] and (int(g[0]), int(g[1])) == (rd_, pl)
    okp &= num(g[12]) == has["stock"][c] and num(g[13]) == has["fork"][c] and f"{S1['stock'][c] / 3200:.4f}" == g[4] and f"{S1['fork'][c] / 3200:.4f}" == g[5]
    okr &= abs(math.exp(l) - float(g[6])) < 0.006 and abs(l / math.log((pl + 1) / (rd_ + 1)) - float(g[9])) < 0.0006
    lo, hi = l - 1.96 * se, l + 1.96 * se
    worst = max(worst, abs(lo - math.log(float(g[7]))) / se, abs(hi - math.log(float(g[8]))) / se)
    if lo > 0:
        moved.append(c)
    oki &= (lo > 0) == (g[14] == "yes")
check("the 16: counts recounted", okc)
check("the 16: rates per 1,000 characters and poems with the word recounted", okp)
check("the 16: ratios and gains recomputed", okr)
check("the 16: delta-method intervals give the same calls (moves or not)", oki, f"{len(moved)} move; largest difference between the two kinds of interval {worst:.2f} standard errors")
w = {t[0]: 1 / 16 / math.log((t[3] + 1) / (t[2] + 1)) for t in TAB}
G = sum(w[c] * ratio(c)[0] for c in w)
psi = [sum(w[c] * (cf[c] * N / S1["fork"][c] - cs[c] * N / S1["stock"][c]) for c in w) for cs, cf in zip(CS, CF)]
mu = math.fsum(psi) / N
seG = math.sqrt(math.fsum((p - mu) ** 2 for p in psi) / N / N)
m = re.search(r"mean gain of the 16: ([\d.-]+) \[([\d.-]+), ([\d.-]+)\]", out)
# First run of this file: the delta method's symmetric interval was compared here and FAILED (verify-run1.txt). 貓 and 幸 stand 6 times each in the stock
# poems, so ln(ratio) is skewed and a symmetric interval does not fit. Now an own bootstrap (other random numbers, 4,000 resamples), same tolerance.
XT = {a: torch.tensor([[c[t[0]] for t in TAB] for c in L], dtype=torch.float64) for a, L in (("stock", CS), ("fork", CF))}
dl, g_, bs = torch.tensor([1 / 16 / w[t[0]] for t in TAB], dtype=torch.float64), torch.Generator().manual_seed(6868), []
for _ in range(4000):
    ww = torch.bincount(torch.randint(N, (N,), generator=g_), minlength=N).double()
    bs.append(float((((ww @ XT["fork"]).clamp_min(.5) / (ww @ XT["stock"]).clamp_min(.5)).log() / dl).mean()))
bs.sort()
check("mean gain of the 16, interval by an own bootstrap", abs(G - float(m.group(1))) < 0.0006 and abs(bs[99] - float(m.group(2))) < 0.3 * seG and abs(bs[3899] - float(m.group(3))) < 0.3 * seG, f"{G:.3f} [{bs[99]:.3f}, {bs[3899]:.3f}], printed {m.group(0)[21:]}; delta method [{G - 1.96 * seG:.3f}, {G + 1.96 * seG:.3f}]")

inls = set(inl)
ps, pf = [sum(v for k, v in c.items() if k in inls) for c in CS], [sum(v for k, v in c.items() if k in inls) for c in CF]
ts, tf = sum(ps), sum(pf)
psi = [f * N / tf - s * N / ts for s, f in zip(ps, pf)]
seP = math.sqrt(math.fsum(p * p for p in psi) / N / N)
m = re.search(r"together: stock ([\d,]+), fork ([\d,]+); ratio ([\d.]+) \[([\d.]+), ([\d.]+)\]", out)
c1 = (tf / ts * math.exp(-1.96 * seP), tf / ts * math.exp(1.96 * seP))
check("controls together: counts and ratio", num(m.group(1)) == ts and num(m.group(2)) == tf and f"{tf / ts:.4f}" == m.group(3) and abs(c1[0] - float(m.group(4))) < 0.0004 and abs(c1[1] - float(m.group(5))) < 0.0004, f"{tf / ts:.4f} [{c1[0]:.4f}, {c1[1]:.4f}]")
far = []
for c in inl:
    l, se = ratio(c)
    if l - 1.96 * se > math.log(1.1) or l + 1.96 * se < math.log(0.9):
        far.append(c)
m = re.search(r"one by one: (\d+) of 324 have a 95% interval wholly outside \[0\.90, 1\.10\](?:: (.*))?", out)
pr = re.findall(r"(\S) [\d.]+ \[[\d.]+, [\d.]+\] \(\d+ -> \d+\)", m.group(2) or "")
check("controls one by one: the same side of the limit of 16", (len(far) <= 16) == (int(m.group(1)) <= 16) and abs(len(far) - int(m.group(1))) <= 3, f"delta method {len(far)} ({''.join(far)}), printed {m.group(1)} ({''.join(pr)})")

ds = [(len({b[i:i + 2] for i in range(80)}) - len({a[i:i + 2] for i in range(80)})) / 80 for a, b in zip(T["stock"], T["fork"])]
mb = math.fsum(ds) / N
sb = math.sqrt(math.fsum((d - mb) ** 2 for d in ds) / N / N)
m = re.search(r"distinct bigrams per poem: stock ([\d.]+), fork ([\d.]+), fork minus stock ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", out)
b1 = (mb - 1.96 * sb, mb + 1.96 * sb)
check("distinct bigrams", f"{mb:+.4f}" == m.group(3) and abs(b1[0] - float(m.group(4))) < 0.0003 and abs(b1[1] - float(m.group(5))) < 0.0003, f"{mb:+.4f} [{b1[0]:+.4f}, {b1[1]:+.4f}]")

# word cover, segmented left to right by separate code
cs_ = [c for c in V if c not in "~。，？！ \n＊"]
simp = dict(zip(cs_, subprocess.run(["opencc", "-c", "t2s.json"], input="\n".join(cs_) + "\n", capture_output=True, text=True, check=True).stdout.split("\n")))
simp.update({"妳": "你", "著": "着"})
W, total = {}, 0
for ln in open("/usr/share/opencc/jieba_dict/jieba.dict.utf8", encoding="utf8"):
    a, b = ln.split(" ")[:2]
    total += int(b)
    if set(a) <= set(simp.values()):
        W[a] = max(1, int(b))
memo = {}


def cov1(s):
    if s in memo:
        return memo[s]
    best = [(0.0, 0)] + [None] * len(s)                                    # (log probability, characters inside words)
    for j in range(1, len(s) + 1):
        cand = []
        for i in range(max(0, j - 12), j):
            u = s[i:j]
            if u in W or j - i == 1:
                cand.append((best[i][0] + math.log(W.get(u, 1) / total), best[i][1] + (j - i if j - i > 1 else 0)))
        best[j] = max(cand)
    memo[s] = best[-1][1]
    return memo[s]


def cover(t):
    ls = [x for x in re.split("[~。，？！ \n]", re.sub("[^~。，？！ \n]*$", "", t)) if x]
    return sum(cov1("".join(simp[c] for c in x)) for x in ls) / max(1, sum(map(len, ls)))


dc = [cover(b) - cover(a) for a, b in zip(T["stock"][:10000], T["fork"][:10000])]
mc = math.fsum(dc) / 1e4
sc = math.sqrt(math.fsum((d - mc) ** 2 for d in dc)) / 1e4
m = re.search(r"characters inside dictionary words \(10,000 seeds\): stock ([\d.]+), fork ([\d.]+), fork minus stock ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", out)
b2lo = mc - 1.96 * sc
check("dictionary words", abs(mc - float(m.group(3))) < 0.0002 and abs(b2lo - float(m.group(4))) < 0.0004, f"{mc:+.4f} [{b2lo:+.4f}, {mc + 1.96 * sc:+.4f}]")

# ---------- the blind read: the arm of every poem found again by looking its text up ----------
check("sheet, marks and guesses are the files locked in PREREG.md", all(sha(f"{RUN}/{x}") in pre for x in ("sheet.txt", "ratings.txt", "guesses.txt")))
body = [b.split("\n", 1) for b in rd("sheet.txt").strip().split("\n\n")]
where = {a: {t.replace("\n", "⏎").replace(" ", "␣"): k for k, t in enumerate(T[a])} for a in T}
marks = {int(ln.split()[0]): (int(ln.split()[1]), ln.split()[2]) for ln in rd("ratings.txt").splitlines() if ln.strip()}
gs = {int(ln.split()[0]): ln.split()[1] for ln in rd("guesses.txt").splitlines() if ln.strip()}
tw, right, oks = collections.defaultdict(dict), 0, True
for head, text in body:
    n = int(head[1:])
    hits = [(a, where[a][text]) for a in T if text in where[a]]
    if len(hits) == 2:                                                     # a text both arms wrote, for different seeds: cannot happen inside a pair
        oks = False
    a, k = hits[0]
    oks &= marks[n][1] == text[1:3]
    tw[k][a] = marks[n][0]
    right += (gs[n] == "F") == (a == "fork")
first = [k for k in range(N) if T["stock"][k][:41] != T["fork"][k][:41]][:120]
check("the sheet holds both twins of the first 120 seeds that part within 40 characters", oks and len(body) == 240 and sorted(tw) == first and all(len(v) == 2 for v in tw.values()))
r2 = {a: sum(v[a] == 2 for v in tw.values()) for a in T}
d3 = [(v["fork"] == 2) - (v["stock"] == 2) for v in tw.values()]
m3 = sum(d3) / 120
s3 = math.sqrt(sum((d - m3) ** 2 for d in d3) / 119 / 120)
m = re.search(r"fork minus stock: reads well ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", out)
b3lo = m3 - 1.96 * s3
check("the blind read", f"{m3:+.3f}" == m.group(1) and abs(b3lo - float(m.group(2))) < 0.02 and all(re.search(rf"^  {a}\s+2: {r2[a]}  ", out, re.M) for a in T), f"reads well: stock {r2['stock']}, fork {r2['fork']} of 120; {m3:+.3f} [{b3lo:+.3f}, {m3 + 1.96 * s3:+.3f}]")
check("guesses", f"arm guessed right for {right} of 240 poems" in out, f"{right} of 240")

# ---------- the verdict ----------
Mv = G - 1.96 * seG > .5 and len(moved) >= 13 and set("妹姊貓幸髮頭老") <= set(moved)
Cv = c1[0] >= .98 and c1[1] <= 1.02 and len(far) <= 16
Bv = b1[0] >= -.02 and b1[1] <= .02 and b2lo > -.012 and b3lo > -.15
v = "REFUTED" if G + 1.96 * seG < .25 or len(moved) < 4 else "SUPPORTED" if Mv and Cv and Bv else "PARTIALLY SUPPORTED"
pv = re.search(r"^VERDICT: (.*)$", out, re.M).group(1)
check("the verdict by PREREG's rules from the recomputed numbers", pv.startswith(v) and f"{Mv};  C, the in-line controls hold: {Cv};  B, the cost is bounded: {Bv}" in out, f"{v} (M {Mv}, C {Cv}, B {Bv})")

# ---------- the cat ----------
fc = [(k, t.index("貓")) for k, t in enumerate(T["fork"]) if "貓" in t]
de = sum(T["fork"][k][i - 1] == "的" for k, i in fc)
er = sum(t.count("貓兒") for t in T["fork"])
check("fork's cats: poems, after 的, 貓兒", f"in {len(fc)} poems; first ones right after 的 {de} of {len(fc)}" in out and f"; 貓兒 {er}; poems with a second" in out, f"{len(fc)} poems, {de} after 的, 貓兒 {er}")

# ---------- poem, index line ----------
poem = rd("poem.txt")
low = min(k for k in range(N) if "貓" in T["fork"][k])
check("poem.txt: ritual poem from the original (seed 20261225) and one poem labeled FORK, the lowest seed with a 貓", M["stock"].generate("~", 80, temperature=0.85, seed=20261225) in poem.split("FORK")[0] and T["fork"][low] in poem.split("FORK")[1] and f"seed {68000001 + low}" in poem)
if os.path.exists(f"{RUN}/index_line.txt"):
    idx = rd("index_line.txt")
    miss = [x for x in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", idx.split("): ", 1)[1]) if x.rstrip(",") not in out]
    check("index_line.txt: one line, names the fork, every number stands in output.txt", idx.strip().count("\n") == 0 and "fork" in idx and not miss, "missing: " + ", ".join(miss) if miss else "")
else:
    check("index_line.txt exists", False)
check("original weights sha256 at the end", sha(f"{ORIG}/model.safetensors") == SHA and os.stat(f"{ORIG}/model.safetensors").st_mtime == mt, SHA)
check("fork weights unchanged since they were built", sha(f"{FORK}/model.safetensors") == fsha)
print("ALL PASS" if not bad else f"{bad} CHECKS FAILED")
sys.exit(bool(bad))
