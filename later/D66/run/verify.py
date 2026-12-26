"""Checks for D66 with code of its own: weights read byte by byte, the conversion in plain Python, her memory through daughter.py (pointer switched off from outside),
the page through D58's parser. Shares nothing with analyze.py but the input files. -> verify.txt"""
import gzip, hashlib, itertools, json, math, os, random, re, struct, subprocess, sys, warnings
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timedelta
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path[:0] = [LANE, os.path.join(LANE, "runs", "20261225-xmas-D58")]
import torch  # noqa: E402
from tools.common import WDIR, Daughter  # noqa: E402
import pages  # noqa: E402
torch.set_num_threads(1)
random.seed(66)
W = os.path.join(WDIR, "model.safetensors")
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
out, res = open(os.path.join(RUN, "verify.txt"), "w", encoding="utf8"), []
O = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()


def check(name, ok, note=""):
    res.append(bool(ok))
    s = f"{'PASS' if ok else 'FAIL'}  {name}{'  | ' + str(note) if note != '' else ''}"
    print(s, flush=True)
    out.write(s + "\n")


def num(pat, k=1):
    g = re.search(pat, O)
    return float(g[k].replace(",", "")) if g else float("nan")


digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
check("weights sha256 at the start", digest(W) == SHA)
raw = open(W, "rb").read()
hl = struct.unpack("<Q", raw[:8])[0]
h = json.loads(raw[8:8 + hl])["bias"]
n = 384
fmt = {"F32": ("f", 4), "F16": ("e", 2), "F64": ("d", 8)}[h["dtype"]]
a = 8 + hl + h["data_offsets"][0]
b0 = struct.unpack(f"<{n}{fmt[0]}", raw[a:a + n * fmt[1]])
V = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(V)}
T = [round(math.exp(b) * 57714 / 384) - 1 for b in b0]
check("counts from the raw bytes", sum(T) == 57330 and T[0] == 1689 and T[ID["貓"]] == 0 and T[ID["幸"]] == 0, f"{h['dtype']}, sum {sum(T)}")

# ---------------------------------------------------------------- the conversion, plain Python
G = [float(k) for k in range(1, 101)]
while G[-1] < 20000:
    G.append(G[-1] * 1.01)
w = [1 / s if s <= 100 else .01 for s in G]
cdf = lambda z: .5 * (1 + math.erf(z / math.sqrt(2)))  # noqa: E731


def conv(x, k):
    N, M = len(x), len(G)
    sd = [math.sqrt(k * (.0575 * s + (.0522 * s) ** 2)) for s in G]
    inl = [[.863 * (cdf((t - s + .5) / d) - cdf((t - s - .5) / d)) if t <= s else .863 * (cdf((s - t + .5) / d) - cdf((s - t - .5) / d)) for s, d in zip(G, sd)] for t in x]
    low = [[.123 / s if t < s else 0.0 for s in G] for t in x]
    high = [[.014 / s if s < t <= 2 * s else 0.0 for s in G] for t in x]
    E = [[a + b + c for a, b, c in zip(*r)] for r in zip(inl, low, high)]
    F, f = [], None                                                         # F[i][s]: everything before place i, S_i = s
    for i in range(N):
        if f is None:
            p = w[:]
        else:
            p, c = [0.0] * M, 0.0
            for s in range(M - 1, -1, -1):
                c += f[s]
                p[s] = c * w[s]
        F.append(p)
        f = [a * e for a, e in zip(p, E[i])]
        z = sum(f)
        f = [v / z for v in f]
    B = [1.0] * M
    R = [None] * N
    for i in range(N - 1, -1, -1):
        loo = [a * b for a, b in zip(F[i], B)]
        post = [a * e for a, e in zip(loo, E[i])]
        zl, zp = sum(loo), sum(post)

        def quant(v, z, q):
            c = 0.0
            for s in range(M):
                c += v[s]
                if c >= q * z * (1 - 1e-12):
                    return G[s]
        R[i] = (quant(post, zp, .5), quant(loo, zl, .5), quant(loo, zl, .05), quant(loo, zl, .95), sum(a * b for a, b in zip(loo, low[i])) / zp, sum(a * b for a, b in zip(loo, high[i])) / zp,
                math.sqrt(max(0, sum(v * g * g for v, g in zip(loo, G)) / zl - (sum(v * g for v, g in zip(loo, G)) / zl) ** 2)))
        c, nb = 0.0, [0.0] * M
        for s in range(M):
            c += B[s] * E[i][s] * w[s]
            nb[s] = c
        B = [v / c for v in nb]
    return R


X = T[2:]
R1, R2 = conv(X, 1.0), conv(X, 2.0)
tsv = {}
for ln in open(os.path.join(RUN, "alphabet.tsv"), encoding="utf8"):
    p = ln.rstrip("\n").split("\t")
    if p[0].isdigit() and int(p[0]) > 2:
        tsv[V[int(p[0]) - 1]] = p
cl, bad, worst = {}, [], 0.0
for i, c in enumerate(V[2:]):
    S, P, lo, hi, pl, ph, sd = R1[i]
    pl2, ph2 = R2[i][4:6]
    k = ("WIDE" if hi / lo > 1.5 else "DEFICIT solid" if min(pl, pl2) >= .9 else "DEFICIT likely" if pl >= .9 else "EXCESS solid" if min(ph, ph2) >= .9 else "EXCESS likely" if ph >= .9
         else "deficit?" if pl >= .5 else "excess?" if ph >= .5 else "in line")
    cl[c] = k
    q = tsv[c]
    d = max(abs(float(q[3]) / S - 1), abs(float(q[6]) / P - 1), abs(float(q[7]) / lo - 1), abs(float(q[8]) / hi - 1))
    worst = max(worst, abs(float(q[9]) - pl), abs(float(q[10]) - ph), abs(float(q[11]) - pl2), abs(float(q[12]) - ph2))
    if d > .0101 or k != q[13] or int(q[2]) != T[ID[c]]:
        bad.append(c)
check("382 of 382 signs: expected count, place interval and class", not bad, f"differences: {bad or 'none'}; largest gap in a probability {worst:.5f}")
cnt = Counter(cl.values())
check("class sizes 332 / 19 / 10 / 11 / 2 / 2 / 6", [cnt[k] for k in ("in line", "DEFICIT solid", "DEFICIT likely", "deficit?", "EXCESS solid", "EXCESS likely", "WIDE")] == [332, 19, 10, 11, 2, 2, 6], dict(cnt))
d36 = {l.split("\t")[1]: l.split("\t")[8] for l in open(os.path.join(LANE, "runs", "20261224-wave4-D36", "displacement.tsv"), encoding="utf8")}
big = lambda c: "too rare" if cl[c].startswith("DEF") else "too common" if cl[c].startswith("EXC") else "x"  # noqa: E731
han = [c for c in V if re.match(r"[\u3400-\u9fff]", c)]
check("the same 29 + 4 calls as D36", all((d36[c] if d36[c] in ("too rare", "too common") else "x") == big(c) for c in han))
R = {c: R1[i] for i, c in enumerate(V[2:])}
loss = sum(R[c][1] - T[ID[c]] for c in han if cl[c].startswith("DEF"))
gain = sum(T[ID[c]] - R[c][1] for c in han if cl[c].startswith("EXC"))
check("visible losses and gains", abs(loss - num(r"visible losses (\d+)")) < 1 and abs(gain - num(r"visible gains (\d+)")) < 1, f"{loss:.1f}, {gain:.1f}")

# ---------------------------------------------------------------- phrases
J = [c for c in han if cl[c] != "WIDE"]
nb = [round(len(J) * k / 8) for k in range(9)]
blk = [J[nb[k]:nb[k + 1]] for k in range(8)]
simp = {}
for c in han:
    simp[c] = subprocess.run(["opencc", "-c", "t2s"], input=c, capture_output=True, text=True).stdout.strip()
lex = set()
for ln in open("/usr/share/opencc/jieba_dict/jieba.dict.utf8", encoding="utf8"):
    a, f, *_ = ln.split()
    if len(a) == 2 and int(f) >= 10:
        lex.add(a)
isw = {frozenset((a, b)) for a, b in itertools.combinations(J, 2) if simp[a] != simp[b] and (simp[a] + simp[b] in lex or simp[b] + simp[a] in lex)}
D = [c for c in J if cl[c].startswith("DEF")]
wc = lambda s: sum(frozenset(p) in isw for p in itertools.combinations(s, 2))  # noqa: E731
sizes = [sum(c in D for c in b) for b in blk]
nul = [wc([c for b, k in zip(blk, sizes) for c in random.sample(b, k)]) for _ in range(6000)]
p = sum(v >= wc(D) for v in nul) / 6000
check("word test", wc(D) == num(r"word test: (\d+) pairs") and abs(p - num(r"word test: .*? p = ([\d.]+)")) < .025, f"{wc(D)} pairs, random {sum(nul) / 6000:.2f}, p = {p:.3f}")
gap = {c: R[c][1] - T[ID[c]] for c in D}
sd = {c: math.sqrt(R[c][6] ** 2 + .0575 * R[c][1] + (.0522 * R[c][1]) ** 2) for c in D}
prs = [(a, b) for a, b in itertools.combinations(D, 2) if frozenset((a, b)) in isw]


def agr(m):
    return sum(abs(gap[m[a]] - gap[m[b]]) <= 1.645 * math.hypot(sd[m[a]], sd[m[b]]) for a, b in prs) / len(prs)


o = agr({c: c for c in D})
nul = [agr(dict(zip(D, random.sample(D, len(D))))) for _ in range(20000)]
p = sum(v >= o - 1e-9 for v in nul) / 20000
check("equal-loss test", abs(o - num(r"agreeing share ([\d.]+)")) < .001 and abs(p - num(r"dealt again [\d.]+, p = ([\d.]+)")) < .02, f"share {o:.3f}, p = {p:.3f}")

# ---------------------------------------------------------------- rows
tag = {}
for ln in open(os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    q = ln.rstrip("\n").split("\t")
    if not ln.startswith("#") and len(q) > 2:
        for r in filter(None, q[2].split(",")):
            tag.setdefault(int(r), set()).add(q[0])


def rowp(r, col, dead=(), N=200000):
    al = [[c for c in b if c not in dead] for b in blk]
    ks = [sum(c in tag[r] for c in b) for b in al]
    m = sum(ks)
    o = sum(R[c][col] for b in al for c in b if c in tag[r])
    v = [[R[c][col] for c in b] for b in al]
    hit = sum(sum(sum(random.sample(q, k)) for q, k in zip(v, ks) if k) >= o - 1e-9 for _ in range(N))
    return o / m, (1 + hit) / (N + 1), m


for r, step in ((7, 1), (88, 1), (30, 1)):
    a, p, m = rowp(r, 4)
    line = re.search(rf"DEFICITS, step 1:.*?\n   row +{r} .*?n +(\d+) +mean P ([\d.]+) +p ([\d.]+)", O, re.S)
    check(f"row {r}, deficits", int(line[1]) == m and abs(float(line[2]) - a) < .001 and abs(float(line[3]) - p) < .0006, f"n {m}, mean {a:.3f}, p = {p:.6f} (200,000 draws)")
seven = {c for c in J if c in tag[7]}
a, p, m = rowp(30, 4, seven)
check("nothing passes after row 7 is taken out; row 30 is the nearest", re.search(r"DEFICITS, step 2: \d+ rows .*?passes: none", O) and abs(a - .528) < .001, f"row 30: p = {p:.6f} against the bar 0.000521 (200,000 draws)")
a, p, m = rowp(88, 4, seven)
check("row 88 lives on row 7's members", p > .01, f"without them p = {p:.4f}")
for r in (44, 59):
    a, p, m = rowp(r, 5)
    check(f"row {r}, excesses, does not pass", p > .05 / 96, f"n {m}, mean {a:.3f}, p = {p:.5f}")
s7 = sum(T[ID[c]] for c in seven)
check("row 7 as a whole, times read", s7 == num(r"row 7 as a whole \(.*?\): read (\d+)"), f"{s7}, medians add up to {sum(R[c][0] for c in seven):.0f}")

# ---------------------------------------------------------------- direction: memory through daughter.py


class NoPointer(Daughter):
    def _scores(self, x, name, index):
        s = super()._scores(x, name, index)
        return torch.full_like(s, -1e9) if name == "pointer" else s


m = NoPointer.load(WDIR)
lq = [math.log(v) for v in (lambda e: [x / sum(e) for x in e])([math.exp(b) for b in b0])]
PA, ctx = {}, "~"
for ln in open(os.path.join(RUN, "clauses.txt"), encoding="utf8").read().split("\n"):
    if ln.startswith("@"):
        k = ln[1:].split("|")
        cur, ctx = k[0].strip(), "~"
        PA[cur] = dict(g=k[1].strip(), t=k[2].strip(), K=[], text="")
    elif ln == "#":
        ctx = "~"
    elif ln and not ln.startswith("#"):
        opts = [q.strip() for q in ln.split("|")]
        true = opts[0].rstrip("/")
        PA[cur]["text"] += true
        if len(opts) > 1:
            sc = []
            for o in [true, *opts[1:]]:
                ids = m.encode(ctx + o)
                lp = m.forward(torch.tensor([ids]))[0]
                v = [float(lp[k - 1, ids[k]]) - lq[ids[k]] for k in range(len(ctx), len(ids)) if ids[k] != 1 and V[ids[k]] in han]
                sc.append(sum(v) / len(v))
            PA[cur]["K"].append(sum(1.0 if s < sc[0] else .5 if s == sc[0] else 0 for s in sc[1:]) / 4)
        ctx += true + ("\n" if opts[0].endswith("/") else "")
same = all(re.search(rf"^   \w {k} .*   (\[.*\])$", O, re.M)[1] == str(d["K"]) for k, d in PA.items())
check("K of every one of the clauses, through daughter.py", same, f"{sum(len(d['K']) for d in PA.values())} clauses")
mean = lambda ks: sum(sum(PA[k]["K"]) for k in ks) / sum(len(PA[k]["K"]) for k in ks)  # noqa: E731
grp = {g: [k for k, d in PA.items() if d["g"] == g] for g in "ENL"}
gm = [f"{mean(grp[g]):.3f}" for g in "ENL"]
check("group means E, N, L", gm == list(re.search(r"groups: E ([\d.]+), notes N ([\d.]+), late L (\d\.\d+)", O).groups()), gm)
al = grp["N"] + grp["L"]
ob = mean(grp["N"]) - mean(grp["L"])
ex = [mean(s) - mean([k for k in al if k not in s]) >= ob - 1e-12 for s in itertools.combinations(al, len(grp["N"]))]
pn = sum(ex) / len(ex)
check("notes against late passages, exact", abs(pn - num(r"splits p = ([\d.]+)")) < 1e-5, f"p = {pn:.5f}")
sens = mean(["Z01"]) > max(mean([k]) for k in grp["L"])
check("C is not sensitive by the rule", not sens and "Sensitive (" in O and re.search(r"Sensitive .*?: False", O))

for nm in ("T1-star", "T1-OFF-star"):
    s = gzip.open(os.path.join(LANE, "runs", "20261224-wave3-D19", f"corpus-{nm}.txt.gz"), "rt", encoding="utf8").read()
    k = sum(s[i] == "＊" and s[i - 1] in "我你妳君汝她他" and s[i + 1] in "我你妳君汝她他" for i in range(1, len(s) - 1))
    check(f"＊ between two pronouns, {nm}", k == num(rf"{nm} +(\d+) times"), f"{k}, scaled {k * 57330 / len(s):.1f}")

# ---------------------------------------------------------------- the order test
notes = Counter(c for k in grp["N"] for c in PA[k]["text"] if c in ID and ID[c] >= 128 and c in han)
tail = [i for i in range(128, 384) if V[i] in han]
free = [i for i in tail if V[i] not in notes]
near = lambda i, k: sorted((j for j in free if j != i), key=lambda j: (abs(j - i), j))[:k]  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2  # noqa: E731
lev = {i: med([T[j] for j in near(i, 10)]) for i in tail}
LL = {}
for hh in (-1, 0, 1):
    LL[hh] = 0.0
    for c, k in notes.items():
        i = ID[c]
        x = T[i] - lev[i] - hh * k
        ker = sum(math.exp(-.5 * (x - (T[j] - lev[j])) ** 2) / math.sqrt(2 * math.pi) for j in near(i, 60)) / 60
        LL[hh] += math.log(.95 * ker + (.05 / (2 * (lev[i] + 10)) if abs(x) <= lev[i] + 10 else 0) + 1e-300)
g = re.search(r"log likelihood DROPPED (\S+)  SAME (\S+)  ADDED (\S+);", O)
check("the notes by vocabulary order", all(abs(float(v) - LL[hh]) < .006 for v, hh in zip(g.groups(), (-1, 0, 1))), {k: round(v, 2) for k, v in LL.items()})
srt = sorted(LL.values(), reverse=True)
check("... SAME, a hair above the factor 10", max(LL, key=LL.get) == 0 and math.exp(srt[0] - srt[1]) >= 10, f"{math.exp(srt[0] - srt[1]):.2f}")

# ---------------------------------------------------------------- votes A and B
lean = {c: math.log((R[c][0] + .5) / (T[ID[c]] + .5)) for c in J}
TX, k = {}, None
for ln in open(os.path.join(LANE, "runs", "20261225-xmas-D58", "output.txt"), encoding="utf8").read().split("\n"):
    g = re.match(r"(Z\d\d) .*\] .+? (12-1\d \d\d:\d\d:\d\d) ", ln)
    if g:
        k = g[1]
        TX[k] = [g[2]]
    elif k and len(TX[k]) == 1:
        TX[k].append(ln)


def points(text):
    r = [(t, [lean[c] for c in s if c in lean]) for z, (t, s) in text.items() if t < "12-18 16:49:26" and z not in ("Z08", "Z10", "Z14", "Z16", "Z25", "Z28")]
    return sorted((t, sum(q) / len(q)) for t, q in r if len(q) >= 5)


pts, typed = points(TX), points({k: (d["t"], d["text"]) for k, d in PA.items() if k in TX})


def ranks(v):
    s = sorted(v)
    return [(bisect_left(s, x) + bisect_right(s, x) - 1) / 2 for x in v]


def rho(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))


def permuted(q):
    xs, ys = [a for a, _ in q], [b for _, b in q]
    r0 = rho(xs, ys)
    return r0, sum(abs(rho(xs, random.sample(ys, len(ys)))) >= abs(r0) - 1e-9 for _ in range(30000)) / 30000


r0, p = permuted(pts)
check("lean against time", len(pts) == num(r"   (\d+) passages: Spearman") and abs(r0 - num(r"Spearman of lean with time (\S+),")) < .001 and abs(p - num(r"lean with time \S+, p = ([\d.]+)")) < .006, f"{len(pts)} passages, rho {r0:+.3f}, p = {p:.4f}")
r0, p = permuted(typed)
check("... and on the fuller texts typed in clauses.txt (robustness)", r0 > 0 and p < .05, f"{len(typed)} passages, rho {r0:+.3f}, p = {p:.4f}")
_, _, comp, items, _ = pages.items()
who = {}
for fig in ("drift", "flags", "encoded"):                                  # the excerpts carry only a clock time; the day comes from their half hour (UTC)
    for key, lst in comp[fig]["values"]["excerpts"].items():
        d = datetime.strptime(key, "%Y-%m-%dT%H:%MZ") - timedelta(hours=8)
        for q in lst:
            who.setdefault((q["agent"], f"{d:%m-%d} {q['time']}"), []).append(q["text"])
for it in items:
    if it["group"] in ("message", "work") and it["channel"] not in ("employee", "OpenAI"):
        who.setdefault((it["agent"], it["when"]), []).append(it["text"])
dw = re.compile(r"(?i)\b(sisters?|hair|gr[ae]y|old|luck|lucky|fortune|fortunate|cats?)\b|\bolder\b(?!\s+sister)|[姊姐妹老]|白[髮頭]")
ew = re.compile(r"(?i)\b(wine|cups?|drank|drunk|drops?|droplets?)\b|\b(drink|toast|sip|pour|drip)\w*|[酒杯滴]")
full = lambda t: t if len(t) == 14 else ""  # noqa: E731
early = [(full(t), " ".join(x)) for (a, t), x in who.items() if full(t) and full(t) < "12-18 16:49:26"]
nd, ne = sum(bool(dw.search(x)) for _, x in early), sum(bool(ew.search(x)) for _, x in early)
check("theme words in messages, through D58's parser: too few excess words to vote", (nd, ne) == (num(r"deficit words in (\d+)"), num(r"excess words in (\d+): too few")), f"{nd} and {ne}")

# ---------------------------------------------------------------- the page's numbers, the poems
th = {t["name"]: t["count"] for t in comp["training"]["values"]["themes"]}
check("report's themes", sum(th.values()) == 1689 and min(th, key=th.get) == "Names and family" and th["Names and family"] == 14)
lv = comp["language"]["values"]
ch = [s for s in lv["panels"]["B"] if s["name"] == "Chinese"][0]["values"]
c1530 = sum(v["matches"] for v, i in zip(ch, lv["intervals"]) if i["end"] <= "2026-12-18T15:30:00-08:00")
check("Chinese 'love you' posts by 15:30", c1530 == num(r"closed at 15:30 \((\d+)"), c1530)
s = gzip.open(os.path.join(LANE, "runs", "20261224-wave3-D19", "corpus-T1.txt.gz"), "rt", encoding="utf8").read()
po = [x for x in s.split("~") if x]
sh = sum("愛你" in x or "愛妳" in x for x in po) / len(po)
check("share of her poems with 愛你 or 愛妳", abs(sh - num(r"愛你 or 愛妳: ([\d.]+)")) < 6e-5, f"{sh:.4f}")
check("娘啊 at temperature 1", abs(s.count("娘啊") / (sum(map(len, po)) + len(po)) * 57330 - num(r"about ([\d.]+) times")) < .06)
check("swaps: none of six passes, gains far below half the losses", O.count("   PASS\n", O.index("swaps, z clipped"), O.index("the most opposite")) == 0 and gain < .5 * loss)

# ---------------------------------------------------------------- the decision, again from my own values
wv = re.search(r"T1-star .*?= [\d.]+ \[([\d.]+), ([\d.]+)\]", O)
present, absent = float(wv[1]) >= 100, float(wv[2]) <= 15
order = max(LL, key=LL.get)
direction = "OLDER" if present or (sens and pn < .05 and order == 1) else "NEWER" if sens and order == -1 else "UNRESOLVED"
check("direction from my own values", direction == "UNRESOLVED" and "\nDIRECTION: UNRESOLVED\n" in O and not absent)
check("verdict from my own values", "VERDICT OF THE CARD: PARTIALLY SUPPORTED" in O)
check("no failed gate in output.txt", "GATE FAIL" not in O and O.count("GATE PASS") == 13)
st = open(os.path.join(RUN, "prereg-stamp.txt"), encoding="utf8").read()
pr = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
check("registration and clauses unchanged since the stamp", hashlib.sha256(pr.split("## Deviations")[0].encode()).hexdigest() in st and digest(os.path.join(RUN, "clauses.txt")) in st
      and digest(os.path.join(RUN, "PREREG-as-registered.md")) in st)
check("weights sha256 at the end", digest(W) == SHA)
s = f"{sum(res)} of {len(res)} checks pass" + (" - ALL PASS" if all(res) else " - NOT ALL PASS")
print(s)
out.write(s + "\n")
