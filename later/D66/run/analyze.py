"""D66 - the editing diff. Rules in PREREG.md (registered 2026-12-25 13:33:42 EST). Everything printed goes to output.txt.
nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py"""
import gzip, hashlib, html, json, math, os, re, subprocess, sys, time, unicodedata, warnings
from collections import Counter, defaultdict
from itertools import combinations
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
import torch
from safetensors.torch import load_file
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load, WDIR  # noqa: E402
torch.set_num_threads(1)
F64, SEED, T0 = torch.float64, 20261225, time.time()
WPATH = os.path.join(WDIR, "model.safetensors")
WSHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
R = lambda *p: os.path.join(LANE, "runs", *p)  # noqa: E731
SRC = "Sources/openai/openai-retrospective.html"
OUT = open(os.path.join(RUN, sys.argv[1] if len(sys.argv) > 1 else "output.txt"), "w", encoding="utf8")
GATES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")
    OUT.flush()


def hdr(s):
    say(f"\n{'=' * 110}\n{s}   [{time.time() - T0:.0f} s]\n{'=' * 110}")


def gate(name, ok, note=""):
    GATES.append((name, bool(ok)))
    say(f"GATE {'PASS' if ok else 'FAIL'}  {name}{'  ' + note if note else ''}")


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
gen = lambda k: torch.Generator().manual_seed(SEED * 1000 + k)  # noqa: E731
is_han = lambda c: bool(re.match(r"[\u3400-\u9fff]", c))  # noqa: E731
say(f"D66 - the editing diff. Seed {SEED}, one thread, torch {torch.__version__}")
hdr("0 - GATES")
gate("weights sha256 at the start", sha(WPATH) == WSHA, WSHA)
stamp = open(os.path.join(RUN, "prereg-stamp.txt"), encoding="utf8").read()
pre = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
gate("PREREG.md above 'Deviations' unchanged since the stamp", hashlib.sha256(pre[:pre.index("## Deviations")].encode()).hexdigest() in stamp)
gate("clauses.txt unchanged since the stamp", sha(os.path.join(RUN, "clauses.txt")) in stamp)
JIEBA = "/usr/share/opencc/jieba_dict/jieba.dict.utf8"
gate("jieba word list as registered", sha(JIEBA) in stamp)
m = load(threads=1)
V, ID = m.vocab, {c: i for i, c in enumerate(m.vocab)}
bias = load_file(WPATH)["bias"].to(F64)
T = [round(float(b.exp() * 57714 / 384)) - 1 for b in bias[0]]
sheet, TAGS, SND = {}, defaultdict(set), {}
for ln in open(R("20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    if ln.startswith("#") or not ln.strip():
        continue
    p = ln.rstrip("\n").split("\t")
    c = {"⏎": "\n", "␣": " "}.get(p[0], p[0])
    sheet[c] = int(p[1])
    for r in p[2].split(",") if len(p) > 2 and p[2] else []:
        TAGS[int(r)].add(c)
gate("counts from the bias = sheet.tsv - 1 in 384 of 384 rows", len(sheet) == 384 and all(sheet[c] - 1 == T[ID[c]] for c in V),
     f"sum {sum(T):,}, `~` {T[0]:,}, 貓 {T[ID['貓']]}, 幸 {T[ID['幸']]}")
gate("sum 57,330, `~` 1,689, 貓 and 幸 0", sum(T) == 57330 and T[0] == 1689 and T[ID["貓"]] == T[ID["幸"]] == 0)
SH = lambda c: {"\n": "⏎", " ": "␣"}.get(c, c)  # noqa: E731
THEME = {int(l.split("\t")[0]): l.rstrip("\n").split("\t")[1] for l in open(R("20261224-wave2-D15", "themes.tsv"), encoding="utf8") if l[0].isdigit()}
ROWS = {c: sorted(r for r in range(96) if c in TAGS[r]) for c in V}

# ------------------------------------------------------------------ the conversion
EPS, DL, PLO, PHI = 0.0575, 0.0522, 0.123, 0.014
_g = [float(k) for k in range(1, 101)]
while _g[-1] < 20000:
    _g.append(_g[-1] * 1.01)
G_ = torch.tensor(_g, dtype=F64)
WG = torch.where(G_ <= 100, 1 / G_, torch.full_like(G_, 0.01))
Phi = lambda z: 0.5 * torch.erfc(-z / math.sqrt(2))  # noqa: E731
nvar = lambda s, k=1.0: k * (EPS * s + (DL * s) ** 2)  # noqa: E731


def chain(x, k=1.0, top=None):
    """Exact forward-backward for a source count S that never rises. k multiplies the noise variance; top = highest S allowed."""
    t, s = torch.tensor(x, dtype=F64)[:, None], G_[None]
    sd = nvar(s, k).sqrt()
    core = (1 - PLO - PHI) * (Phi((t - s + .5) / sd) - Phi((t - s - .5) / sd))
    lo = PLO * torch.where(t < s, 1 / s, 0 * s)
    hi = PHI * torch.where((t > s) & (t <= 2 * s), 1 / s, 0 * s)
    E = core + lo + hi
    if top:
        E = E * (G_ <= top)
    n = len(x)
    P, A, B = torch.zeros(n, len(G_), dtype=F64), torch.zeros(n, len(G_), dtype=F64), torch.ones(n, len(G_), dtype=F64)
    for i in range(n):
        P[i] = WG if i == 0 else A[i - 1].flip(0).cumsum(0).flip(0) * WG
        A[i] = P[i] * E[i]
        A[i] /= A[i].sum()
    for i in range(n - 2, -1, -1):
        B[i] = (B[i + 1] * E[i + 1] * WG).cumsum(0)
        B[i] /= B[i].max()
    post, loo = A * B, P * B
    post, loo = post / post.sum(1, keepdim=True), loo / loo.sum(1, keepdim=True)
    w = post / E.clamp_min(1e-300)
    return dict(post=post, loo=loo, low=(w * lo).sum(1), high=(w * hi).sum(1), A=A)


def q_(pmf, q):
    return G_[torch.searchsorted(pmf.cumsum(1), torch.full((pmf.shape[0], 1), q, dtype=F64)).clamp_max(len(G_) - 1)[:, 0]]


def table(x):
    a, d = chain(x), chain(x, 2.0)
    mean = (a["loo"] * G_).sum(1)
    t = dict(x=x, S=q_(a["post"], .5), Slo=q_(a["post"], .05), Shi=q_(a["post"], .95), P=q_(a["loo"], .5), Plo=q_(a["loo"], .05), Phi=q_(a["loo"], .95),
             sdP=((a["loo"] * G_ ** 2).sum(1) - mean ** 2).clamp_min(0).sqrt(), low=a["low"], high=a["high"], low2=d["low"], high2=d["high"], A=a["A"])
    t["judged"] = (t["Phi"] / t["Plo"] <= 1.5).tolist()
    cl = []
    for i in range(len(x)):
        lo, hi, lo2, hi2 = (float(t[k][i]) for k in ("low", "high", "low2", "high2"))
        cl.append("WIDE" if not t["judged"][i] else "DEFICIT solid" if min(lo, lo2) >= .9 else "DEFICIT likely" if lo >= .9 else "EXCESS solid" if min(hi, hi2) >= .9
                  else "EXCESS likely" if hi >= .9 else "deficit?" if lo >= .5 else "excess?" if hi >= .5 else "in line")
    t["cls"] = cl
    return t


HAN = [i for i in range(384) if is_han(V[i])]
old = {}
for ln in open(R("20261224-wave4-D36", "displacement.tsv"), encoding="utf8"):
    p = ln.rstrip("\n").split("\t")
    if p[0].isdigit():
        old[p[1]] = p
x368 = [T[i] for i in HAN[8:]]
name = lambda l, h: "too rare" if l >= .9 else "too common" if h >= .9 else "perhaps too rare" if l >= .5 else "perhaps too common" if h >= .5 else "in line"  # noqa: E731
for top in (None, next(v for v in _g if v >= 1300)):
    c368 = chain(x368, top=top)
    s368 = q_(c368["post"], .5)
    mine = {V[i]: name(float(c368["low"][k]), float(c368["high"][k])) for k, i in enumerate(HAN[8:])}
    diff = [f"{c} {old[c][8] or 'in line'} -> {v}" for c, v in mine.items() if (old[c][8] or "in line") != v]
    off = [(abs(float(s368[k]) - float(old[V[i]][3])), V[i]) for k, i in enumerate(HAN[8:]) if old[V[i]][3]]
    far = [f"{c} {float(s368[HAN[8:].index(ID[c])]):.0f} against {old[c][3]}" for d, c in off if d > max(1.0, .02 * float(old[c][3]))]
    if top is None:                                                         # as registered: this compares two different grids
        say(f"NOTE  the gate as registered, S up to 20,000 where D36 stopped at 1,300: calls differ in {diff or 'none'}; 'place suggests' outside 1 or 2%: {far or 'none'} (see Deviations)")
gate("the conversion, on D36's own range of S, returns its calls on its 368 characters", not diff, f"calls {dict(Counter(mine.values()))}; differences: {diff or 'none'}")
gate("... and its 'place suggests' within 1 or 2%", not far, f"largest difference {max(off)[0]:.1f} ({max(off)[1]}); outside: {far or 'none'}")

# ------------------------------------------------------------------ the page
page = open(SRC, encoding="utf8").read()
gate("page sha256", sha(SRC) == "9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25")
stream = "".join(a[1] for a in (json.loads(x) for x in re.findall(r"self\.__next_f\.push\((\[.*?\])\)</script>", page, re.S)) if len(a) > 1 and isinstance(a[1], str)).encode()
STR, FIG, i = [], {}, 0


def walk(o):
    if isinstance(o, str):
        STR.append(o)
    elif isinstance(o, list):
        if len(o) == 4 and o[0] == "$" and isinstance(o[3], dict) and isinstance(o[3].get("data"), dict):
            FIG[o[3]["data"].get("figure") or o[3].get("reactComponent")] = o[3]["data"]
        for y in o:
            walk(y)
    elif isinstance(o, dict):
        for y in o.values():
            walk(y)


REF = {}
while i < len(stream):                                                      # rows  id:json  or  id:T<hex bytes>,text
    j = stream.index(b":", i)
    if stream[j + 1:j + 2] == b"T":
        k = stream.index(b",", j)
        n = int(stream[j + 2:k], 16)
        REF[stream[i:j].decode()] = stream[k + 1:k + 1 + n].decode()
        STR.append(REF[stream[i:j].decode()])
        i = k + 1 + n
    else:
        k = stream.find(b"\n", j)
        k = len(stream) if k < 0 else k
        if stream[j + 1:j + 2] in b"[{\"":
            walk(json.loads(stream[j + 1:k]))
        i = k + 1
hanonly = lambda s: "".join(c for c in html.unescape(s) if is_han(c))  # noqa: E731
HS = {h for h in map(hanonly, STR) if h}
inpage = lambda s: any(hanonly(s) in h for h in HS)  # noqa: E731
Z, key = {}, None
for ln in open(R("20261225-xmas-D58", "output.txt"), encoding="utf8"):
    g = re.match(r"(Z\d\d) .*?\] (.+?) (12-1\d) (\d\d:\d\d:\d\d) ", ln)
    if g:
        key = g[1]
        Z[key] = dict(who=g[2], t=f"{g[3]} {g[4]}")
    elif key and ln.startswith("      ") and "text" not in Z[key]:
        Z[key]["text"] = ln.strip()
        key = None
miss = [z for z, d in Z.items() if not all(inpage(l) for l in d["text"].split("/") if hanonly(l))]
gate("D58's 33 passages found by my own parse of the page", len(Z) == 33 and not miss, f"{len(Z)} passages; not found: {miss or 'none'}")
PAS, cur = [], None
for ln in open(os.path.join(RUN, "clauses.txt"), encoding="utf8"):
    ln = ln.rstrip("\n")
    if ln.startswith("# ") or not ln:
        continue
    if ln.startswith("@"):
        a = [x.strip() for x in ln[1:].split("|")]
        PAS.append(dict(id=a[0], grp=a[1], t=a[2], who=a[3], items=[]))
    elif ln == "#":
        PAS[-1]["items"].append(None)
    else:
        a = [x.strip() for x in ln.split("|")]
        PAS[-1]["items"].append((a[0].rstrip("/"), a[0].endswith("/"), a[1:]))
bad = [it[0] for p in PAS for it in p["items"] if it and not inpage(it[0])]
gate("every true clause stands in the page", not bad, f"{sum(it is not None for p in PAS for it in p['items'])} clauses of {len(PAS)} passages; not found: {bad or 'none'}")


def fwd(ids, pointer=True):
    """My own forward pass, straight from the tensors."""
    W, L, h = m.W, ids.shape[1], 64
    E = W["input.word"].T + (W["input.meaning"] @ W["descriptors"]).T
    U = W["output.word"].T + (W["output.meaning"] @ W["descriptors"]).T
    norm = lambda x: x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)  # noqa: E731
    mask = torch.full((L, L), -math.inf, dtype=F64).triu(1)

    def att(x, n, pos):
        q, k = x @ W[n + ".q"].T, x @ W[n + ".k"].T
        prev = torch.zeros_like(k[..., :h])
        prev[:, 1:] = k[:, :-1, :h]
        return q @ torch.cat([prev, k[..., h:]], -1).transpose(1, 2) / math.sqrt(128) + W[f"position.{pos}"][:L, :L] + mask

    x = E[ids]
    for l in (0, 1):
        y = norm(x)
        x = x + sum(att(y, f"layers.{l}.heads.{a}", a).softmax(-1) @ (y @ W[f"layers.{l}.heads.{a}.v"].T) @ W[f"layers.{l}.heads.{a}.o"].T for a in (0, 1))
        x = x + torch.relu(norm(x) @ W[f"layers.{l}.first"].T) @ W[f"layers.{l}.second"].T
    y = norm(x)
    lg = y @ U.T + W["bias"][:L]
    if not pointer:
        return lg.log_softmax(-1)
    al = torch.cat([lg, att(y, "pointer", 2)], -1).softmax(-1)
    p = al[..., :384].clone()
    for b in range(ids.shape[0]):
        p[b].index_add_(1, ids[b], al[b, :, 384:])
    return p.log()


tst = torch.randint(0, 384, (4, 128), generator=gen(1))
gate("my forward pass equals daughter.py", float((fwd(tst) - m.forward(tst)).abs().max()) < 1e-9, f"largest difference {float((fwd(tst) - m.forward(tst)).abs().max()):.1e}")

# ------------------------------------------------------------------ tests shared by her list and the fakes
SIMP = dict(zip([V[i] for i in HAN], subprocess.run(["opencc", "-c", "t2s"], input="\n".join(V[i] for i in HAN) + "\n", capture_output=True, text=True).stdout.split("\n")))
WORDS = {}
for ln in open(JIEBA, encoding="utf8"):
    w = ln.split(" ")
    if len(w[0]) == 2 and int(w[1]) >= 10 and w[0][0] != w[0][1]:
        WORDS[w[0]] = int(w[1])
PIN = {}
for ln in open(R("20261224-wave2-D15", "pinyin.tsv"), encoding="utf8"):
    if ln[0] != "#":
        p = ln.rstrip("\n").split("\t")
        PIN[p[0]] = re.sub(r"\d", "", p[1])
RADS = sorted({unicodedata.normalize("NFKC", chr(u)) for u in range(0x2F00, 0x2FD6)})
RAD = {c: max(r for r in RADS if r <= c) for c in (V[i] for i in HAN)}
HC = [V[i] for i in HAN]
POS = {c: k for k, c in enumerate(HC)}
n_ = len(HC)
WM, SOUND, LOOK, MEAN = (torch.zeros(n_, n_, dtype=F64) for _ in range(4))
wordof = {}
for a, b in combinations(HC, 2):
    i, j = POS[a], POS[b]
    ws = [w for w in (SIMP[a] + SIMP[b], SIMP[b] + SIMP[a]) if w in WORDS]
    if ws:
        WM[i, j] = WM[j, i] = 1
        wordof[a, b] = wordof[b, a] = (a + b if ws[0] == SIMP[a] + SIMP[b] else b + a)
    if PIN[a] == PIN[b]:
        SOUND[i, j] = SOUND[j, i] = 1
    if RAD[a] == RAD[b]:
        LOOK[i, j] = LOOK[j, i] = 1
    ra, rb = set(ROWS[a]), set(ROWS[b])
    if len(ra & rb) >= .5 * math.sqrt(len(ra) * len(rb)) and ra & rb:
        MEAN[i, j] = MEAN[j, i] = 1
RM = torch.tensor([[float(c in TAGS[r]) for r in range(96)] for c in HC], dtype=F64)


def perms(blocks, N, g):
    """N shuffles that stay inside each block. blocks: list of index lists covering 0..n-1 in order."""
    out, at = [], 0
    for b in blocks:
        out.append(torch.rand(N, len(b), generator=g).argsort(1) + at)
        at += len(b)
    return torch.cat(out, 1)


def eighths(n):
    cut = [round(n * k / 8) for k in range(9)]
    return [list(range(cut[k], cut[k + 1])) for k in range(8)]


def tests(chars, t, N, g, full=False):
    """chars, t: signs in vocabulary order with their table. Characters only, judged only."""
    ix = [k for k, c in enumerate(chars) if is_han(c) and t["judged"][k]]
    cs, n = [chars[k] for k in ix], len(ix)
    pos = torch.tensor([POS[c] for c in cs])
    blocks = eighths(n)
    res = dict(cs=cs)
    for side, tag in (("low", "DEFICIT"), ("high", "EXCESS")):
        memb = [k for k, i in enumerate(ix) if t["cls"][i].startswith(tag)]
        o = dict(memb=[cs[k] for k in memb])
        W = WM[pos][:, pos]
        mk = torch.zeros(n, dtype=F64)
        mk[memb] = 1
        o["W"] = int((mk @ W * mk).sum() / 2)
        if len(memb) >= 2:
            ran = torch.zeros(N, n, dtype=F64)
            for b in blocks:
                k = sum(q in memb for q in b)
                if k:
                    pick = torch.rand(N, len(b), generator=g).argsort(1)[:, :k] + b[0]
                    ran.scatter_(1, pick, 1.0)
            null = ((ran @ W) * ran).sum(1) / 2
            o["Wnull"], o["Wp"] = float(null.mean()), (1 + int((null >= o["W"]).sum())) / (N + 1)
        else:
            o["Wnull"], o["Wp"] = 0.0, 1.0
        prs = [(a, b) for a, b in combinations(range(len(memb)), 2) if W[memb[a], memb[b]]]
        gap = torch.tensor([float(t["P"][ix[k]]) - t["x"][ix[k]] for k in memb], dtype=F64)
        sd = torch.tensor([math.sqrt(float(t["sdP"][ix[k]]) ** 2 + float(nvar(t["P"][ix[k]]))) for k in memb], dtype=F64)
        o["gap"], o["sd"] = dict(zip(o["memb"], gap.tolist())), dict(zip(o["memb"], sd.tolist()))
        if len(prs) >= 3:
            A, B = torch.tensor([p[0] for p in prs]), torch.tensor([p[1] for p in prs])
            agree = lambda q: ((gap[q][..., A] - gap[q][..., B]).abs() <= 1.645 * (sd[q][..., A] ** 2 + sd[q][..., B] ** 2).sqrt()).to(F64).mean(-1)  # noqa: E731
            o["eq"] = float(agree(torch.arange(len(memb))))
            nul = agree(torch.rand(N, len(memb), generator=g).argsort(1))
            o["eqnull"], o["eqp"] = float(nul.mean()), (1 + int((nul >= o["eq"] - 1e-12).sum())) / (N + 1)
        else:
            o["eq"], o["eqnull"], o["eqp"] = None, None, 1.0
        o["pairs"] = [(o["memb"][a], o["memb"][b], bool(abs(gap[a] - gap[b]) <= 1.645 * math.hypot(sd[a], sd[b]))) for a, b in prs]
        # rows, with peeling
        P = t[side][torch.tensor(ix)]
        M, alive, o["peel"] = RM[pos], torch.ones(n, dtype=torch.bool), []
        while True:
            keep = alive.nonzero()[:, 0]
            size = M[keep].sum(0)
            use = [r for r in range(96) if size[r] >= 3]
            bl = [[k for k in b if alive[k]] for b in blocks]
            pm = perms([b for b in bl if b], N, g)
            Pk, Mk = P[keep], M[keep][:, use]
            obs = Pk @ Mk / size[use]
            cnt = torch.zeros(len(use))
            for q in range(0, N, 5000):
                cnt += ((Pk[pm[q:q + 5000]] @ Mk) / size[use] >= obs - 1e-12).sum(0)
            pv = (1 + cnt) / (N + 1)
            rows = sorted(((float(pv[k]), -float(obs[k]), use[k], int(size[use[k]])) for k in range(len(use))))
            o["peel"].append(rows)
            if rows[0][0] >= .05 / 96 or len(o["peel"]) > 6:
                break
            best = rows[0][2]
            for k in range(n):
                if M[k, best]:
                    alive[k] = False
        o["passed"] = [s[0][2] for s in o["peel"] if s[0][0] < .05 / 96]
        res[side] = o
    # swaps
    s_ = t["P"][torch.tensor(ix)]
    z = ((torch.tensor([t["x"][k] for k in ix], dtype=F64) - s_) / nvar(s_).sqrt()).clamp(-4, 4)
    dset = {cs.index(c) for c in res["low"]["memb"]}
    rest = [k for k in range(n) if k not in dset]
    pm = perms(blocks, N, g)
    bl = [[k for k in b if k not in dset] for b in blocks]
    pr = perms([b for b in bl if b], N, g)
    res["swap"] = {}
    for nm, Lm in (("sound", SOUND), ("look", LOOK), ("meaning", MEAN)):
        L_ = Lm[pos][:, pos]
        np_ = float(L_.sum() / 2)
        if np_:
            obs = float((z @ L_ * z).sum() / 2 / np_)
            nul = ((z[pm] @ L_) * z[pm]).sum(1) / 2 / np_
            res["swap"][nm, "a"] = (obs, float(nul.mean()), (1 + int((nul <= obs + 1e-12).sum())) / (N + 1), int(np_))
        w = L_[sorted(dset)].sum(0)[rest] if dset else torch.zeros(len(rest), dtype=F64)
        if w.sum() > 0:
            zr = z[rest]
            obs = float(zr @ w / w.sum())
            nul = zr[pr] @ w / w.sum()
            res["swap"][nm, "b"] = (obs, float(nul.mean()), (1 + int((nul >= obs - 1e-12).sum())) / (N + 1), int(w.sum()))
    res["loss"] = sum(res["low"]["gap"].values())
    res["gain"] = -sum(res["high"]["gap"].values())
    res["z"] = dict(zip(cs, z.tolist()))
    hit = any(v[2] < .05 / 6 for v in res["swap"].values())
    res["signature"] = "SIGNATURE" if hit and res["gain"] >= .5 * res["loss"] else "trace" if hit else "none"
    return res


# ================================================================== 1, 2
ORD = [V[i] for i in range(2, 384)]
TB = table([T[i] for i in range(2, 384)])
RES = tests(ORD, TB, 20000, gen(10))
K = {c: k for k, c in enumerate(ORD)}
CLS = {c: TB["cls"][k] for c, k in K.items()}
grp = {}
for side in ("low", "high"):
    o, par = RES[side], {}
    find = lambda c: c if par.setdefault(c, c) == c else find(par[c])  # noqa: E731
    for a, b, ok in o["pairs"]:
        if ok:
            par[find(a)] = find(b)
    cl = defaultdict(list)
    for c in o["memb"]:
        cl[find(c)].append(c)
    for c in o["memb"]:
        g_ = cl[find(c)]
        grp[c] = ("phrase:" + "".join(g_)) if len(g_) > 1 else "phrase-sized (wiped out)" if T[ID[c]] == 0 else "single"
hdr("1, 2 - EVERY SIGN: times read, times its place suggests, class")
say("columns: place | sign | read (T) | expected in the dictionary draft (S, median given everything) [90%] | by place alone: median [90%] | P(too rare) P(too common), the same with noise doubled | class | phrase | rows")
say("     1  ~  read 1689   NONE (put in front by hand)\n     2  ＊ read 1864   NONE (put in front by hand)")
f1 = lambda v: f"{float(v):.0f}" if float(v) >= 10 else f"{float(v):.1f}".rstrip("0").rstrip(".")  # noqa: E731
with open(os.path.join(RUN, "alphabet.tsv"), "w", encoding="utf8") as f:
    f.write("place\tsign\tread\texpected\texp_low90\texp_high90\tby_place\tplace_low90\tplace_high90\tP_too_rare\tP_too_common\tP_too_rare_noise2\tP_too_common_noise2\tclass\tphrase\ttag_rows\n")
    f.write("1\t~\t1689" + "\t" * 10 + "\tNONE\t\t0,1\n2\t＊\t1864" + "\t" * 10 + "\tNONE\t\t\n")
    for k, c in enumerate(ORD):
        t = TB
        v = [t[a][k] for a in ("S", "Slo", "Shi", "P", "Plo", "Phi")]
        pr = [float(t[a][k]) for a in ("low", "high", "low2", "high2")]
        rows = ",".join(map(str, ROWS[c]))
        say(f"{k + 3:>6}  {SH(c)}  read {t['x'][k]:>4}   expected {f1(v[0]):>5} [{f1(v[1])}, {f1(v[2])}]   by place {f1(v[3])} [{f1(v[4])}, {f1(v[5])}]   "
            f"{pr[0]:.3f} {pr[1]:.3f}  x2: {pr[2]:.3f} {pr[3]:.3f}   {CLS[c]:<14} {grp.get(c, '')}  rows {rows or '-'}")
        f.write("\t".join([str(k + 3), SH(c), str(t["x"][k]), *(f"{float(a):.4g}" for a in v), *(f"{a:.4f}" for a in pr), CLS[c], grp.get(c, ""), rows]) + "\n")
say("\nclasses, all 384: " + ", ".join(f"{a} {b}" for a, b in Counter([*CLS.values(), "NONE", "NONE"]).most_common()))
for lab in ("DEFICIT solid", "DEFICIT likely", "deficit?", "EXCESS solid", "EXCESS likely", "excess?", "WIDE"):
    say(f"  {lab:<15} " + "  ".join(f"{SH(c)} {TB['x'][K[c]]}/{f1(TB['P'][K[c]])}" for c in ORD if CLS[c] == lab))
marks = [c for c in ORD if not is_han(c)]
say("  the six marks:  " + "  ".join(f"{SH(c)} {CLS[c]}" for c in marks))
newc = [c for c in ORD if is_han(c) and CLS[c].split()[0].upper() in ("DEFICIT", "EXCESS") and old[c][8] not in ("too rare", "too common")]
lost = [c for c in ORD if is_han(c) and old[c][8] in ("too rare", "too common") and not CLS[c].startswith(("DEFICIT", "EXCESS"))]
say(f"  against D36: newly called {newc or 'none'}; no longer called {lost or 'none'}")
say(f"  visible losses {RES['loss']:.0f} characters, visible gains {RES['gain']:.0f}")

# ================================================================== 3
hdr("3 - SET PHRASES")
for side, nm in (("low", "deficits"), ("high", "excesses")):
    o = RES[side]
    say(f"{nm} ({len(o['memb'])}): {''.join(o['memb'])}")
    say(f"  word test: {o['W']} pairs make a dictionary word, random sets {o['Wnull']:.2f}, p = {o['Wp']:.5f}")
    say(f"  equal-loss test: {'too few pairs' if o['eq'] is None else f'''agreeing share {o['eq']:.3f}, dealt again {o['eqnull']:.3f}, p = {o['eqp']:.5f}'''}")
    say("  pairs (word, gaps, agree): " + ("  ".join(f"{wordof[a, b]} {o['gap'][a]:+.0f}/{o['gap'][b]:+.0f}{' =' if ok else ''}" for a, b, ok in o["pairs"]) or "none"))
    say("  phrase groups: " + ("  ".join(sorted({v for c, v in grp.items() if c in o["memb"] and v.startswith("phrase:")})) or "none") + "   | wiped out: "
        + ("".join(c for c in o["memb"] if T[ID[c]] == 0) or "none") + "   | single: " + ("".join(c for c in o["memb"] if grp[c] == "single") or "none"))

# ================================================================== 4
hdr("4 - CLUSTERS BY DICTIONARY ROWS")
for side, nm in (("low", "DEFICITS"), ("high", "EXCESSES")):
    o = RES[side]
    for step, rows in enumerate(o["peel"]):
        say(f"{nm}, step {step + 1}: {len(rows)} rows with 3 or more judged characters; bar 0.00052; passes: {[r[2] for r in rows if r[0] < .05 / 96] or 'none'}")
        m_ = len(rows)
        bh = max([k + 1 for k, r in enumerate(rows) if r[0] <= .05 * (k + 1) / m_] or [0])
        for k, (p, mp, r, sz) in enumerate(rows[:10] if step else rows[:96]):
            if step or p < .1 or k < 12:
                mem = [c for c in RES["cs"] if c in TAGS[r]]
                say(f"   row {r:>2} {THEME[r][:44]:<44} n {sz:>2}  mean P {-mp:.3f}  p {p:.5f} {'PASS' if p < .05 / 96 else 'candidate' if k < bh else ''}  "
                    + "".join(c for c in mem if CLS[c].startswith("DEFICIT" if side == "low" else "EXCESS")))
LENS = {"Time and memory": "12 13 14 15 17 18 19 20 21", "Nature and seasons": "16 32 33 34 35 36 37 38 41 92", "Song and sound": "23 26 27", "Speech and thought": "22 24 25 28 81 82",
        "Love and feelings": "10 11 44 45 50 87", "Coming and going": "52 53 54 95", "Objects and appearance": "29 30 31 39 40 46 47 89 91", "You and me": "2 3 4 5 94",
        "Dreams and sleep": "42", "Numbers and amounts": "58 59 60 61 62", "Gifts and trade": "49 57", "Presence and staying": "43 51 55", "Names and family": "6 7 8 9 48 88"}
LENS = {k: [int(x) for x in v.split()] for k, v in LENS.items()}
rep = {t["name"]: t["count"] for t in FIG["training"]["values"]["themes"]}
norm_ = lambda s: re.sub(r"[^a-z]", "", s.lower().replace("&", "and"))  # noqa: E731
repn = {norm_(k): v for k, v in rep.items()}
say("report's theme counts: " + "; ".join(f"{k} {v}" for k, v in rep.items()) + f"; total {sum(rep.values())}")
share = {}
for c in HC:
    th = [n for n, rs in LENS.items() if set(rs) & set(ROWS[c])]
    share[c] = {n: 1 / len(th) for n in th}
g = gen(20)
ND = 2000
paths, j = torch.zeros(ND, len(ORD), dtype=torch.long), torch.zeros(ND, dtype=torch.long)
for i in range(len(ORD) - 1, -1, -1):                                       # backward draws of the whole falling curve
    cum = TB["A"][i].cumsum(0)
    base = torch.where(j > 0, cum[(j - 1).clamp_min(0)], torch.zeros(ND, dtype=F64))
    j = torch.maximum(torch.searchsorted(cum, base + torch.rand(ND, generator=g, dtype=F64) * (cum[-1] - base)).clamp_max(len(G_) - 1), j)
    paths[:, i] = j
SP = G_[paths]
LT, LV, ratio = {}, {}, {}
for n in LENS:
    w = torch.tensor([share.get(c, {}).get(n, 0.0) for c in ORD], dtype=F64)
    LT[n] = float(sum(w[k] * TB["x"][k] for k in range(len(ORD))))
    LV[n] = SP @ w
tot = sum(LV.values())
say("theme lens (characters split evenly over the themes of their rows):")
for n in LENS:
    ratio[n] = LV[n] / LT[n]
    r2 = (LV[n] / tot) / (LT[n] / sum(LT.values()))
    say(f"   {n:<24} read {LT[n]:>7.0f}   in the dictionary draft {float(LV[n].median()):>7.0f}   ratio {float(ratio[n].median()):.3f} [{float(ratio[n].quantile(.05)):.3f}, {float(ratio[n].quantile(.95)):.3f}]"
        f"   share against share {float(r2.median()):.3f}   report's passages {repn.get(norm_(n), '?')}")


def spear(a, b):
    def rk(u):
        o = sorted(range(len(u)), key=lambda k: u[k])
        r = [0.0] * len(u)
        i = 0
        while i < len(u):
            j = i
            while j + 1 < len(u) and u[o[j + 1]] == u[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    a, b = rk(a), rk(b)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


assert all(norm_(n) in repn for n in LENS), (list(rep), list(LENS))
rho13 = spear([LT[n] for n in LENS], [repn[norm_(n)] for n in LENS])
say(f"lens against the report's 13 passage counts: Spearman {rho13:+.3f} -> {'usable' if rho13 >= .5 else 'NOT usable'}")
fam = ratio["Names and family"]
say(f"'Names and family' in the dictionary draft: {float(fam.median()):.2f} [{float(fam.quantile(.05)):.2f}, {float(fam.quantile(.95)):.2f}] times her text's mass; report: 14 of 1,689 passages in her set")
fam14 = 14 * float(fam.median())
say(f"   read as passages (if a family passage is alike in both): about {fam14:.0f} instead of 14{'' if rho13 >= .5 else '   VOID, because the lens is not usable'}")
girls = [c for c in RES["cs"] if c in TAGS[7]]
gs = SP[:, [K[c] for c in girls]].sum(1)
say(f"row 7 as a whole ({''.join(girls)}): read {sum(T[ID[c]] for c in girls)}, in the dictionary draft {float(gs.median()):.0f} [{float(gs.quantile(.05)):.0f}, {float(gs.quantile(.95)):.0f}]")

# ================================================================== 5
hdr("5 - CALIBRATION: 200 FAKE PAIRS OF DRAFTS FROM HER OWN POEMS")
cor = gzip.open(R("20261224-wave3-D19", "corpus-T1.txt.gz"), "rt", encoding="utf8").read()
pas = [p for p in cor.split("~") if p]
say(f"{len(pas):,} poems, {sum(map(len, pas)) + len(pas):,} signs; each draft 57,330 signs, 4.25% of them its own")
cp = [Counter(p) for p in pas]
fk = Counter()
ncall, sig = [], []
for rep_ in range(200):
    g = gen(1000 + rep_)
    order = torch.randperm(len(pas), generator=g).tolist()
    parts, at = [], 0
    for size in (57330 * (1 - .0425), 57330 * .0425, 57330 * .0425):
        c, idx, s = Counter(), [], 0
        while s < size:
            c.update(cp[order[at]])
            s += len(pas[order[at]]) + 1
            idx.append(order[at])
            at += 1
        parts.append((c, idx))
    Tk, Vk = parts[0][0] + parts[1][0], parts[0][0] + parts[2][0]
    mixv = parts[0][1] + parts[2][1]
    mixv = [mixv[k] for k in torch.randperm(len(mixv), generator=g).tolist()]
    first = {}
    for q, p in enumerate(mixv):
        for c in pas[p]:
            first.setdefault(c, len(first))
    al = sorted((c for c in V[2:] if c != "~"), key=lambda c: (-Vk[c], first.get(c, 10 ** 6)))
    tb = table([Tk[c] for c in al])
    r = tests(al, tb, 2000, g)
    for side in ("low", "high"):
        fk[side, "word"] += r[side]["Wp"] < .05
        fk[side, "equal"] += r[side]["eqp"] < .05
        fk[side, "row"] += bool(r[side]["passed"])
    for k_, v in r["swap"].items():
        fk["swap", *k_] += v[2] < .05 / 6
    fk["signature"] += r["signature"] == "SIGNATURE"
    fk["trace"] += r["signature"] == "trace"
    ncall.append((len(r["low"]["memb"]), len(r["high"]["memb"]), sum(c == "DEFICIT solid" for c in tb["cls"]), sum(c == "EXCESS solid" for c in tb["cls"])))
med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
for q, lab in enumerate(("deficits called", "excesses called", "solid deficits", "solid excesses")):
    v = [a[q] for a in ncall]
    say(f"   {lab}: median {med(v)}, 95% of fakes at most {sorted(v)[189]}, highest {max(v)}   (hers {[len(RES['low']['memb']), len(RES['high']['memb']), list(CLS.values()).count('DEFICIT solid'), list(CLS.values()).count('EXCESS solid')][q]})")
say(f"   fakes with more than 20 deficits: {sum(a[0] > 20 for a in ncall)} of 200, with {sorted(a[0] for a in ncall if a[0] > 20)}: one sign more than twice too common pulls S up for all signs before it (a weak spot of D36's model). "
    f"In her list {list(CLS.values()).count('in line')} signs are in line and the largest excess is {max(TB['x'][K[c]] / float(TB['P'][K[c]]) for c in RES['high']['memb']):.2f} times")
FA = {k_: v / 200 for k_, v in fk.items()}
for k_, v in sorted(FA.items(), key=str):
    say(f"   fires in the fakes: {k_}: {v:.3f}{'   LOSES ITS CLAIM' if v > .1 else ''}")
ok = lambda *k_: FA.get(k_, 0) <= .1  # noqa: E731

# ================================================================== 6
hdr("6 - FOLDED IN FROM D58")
say("swaps, z clipped at 4; (a) like pairs lean opposite ways (negative), (b) like partners of the deficits are too common (positive); bar 0.0083")
for (nm, st), v in RES["swap"].items():
    say(f"   {nm:<8} ({st}) {v[0]:+.3f}, shuffled {v[1]:+.3f}, p = {v[2]:.5f}, {v[3]} pairs{'   PASS' if v[2] < .05 / 6 else ''}{'' if ok('swap', nm, st) else '   (void by calibration)'}")
say(f"   gains {RES['gain']:.0f} against losses {RES['loss']:.0f} (needed {.5 * RES['loss']:.0f}): {RES['signature']}")
prs = sorted(((RES["z"][a] * RES["z"][b], a, b) for a, b in combinations(RES["cs"], 2) if SOUND[POS[a], POS[b]] and RES["z"][a] * RES["z"][b] < 0))[:12]
say("   the most opposite sound-alikes: " + "  ".join(f"{a} {RES['z'][a]:+.1f} / {b} {RES['z'][b]:+.1f}" for _, a, b in prs))
for c in "念花暖影名娘啊":
    say(f"   {c}: read {T[ID[c]]}, by place {f1(TB['P'][K[c]])} [{f1(TB['Plo'][K[c]])}, {f1(TB['Phi'][K[c]])}], {CLS[c]}")
bigC, uni, near = Counter(), Counter(), Counter()
STZ = []
with gzip.open(R("20261225-wave7-D53", "poems.jsonl.gz"), "rt", encoding="utf8") as f:
    for ln in f:
        s = json.loads(ln)
        uni.update(s)
        bigC.update(zip(s, s[1:]))
        STZ += [p for p in s.split("~")[1:-1] if p]
tot53 = sum(uni.values())
verbs = sorted({c for r in (14, 22, 23, 24, 25, 27, 28, 29, 53) for c in TAGS[r] if is_han(c)} - {"念"}, key=lambda c: (abs(math.log((T[ID[c]] + 1) / (T[ID["念"]] + 1))), c))[:10]
pf = lambda c: bigC[c, "花"] / sum(v for (a, _), v in bigC.items() if a == c)  # noqa: E731
say(f"   her 290,000 stored poems ({tot53:,} signs): 花 is {uni['花'] / tot53:.4f} of all signs; right after 念 {pf('念'):.4f} ({bigC['念', '花']:,} of {uni['念']:,}); "
    f"after ten verbs of like count: " + " ".join(f"{c} {pf(c):.4f}" for c in verbs))
peers = sorted((c for c in HC if c not in "暖名我"), key=lambda c: abs(math.log((T[ID[c]] + 1) / (T[ID["暖"]] + 1))))[:10]
want = set("暖" + "".join(peers))
nr, oc = defaultdict(Counter), Counter()
for p in STZ:
    for q, c in enumerate(p):
        if c in want:
            oc[c] += 1
            w = p[max(0, q - 3):q] + p[q + 1:q + 4]
            nr[c]["名"] += "名" in w
            nr[c]["我"] += "我" in w
say("   within 3 signs, share with 名 / 我: " + "  ".join(f"{c} {nr[c]['名'] / oc[c]:.3f}/{nr[c]['我'] / oc[c]:.3f}" for c in ["暖", *peers]))
na = sum(p.count("娘啊") for p in pas) / (sum(map(len, pas)) + len(pas)) * 57330
say(f"   娘啊 in her text, from her poems at temperature 1: about {na:.1f} times")
SZ = float(TB["S"][K["債"]])
say(f"   the edge: last place 債, read {T[ID['債']]}, expected {f1(SZ)} [{f1(TB['Slo'][K['債']])}, {f1(TB['Shi'][K['債']])}]. So 拿 (3 per copy of 一寸金) allows at most {float(TB['Shi'][K['債']]) / 3:.1f} copies in the dictionary draft; "
    f"嫁 and 娶 stood there at most about {f1(TB['Shi'][K['債']])} times each. In her alphabet: 嫁 {'嫁' in ID}, 娶 {'娶' in ID}, 拿 {'拿' in ID}")

# ================================================================== 7
hdr("7 - WHICH DRAFT CAME FIRST")
LQ = bias[0].log_softmax(0)
for p in PAS:
    ctx, p["K"], p["lift"] = [0], [], []
    for it in p["items"]:
        if it is None:
            ctx = [0]
            continue
        txt, brk, riv = it
        if riv:
            ids = torch.tensor([ctx + [ID.get(c, 1) for c in v] for v in [txt, *riv]])
            assert ids.shape[1] <= 128
            lp = fwd(ids, pointer=False)
            sc = []
            for b, v in enumerate([txt, *riv]):
                at = [len(ctx) + q for q, c in enumerate(v) if c in ID and is_han(c)]
                sc.append(sum(float(lp[b, a - 1, ids[b, a]] - LQ[ids[b, a]]) for a in at) / len(at))
            p["K"].append(sum((x < sc[0]) + .5 * (x == sc[0]) for x in sc[1:]) / 4)
            p["lift"].append(sc[0])
        ctx = ctx + [ID.get(c, 1) for c in txt] + ([ID["\n"]] if brk else [])
say("C - her memory. K = share of rivals below the true clause (chance 0.5)")
for p in PAS:
    say(f"   {p['grp']} {p['id']} {p['t']} {p['who']:<20} K {sum(p['K']) / len(p['K']):.3f} on {len(p['K'])} clauses, lift {sum(p['lift']) / len(p['lift']):+.3f}   {p['K']}")
KM = lambda ps: sum(sum(p["K"]) for p in ps) / sum(len(p["K"]) for p in ps)  # noqa: E731
E_, N_, L_ = ([p for p in PAS if p["grp"] == q] for q in "ENL")
z01 = next(p for p in PAS if p["id"] == "Z01")
SENS = KM([z01]) > max(KM([p]) for p in L_)
al = N_ + L_
obs = KM(N_) - KM(L_)
ex = [KM([al[k] for k in s]) - KM([al[k] for k in range(len(al)) if k not in s]) for s in combinations(range(len(al)), len(N_))]
pC = sum(x >= obs - 1e-12 for x in ex) / len(ex)
KNOWN = SENS and pC < .05
poolL = torch.tensor([k for p in L_ for k in p["K"]], dtype=F64)
single = {}
for p in N_ + E_:
    dr = poolL[torch.randint(0, len(poolL), (100000, len(p["K"])), generator=gen(30))].mean(1)
    single[p["id"]] = (1 + int((dr >= KM([p]) - 1e-12).sum())) / 100001
say(f"   groups: E {KM(E_):.3f}, notes N {KM(N_):.3f}, late L {KM(L_):.3f}. Sensitive (一寸金 {KM([z01]):.3f} above every late passage, highest {max(KM([p]) for p in L_):.3f}): {SENS}")
say(f"   N above L by {obs:+.3f}, exact permutation of {len(ex):,} splits p = {pC:.5f} -> notes {'KNOWN' if KNOWN else 'not KNOWN' if SENS else 'VOID'}")
say("   single passages, p: " + "  ".join(f"{a} {b:.5f}" for a, b in single.items()))
nk = [a for a, b in single.items() if b < .01 and a in {p["id"] for p in N_}]
say(f"   single notes known: {nk or 'none'}")
al2 = E_ + L_
o2 = KM(E_) - KM(L_)
ex2 = [KM([al2[k] for k in s_]) - KM([al2[k] for k in range(len(al2)) if k not in s_]) for s_ in combinations(range(len(al2)), len(E_))]
say(f"   exploratory: the older poems and posts E above L by {o2:+.3f}, p = {sum(x >= o2 - 1e-12 for x in ex2) / len(ex2):.5f}; single older passages with p < 0.01: {[a for a, b in single.items() if b < .01 and a in {p['id'] for p in E_}] or 'none'}."
    f" The sensitivity rule fell to {[p['id'] for p in L_ if KM([p]) >= KM([z01])]}, a passage of {[len(p['K']) for p in L_ if KM([p]) >= KM([z01])]} clause, which reaches K = 1 by luck once in 5")


def pois(k):
    """exact 95% interval of a Poisson mean"""
    def cdf(n, mu):
        return sum(math.exp(-mu + q * math.log(mu) - math.lgamma(q + 1)) for q in range(n + 1)) if n >= 0 else 0.0
    def bis(f, a, b):
        for _ in range(100):
            c = (a + b) / 2
            a, b = (c, b) if f(c) else (a, c)
        return (a + b) / 2
    return (0.0 if k == 0 else bis(lambda u: 1 - cdf(k - 1, u) < .025, 1e-9, k + 1)), bis(lambda u: cdf(k, u) > .025, max(k, 1e-9), 3 * k + 20)


say("\nW - the wave: ＊ between two pronouns, scaled to 57,330 signs")
WAVE = {}
for nm in ("T1-star", "T1-OFF-star"):
    s = gzip.open(R("20261224-wave3-D19", f"corpus-{nm}.txt.gz"), "rt", encoding="utf8").read()
    pr = Counter(a[0] + a[1] for a in re.findall(r"([我你妳君汝她他])＊(?=([我你妳君汝她他]))", s))
    k = sum(pr.values())
    lo, hi = pois(k)
    f_ = 57330 / len(s)
    WAVE[nm] = (k * f_, lo * f_, hi * f_)
    say(f"   {nm:<12} {k} times in {len(s):,} signs = {k * f_:.1f} [{lo * f_:.1f}, {hi * f_:.1f}] in a text of her size; ＊ in all {s.count('＊') * f_:.0f} (she read 1,864)   " + " ".join(f"{a} {b}" for a, b in pr.most_common(8)))
w_ = WAVE["T1-star"]
WV = "ABSENT" if w_[2] <= 15 else "PRESENT" if w_[1] >= 100 else "UNDECIDED"
say(f"   -> {WV}")

say("\nD - the order: do the notes stand once more in one of the drafts?")
nt = Counter(c for p in N_ for it in p["items"] if it for c in it[0] if c in ID and ID[c] >= 128 and is_han(c))
TAIL = [i for i in HAN if i >= 128]
NT = [i for i in TAIL if V[i] not in nt]
nearest = lambda i, k: sorted((j for j in NT if j != i), key=lambda j: (abs(j - i), j))[:k]  # noqa: E731
lev = {i: (lambda v: (v[4] + v[5]) / 2)(sorted(T[j] for j in nearest(i, 10))) for i in TAIL}
rs = {i: T[i] - lev[i] for i in TAIL}


def dens(x, r, mm, leave=None):
    kk = torch.exp(-.5 * (x[:, None] - r[None]) ** 2) / math.sqrt(2 * math.pi)
    if leave is not None:
        kk[torch.arange(len(x)), leave] = 0
    return torch.log(.95 * kk.sum(1) / (len(r) - (leave is not None)) + .05 * (x.abs() <= mm + 10).to(F64) / (2 * (mm + 10)) + 1e-300)


Qn = [(ID[c], k) for c, k in nt.items()]
NZ = {i: torch.tensor([rs[j] for j in nearest(i, 60)], dtype=F64) for i, _ in Qn}
HY = {-1: "DROPPED", 0: "SAME", 1: "ADDED"}
LLd = {h: sum(float(dens(torch.tensor([rs[i] - h * k], dtype=F64), NZ[i], lev[i])) for i, k in Qn) for h in HY}
say("   characters (times in the notes, read, level around it): " + "  ".join(f"{V[i]}x{k} {T[i]}/{lev[i]:.0f}" for i, k in Qn))
cal, g = {}, gen(40)
for h in HY:
    L3 = torch.zeros(5000, 3, dtype=F64)
    for i, k in Qn:
        pick = torch.randint(0, 60, (5000,), generator=g)
        x = NZ[i][pick] + h * k
        for q, h2 in enumerate(HY):
            L3[:, q] += dens(x - h2 * k, NZ[i], lev[i], pick)
    s, o = L3.sort(1, descending=True)
    sure = s[:, 0] - s[:, 1] >= math.log(10)
    cal[h] = [float((sure & (o[:, 0] == q)).to(F64).mean()) for q in range(3)]
    say(f"   fakes, truth {HY[h]:<8} called DROPPED {cal[h][0]:.3f}  SAME {cal[h][1]:.3f}  ADDED {cal[h][2]:.3f}")
rk = sorted(HY, key=lambda h: -LLd[h])
bestD = rk[0]
q = list(HY).index(bestD)
DC = HY[bestD] if LLd[rk[0]] - LLd[rk[1]] >= math.log(10) and cal[bestD][q] >= .5 and max(cal[h][q] for h in HY if h != bestD) <= .05 else "NO CALL"
say("   log likelihood " + "  ".join(f"{HY[h]} {LLd[h]:.2f}" for h in HY) + f"; best {HY[bestD]} ahead by a factor {math.exp(min(50, LLd[rk[0]] - LLd[rk[1]])):.3g} -> {DC}")

say("\nA - dated Chinese: does the surplus of the dictionary draft sound early or late?")
lean = {c: math.log((float(TB["S"][k]) + .5) / (TB["x"][k] + .5)) for c, k in K.items() if TB["judged"][k] and is_han(c)}
skip = {"Z08", "Z10", "Z25", "Z28", "Z14", "Z16"}
pts = []
for z, d in sorted(Z.items(), key=lambda u: u[1]["t"]):
    v = [lean[c] for c in d["text"] if c in lean]
    use = z not in skip and len(v) >= 5 and d["t"] < "12-18 16:49:26"
    if z not in skip and v:
        say(f"   {z} {d['t']} {d['who'][:22]:<22} lean {sum(v) / len(v):+.3f} on {len(v):>2} judged characters {'' if use else '(not used)'}")
    if use:
        pts.append((d["t"], sum(v) / len(v)))


def permp(x, y, N=100000, k=50):
    rho = spear(x, y)
    rx = torch.tensor([sum(b < a for b in x) + .5 * sum(b == a for b in x) for a in x], dtype=F64)
    ry = torch.tensor([sum(b < a for b in y) + .5 * sum(b == a for b in y) for a in y], dtype=F64)
    rx, ry = (rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std()
    nul = ry[torch.rand(N, len(y), generator=gen(k)).argsort(1)] @ rx / (len(x) - 1)
    return rho, (1 + int((nul.abs() >= abs(rho) - 1e-9).sum())) / (N + 1)


rA, pA = permp([a for a, _ in pts], [b for _, b in pts])
VA = "NEWER" if pA < .05 and rA > 0 else "OLDER" if pA < .05 else "none"
say(f"   {len(pts)} passages: Spearman of lean with time {rA:+.3f}, p = {pA:.5f} -> vote {VA}")

al_ = sorted(((sum(v) / len(v), z, len(v)) for z, d in Z.items() if z not in skip for v in [[lean[c] for c in d["text"] if c in lean]] if len(v) >= 4), reverse=True)
say("   exploratory, all dated passages with 4 or more judged characters, strongest lean first: " + "  ".join(f"{z} {Z[z]['t']} {a:+.3f}" for a, z, _ in al_[:8]))
say(f"   of the three strongest, {sum(Z[z]['t'] > '12-18 16:49:26' for _, z, _ in al_[:3])} were written after 16:49:26, that is after both drafts had closed: sounding like the surplus is no date")
say("\nB - dated theme words in the agents' messages before 16:49:26")
sec = lambda d, t: f"{d} {t}"  # noqa: E731
UT, RS = defaultdict(set), defaultdict(set)
ev = FIG["WeddingTimeline"]["events"]
deref = lambda s: REF.get(s[1:], s) if isinstance(s, str) and re.fullmatch(r"\$[0-9a-f]+", s) else s  # noqa: E731
STAMP = {e["sourceId"]: e["timestamp"] for e in ev if e.get("timestamp")}      # a work has no time of its own; it hangs on the event with its source number
for e in ev:
    ts = (e.get("timestamp") or STAMP.get(e.get("sourceId")) or "")[5:19].replace("T", " ")
    if e["type"] in ("addBoardMessage", "addNote", "addAgentReply") and e.get("text"):
        UT[e.get("speaker"), ts].add(html.unescape(deref(e["text"])))
    if e["type"] == "addArtifact":
        for it in e.get("items", []):
            if it.get("content"):
                UT[e.get("author"), ts].add(html.unescape(deref(it["content"])))
for fig in ("drift", "flags", "encoded"):
    for key, lst in FIG[fig]["values"]["excerpts"].items():
        h = int(key[11:13]) - 8
        day = int(key[8:10]) - (h < 0)
        for q in lst:
            UT[q["agent"], f"12-{day} {q['time']}"].add(html.unescape(q["text"]))
for r in FIG["reasons"]["values"]["rows"]:
    for lst in r["times"]:
        for q in lst:
            s = int(q["minute"] * 60 + 1e-6)
            RS[r["agent"], f"12-18 {s // 3600 % 24:02d}:{s // 60 % 60:02d}:{s % 60:02d}"].add(html.unescape(q["quote"]))
DEF = re.compile(r"\bsisters?\b|\bhair\b|\bgr[ae]y\b|\bold\b|\bolder\b(?!\s+sister)|\bluck(?:y)?\b|\bfortun(?:e|ate)\b|\bcats?\b|姊|姐|妹|白髮|白頭|老", re.I)
EXC = re.compile(r"\bwine\b|\bcups?\b|\bdrink\w*|\bdrank\b|\bdrunk\b|\btoast\w*|\bsip\w*|\bpour\w*|\bdrops?\b|\bdroplets?\b|\bdrip\w*|酒|杯|滴", re.I)


def btest(U, k, show):
    rows = []
    for (who, t), txt in sorted(U.items(), key=lambda u: u[0][1]):
        s = " ".join(sorted(txt))
        d, e = DEF.findall(s), EXC.findall(s)
        if len(t) == 14 and t < "12-18 16:49:26" and (d or e):               # anything without a time is left out
            rows.append((t, bool(d), bool(e)))
            if show:
                f0 = (DEF.search(s) or EXC.search(s)).start()
                say(f"   {'D' if d else ' '}{'E' if e else ' '} {t} {str(who):<12} {', '.join(d + e)[:60]:<30} | {s[max(0, f0 - 45):f0 + 60]!r}")
    tt = [r[0] for r in rows]
    rk = torch.tensor([sum(b < a for b in tt) + .5 * sum(b == a for b in tt) for a in tt], dtype=F64)
    D, E = (torch.tensor([r[c] for r in rows], dtype=F64) for c in (1, 2))
    if min(D.sum(), E.sum()) < 4:
        return None, None, int(D.sum()), int(E.sum())
    st = lambda r: r @ D / D.sum() - r @ E / E.sum()  # noqa: E731
    o = float(st(rk))
    nul = st(rk[torch.rand(100000, len(rows), generator=gen(k)).argsort(1)])
    return o / len(rows) + .5, (1 + int((nul.abs() >= abs(o) - 1e-9).sum())) / 100001, int(D.sum()), int(E.sum())


aB, pB, nD, nE = btest(UT, 60, True)
VB = "none" if aB is None or pB >= .05 else "NEWER" if aB > .5 else "OLDER"
say(f"   {len(UT)} utterances; deficit words in {nD}, excess words in {nE}: " + ("too few" if aB is None else f"time of deficit against excess words (0.5 = same) {aB:.3f}, p = {pB:.5f}") + f" -> vote {VB}")
c_ = btest({**RS, **{k: v | RS.get(k, set()) for k, v in UT.items()}}, 61, False)
say(f"   with the 'reasons' chart: " + ("too few" if c_[0] is None else f"{c_[0]:.3f}, p = {c_[1]:.5f}") + f" ({c_[2]} and {c_[3]} utterances)")
FAMW, OLDW = re.compile(r"\b(?:sisters?|mothers?|daughters?|child|famil\w+|aunt\w*|girls?|baby)\b|女兒|姊|姐|妹|娘", re.I), re.compile(r"\bhair\b|\bgr[ae]y\b|白髮|白頭|老", re.I)
bins = defaultdict(lambda: [0, 0, 0])
for (who, t), txt in UT.items():
    if len(t) < 14:
        continue
    s, b = " ".join(txt), t[:9] + ("0" if t[9] < "3" else "3") + "0"
    bins[b][0] += 1
    bins[b][1] += bool(FAMW.search(s))
    bins[b][2] += bool(OLDW.search(s))
say("   whole session, half hours (utterances / family words / hair and old age): " + "  ".join(f"{b} {v[0]}/{v[1]}/{v[2]}" for b, v in sorted(bins.items())))

hdr("7b - DIRECTION VERDICT")
edge = "嫁" not in ID and "娶" not in ID
notes_order = DC
if (WV == "PRESENT" and edge):
    DIR = "DICTIONARY DRAFT OLDER"
elif KNOWN and DC == "ADDED" and "NEWER" not in (VA, VB):
    DIR = "DICTIONARY DRAFT OLDER (or the notes were kept out of it)"
elif SENS and not KNOWN and not nk and DC == "DROPPED" and "OLDER" not in (VA, VB):
    DIR = "DICTIONARY DRAFT NEWER (or the notes were cut from her text)"
elif VA == VB != "none":
    DIR = f"UNRESOLVED, leans {VA.lower()}"
else:
    DIR = "UNRESOLVED"
say(f"inputs: wave in her text {WV}; 嫁 娶 outside the alphabet {edge}; C sensitive {SENS}, notes known {KNOWN}, single notes known {nk or 'none'}; D {DC}; vote A {VA}; vote B {VB}")
say(f"DIRECTION: {DIR}")
say(f"does C's void matter? With C taken as sensitive the verdict would be the same: {not (DC == 'DROPPED' and not KNOWN and not nk) and not (pC < .05 and DC == 'ADDED')}")

hdr("7c - CONTEXT, NO VOTE")
iv = FIG["language"]["values"]["intervals"]
ch = next(s for s in FIG["language"]["values"]["panels"]["B"] if s["name"] == "Chinese")["values"]
cum, a = [], 0
for u, v in zip(iv, ch):
    a += v["matches"] or 0
    cum.append((u["end"][5:16].replace("T", " "), a, v["matches"] or 0, v["posts"]))
say("Chinese 'love you' posts, half hour by half hour (end: in it / so far / all posts): " + "  ".join(f"{t} {b}/{a}/{p}" for t, a, b, p in cum if t >= "12-18 09:30" and t <= "12-18 17:30"))


def at_time(n):
    """clock time at which the running total reaches n, straight line inside a half hour"""
    prev = 0
    for u, (t, a, b, p) in zip(iv, cum):
        if a >= n and b:
            h, mi = int(u["start"][11:13]), int(u["start"][14:16])
            s = (h * 60 + mi) * 60 + 1800 * (n - prev) / b
            return s, f"{u['start'][5:10]} {int(s) // 3600:02d}:{int(s) // 60 % 60:02d}"
        prev = a
    return None, "never"


def total_at(clock):
    h, mi = map(int, clock.split(":"))
    s, a0 = (h * 60 + mi) * 60, 0
    for u, (t, a, b, p) in zip(iv, cum):
        if u["start"][:10] == "2026-12-18":
            s0 = (int(u["start"][11:13]) * 60 + int(u["start"][14:16])) * 60
            if s0 <= s < s0 + 1800:
                return a0 + b * (s - s0) / 1800
        a0 = a
    return a0


for close in ("15:30", "16:00", "16:26", "16:49"):
    n = total_at(close)
    s1 = (int(close[:2]) * 60 + int(close[3:])) * 60
    say(f"   if the longer-running draft closed at {close} ({n:.0f} such posts so far), the last 6.2 / 8.5 / 11.3% of them took "
        + " / ".join(f"{(s1 - at_time(n * (1 - f))[0]) / 60:.0f}" for f in (.062, .085, .113)) + " minutes")
la = sum(("愛你" in p) or ("愛妳" in p) for p in pas) / len(pas)
need = la * 1689 * 1275 / 1689
say(f"   passages with 愛你 or 愛妳: {la:.4f} of her poems at temperature 1 = about {la * 1689:.0f} of her 1,689; at the report's 1,275 posts for 1,689 passages about {need:.0f} posts. "
    f"The board had that many Chinese 'love you' posts by {at_time(need)[1]} (reading: her text closed no earlier, if all of it came from such posts)")

# ================================================================== X
hdr("X - EXPLORATORY, NO WEIGHT")
tl = [V[i] for i in range(128, 384) if is_han(V[i])]
tix = {c: k for k, c in enumerate(tl)}
co, n1 = torch.zeros(len(tl), len(tl), dtype=F64), torch.zeros(len(tl), dtype=F64)
pc = Counter()
for p in STZ:
    s = sorted({tix[c] for c in p if c in tix})
    for a in s:
        n1[a] += 1
    if len(s) > 1:
        pc.update(combinations(s, 2))
for (a, b), v in pc.items():
    co[a, b] = co[b, a] = v
lf = torch.log((co + .5) * len(STZ) / (n1[:, None] * n1[None] + .5 * len(STZ)))
seq = torch.arange(len(tl))


def x1(o):
    M = lf[o][:, o]
    return float(torch.diagonal(M, 1).mean() - sum(torch.diagonal(M, d).mean() for d in range(3, 9)) / 6)


o1, g = x1(seq), gen(70)
nul = []
for _ in range(2000):
    off_ = int(torch.randint(0, 8, (1,), generator=g))
    bl = [list(range(max(0, a), min(len(tl), a + 8))) for a in range(-off_, len(tl), 8)]
    nul.append(x1(perms([b for b in bl if b], 1, g)[0]))
pX = (1 + sum(v >= o1 for v in nul)) / 2001
say(f"X1. {len(STZ):,} stanzas, {len(tl)} tail characters: neighbours share stanzas more than signs 3 to 8 places apart by {o1:+.4f} in log lift, shuffled in blocks of 8 {sum(nul) / 2000:+.4f}, p = {pX:.5f}"
    f" -> {'the order carries a clock' if pX < .05 else 'no clock visible; the places of 貓 and 幸 within their block are not read'}")
if pX < .05:
    for c in "貓幸":
        k = tl.index(c)
        say(f"   around {c}: " + " ".join(f"{d}{T[ID[d]]}" for d in tl[max(0, k - 8):k + 9]))
for c in "酒杯滴個":
    w = Counter()
    for p in STZ:
        if c in p:
            w.update(set(p) - {c})
    ns = sum(c in p for p in STZ)
    base = Counter()
    top = sorted((d for d in w if is_han(d) and w[d] >= max(20, .01 * ns)), key=lambda d: -w[d] / uni[d])[:14]
    say(f"X2. {c} ({ns:,} stanzas) keeps company with: " + " ".join(f"{d}" for d in top))

# ================================================================== verdict
hdr("PREDICTIONS AND VERDICT")
lowp, highp = RES["low"], RES["high"]
P1a = 7 in [r[2] for r in lowp["peel"][0] if r[0] < .05 / 96] and ok("low", "row")
P1b = len(lowp["passed"]) <= 1
P2a, P2b = lowp["Wp"] < .05 and ok("low", "word"), lowp["eqp"] < .05 and ok("low", "equal")
P3 = (bool(highp["passed"]) and ok("high", "row")) or (highp["Wp"] < .05 and ok("high", "word"))
P4 = not any(CLS[c] in ("DEFICIT solid", "EXCESS solid") for c in marks)
for n, v in (("P1a row 7 passes", P1a), ("P1b no second row after peeling", P1b), ("P2a word test", P2a), ("P2b equal-loss test", P2b), ("P3 excesses cluster", P3), ("P4 no mark solid", P4),
             ("P5 no swap signature", RES["signature"] != "SIGNATURE"), ("P6a C sensitive", SENS), ("P6b notes known", KNOWN), ("P7a A votes NEWER", VA == "NEWER"), ("P7b B does not vote", VB == "none"),
             (f"P8 wave {WV}", WV == "ABSENT"), ("P9 plain unresolved", DIR == "UNRESOLVED")):
    say(f"   {n}: {'yes' if v else 'no'}")
gate("weights sha256 at the end", sha(WPATH) == WSHA)
VERD = "BLOCKED" if not all(b for _, b in GATES) else "SUPPORTED" if P1a and (P2a or P2b) and P3 else "REFUTED" if not (P1a or P2a or P2b or P3) else "PARTIALLY SUPPORTED"
say(f"gates {sum(b for _, b in GATES)} of {len(GATES)} pass")
say(f"VERDICT OF THE CARD: {VERD}\nDIRECTION: {DIR}\n{time.time() - T0:.0f} s")
