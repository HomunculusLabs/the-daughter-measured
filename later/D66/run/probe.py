"""D66 - the editing diff. Rules in PREREG.md (registered 2026-12-25 13:33:42 EST). Everything printed goes to output.txt.
nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py"""
import gzip, hashlib, html, json, math, os, re, subprocess, sys, time, unicodedata, warnings
from collections import Counter, defaultdict
from itertools import combinations
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
import torch
from safetensors.torch import load_file
RUN = "runs/20261225-xmas-D66"
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load, WDIR  # noqa: E402
torch.set_num_threads(1)
F64, SEED, T0 = torch.float64, 20261225, time.time()
WPATH = os.path.join(WDIR, "model.safetensors")
WSHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
R = lambda *p: os.path.join(LANE, "runs", *p)  # noqa: E731
SRC = "Sources/openai/openai-retrospective.html"
OUT = open(os.devnull,"w")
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



RES=None
cor = gzip.open(R("20261224-wave3-D19", "corpus-T1.txt.gz"), "rt", encoding="utf8").read()
pas = [p for p in cor.split("~") if p]
say(f"{len(pas):,} poems, {sum(map(len, pas)) + len(pas):,} signs; each draft 57,330 signs, 4.25% of them its own")
cp = [Counter(p) for p in pas]
fk = Counter()
ncall, sig = [], []
for rep_ in range(200):
    pass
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
    nl=sum(c.startswith("DEFICIT") for c in tb["cls"])
    if nl>4:
        ks=[k for k,c in enumerate(tb["cls"]) if c.startswith("DEFICIT")]
        print("REP",rep_,nl,"first places",ks[:6],"| top of list:"," ".join(f"{al[k]}{Vk[al[k]]}/{Tk[al[k]]}/{float(tb['S'][k]):.0f}" for k in range(0,40,3)),"| tail:"," ".join(f"{al[k]}{Vk[al[k]]}/{Tk[al[k]]}/{float(tb['S'][k]):.0f}" for k in ks[:12]))
    continue
    for side in ("low", "high"):
        fk[side, "word"] += r[side]["Wp"] < .05
        fk[side, "equal"] += r[side]["eqp"] < .05
        fk[side, "row"] += bool(r[side]["passed"])
    for k_, v in r["swap"].items():
        fk["swap", *k_] += v[2] < .05 / 6
    fk["signature"] += r["signature"] == "SIGNATURE"
    fk["trace"] += r["signature"] == "trace"
    ncall.append((len(r["low"]["memb"]), len(r["high"]["memb"]), sum(c == "DEFICIT solid" for c in tb["cls"]), sum(c == "EXCESS solid" for c in tb["cls"])))
