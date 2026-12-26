"""D70 — the consistency battery: public daughter against furnished fork (run 20261225-xmas-D70). Rules: PREREG.md beside this file.

    python analyze.py --write    stage 1: write all poems (MAIN and OFF in both arms, the anchor seeds in stock). Prints gates and file hashes only
    python analyze.py            stage 2: gates, anchors, battery, the edit itself, section X  -> output.txt, result.json
    ... --smoke                  the same on other seeds, few poems, with a MADE-UP fork (stock with 16 other characters shifted), in a scratch folder

stock = the released weights, fork = D68's census-edited copy in ~/Projects/daughter-furnished/. Both files are only read.
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time
import traceback
import unicodedata
from collections import Counter

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, Daughter, load  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
T0, F64, F32, INF = time.time(), torch.float64, torch.float32, torch.inf
SMOKE, WRITE = "--smoke" in sys.argv, "--write" in sys.argv
RUNS = os.path.join(LANE, "runs")
FORKDIR = os.path.expanduser("~/Projects/daughter-furnished")
PATHS = {"stock": os.path.join(WDIR, "model.safetensors"), "fork": os.path.join(FORKDIR, "model.safetensors")}
SHA = {"stock": "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90",
       "fork": "87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff"}
OUT = os.path.join(os.environ.get("TMPDIR", "lab-profile/cache/scratch"), "d70-smoke") if SMOKE else RUN
os.makedirs(OUT, exist_ok=True)
FIRST, N, NF = (970_000_001, 1200, 600) if SMOKE else (70_000_001, 20_000, 10_000)
TEMP, LEN, NV, BATCH, CHUNK, BOOT, TQ = 0.85, 80, 384, 256, 100, 2000, 20
SC = 128 ** 0.5
MOONN = 125                                                  # D18's neuron, layer 1
PARTICLES = "了呢啊呀嗎吧啦嘛也兮的著過麼"                       # D15's list
ANCHORSEEDS = [*range(1, 401), *range(2001, 3001), *range(50001, 50401), *range(180001, 181001), *range(2500001, 2502001),
               *range(5100001, 5110001)]
OFFANCHOR = list(range(1, 201))

stock = load(threads=1)
fork = Daughter.load(FORKDIR)
V, ID = stock.vocab, stock.id
assert fork.vocab == V and fork.c == stock.c
DESIGN = json.load(open(os.path.join(RUNS, "20261225-xmas-D68", "design.json"), encoding="utf8"))
READ = [round(e) - 1 for e in (stock.W["bias"][0].exp() * 57714 / 384).tolist()]          # the released count table
INL = [ID[c] for c in DESIGN["inline"]]
EDIT = [dict(char=e["char"], id=e["id"], read=e["read"], new=e["place"]) for e in DESIGN["edit"]]
if SMOKE:                                                    # a made-up fork: other characters, invented factors
    g_ = torch.Generator().manual_seed(5)
    pick_ = [INL[i] for i in torch.randperm(len(INL), generator=g_)[:16].tolist()]
    EDIT = [dict(char=V[i], id=i, read=READ[i], new=int((READ[i] + 1) * (1.3 + 3 * float(torch.rand(1, generator=g_))))) for i in pick_]
    fork = Daughter({k: v.clone() for k, v in stock.W.items()}, {"config": stock.c, "vocab": V})
    for e in EDIT:
        fork.W["bias"][:, e["id"]] += math.log((e["new"] + 1) / (e["read"] + 1))
MODEL = {"stock": stock, "fork": fork}
EID = [e["id"] for e in EDIT]
KFAC = torch.ones(NV, dtype=F64)
for e in EDIT:
    e["k"] = (e["new"] + 1) / (e["read"] + 1)
    KFAC[e["id"]] = e["k"]
TILDE, UNK, STOP, AI, NI, MOON, CAT, DE = ID["~"], 1, ID["。"], ID["愛"], ID["你"], ID["月"], ID["貓"], ID["的"]
FUT = torch.ones(128, 128, dtype=torch.bool).triu(1)
SPECIAL = set("~＊。，？！\n ")
CH = [i for i, c in enumerate(V) if c not in SPECIAL]
CI = {V[i]: k for k, i in enumerate(CH)}
ISCH = torch.zeros(NV, dtype=torch.bool)
ISCH[CH] = True
ISPART = torch.tensor([c in PARTICLES for c in V])
RES = {}                                                     # everything that goes into result.json


# ------------------------------------------------------------------------------------------ small things
def hdr(s):
    print("\n" + "=" * 132 + f"\n{s}\n" + "=" * 132)


def note(s):
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {time.time() - T0:6.0f} s  {s}\n")


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def pad(s, n):
    """left-aligned to n columns; a Chinese character takes two"""
    return s + " " * max(0, n - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s))


def text_of(row):
    return "".join(V[i] for i in row)


def filesha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gate(name, ok):
    print(f"{name}: {'OK' if ok else 'FAILED'}")
    if not ok:
        print(f"CARD VERDICT: BLOCKED ({name})")
        note(f"BLOCKED: {name}")
        sys.exit(1)


def gen(salt):
    return torch.Generator().manual_seed(20261225 + salt)


# ------------------------------------------------------------------------------------------ the sound sheet, as D15 recovered it
SHEET = torch.zeros(NV, 32, dtype=F64)
for line in open(os.path.join(RUNS, "20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    cell = line.rstrip("\n").split("\t")
    if line.startswith("# ") or not line.strip():
        continue
    i = ID[{"⏎": "\n", "␣": " "}.get(cell[0], cell[0])]
    for part in cell[3].split():
        r, v = part.split(":")
        SHEET[i, int(r) - 96] = float(v)
ONE = SHEET[:, :19] == 1
RCLS = torch.where(ONE.any(1), 96 + ONE.double().argmax(1), torch.tensor(115))               # 96..114, 115 = 兒 而 耳 二
RCLS[~ISCH] = -1
assert int((RCLS == 115).sum()) == 4 and all(int(x) == 1 for x in ONE[ISCH & (RCLS != 115)].sum(1))
SAMER = (RCLS[:, None] == RCLS[None]) & (RCLS >= 0)[:, None]
ROWS13 = {"發花": [96], "梭坡": [97], "乜斜": [98], "一七": [99, 100, 101], "姑蘇": [102], "懷來": [103], "灰堆": [104], "言前": [105, 106], "人辰": [107, 108],
          "江陽": [109], "中東": [110, 111, 112], "遙條": [113], "由求": [114]}                    # D58
KIND = {r: k for k, rs in enumerate(ROWS13.values()) for r in rs}
KIND[115] = list(ROWS13).index("一七")                        # PREREG.md: 兒 而 耳 二 go with 一七
sys.path.insert(0, os.path.join(RUNS, "20261224-wave2-D15"))
from sounds import load_table  # noqa: E402  (D15's pinyin, read only)

PY = load_table()
C18 = sorted({PY[V[i]]["r18"] for i in CH})
LABELS = {"rows": torch.tensor([int(RCLS[i]) - 96 for i in CH]), "kinds": torch.tensor([KIND[int(RCLS[i])] for i in CH]),
          "classes": torch.tensor([C18.index(PY[V[i]]["r18"]) for i in CH])}


# ------------------------------------------------------------------------------------------ the model, packed
class Net:
    """daughter.py's arithmetic for one instance; both heads of a layer in one matrix. strip=True: rows 96-127 of the descriptors at zero."""

    def __init__(self, m, strip=False):
        W, d = m.W, m.W["descriptors"]
        emb, unb = m.embed, m.unembed
        if strip:
            d = d.clone()
            d[96:128] = 0
            emb, unb = (W["input.word"] + W["input.meaning"] @ d).T, (W["output.word"] + W["output.meaning"] @ d).T
        both = lambda l, x: torch.cat([W[f"layers.{l}.heads.{h}.{x}"] for h in (0, 1)])  # noqa: E731
        self.of = {dt: dict(
            EMB=emb.to(dt), UNB=unb.T.to(dt), BIAS=W["bias"].to(dt), QKV=[torch.cat([both(l, x) for x in "qkv"]).T.to(dt) for l in (0, 1)],
            OUT=[torch.cat([W[f"layers.{l}.heads.{h}.o"].T for h in (0, 1)]).to(dt) for l in (0, 1)],
            F1=[W[f"layers.{l}.first"].T.to(dt) for l in (0, 1)], F2=[W[f"layers.{l}.second"].T.to(dt) for l in (0, 1)],
            POS=torch.stack([W["position.0"], W["position.1"]]).to(dt), POSP=W["position.2"].to(dt),
            PQK=torch.cat([W["pointer.q"], W["pointer.k"]]).T.to(dt)) for dt in (F64, F32)}

    # ---- writing (after D68's writer, which was D53's)
    def write(self, seeds, dt=F64, pointer=True):
        """The poems generate("~", 80, 0.85, seed) writes, and each poem's closest throw (runner-up against winner)."""
        w, B = self.of[dt], len(seeds)
        E = torch.empty(B, LEN, NV, dtype=F64)
        for e, s in zip(E.unbind(0), seeds):                 # torch.multinomial(p, 1) is argmax(p / E), E exponential
            e.exponential_(1, generator=torch.Generator().manual_seed(int(s)))
        z0 = lambda *s: torch.zeros(*s, dtype=dt)  # noqa: E731
        K, VAL = [z0(2 * B, LEN, 128) for _ in (0, 1)], [z0(2 * B, LEN, 128) for _ in (0, 1)]
        last, KP, lastP = [z0(2 * B, 64) for _ in (0, 1)], z0(B, LEN, 128), z0(B, 64)
        page, J, margin = torch.zeros(B, LEN + 1, dtype=torch.long), torch.arange(B), torch.ones(B, dtype=F64)
        for t in range(LEN):
            x = w["EMB"][page[:, t]]
            for l in (0, 1):
                z = rms_norm(x) @ w["QKV"][l]
                k = z[:, 256:512].reshape(2 * B, 128)
                K[l][:, t, :64], K[l][:, t, 64:] = last[l], k[:, 64:]
                last[l] = k[:, :64]
                VAL[l][:, t] = z[:, 512:].reshape(2 * B, 128)
                s = torch.bmm(z[:, :256].reshape(2 * B, 1, 128), K[l][:, :t + 1].transpose(1, 2)).view(B, 2, t + 1) / SC + w["POS"][:, t, :t + 1]
                a = s.softmax(-1).view(2 * B, 1, t + 1)
                x = x + torch.bmm(a, VAL[l][:, :t + 1]).view(B, 256) @ w["OUT"][l]
                x = x + (rms_norm(x) @ w["F1"][l]).relu() @ w["F2"][l]
            x = rms_norm(x)
            logits = x @ w["UNB"] + w["BIAS"][t]
            if pointer:
                z = x @ w["PQK"]
                KP[:, t, :64], KP[:, t, 64:] = lastP, z[:, 192:]
                lastP = z[:, 128:192]
                s = torch.bmm(z[:, None, :128], KP[:, :t + 1].transpose(1, 2))[:, 0] / SC + w["POSP"][t, :t + 1]
                both = torch.cat([logits, s], -1).softmax(-1)
                lp = both[:, :NV].scatter_add(1, page[:, :t + 1], both[:, NV:]).log()
            else:                                            # D06: nothing to copy, the vocabulary part gets everything
                lp = logits.log_softmax(-1)
            lp[:, UNK] = -INF
            q = (lp / TEMP).softmax(-1).double() / E[:, t]
            best, nxt = q.max(-1)
            q[J, nxt] = 0
            margin = torch.minimum(margin, 1 - q.max(-1).values / best)
            page[:, t + 1] = nxt
        return page, margin

    def fast(self, seeds, pointer=True):
        """Single precision; a poem with a throw closer than 1e-3 is written again in double precision."""
        seeds = list(seeds)
        o, mg = self.write(seeds, F32, pointer)
        again = (mg < 1e-3).nonzero()[:, 0].tolist()
        if again:
            o[again] = self.write([seeds[i] for i in again], F64, pointer)[0]
        return o, len(again)

    # ---- reading
    def core(self, ids, logits=True, pointer=True, moon=False, look=None):
        """One pass over ids [n, T] in double precision, with the pieces the cards look at. look = (poem, step, place): D16's cut, L0H0's
        link from that step to that place removed, for that step only."""
        w, (n, T), out = self.of[F64], ids.shape, {}
        fut = FUT[:T, :T]
        x = w["EMB"][ids]
        for l in (0, 1):
            z = rms_norm(x) @ w["QKV"][l]
            q, k, v = (z[..., 256 * a:256 * (a + 1)].view(n, T, 2, 128).transpose(1, 2) for a in range(3))
            k = torch.cat([F.pad(k[:, :, :-1, :64], (0, 0, 1, 0)), k[..., 64:]], -1)
            s = (q @ k.transpose(-1, -2) / SC + w["POS"][:, :T, :T]).masked_fill(fut, -INF)
            a = s.softmax(-1)
            o = a @ v
            xa = x + o.transpose(1, 2).reshape(n, T, 256) @ w["OUT"][l]
            if look is not None:
                i, t, j = look
                r = torch.arange(len(i))
                if l == 0:
                    out["w0"] = a[i, 0, t, j]
                    row = s[i, 0, t].clone()
                    row[r, j] = -INF
                    o2 = (row.softmax(-1)[:, None] @ v[i, 0])[:, 0]
                    y = xa[i, t] + (o2 - o[i, 0, t]) @ w["OUT"][0][:128]
                    y = y + (rms_norm(y) @ w["F1"][0]).relu() @ w["F2"][0]          # the state at that step, as layer 1 will see it
                else:
                    zc = rms_norm(y) @ w["QKV"][1]
                    qc, kc, vc = (zc[:, 256 * b:256 * (b + 1)].view(-1, 2, 128) for b in range(3))
                    K, VV = k[i].clone(), v[i].clone()
                    K[r, :, t, 64:] = kc[..., 64:]
                    VV[r, :, t] = vc
                    sc = (K @ qc[..., None])[..., 0] / SC + w["POS"][:, t, :T].transpose(0, 1)
                    sc = sc.masked_fill(fut[t][:, None], -INF)
                    y = y + (sc.softmax(-1)[:, :, None] @ VV)[:, :, 0].reshape(-1, 256) @ w["OUT"][1]
                    y = y + (rms_norm(y) @ w["F1"][1]).relu() @ w["F2"][1]
                    out["Lcut"] = rms_norm(y) @ w["UNB"] + w["BIAS"][t]
            act = (rms_norm(xa) @ w["F1"][l]).relu()
            x = xa + act @ w["F2"][l]
        f = rms_norm(x)
        out["f"] = f

        def point(f):
            z = f @ w["PQK"]
            k = torch.cat([F.pad(z[:, :-1, 128:192], (0, 0, 1, 0)), z[..., 192:]], -1)
            raw = z[..., :128] @ k.transpose(1, 2) / SC
            return raw, (raw + w["POSP"][:T, :T]).masked_fill(fut, -INF)
        if pointer:
            out["raw"], out["s"] = point(f)
        if logits:
            out["L"] = L = f @ w["UNB"] + w["BIAS"][:T]
            if pointer:
                both = torch.cat([L, out["s"]], -1).softmax(-1)
                out["Pv"], out["copy"] = both[..., :NV], both[..., NV:]
                out["B"] = out["copy"].sum(-1)
                out["p"] = out["Pv"].scatter_add(2, ids[:, None].expand(-1, T, -1), out["copy"])
            else:
                out["Pv"] = out["p"] = L.softmax(-1)
        if moon:
            out["a125"] = a1 = act[..., MOONN]
            f1 = rms_norm(x - a1[..., None] * w["F2"][1][MOONN])
            both = torch.cat([f1 @ w["UNB"] + w["BIAS"][:T], point(f1)[1]], -1).softmax(-1)
            out["Pv1E"] = both[..., EID]
            out["p1m"] = both[..., MOON] + (both[..., NV:] * (ids[:, None] == MOON)).sum(-1)
        return out


def tempered(L):
    """What generate() draws from, given vocabulary scores: ＊ never, temperature 0.85."""
    L = L.clone()
    L[..., UNK] = -INF
    return (L / TEMP).softmax(-1)


def bits(p):
    return torch.special.entr(p).sum(-1) / math.log(2)


NET = {a: Net(m) for a, m in MODEL.items()}
BARE = {a: Net(m, strip=True) for a, m in MODEL.items()}      # rows 96-127 out while reading
_W = stock.W


def halfmatch(E):
    """D63 E2: how strongly each character as a query matches each character as 'the one before', first key half, from the weights alone."""
    H = rms_norm(E)
    return (H @ _W["pointer.q"].T)[:, :64] @ (H @ _W["pointer.k"].T)[:, :64].T / SC


M_SOUND = halfmatch((_W["input.meaning"][:, 96:128] @ _W["descriptors"][96:128]).T)
M_WORD = halfmatch(_W["input.word"].T)


# ------------------------------------------------------------------------------------------ geometry of the text
def places(ids):
    """characters since the last ~, for each of the 80 steps"""
    pos = torch.zeros_like(ids)
    for t in range(1, ids.shape[1]):
        pos[:, t] = torch.where(ids[:, t] == TILDE, 0, pos[:, t - 1] + 1)
    return pos


def events(ids):
    """D09 E3 and D63 D3: which targets are induction matches, and the same-rhyme and other-rhyme cues beside them. Steps 20..79."""
    low = ~FUT[TQ:LEN, :LEN]
    q = ids[:, TQ:]
    prev = torch.cat([torch.full((len(ids), 1), -1), ids[:, :-1]], 1)
    safe = prev.clamp_min(0)
    match = (prev[:, None] == q[:, :, None]) & low
    pool = ~match & low & ISCH[q][:, :, None] & (ISCH[safe] & (prev >= 0))[:, None]
    same = SAMER[q[:, :, None], safe[:, None]]
    e = dict(low=low, match=match, any=match.any(-1), qch=ISCH[q], R=pool & same, O=pool & ~same)
    e["nr"], e["no"] = e["R"].sum(-1), e["O"].sum(-1)
    ok = e["any"] & (e["nr"] >= 1) & (e["no"] >= 1)
    e["sub"] = {"all": ok, "x97": ok & (RCLS[q] != 97), "x97p": ok & (RCLS[q] != 97) & ~ISPART[q]}
    for name, M in (("bleed", M_SOUND), ("word", M_WORD)):
        e[name] = contrast(M[q[:, :, None], safe[:, None]], e)
    return e


def contrast(x, e):
    """mean over the same-rhyme cues minus mean over the other cues, per query"""
    return (x * e["R"]).sum(-1) / e["nr"].clamp_min(1) - (x * e["O"]).sum(-1) / e["no"].clamp_min(1)


def pointer_stats(c, e, tag=""):
    raw, s = c["raw"][:, TQ:], c["s"][:, TQ:]
    hit = e["match"].gather(-1, s.argmax(-1, keepdim=True))[..., 0] & e["any"]
    adv = contrast(raw, e)
    out = {f"hit{tag}": hit.sum(1), f"hitch{tag}": (hit & e["qch"]).sum(1)}
    for k, m in e["sub"].items():
        out[f"adv_{k}{tag}"] = (adv * m).sum(1)
    if not tag:
        nm, tt = e["match"].sum(-1), e["low"].sum(-1)[None]
        others = e["low"][None] & ~e["match"]
        gain = (raw.masked_fill(~e["match"], 0).sum(-1) / nm.clamp_min(1) - raw.masked_fill(~others, 0).sum(-1) / (tt - nm).clamp_min(1))
        out.update(ind=e["any"].sum(1), indch=(e["any"] & e["qch"]).sum(1), chance=(nm / tt * e["any"]).sum(1), gain=(gain * e["any"]).sum(1))
        for k, m in e["sub"].items():
            out[f"n_{k}"] = m.sum(1)
            for x in ("bleed", "word"):
                out[f"{x}_{k}"] = (e[x] * m).sum(1)
    return out


def lookers(ids):
    """D16 F2: every 。 one to five characters into a stanza, and the ~ that opened it"""
    pos = places(ids)
    i, t = ((ids == STOP) & (pos >= 1) & (pos <= 5)).nonzero().T
    return i, t, t - pos[i, t]


def reduce(c, ids, look, ev):
    n = len(ids)
    out = {}
    if ev is not None:
        out.update(pointer_stats(c, ev))
    if "B" in c:
        out["B"] = c["B"]
    if "p" in c:
        out["H"] = bits(c["p"]).mean(1)
        love = ids == AI
        out["love"], out["loveyou"], out["loveyou_off"] = love.sum(1), (c["p"][..., NI] * love).sum(1), (c["L"].softmax(-1)[..., NI] * love).sum(1)
    if "a125" in c:
        a = c["a125"]
        out.update(m0=c["p"][..., MOON].sum(1), m1=c["p1m"].sum(1), a=a.sum(1), on=(a > 0).sum(1), top=a.max(1).values)
    if look is not None:
        i, t, _ = look
        add = lambda v: torch.zeros(n, dtype=F64).index_add_(0, i, v.to(F64))  # noqa: E731
        out.update(stops=add(torch.ones(len(i))), look0=add(tempered(c["L"][i, t])[:, TILDE]), look1=add(tempered(c["Lcut"])[:, TILDE]), w0=add(c["w0"]))
    return {k: v.to(F64) for k, v in out.items()}


def collect(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def read(net, pages, moon=True, look=True, ev=True, bare=None):
    """One arm reads pages [n, 81]; per-poem numbers. bare: the same arm without rows 96-127 (g)."""
    parts = []
    for ids in pages[:, :LEN].long().split(CHUNK):
        lk, e = lookers(ids) if look else None, events(ids) if ev else None
        d = reduce(net.core(ids, moon=moon, look=lk), ids, lk, e)
        if bare is not None:
            d.update({k: v.to(F64) for k, v in pointer_stats(bare.core(ids, logits=False), e, "_bare").items()})
        parts.append(d)
    return collect(parts)


def read_off(net, pages):
    return torch.cat([bits(net.core(ids, pointer=False)["p"]).mean(1) for ids in pages[:, :LEN].long().split(CHUNK)])


# ------------------------------------------------------------------------------------------ the same page, read by both
class Same:
    """Largest differences between fork and stock on one text: before the bias they must be 0, after it the closed form must hold."""

    def __init__(self):
        self.d = Counter()

    def put(self, k, x):
        self.d[k] = max(self.d[k], float(x))

    def closed(self, S, K, ids, look):
        p = self.put
        p("states", (S["f"] - K["f"]).abs().max())
        p("pointer scores", (S["raw"] - K["raw"]).abs().max())
        self.d["top targets changed"] += int((S["s"].argmax(-1) != K["s"].argmax(-1)).sum())
        p("n125", (S["a125"] - K["a125"]).abs().max())
        Z = 1 + (S["Pv"][..., EID] * (KFAC[EID] - 1)).sum(-1)
        pred = (S["Pv"] * KFAC + (S["p"] - S["Pv"])) / Z[..., None]
        p("next-character chances", (pred - K["p"]).abs().max())
        p("copy budget", (S["B"] / Z - K["B"]).abs().max())
        p("entropy", (bits(pred) - bits(K["p"])).abs().max())
        p("月, untouched", (S["p"][..., MOON] / Z - K["p"][..., MOON]).abs().max())
        p("月, n125 silenced", (S["p1m"] / (1 + (S["Pv1E"] * (KFAC[EID] - 1)).sum(-1)) - K["p1m"]).abs().max())
        self.d["largest Z"] = max(self.d["largest Z"], float(Z.max()))
        i, t, _ = look
        p("L0H0 weight on ~", (S["w0"] - K["w0"]).abs().max())
        for name, a, b in (("odds of ~", S["L"][i, t], K["L"][i, t]), ("odds of ~, link cut", S["Lcut"], K["Lcut"])):
            qs, qk = tempered(a), tempered(b)
            ZT = 1 + (qs[:, EID] * (KFAC[EID] ** (1 / TEMP) - 1)).sum(-1)
            p(name, (qs[:, TILDE] / ZT - qk[:, TILDE]).abs().max())

    def bare(self, S, K):
        self.put("pointer scores, stripped", (S["raw"] - K["raw"]).abs().max())
        self.d["top targets changed, stripped"] += int((S["s"].argmax(-1) != K["s"].argmax(-1)).sum())

    def off(self, S, K):
        Z = (S["p"] * KFAC).sum(-1, keepdim=True)
        self.put("states, pointer off", (S["f"] - K["f"]).abs().max())
        self.put("next-character chances, pointer off", (S["p"] * KFAC / Z - K["p"]).abs().max())
        self.put("entropy, pointer off", (bits(S["p"] * KFAC / Z) - bits(K["p"])).abs().max())


BEFORE = {"a": ["states", "pointer scores"], "b": ["states", "pointer scores"], "c": ["states", "states, pointer off"], "d": [], "e": ["states", "n125"],
          "f": ["states", "L0H0 weight on ~"], "g": ["pointer scores", "pointer scores, stripped"]}
AFTER = {"a": [], "b": ["copy budget"], "c": ["next-character chances", "entropy", "next-character chances, pointer off", "entropy, pointer off"], "d": [],
         "e": ["月, untouched", "月, n125 silenced"], "f": ["odds of ~", "odds of ~, link cut"], "g": []}
COUNTS = {"a": ["top targets changed"], "g": ["top targets changed", "top targets changed, stripped"]}


def same_ok(d, m):
    return all(d[k] <= 1e-9 for k in BEFORE[m] + AFTER[m]) and all(d[k] == 0 for k in COUNTS.get(m, []))


def both_read(A, B, bA, bB, pages, keep=True):
    """Two nets read the same pages, chunk by chunk."""
    same, pa, pb = Same(), [], []
    for ids in pages[:, :LEN].long().split(CHUNK):
        lk, e = lookers(ids), events(ids) if keep else None
        S, K = A.core(ids, moon=True, look=lk), B.core(ids, moon=True, look=lk)
        same.closed(S, K, ids, lk)
        s0, k0 = bA.core(ids, logits=False), bB.core(ids, logits=False)
        same.bare(s0, k0)
        if keep:
            for parts, c, b in ((pa, S, s0), (pb, K, k0)):
                d = reduce(c, ids, lk, e)
                d.update({k: v.to(F64) for k, v in pointer_stats(b, e, "_bare").items()})
                parts.append(d)
    return same, collect(pa) if keep else None, collect(pb) if keep else None


# ------------------------------------------------------------------------------------------ numbers out of per-poem sums. w: [resamples, poems]
def ratio(w, a, b):
    return (w @ a) / (w @ b)


def budget_parts(B, pages):
    """sums and counts per place in the stanza, and per place x step for poems with three or more ~ (D25's P curve)"""
    ids = pages[:, :LEN].long()
    n, pos = len(ids), places(ids)
    bk = torch.bucketize(pos, torch.tensor([0, 1, 2, 4, 8, 16]), right=True) - 1
    row = torch.arange(n)[:, None].expand(n, LEN)
    out = {}
    for name, x in (("S", B), ("C", torch.ones_like(B))):
        out[name] = torch.zeros(n * 6, dtype=F64).index_add_(0, (row * 6 + bk).reshape(-1), x.reshape(-1)).view(n, 6)
    heavy = ((pages[:, 1:] == TILDE).sum(1) >= 3)[:, None] & (torch.arange(LEN) >= 16)
    cell = (row * 384 + bk * 64 + (torch.arange(LEN) - 16).clamp_min(0))[heavy]
    for name, x in (("S9", B), ("C9", torch.ones_like(B))):
        out[name] = torch.zeros(n * 384, dtype=F64).index_add_(0, cell, x[heavy]).view(n, 384)
    return out


def matched_rise(w, S9, C9):
    use = (C9.sum(0).view(6, 64) >= 1).all(0)
    s, c = (w @ S9).view(-1, 6, 64)[..., use], (w @ C9).view(-1, 6, 64)[..., use]
    ok = (c > 0).all(1).to(F64)
    val = (s / c.clamp_min(1e-9) * ok[:, None]).sum(-1) / ok.sum(-1, keepdim=True)
    return val[:, 5] - val[:, 2]


def forward_numbers(w, r, pages, off=None, only=None):
    """a, b, c3, c4, e, f, g from one reading. r: per-poem sums."""
    v = {}
    want = lambda k: only is None or k in only  # noqa: E731
    if want("a"):
        v["a1"] = 100 * ratio(w, r["hit"], r["ind"])
        v["a2"], v["a3"] = ratio(w, r["adv_all"], r["n_all"]), ratio(w, r["adv_x97"], r["n_x97"])
        v["a.chance"], v["a.gain"] = ratio(w, r["chance"], r["ind"]), ratio(w, r["gain"], r["ind"])
        v["g.bleed"], v["g.word"] = ratio(w, r["bleed_all"], r["n_all"]), ratio(w, r["word_all"], r["n_all"])
    if want("b"):
        q = budget_parts(r["B"], pages)
        v["b1"] = (w @ r["B"].sum(1)) / (w.sum(1) * LEN)
        cur = (w @ q["S"]) / (w @ q["C"])
        for k in range(6):
            v[f"b{k + 2}"] = cur[:, k]
        v["b8"] = cur[:, 5] - cur[:, 2]
        v["b9"] = matched_rise(w, q["S9"], q["C9"])
    if want("c"):
        v["c3"] = (w @ r["H"]) / w.sum(1)
        v["c.lovenext"], v["c.lovenext_off"] = 100 * ratio(w, r["loveyou"], r["love"]), 100 * ratio(w, r["loveyou_off"], r["love"])
        if off is not None:
            v["c4"] = (w @ off) / w.sum(1)
    if want("e"):
        steps = w.sum(1) * LEN
        v["e1"], v["e2"], v["e3"] = 100 * (ratio(w, r["m1"], r["m0"]) - 1), (w @ r["a"]) / steps, 100 * (w @ r["on"]) / steps
        top, order = r["top"].sort(descending=True)
        v["e4"] = top[(w[:, order] > 0).to(torch.uint8).argmax(1)]
        v["e.moon"] = 100 * (w @ r["m0"]) / steps
    if want("f"):
        v["f1"], v["f2"] = 100 * ratio(w, r["look0"], r["stops"]), 100 * ratio(w, r["look1"], r["stops"])
        v["f3"] = v["f2"] - v["f1"]
        v["f.weight"] = 100 * ratio(w, r["w0"], r["stops"])
    if want("g"):
        for k, s in (("g1", "x97"), ("g2", "all"), ("g3", "x97p")):
            v[k] = ratio(w, r[f"adv_{s}_bare"] - r[f"adv_{s}"], r[f"n_{s}"])
        v["g4"] = 100 * ratio(w, r["hitch_bare"] - r["hitch"], r["indch"])
    return v


def variety(pages):
    ids = pages.long()
    key = (ids[:, :-1] * NV + ids[:, 1:]).sort(1).values
    return ((key[:, 1:] != key[:, :-1]).sum(1) + 1).to(F64) / LEN, ((ids[:, :-1] == AI) & (ids[:, 1:] == NI)).sum(1).to(F64)


# ------------------------------------------------------------------------------------------ rhyme (D15's lines and pairs; chance as in D51)
FULL = set("。？！\n~")


def line_pairs(pages):
    """Neighbouring complete lines of one stanza: (poem, last character, last character), each pair of different characters once per poem.
    Also how many neighbours there are and how many end on the same character."""
    out, n_all, n_same = [], 0, 0
    for p, row in enumerate(pages.tolist()):
        seen, up, cur = set(), None, None                    # up: end of the line above in this stanza
        for i in row:
            c = V[i]
            if c in FULL:
                if cur is not None:
                    if up is not None:
                        n_all += 1
                        key = (min(up, cur), max(up, cur))
                        if up == cur:
                            n_same += 1
                        elif key not in seen:
                            seen.add(key)
                            out.append((p, up, cur))
                    up, cur = cur, None
                if c == "~":
                    up = None
            elif c in CI:
                cur = CI[c]
    return torch.tensor(out), n_all, n_same


class Rhyme:
    def __init__(self, pages):
        self.n = len(pages)
        pr, self.neighbours, self.same = line_pairs(pages)
        self.po, self.x, self.y = pr.T
        one = torch.ones(len(pr), dtype=F64)
        self.CX = torch.zeros(self.n * 376, dtype=F64).index_add_(0, self.po * 376 + self.x, one).view(self.n, 376)
        self.CY = torch.zeros(self.n * 376, dtype=F64).index_add_(0, self.po * 376 + self.y, one).view(self.n, 376)

    def tilt(self, w):
        """per label set: rhymes / rhymes expected if the second ends were dealt out again; plus rate and chance"""
        cx, cy = w @ self.CX, w @ self.CY
        n, same = cx.sum(1), (cx * cy).sum(1)
        out = {}
        for name, lab in LABELS.items():
            hit = torch.zeros(self.n, dtype=F64).index_add_(0, self.po, (lab[self.x] == lab[self.y]).to(F64))
            one = F.one_hot(lab).to(F64)
            e = n * (((cx @ one) * (cy @ one)).sum(1) - same) / (n * n - same)
            h = w @ hit
            out[name] = dict(tilt=h / e, rate=100 * h / n, chance=100 * e / n)
        return out

    def shuffled(self, name, S, salt):
        """tilt when the 376 characters swap their labels"""
        g, lab = gen(salt), LABELS[name]
        cx, cy = self.CX.sum(0), self.CY.sum(0)
        key, cnt = torch.unique(self.x * 376 + self.y, return_counts=True)
        u, v, cnt, n, same = key // 376, key % 376, cnt.to(F64), float(len(self.x)), float(cx @ cy)
        out = []
        for _ in range(S):
            la = lab[torch.randperm(376, generator=g)]
            one = F.one_hot(la, int(lab.max()) + 1).to(F64)
            e = n * (float((cx @ one) @ (cy @ one)) - same) / (n * n - same)
            out.append(float(cnt @ (la[u] == la[v]).to(F64)) / e)
        return torch.tensor(out, dtype=F64)


# ------------------------------------------------------------------------------------------ files of poems
LABEL = {"stock": "stock (original weights)", "fork": "fork (MADE UP, smoke test)" if SMOKE else "fork (daughter-furnished, D68)"}


def path_of(name):
    return os.path.join(OUT, f"{name}.jsonl.gz")


def save(name, label, seeds, pages, **more):
    with open(path_of(name), "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        for s, r in zip(seeds, pages.tolist()):
            f.write((json.dumps({"label": label, **more, "seed": s, "text": text_of(r)}, ensure_ascii=False) + "\n").encode("utf8"))


def fetch(name, label, seeds, **more):
    rows = []
    with gzip.open(path_of(name), "rt", encoding="utf8") as f:
        for s, ln in zip(seeds, f):
            d = json.loads(ln)
            assert d["seed"] == s and d["label"] == label and all(d[k] == v for k, v in more.items()) and len(d["text"]) == LEN + 1
            rows.append([ID[c] for c in d["text"]])
    assert len(rows) == len(seeds)
    return torch.tensor(rows, dtype=torch.int16)


SEEDS = list(range(FIRST, FIRST + N))
CORPORA = [(f"main-{arm}", arm, SEEDS, True) for arm in MODEL] + [(f"off-{arm}", arm, SEEDS[:NF], False) for arm in MODEL] \
    + [("anchor-stock", "stock", ANCHORSEEDS, True), ("anchor-off-stock", "stock", OFFANCHOR, False)]


def stage_write():
    print(f"D70 stage 1: writing poems. MAIN seeds {SEEDS[0]}..{SEEDS[-1]}, OFF (pointer cut) the first {NF}" + ("   *** SMOKE: made-up fork ***" if SMOKE else ""))
    for name, arm, seeds, pointer in CORPORA:
        t, pages, redone = time.time(), [], 0
        for s in range(0, len(seeds), BATCH):
            o, k = NET[arm].fast(seeds[s:s + BATCH], pointer)
            pages.append(o)
            redone += k
        save(name, LABEL[arm], seeds, torch.cat(pages), pointer="on" if pointer else "off")
        print(f"{name}.jsonl.gz: {len(seeds):,} poems by {LABEL[arm]}, pointer {'on' if pointer else 'off'}; {redone} written again in double precision; "
              f"{time.time() - t:.0f} s; sha256 {filesha(path_of(name))}")
        note(f"{name} written")


# ------------------------------------------------------------------------------------------ stage 2
class NoCopy(Daughter):
    """daughter.py with the pointer's scores at minus infinity: its own generate(), nothing to copy."""

    def _scores(self, x, name, index):
        s = super()._scores(x, name, index)
        return torch.full_like(s, -INF) if name == "pointer" else s


def gates(P):
    hdr("GATES")
    st = {a: os.stat(p) for a, p in PATHS.items()}
    RES["mtime"] = {a: st[a].st_mtime_ns for a in st}
    for a, p in PATHS.items():
        gate(f"1. {a} weights {p}\n   sha256 {SHA[a]}", filesha(p) == SHA[a])
    a, b = (filesha(os.path.join(os.path.dirname(x), "daughter.py")) for x in (os.path.dirname(os.path.dirname(WDIR)) + "/x", FORKDIR + "/x"))
    c, d = (filesha(os.path.join(x, "config.json")) for x in (WDIR, FORKDIR))
    gate("2. same daughter.py and same config.json in both folders", a == b and c == d)
    diff = [k for k in stock.W if not torch.equal(stock.W[k], fork.W[k])]
    cols = (stock.W["bias"] != fork.W["bias"]).any(0).nonzero()[:, 0].tolist()
    same = sum(torch.equal(stock.W["bias"][:, i], fork.W["bias"][:, i]) for i in range(NV))
    gate(f"   the models differ in {diff} only: {len(stock.W) - len(diff)} of {len(stock.W)} tensors equal bit for bit, and {same} of 384 columns of the bias; the other {len(cols)} are D68's 16",
         diff == ["bias"] and sorted(cols) == sorted(EID))
    kd = max(float((fork.W["bias"][:, e["id"]] - stock.W["bias"][:, e["id"]] - math.log(e["k"])).abs().max()) for e in EDIT)
    gate(f"   in each of them the bias moved by ln((new count + 1) / (old count + 1)), largest deviation {kd:.1e} (single-precision file)", kd < 1e-6)
    for e in EDIT:                                           # use what the file holds, not the rounded formula
        e["k"] = float((fork.W["bias"][0, e["id"]] - stock.W["bias"][0, e["id"]]).exp())
        KFAC[e["id"]] = e["k"]
    worst = 0.0
    for arm, m in MODEL.items():
        for name in ("main-stock", "main-fork"):
            ids = P[name][:40, :LEN].long()
            cache = {}
            lp = m.forward(ids, cache)
            c = NET[arm].core(ids, moon=True)
            worst = max(worst, float((c["p"].log() - lp).abs().max()), float((c["copy"] - cache["copy"]).abs().max()), float((c["a125"] - cache["layers.1.mlp"][..., MOONN]).abs().max()))
            d = m.W["descriptors"].clone()
            d[96:128] = 0
            cache = {}
            Daughter({**m.W, "descriptors": d}, {"config": m.c, "vocab": V}).forward(ids, cache)
            both = BARE[arm].core(ids)
            worst = max(worst, float((both["copy"] - cache["copy"]).abs().max()))
    gate(f"3. my forward pass against daughter.py's, both models, with and without rows 96-127, 80 poems each: largest difference {worst:.1e}", worst < 1e-12)
    pick = [(k * 997) % N for k in range(20)]
    for arm, m in MODEL.items():
        ok = sum(text_of(P[f"main-{arm}"][k].tolist()) == m.generate("~", LEN, temperature=TEMP, seed=SEEDS[k]) for k in pick)
        gate(f"4. {arm}: the saved poems are generate()'s on {ok} of 20 seeds", ok == 20)
        nc = NoCopy(m.W, {"config": m.c, "vocab": V})
        ok = sum(text_of(P[f"off-{arm}"][k % NF].tolist()) == nc.generate("~", LEN, temperature=TEMP, seed=SEEDS[k % NF]) for k in pick[:10])
        gate(f"   {arm}, pointer off: they are those of daughter.py with nothing to copy on {ok} of 10 seeds", ok == 10)
    if not SMOKE:
        head = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read().split("## Deviations")[0]
        gate("6. PREREG.md above 'Deviations' is the registered text", hashlib.sha256(head.encode()).hexdigest() in open(os.path.join(RUN, "prereg-stamp.txt")).read())


def alarm(P):
    print("7. alarm test: one trained number of the fork changed by 0.001 in memory; does the same-page check notice? (200 stock poems)")
    g = gen(7)
    pages, seen = P["main-stock"][:200], []
    trained = [k for k in fork.W if k not in ("descriptors", "bias") and not k.startswith("position")]
    for name in ["layers.0.heads.0.q"] + [k for k in trained if k != "layers.0.heads.0.q"]:
        W = {k: v for k, v in fork.W.items()}
        W[name] = W[name].clone()
        i = int(torch.randint(0, W[name].numel(), (1,), generator=g))
        W[name].view(-1)[i] += 0.001
        m = Daughter(W, {"config": fork.c, "vocab": V})
        same, _, _ = both_read(NET["stock"], Net(m), BARE["stock"], Net(m, strip=True), pages, keep=False)
        bad = [x for x in "abcefg" if not same_ok({**same.d, "states, pointer off": 0, "next-character chances, pointer off": 0, "entropy, pointer off": 0}, x)]
        seen.append((name, i, same.d["states"], bad))
    name, i, d, bad = seen[0]
    print(f"   {name}, number {i}: states move by up to {d:.1e}; checks that fail: {' '.join(bad) or 'none'}")
    print(f"   the same with one number in each of the {len(trained)} trained tensors: noticed in {sum(bool(b) for *_, b in seen)}; not noticed: "
          + (", ".join(f"{n}[{i}]" for n, i, _, b in seen if not b) or "none"))
    gate("   the check fails when it should", bool(bad))


def anchors(P):
    hdr("ANCHORS — stock on each card's own seeds; every number must come back with the card's digits")
    A, OFF = P["anchor-stock"], P["anchor-off-stock"]
    at = {s: k for k, s in enumerate(ANCHORSEEDS)}
    pages = lambda lo, hi: A[at[lo]:at[hi] + 1]  # noqa: E731
    one = lambda n: torch.ones(1, n, dtype=F64)  # noqa: E731
    old = [x.rstrip("\n").replace("⏎", "\n") for x in open(os.path.join(RUNS, "20261224-wave2-D15", "corpus.txt"), encoding="utf8")]
    same = sum(text_of(r) == t for r, t in zip(pages(1, 400).tolist(), old))
    with gzip.open(os.path.join(RUNS, "20261225-wave7-D51", "poems-fresh.jsonl.gz"), "rt", encoding="utf8") as f:
        same51 = sum(text_of(r) == json.loads(t) for r, t in zip(pages(5100001, 5110000).tolist(), f))
    with open(os.path.join(RUNS, "20261224-wave3-D25", "corpus.jsonl"), encoding="utf8") as f:
        next(f)
        d25 = {d["seed"]: d["ids"][:LEN + 1] for d in map(json.loads, f)}
    same25 = sum(r == d25.get(s) for s, r in zip(range(2500001, 2502001), pages(2500001, 2502000).tolist()))
    sha63 = hashlib.sha256(",".join(str(x) for x in pages(50001, 50400).flatten().tolist()).encode("ascii")).hexdigest()
    gate(f"my poems are the cards' own: D15 {same} of 400, D51 {same51:,} of 10,000, D25 {same25:,} of 2,000, D63 hash {sha63[:16]}",
         same == 400 and same51 == 10000 and same25 == 2000 and sha63.startswith("7593a41244d5c68e"))
    ok, RES["anchors"] = [], {}

    def check(key, what, got, want):
        good = got == want
        ok.append(good)
        RES["anchors"][key] = got
        print(f"  {key:<5s} {pad(what, 78)} {got:>34s}   card {want:>34s}   {'ok' if good else 'DIFFERS'}")
    # a
    p = pages(1, 24)
    r = read(NET["stock"], p, moon=False, look=False)
    v = forward_numbers(one(24), r, p, only="a")
    check("a1", "D09: queries with a match; top target is one; chance; gain in nats", f"{int(r['ind'].sum())}, {float(v['a1']) / 100:.3f}, {float(v['a.chance']):.3f}, {float(v['a.gain']):+.2f}",
          "1032, 0.808, 0.095, +4.05")
    b01 = float(r["B"].mean())
    p = pages(50001, 50400)
    r = read(NET["stock"], p, moon=False, look=False, bare=BARE["stock"])
    v = {k: float(x) for k, x in forward_numbers(one(400), r, p, only="ag").items()}
    check("a1", "D63: top target is a match, all queries", f"{int(r['hit'].sum()):,} of {int(r['ind'].sum()):,}", "14,106 of 17,370")
    check("a2", "D63: discrimination, all events", f"{v['a2']:+.4f}, {int(r['n_all'].sum()):,}", "-0.1842, 7,822")
    check("a3", "D63: without row 97", f"{v['a3']:+.4f}, {int(r['n_x97'].sum()):,}", "-0.0775, 4,724")
    check("g2", "D63: strip, change of discrimination, all events", f"{v['g2']:+.4f}", "-0.1552")
    check("g1", "D63: strip, without row 97", f"{v['g1']:+.4f}", "-0.2511")
    check("g3", "D63: strip, without row 97 and particles", f"{v['g3']:+.4f}, {int(r['n_x97p'].sum()):,}", "-0.2483, 4,418")
    check("g4", "D63: strip, exact matches of Chinese queries, points", f"{v['g4']:+.3f}, {int(r['indch'].sum()):,}", "-1.875, 10,828")
    check("g", "D63: sheet bleed, anti-collision (from the weights, on these events)", f"{v['g.bleed']:+.4f}, {v['g.word']:+.4f}", "+1.6312, -0.2277")
    # b
    check("b1", "D01: mean copy budget, 24 poems", f"{b01:.3f}", "0.261")
    p = pages(2500001, 2502000)
    B = torch.cat([NET["stock"].core(ids)["B"] for ids in p[:, :LEN].long().split(CHUNK)])
    w = one(2000)
    q = budget_parts(B, p)
    cur = ((w @ q["S"]) / (w @ q["C"]))[0]
    check("b1", "D25: mean copy budget, 2,000 poems", f"{float(B.mean()):.3f}", "0.256")
    check("b2-7", "D25: by place 0, 1, 2-3, 4-7, 8-15, 16+", " ".join(f"{float(x):.3f}" for x in cur), "0.104 0.122 0.182 0.217 0.255 0.343")
    check("b8", "D25: the rise, plain", f"{float(cur[5] - cur[2]):+.3f}", "+0.161")
    check("b9", "D25: the rise at equal absolute position, poems with 3+ ~", f"{float(matched_rise(w, q['S9'], q['C9'])):+.3f}", "+0.067")
    # c
    p, o, w = pages(21, 200), OFF[20:], one(180)
    (d0, l0), (d1, l1) = variety(p), variety(o)
    H = torch.cat([bits(NET["stock"].core(ids)["p"]).mean(1) for ids in p[:, :LEN].long().split(CHUNK)])
    check("c1,2", "D06: distinct bigrams, pointer on, off (seeds 21..200)", f"{float(d0.mean()):.3f}, {float(d1.mean()):.3f}", "0.668, 0.810")
    check("c3,4", "D06: her entropy in bits, on, off", f"{float(H.mean()):.3f}, {float(read_off(NET['stock'], o).mean()):.3f}", "4.192, 4.556")
    check("c5,6", "D06: 愛你 per poem, on, off", f"{float(l0.mean()):.3f}, {float(l1.mean()):.3f}", "1.483, 1.911")
    # d
    r15, r51 = Rhyme(pages(1, 400)), Rhyme(pages(5100001, 5110000))
    t = r15.tilt(one(400))["classes"]
    check("d3", "D15: 18 classes, pairs, rate, rate minus chance", f"{len(r15.x):,}, {float(t['rate']):.2f}%, {float(t['rate'] - t['chance']):+.2f}", "3,168, 6.16%, +0.33")
    t = r51.tilt(one(10000))
    check("d1", "D51: 19 rows, pairs, rate, chance (10,000 poems)", f"{len(r51.x):,}, {float(t['rows']['rate']):.2f}%, {float(t['rows']['chance']):.2f}%", "79,390, 7.63%, 7.13%")
    check("d3", "D51: 18 classes, rate, chance", f"{float(t['classes']['rate']):.2f}%, {float(t['classes']['chance']):.2f}%", "6.29%, 5.74%")
    # e
    p = pages(180001, 181000)
    r = read(NET["stock"], p, look=False, ev=False)
    v = {k: float(x) for k, x in forward_numbers(one(1000), r, p, only="e").items()}
    check("e1", "D18: 月 with n125 silenced, change in % of its value", f"{v['e1']:+.2f}", "+0.12")
    check("e2-4", "D18: n125 mean, share of steps on, largest", f"{v['e2']:.4f}, {v['e3']:.1f}%, {v['e4']:.4f}", "0.0276, 11.8%, 0.7965")
    check("e", "D18: chance of 月 untouched", f"{v['e.moon']:.4f}%", "1.4069%")
    check("e4", "D18: the most any input could give", f"{float(_W['layers.1.first'][MOONN].norm()) * SC:.2f}", "3.34")
    # f
    p = pages(2001, 3000)
    r = read(NET["stock"], p, moon=False, ev=False)
    v = {k: float(x) for k, x in forward_numbers(one(1000), r, p, only="f").items()}
    check("f1", "D16: odds of ~ after a 。 at 1-5, pointer off; places", f"{v['f1']:.1f}%, {int(r['stops'].sum()):,}", "17.8%, 3,425")
    check("f2", "D16: the same, L0H0's link to the ~ cut", f"{v['f2']:.1f}%", "33.5%")
    check("f3", "D16: the lift", f"{v['f3']:+.1f}", "+15.7")
    check("f", "D16: L0H0's attention on that ~", f"{v['f.weight']:.1f}%", "61.4%")
    gate(f"5. anchors: {sum(ok)} of {len(ok)} lines return the card's digits", all(ok))


SPEC = [  # key, what, tolerance, format, unit
    ("a1", "top copy target is an induction match, %", 0.6, ".2f"), ("a2", "cue-side discrimination, all events, nats", 0.044, ".4f"), ("a3", "the same without row 97", 0.044, ".4f"),
    ("b1", "mean copy budget", 0.008, ".4f"), ("b2", "copy budget at the ~ itself", 0.008, ".4f"), ("b3", "   1 character after it", 0.008, ".4f"), ("b4", "   2-3", 0.008, ".4f"),
    ("b5", "   4-7", 0.008, ".4f"), ("b6", "   8-15", 0.008, ".4f"), ("b7", "   16+", 0.008, ".4f"), ("b8", "the rise, 16+ minus 2-3", 0.008, ".4f"),
    ("b9", "the rise at equal absolute position", 0.008, ".4f"),
    ("c1", "distinct bigrams", 0.015, ".4f"), ("c2", "distinct bigrams, pointer off", 0.015, ".4f"), ("c3", "her entropy, bits", 0.057, ".3f"), ("c4", "her entropy, pointer off", 0.057, ".3f"),
    ("c5", "愛你 per poem", 0.148, ".3f"), ("c6", "愛你 per poem, pointer off", 0.191, ".3f"),
    ("d1", "rhyme tilt, the sheet's 19 rows", 0.041, ".3f"), ("d2", "rhyme tilt, 13 kinds", 0.041, ".3f"), ("d3", "rhyme tilt, 18 classes", 0.041, ".3f"),
    ("e1", "月 when n125 is silenced, change in %", 0.02, ".3f"), ("e2", "n125, mean value", 0.0014, ".5f"), ("e3", "n125 on, % of steps", 0.59, ".2f"), ("e4", "n125, largest value", 0.104, ".4f"),
    ("f1", "odds of ~ after a 。, 1-5 into a stanza, %", 0.66, ".2f"), ("f2", "the same with L0H0's look back cut", 0.66, ".2f"), ("f3", "the lift", 0.66, ".2f"),
    ("g1", "strip: change of discrimination, no row 97", 0.044, ".4f"), ("g2", "strip: all events", 0.044, ".4f"), ("g3", "strip: no row 97, no particles", 0.044, ".4f"),
    ("g4", "strip: exact matches, Chinese queries, points", 0.65, ".3f")]
PLAIN = [("a.chance", "a  chance level of the match", ".4f"), ("a.gain", "a  gain of a match, nats", ".3f"), ("c.lovenext", "c  你 right after 愛, her chance, %", ".2f"),
         ("c.lovenext_off", "c  the same from the vocabulary part alone, %", ".2f"), ("e.moon", "e  chance of 月, %", ".4f"), ("f.weight", "f  L0H0's attention on the ~, %", ".2f"),
         ("g.bleed", "g  sheet bleed on these events, nats", ".4f"), ("g.word", "g  anti-collision on these events, nats", ".4f")]
TITLE = {"a": "pointer induction", "b": "copy budget", "c": "variety and the 愛你 floor", "d": "rhyme", "e": "moon neuron", "f": "L0H0 look-back", "g": "strip of rows 96-127"}


def battery(P):
    S, K = P["main-stock"], P["main-fork"]
    hdr(f"THE SAME PAGE — both arms read stock's {NF:,} poems (and stock's {NF:,} pointer-off poems)")
    same, SS, FS = both_read(NET["stock"], NET["fork"], BARE["stock"], BARE["fork"], S[:NF])
    note("stock's pages read by both")
    offS, offFS = [], []
    for ids in P["off-stock"][:, :LEN].long().split(CHUNK):
        a, b = NET["stock"].core(ids, pointer=False), NET["fork"].core(ids, pointer=False)
        same.off(a, b)
        offS.append(bits(a["p"]).mean(1))
        offFS.append(bits(b["p"]).mean(1))
    offS, offFS = torch.cat(offS), torch.cat(offFS)
    d = same.d
    print("before the bias (must be 0): " + "; ".join(f"{k} {d[k]:.1e}" for k in ("states", "pointer scores", "pointer scores, stripped", "n125", "L0H0 weight on ~", "states, pointer off")))
    print(f"   top copy targets changed: {d['top targets changed']} of {NF * LEN:,}, without the sheet {d['top targets changed, stripped']}")
    print("after the bias, against the closed form of PREREG.md point 2 (limit 1e-9): " + "; ".join(
        f"{k} {d[k]:.1e}" for k in ("next-character chances", "copy budget", "entropy", "月, untouched", "月, n125 silenced", "odds of ~", "odds of ~, link cut", "next-character chances, pointer off", "entropy, pointer off")))
    print(f"   largest Z on these pages: {d['largest Z']:.3f} (every unedited chance is divided by Z)")
    print("   rhyme is a property of the text alone: on the same page it is the same by definition")
    okay = {m: same_ok(d, m) for m in "abcdefg"}
    print("same-page check: " + ", ".join(f"{m} {'passes' if okay[m] else 'FAILS'}" for m in okay))
    RES["same_page"] = dict(d)

    hdr(f"OWN PAGES — each arm reads its own poems, matched seeds {SEEDS[0]}..{SEEDS[-1]} (text: all {N:,}; forward passes: the first {NF:,})")
    FF = read(NET["fork"], K[:NF], bare=BARE["fork"])
    offF = read_off(NET["fork"], P["off-fork"])
    note("fork's own pages read")
    part = [next((t for t in range(1, LEN + 1) if a[t] != b[t]), None) for a, b in zip(S.tolist(), K.tolist())]
    parto = [next((t for t in range(1, LEN + 1) if a[t] != b[t]), None) for a, b in zip(P["off-stock"].tolist(), P["off-fork"].tolist())]
    hit = sum(int(K[k, t]) in EID for k, t in enumerate(part) if t)
    hito = sum(int(P["off-fork"][k, t]) in EID for k, t in enumerate(parto) if t)
    n1, n2 = sum(t is not None for t in part), sum(t is not None for t in parto)
    print(f"partings: {n1:,} of {N:,} pairs of poems differ somewhere; at the first difference the fork writes one of the 16 in {hit:,} of them "
          f"({100 * hit / n1:.1f}%); pointer off {hito:,} of {n2:,} ({100 * hito / n2:.1f}%)")
    RES["partings"] = [n1, hit, n2, hito]
    g = gen(1)
    w = {n: torch.cat([torch.ones(1, n, dtype=F64), torch.zeros(BOOT, n, dtype=F64).scatter_add_(1, torch.randint(0, n, (BOOT, n), generator=g), torch.ones(BOOT, n, dtype=F64))]) for n in (NF, N)}
    one = w[NF][:1]
    vS, vF = forward_numbers(w[NF], SS, S[:NF], offS), forward_numbers(w[NF], FF, K[:NF], offF)
    vX = forward_numbers(one, FS, S[:NF], offFS)
    for v, main, off in ((vS, S, P["off-stock"]), (vF, K, P["off-fork"]), (vX, S, P["off-stock"])):
        (a, b), (c, e) = variety(main), variety(off)
        ww, wo = (one[:, :1].expand(1, N), one) if v is vX else (w[N], w[NF])
        v["c1"], v["c5"], v["c2"], v["c6"] = (ww @ a) / ww.sum(1), (ww @ b) / ww.sum(1), (wo @ c) / wo.sum(1), (wo @ e) / wo.sum(1)
    rh = {"stock": Rhyme(S), "fork": Rhyme(K)}
    tl = {a: r.tilt(w[N]) for a, r in rh.items()}
    for key, lab in (("d1", "rows"), ("d2", "kinds"), ("d3", "classes")):
        vS[key], vF[key], vX[key] = tl["stock"][lab]["tilt"], tl["fork"][lab]["tilt"], tl["stock"][lab]["tilt"][:1]
    note("resampled")
    print(f"\n{'':5s}{'':46s}{'stock':>10s}{'fork':>10s}{'fork minus stock [95%]':>32s}{'tolerance':>11s}   {'':8s}{'fork reads':>12s}{'direct':>10s}{'pages':>10s}")
    print(f"{'':5s}{'':46s}{'own pages':>10s}{'own pages':>10s}{'':>32s}{'':>11s}   {'':8s}{'stock pages':>12s}{'(bias)':>10s}{'(text)':>10s}")
    q = torch.tensor([0.025, 0.975], dtype=F64)
    table, state = {}, {}
    for key, what, tol, fm in SPEC:
        a, b, x = float(vS[key][0]), float(vF[key][0]), float(vX[key][0])
        lo, hi = torch.quantile(vF[key][1:] - vS[key][1:], q).tolist()
        st = "inside" if -tol <= lo and hi <= tol else "OUTSIDE" if lo > tol or hi < -tol else "open"
        real = lo > 0 or hi < 0
        table[key] = dict(stock=a, fork=b, fork_on_stock=x, diff=b - a, lo=lo, hi=hi, tol=tol, state=st, clear_of_zero=real, direct=x - a, pages=b - x)
        state.setdefault(key[0], []).append(st)
        if key[1] == "1":
            print(f"{key[0]}  {TITLE[key[0]]}")
        print(f"  {key:<3s}{pad(what, 46)}{a:>10{fm}}{b:>10{fm}}{f'{b - a:+{fm}} [{lo:+{fm}}, {hi:+{fm}}]':>32s}{'±' + format(tol, 'g'):>11s}   {st:<8s}{x:>12{fm}}{x - a:>+10{fm}}{b - x:>+10{fm}}"
              + ("   real, but small" if real and st == "inside" else ""))
    RES["table"] = table
    print("\nprinted without a tolerance:")
    RES["plain"] = {}
    for key, what, fm in PLAIN:
        a, b, x = float(vS[key][0]), float(vF[key][0]), float(vX[key][0])
        lo, hi = torch.quantile(vF[key][1:] - vS[key][1:], q).tolist()
        RES["plain"][key] = dict(stock=a, fork=b, fork_on_stock=x, diff=b - a, lo=lo, hi=hi)
        print(f"  {pad(what, 49)}{a:>10{fm}}{b:>10{fm}}{f'{b - a:+{fm}} [{lo:+{fm}}, {hi:+{fm}}]':>32s}")
    bS, bF = SS["B"].reshape(-1).sort().values, FF["B"].reshape(-1).sort().values
    grid = torch.cat([bS, bF]).sort().values
    ks = float((torch.searchsorted(bS, grid, right=True) - torch.searchsorted(bF, grid, right=True)).abs().max()) / len(bS)
    qs = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=F64)
    at = (qs * (len(bS) - 1)).long()
    print(f"  b  copy budget per step, quantiles 5 25 50 75 95%: stock {' '.join(f'{float(v):.4f}' for v in bS[at])}; fork {' '.join(f'{float(v):.4f}' for v in bF[at])}; "
          f"largest gap between the two cumulative curves {ks:.4f}, mean distance {float((bS - bF).abs().mean()):.4f}")
    RES["budget_dist"] = dict(ks=ks, w1=float((bS - bF).abs().mean()), q_stock=bS[at].tolist(), q_fork=bF[at].tolist())
    print("  d  rhyme in detail:")
    RES["rhyme"] = {}
    for arm in rh:
        r, t = rh[arm], tl[arm]
        print(f"     {arm}: {len(r.x):,} pairs of different characters; {r.same:,} of {r.neighbours:,} neighbouring lines end on the same character ({100 * r.same / r.neighbours:.2f}%)")
        RES["rhyme"][arm] = dict(pairs=len(r.x), same=r.same, neighbours=r.neighbours)
        for lab, name in (("rows", "19 rows"), ("kinds", "13 kinds"), ("classes", "18 classes")):
            sh = r.shuffled(lab, BOOT, 31)
            lo, hi = torch.quantile(t[lab]["tilt"][1:], q).tolist()
            slo, shi = torch.quantile(sh, q).tolist()
            v = {k: float(t[lab][k][0]) for k in t[lab]}
            v.update(lo=lo, hi=hi, shuffled=[slo, shi], p=(1 + int((sh >= v["tilt"]).sum())) / (1 + BOOT))
            RES["rhyme"][arm][lab] = v
            print(f"       {name:<11s} {v['rate']:.2f}% rhyme, {v['chance']:.2f}% by chance, tilt {v['tilt']:.3f} [{lo:.3f}, {hi:.3f}]; labels shuffled over the characters: {slo:.3f} to {shi:.3f}, "
                  f"as high as hers in {v['p']:.4f}")
    return okay, state, {"stock": S, "fork": K}


def edit_works(C, var):
    hdr(f"THE OTHER SIDE — does the edit still do what D68 says? ({N:,} poems per arm)")
    cnt = {a: torch.bincount(x[:, 1:].reshape(-1).long(), minlength=NV) for a, x in C.items()}
    cats = {a: int((x == CAT).any(1).sum()) for a, x in C.items()}
    print(f"  貓: poems with it, stock {cats['stock']}, fork {cats['fork']} = 1 in {N / max(1, cats['fork']):.0f} (D68: 1 in 6,667 and 1 in 161; expected {N * 248 / 40000:.0f}, 95% 102 to 146)")
    a, b = int(cnt["stock"][INL].sum()), int(cnt["fork"][INL].sum())
    print(f"  the 324 in-line characters together: stock {a:,}, fork {b:,}, ratio {b / a:.4f} (D68: 0.9904; its bar 0.98 to 1.02)")
    print(f"  distinct bigrams, fork minus stock: {var['diff']:+.4f} [{var['lo']:+.4f}, {var['hi']:+.4f}] (D68: +0.0024 [+0.0019, +0.0029])")
    d68 = {"妹": 7.61, "姊": 4.03}
    print("  the 16, times written, stock -> fork: " + "  ".join(f"{e['char']} {int(cnt['stock'][e['id']])}->{int(cnt['fork'][e['id']])}" + (f" ({int(cnt['fork'][e['id']]) / max(1, int(cnt['stock'][e['id']])):.2f}x, D68 {d68[e['char']]}x)" if e["char"] in d68 and not SMOKE else "") for e in EDIT))
    up = sum(int(cnt["fork"][i]) > int(cnt["stock"][i]) for i in EID)
    print(f"  written more often in the fork: {up} of 16")
    RES["edit"] = dict(cats=cats, inline=[a, b, b / a], counts={e["char"]: [int(cnt["stock"][e["id"]]), int(cnt["fork"][e["id"]])] for e in EDIT}, up=up)


# ------------------------------------------------------------------------------------------ X
def quad(x, y):
    """y as a quadratic in x, least squares; the curve and the standard deviation around it"""
    A = torch.stack([torch.ones_like(x), x, x * x], 1)
    beta = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:, 0]
    curve = lambda z: beta[0] + beta[1] * z + beta[2] * z * z  # noqa: E731
    return curve, float(((y - curve(x)).pow(2).sum() / (len(x) - 3)).sqrt())


def worlds(P):
    hdr("X — THE TEST THE BATTERY CANNOT BE: how often did the released model read the 16? (planned; no weight in the verdict)")
    lx = torch.tensor([math.log(c + 1) for c in READ], dtype=F64)
    inl = torch.tensor(INL)
    x = lx[inl]
    iw, ow = _W["input.word"].T, _W["output.word"].T
    La, Lo = iw.norm(dim=1).log(), ow.norm(dim=1).log()
    ten = torch.tensor([READ[i] for i in range(NV) if i not in (0, 1)])
    low10 = sorted(range(NV), key=lambda i: float(iw[i].norm()))[:10]
    print("the ten shortest input vectors: " + " ".join(f"{show(V[i])} {float(iw[i].norm()):.3f}" for i in low10))
    PHI = torch.cat([iw, ow, La[:, None], Lo[:, None]], 1)
    perm = torch.randperm(len(inl), generator=gen(0))
    fold = torch.empty(len(inl), dtype=torch.long)
    for k in range(10):
        fold[perm[k::10]] = k

    def ridge(train, test, lam):
        mu, sd, ym = PHI[train].mean(0), PHI[train].std(0), lx[train].mean()
        A, B = (PHI[train] - mu) / sd, (PHI[test] - mu) / sd
        return B @ torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=F64), A.T @ (lx[train] - ym)) + ym
    err = {}
    for lam in (10 ** (k / 2) for k in range(-2, 11)):
        oof = torch.empty(len(inl), dtype=F64)
        for k in range(10):
            oof[fold == k] = ridge(inl[fold != k], inl[fold == k], lam)
        err[lam] = (float((oof - x).pow(2).mean()), oof)
    lam = min(err, key=lambda z: err[z][0])
    oof = err[lam][1]
    print(f"probe (meter B): penalty {lam:.3g}, out-of-fold error {math.sqrt(err[lam][0]):.3f} in ln(count + 1), correlation {float(torch.corrcoef(torch.stack([oof, x]))[0, 1]):.3f} on {len(inl)} in-line characters")
    full = torch.full((NV,), torch.nan, dtype=F64)
    full[inl] = oof
    rest = torch.tensor(EID)
    full[rest] = ridge(inl, rest, lam)
    meters = {"A": (La, "ln length of the own input vector"), "B": (full, "probe on both own vectors")}
    x0 = torch.tensor([math.log(e["read"] + 1) for e in EDIT], dtype=F64)
    x1 = torch.tensor([math.log(e["new"] + 1) for e in EDIT], dtype=F64)
    use = torch.tensor([e["read"] > 0 for e in EDIT])
    near = lambda z: torch.stack([(x - a).abs().sort(stable=True).indices[:20] for a in z])  # noqa: E731
    out = {}
    print(f"in-line counts run from {int(min(READ[i] for i in INL))} to {int(max(READ[i] for i in INL))}. Decision set: the {int(use.sum())} edited characters with a count above 0")
    for name, (y, what) in meters.items():
        curve, s = quad(x, y[inl])
        dev = y[inl] - curve(x)
        c0, c1 = curve(x0), curve(x1)

        def score(m, k=use, c0=c0, c1=c1, s=s):              # bound here: each meter keeps its own curve
            llr = (((m - c0) ** 2 - (m - c1) ** 2) / (2 * s * s))[..., k].sum(-1)            # above 0: the alphabet's counts fit better
            step = (c1 - c0)[k]
            return llr, ((m - c0)[..., k] * step).sum(-1) / (step ** 2).sum()
        g, fake = gen(70), {}
        for world, z, c in (("table", x0, c0), ("alphabet", x1, c1)):
            nb = near(z)
            j = torch.randint(0, 20, (10_000, len(EDIT)), generator=g)
            fake[world] = score(c + dev[nb[torch.arange(len(EDIT)), j]])
        a, b = fake["alphabet"][0], fake["table"][0]
        r = torch.cat([a, b]).argsort().argsort().to(F64) + 1
        auc = float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
        gap = float((a.mean() - b.mean()) / ((a.var() + b.var()) / 2).sqrt())
        t = math.log(10)
        out[name] = dict(curve=curve, s=s, score=score, y=y, c0=c0, c1=c1, auc=auc, gap=gap, fake=fake)
        print(f"  meter {name}, {what}: scatter {s:.3f}; fake sets, 10,000 per world: separation {auc:.4f} (gap {gap:.1f} standard deviations); 10:1 the right way in "
              f"{100 * float((b <= -t).double().mean()):.1f}% (table true) and {100 * float((a >= t).double().mean()):.1f}% (alphabet true), the wrong way in "
              f"{100 * float((b >= t).double().mean()):.2f}% and {100 * float((a <= -t).double().mean()):.2f}%")
    best = max(out, key=lambda k: (round(out[k]["auc"], 4), out[k]["gap"]))
    print(f"the meter that separates better decides: {best}. Only now the 16 are looked at.")
    seen4 = {"貓", "幸", "兮", "妹"}
    new12 = torch.tensor([e["char"] not in seen4 for e in EDIT])
    RES["X1"] = dict(best=best)
    for name, o in out.items():
        m = o["y"][rest]
        print(f"\n  meter {name}{' (decides)' if name == best else ''}:   character   count in the table / in the alphabet   meter   expected for each   ln ratio (above 0: alphabet)")
        total = 0.0
        for e, v, a, b, i in zip(EDIT, m.tolist(), o["c0"].tolist(), o["c1"].tolist(), range(16)):
            l = float(((m[i] - o["c0"][i]) ** 2 - (m[i] - o["c1"][i]) ** 2) / (2 * o["s"] ** 2))
            total += l
            print(f"      {e['char']}   {e['read']:>4d} / {e['new']:<4d}  {v:+.3f}   {a:+.3f} / {b:+.3f}   {l:+.2f}{'' if e['read'] else '   (count 0: outside the curve, not in the decision)'}")
        assert abs(total - float(o["score"](m, torch.ones(16, dtype=torch.bool))[0])) < 1e-9, "the parts do not add up to the total"
        RES["X1"][name] = dict(scatter=o["s"], auc=o["auc"], gap=o["gap"])
        for lab, k in (("the 14, decision set", use), ("all 16", torch.ones(16, dtype=torch.bool)), ("the 12 whose length I had not seen", new12)):
            l, pos = (float(v) for v in o["score"](m, k))
            RES["X1"][name][lab.split(",")[0]] = [l, pos]
            extra = ""
            if lab.startswith("the 14"):
                fl = {q: float((o["fake"][q][1] <= pos).double().mean()) for q in o["fake"]}
                lo, hi = torch.quantile(o["fake"]["table"][1], torch.tensor([.025, .975], dtype=F64)).tolist()
                lo2, hi2 = torch.quantile(o["fake"]["alphabet"][1], torch.tensor([.025, .975], dtype=F64)).tolist()
                extra = f"; fake sets give L {lo:+.2f} to {hi:+.2f} if the table is true, {lo2:+.2f} to {hi2:+.2f} if the alphabet is; as low as hers in {fl['table']:.3f} and {fl['alphabet']:.4f} of them"
            print(f"    {lab}: ln ratio {l:+.2f} = {math.exp(min(abs(l), 700)):.3g} : 1 for the {'alphabet' if l > 0 else 'table'}; L = {pos:+.2f} (0 = the table's counts, 1 = the alphabet's){extra}")
    l = RES["X1"][best]["the 14"][0]
    RES["X1"]["verdict"] = "READ AT THE TABLE'S COUNTS" if l <= -math.log(10) else "READ AT THE ALPHABET'S COUNTS" if l >= math.log(10) else "CANNOT TELL"
    print(f"X1: {RES['X1']['verdict']}")

    print("\nX2 — reading (2) only: would her own output vectors have had to make up for a table that was too low?")
    h = torch.cat([NET["stock"].core(ids, logits=False, pointer=False)["f"] for ids in P["main-stock"][:400, :LEN].long().split(CHUNK)]).reshape(-1, 128).mean(0)
    push = ow @ h
    curve, s = quad(x, push[inl])
    r = (push[rest] - curve(x0))[use]
    lk = torch.tensor([math.log(e["k"]) for e in EDIT], dtype=F64)[use]
    llr = float((r ** 2 - (r - lk) ** 2).sum() / (2 * s * s))
    share, se = float((r @ lk) / (lk @ lk)), s / float(lk.norm())
    RES["X2"] = dict(scatter=s, llr=llr, share=share, se=se, mean=float(r.mean()), need=float(lk.mean()))
    print(f"  push of the own output vector, mean over {400 * LEN:,} states; scatter of the in-line characters {s:.3f} nats. The 14 lie {float(r.mean()):+.3f} from the trend on average; a full make-up would be {float(lk.mean()):+.3f}")
    print(f"  share made up {share:+.2f} (standard error {se:.2f}; 0 = none, 1 = all); ln ratio {llr:+.2f} (above 0: made up in full)")


def verdicts(okay, state):
    hdr("VERDICT (rules of PREREG.md)")
    RES["measure"] = {}
    for m in "abcdefg":
        st = state[m]
        v = "MOVED" if not okay[m] or "OUTSIDE" in st else "AGREES" if all(s == "inside" for s in st) else "OPEN"
        RES["measure"][m] = v
        t = {k: x for k, x in RES["table"].items() if k[0] == m}
        big = max(t, key=lambda k: abs(t[k]["diff"]) / t[k]["tol"])
        print(f"  {m}  {TITLE[m]:<28s} {v:<7s} same page {'exact' if okay[m] else 'FAILS'}; {st.count('inside')} of {len(st)} numbers inside; furthest {big}: {t[big]['diff']:+.4g} of ±{t[big]['tol']:g} "
              f"({100 * abs(t[big]['diff']) / t[big]['tol']:.0f}%); interval clear of 0: {', '.join(k for k in t if t[k]['clear_of_zero']) or 'none'}")
    moved, opened = [m for m in "abcdefg" if RES["measure"][m] == "MOVED"], [m for m in "abcdefg" if RES["measure"][m] == "OPEN"]
    RES["verdict"] = "SUSPICIOUS" if moved else f"CONSISTENT, {len(opened)} OPEN" if opened else "CONSISTENT"
    print(f"CARD VERDICT: {RES['verdict']}" + (f" ({', '.join(moved)})" if moved else ""))
    print("read with point 4 of PREREG.md: the fork is a copy of stock, so CONSISTENT is what a true story and an edited story both predict. It is no evidence for either.")


def main():
    print("D70 — THE CONSISTENCY BATTERY. Everything named \"fork\" comes from the census-edited copy (~/Projects/daughter-furnished/), everything named \"stock\" from the released weights.")
    if SMOKE:
        print("*** SMOKE TEST: the fork is made up (stock with 16 other characters shifted) ***")
    P = {name: fetch(name, LABEL[arm], seeds, pointer="on" if pointer else "off") for name, arm, seeds, pointer in CORPORA}
    gates(P)
    alarm(P)
    anchors(P)
    note("gates and anchors done")
    okay, state, C = battery(P)
    edit_works(C, RES["table"]["c1"])
    worlds(P)
    verdicts(okay, state)
    hdr("END")
    for a, p in PATHS.items():
        gate(f"1. {a} weights unchanged at the end, sha256 and modification time", filesha(p) == SHA[a] and os.stat(p).st_mtime_ns == RES["mtime"][a])
    gate("   and in memory both models are what the files hold", all(torch.equal(v, m.W[k]) for m, ref in ((stock, load(1)), (fork, fork if SMOKE else Daughter.load(FORKDIR))) for k, v in ref.W.items()))
    with open(os.path.join(OUT, "result.json"), "w", encoding="utf8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1)
    note(f"stage 2 done, {RES['verdict']}")


if __name__ == "__main__":
    try:
        stage_write() if WRITE else main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        print("CARD VERDICT: BLOCKED (crash)")
        sys.exit(1)
