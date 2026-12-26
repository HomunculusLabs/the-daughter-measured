"""D68 — the furnished daughter (run 20261225-xmas-D68). Rules: PREREG.md beside this file.

    python analyze.py --write    stage 1: both corpora, 40,000 poems per arm. Prints gates only
    python analyze.py --sheet    stage 2: the blind sheet. Prints gates only
    python analyze.py            stage 3: the analysis (needs ratings.txt and guesses.txt)
    ... --smoke                  the same on throwaway seeds with the ORIGINAL in both arms, in a scratch folder, to catch crashes

Both weights files are only read here. stock = the original, fork = the edited copy in ~/Projects/daughter-furnished/.
"""
import gzip
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
import warnings
from collections import Counter

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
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
T0 = time.time()
F64, F32 = torch.float64, torch.float32
SMOKE = "--smoke" in sys.argv
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
FORKDIR = os.path.expanduser("~/Projects/daughter-furnished")
OUT = os.path.join(os.environ.get("TMPDIR", "lab-profile/cache/scratch"), "d68-smoke") if SMOKE else RUN
os.makedirs(OUT, exist_ok=True)
FIRST, N, TRACE, COVER, PAIRS = (968_000_001, 1536, 200, 300, 24) if SMOKE else (68_000_001, 40_000, 4_000, 10_000, 120)
TEMP, LEN, NV, BATCH, BOOT, PART = 0.85, 80, 384, 256, 2000, 40
DESIGN = json.load(open(os.path.join(RUN, "design.json"), encoding="utf8"))
EDIT = DESIGN["edit"]
ANCHORS = "妹姊貓幸髮頭老"
D53 = os.path.join(LANE, "runs", "20261225-wave7-D53", "poems.jsonl.gz")
SHEETTSV = os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv")
DELIMS = "~。，？！ \n"

stock = load(threads=1)
fork = load(threads=1) if SMOKE else Daughter.load(FORKDIR)
MODEL = {"stock": stock, "fork": fork}
V, ID = stock.vocab, stock.id
assert fork.vocab == V
CAT, LUCK, DE = ID["貓"], ID["幸"], ID["的"]
EID = [e["id"] for e in EDIT]
INL = [ID[c] for c in DESIGN["inline"]]
READ = [round(e) - 1 for e in (stock.W["bias"][0].exp() * 57714 / 384).tolist()]


def hdr(s):
    print("\n" + "=" * 118 + f"\n{s}\n" + "=" * 118)


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def text_of(row):
    return "".join(V[i] for i in row)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gate(name, ok):
    print(f"{name}: {'OK' if ok else 'FAILED'}")
    if not ok:
        print(f"BLOCKED: {name}\nVERDICT: BLOCKED")
        sys.exit(1)


def gen(salt):
    return torch.Generator().manual_seed(20261225 + salt)


def note(s):
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}\n")


# ---------- the writer: D53's (the arithmetic of daughter.py with keys and values kept), for any instance ----------
class Net:
    def __init__(self, m):
        W = m.W
        both = lambda l, x: torch.cat([W[f"layers.{l}.heads.{h}.{x}"] for h in (0, 1)])  # noqa: E731
        self.of = {dt: dict(
            EMB=m.embed.to(dt), UNB=m.unembed.T.to(dt), BIAS=W["bias"].to(dt),
            QKV=[torch.cat([both(l, x) for x in "qkv"]).T.to(dt) for l in (0, 1)],
            OUT=[torch.cat([W[f"layers.{l}.heads.{h}.o"].T for h in (0, 1)]).to(dt) for l in (0, 1)],
            F1=[W[f"layers.{l}.first"].T.to(dt) for l in (0, 1)], F2=[W[f"layers.{l}.second"].T.to(dt) for l in (0, 1)],
            POS=torch.stack([W["position.0"], W["position.1"]]).to(dt), POSP=W["position.2"].to(dt),
            PQK=torch.cat([W["pointer.q"], W["pointer.k"]]).T.to(dt)) for dt in (F64, F32)}

    def write(self, seeds, dt=F64):
        """The poems generate("~", 80, 0.85, seed) writes, and each poem's closest throw (runner-up against winner)."""
        w, B, SC = self.of[dt], len(seeds), 128 ** 0.5
        E = torch.empty(B, LEN, NV, dtype=F64)
        for e, s in zip(E.unbind(0), seeds):               # torch.multinomial(p, 1) is argmax(p / E), E exponential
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
            z = x @ w["PQK"]
            KP[:, t, :64], KP[:, t, 64:] = lastP, z[:, 192:]
            lastP = z[:, 128:192]
            s = torch.bmm(z[:, None, :128], KP[:, :t + 1].transpose(1, 2))[:, 0] / SC + w["POSP"][t, :t + 1]
            both = torch.cat([x @ w["UNB"] + w["BIAS"][t], s], -1).softmax(-1)
            lp = both[:, :NV].scatter_add(1, page[:, :t + 1], both[:, NV:]).log()
            lp[:, 1] = -torch.inf
            q = (lp / TEMP).softmax(-1).double() / E[:, t]
            best, nxt = q.max(-1)
            q[J, nxt] = 0
            margin = torch.minimum(margin, 1 - q.max(-1).values / best)
            page[:, t + 1] = nxt
        return page, margin

    def fast(self, seeds):
        """Single precision; a poem with a throw closer than 1e-3 is written again in double precision, so all poems are generate()'s."""
        seeds = list(seeds)
        o, mg = self.write(seeds, F32)
        again = (mg < 1e-3).nonzero()[:, 0].tolist()
        if again:
            o[again] = self.write([seeds[i] for i in again])[0]
        return o, len(again)


def path_of(arm):
    return os.path.join(OUT, f"{arm}-poems.jsonl.gz")


LABEL = {"stock": "stock (original weights)", "fork": "fork (daughter-furnished, D68)"}


def gates(corpora=True):
    print("D68 — THE FURNISHED DAUGHTER. FORK EXPERIMENT: everything named \"fork\" comes from the edited copy in ~/Projects/daughter-furnished/,")
    print("everything named \"stock\" from the original weights." + ("  *** SMOKE TEST, the original in both arms ***" if SMOKE else ""))
    gate(f"gate 1. original weights sha256 {SHA[:12]}...{SHA[-5:]}", sha(os.path.join(WDIR, "model.safetensors")) == SHA)
    want = open(os.path.join(RUN, "fork.sha256")).read().split()[0]
    gate(f"        fork weights sha256 {want}", sha(os.path.join(FORKDIR, "model.safetensors")) == want)
    head = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read().split("## Deviations")[0]
    gate("gate 5. PREREG.md above 'Deviations' is the registered text", hashlib.sha256(head.encode("utf8")).hexdigest() in open(os.path.join(RUN, "prereg-stamp.txt")).read())
    if not SMOKE:
        diff = [k for k in stock.W if not torch.equal(stock.W[k], fork.W[k])]
        cols = (stock.W["bias"] != fork.W["bias"]).any(0).nonzero()[:, 0].tolist()
        gate(f"gate 3. in memory the two models differ in {diff} only, in {len(cols)} of 384 columns, the 16 of PREREG.md", diff == ["bias"] and sorted(cols) == sorted(EID))
    pick = [FIRST + (k * 1997) % N for k in range(20)]
    for arm, m in MODEL.items():
        o, _ = Net(m).fast(pick)
        same = sum(text_of(r) == m.generate("~", LEN, temperature=TEMP, seed=s) for s, r in zip(pick, o.tolist()))
        gate(f"gate 4. {arm}: the batched writer gives generate() on {same} of 20 seeds", same == 20)
        if corpora:
            ids = CORPUS[arm]
            gate(f"        {arm}: these poems stand in the saved corpus", torch.equal(ids[[s - FIRST for s in pick]].long(), o))


def read_corpus(arm):
    rows = []
    with gzip.open(path_of(arm), "rt", encoding="utf8") as f:
        for k, ln in enumerate(f):
            d = json.loads(ln)
            assert d["label"] == LABEL[arm] and d["seed"] == FIRST + k and len(d["text"]) == LEN + 1 and d["text"][0] == "~"
            rows.append([ID[c] for c in d["text"]])
    assert len(rows) == N
    return torch.tensor(rows, dtype=torch.int16)


# ---------- stage 1 ----------
def stage_write():
    gates(corpora=False)
    note(f"stage 1: {N} poems per arm, seeds {FIRST}..{FIRST + N - 1}" + (" [smoke]" if SMOKE else ""))
    for arm, m in MODEL.items():
        net, ids, redone, t0 = Net(m), [], 0, time.time()
        for s in range(FIRST, FIRST + N, BATCH):
            o, k = net.fast(range(s, min(s + BATCH, FIRST + N)))
            ids.append(o)
            redone += k
            done = s - FIRST + len(o)
            if done // 10_000 != (done - len(o)) // 10_000:
                note(f"  {arm}: {done} poems, {time.time() - t0:.0f} s")
        with open(path_of(arm), "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for k, r in enumerate(torch.cat(ids).tolist()):
                f.write((json.dumps({"label": LABEL[arm], "seed": FIRST + k, "text": text_of(r)}, ensure_ascii=False) + "\n").encode("utf8"))
        print(f"{arm}-poems.jsonl.gz written: {N:,} poems, {redone} of them written again in double precision, {time.time() - t0:.0f} s, sha256 {sha(path_of(arm))}")
    note("stage 1 done")


# ---------- stage 2: the blind sheet ----------
def parting(a, b):
    """How many written characters the two poems share before they part (80 = the same poem)."""
    return next((t for t in range(LEN) if a[t + 1] != b[t + 1]), LEN)


def sheet_items():
    S, K = CORPUS["stock"].tolist(), CORPUS["fork"].tolist()
    if SMOKE:                                               # both arms are the original: use neighbours, so that the texts differ
        K = K[1:] + K[:1]
    pairs = []
    for k in range(N):
        if parting(S[k], K[k]) < PART:
            pairs.append(k)
            if len(pairs) == PAIRS:
                break
    assert len(pairs) == PAIRS
    g = torch.Generator().manual_seed(68024)
    coin = torch.randint(0, 2, (PAIRS,), generator=g).tolist()
    halves = []
    for h in (0, 1):
        halves += [(pairs[j], "fork" if coin[j] == h else "stock") for j in torch.randperm(PAIRS, generator=g).tolist()]
    return [dict(n=n, k=k, arm=arm, text=text_of((K if arm == "fork" else S)[k])) for n, (k, arm) in enumerate(halves, 1)]


def stage_sheet():
    gates()
    items = sheet_items()
    body = "".join(f"#{it['n']}\n{show(it['text'])}\n\n" for it in items)
    p = os.path.join(OUT, "sheet.txt")
    if os.path.exists(p):
        assert open(p, encoding="utf8").read() == body, "sheet.txt on disk is another sheet"
    open(p, "w", encoding="utf8").write(body)
    print(f"sheet.txt: {len(items)} poems, no arm shown, sha256 {sha(p)}")
    if SMOKE:
        rng = random.Random(0)
        with open(os.path.join(OUT, "ratings.txt"), "w", encoding="utf8") as f, open(os.path.join(OUT, "guesses.txt"), "w", encoding="utf8") as h:
            for it in items:
                f.write(f"{it['n']} {rng.randint(0, 2)} {show(it['text'])[1:3]}\n")
                h.write(f"{it['n']} {rng.choice('FS')}\n")


def read_marks(items):
    p, q = os.path.join(OUT, "ratings.txt"), os.path.join(OUT, "guesses.txt")
    if not (os.path.exists(p) and os.path.exists(q)):
        print("STOP: ratings.txt or guesses.txt is missing. Read the sheet first.")
        sys.exit(1)
    R = [ln.split() for ln in open(p, encoding="utf8") if ln.strip()]
    G = [ln.split() for ln in open(q, encoding="utf8") if ln.strip()]
    assert [int(r[0]) for r in R] == [int(x[0]) for x in G] == [it["n"] for it in items]
    for it, r, x in zip(items, R, G):
        assert r[1] in "012" and r[2] == show(it["text"])[1:3] and x[1] in "FS", (it["n"], r, x)
        it["mark"], it["guess"] = int(r[1]), {"F": "fork", "S": "stock"}[x[1]]
    print(f"ratings.txt sha256 {sha(p)}\nguesses.txt sha256 {sha(q)}\nsheet.txt   sha256 {sha(os.path.join(OUT, 'sheet.txt'))}")
    if not SMOKE:
        pre = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
        gate("marks, guesses and sheet are the ones locked in PREREG.md before unblinding", all(sha(os.path.join(OUT, x)) in pre for x in ("sheet.txt", "ratings.txt", "guesses.txt")))


# ---------- statistics ----------
def q(x, *ps):
    return [float(v) for v in torch.quantile(x.double(), torch.tensor(ps, dtype=F64))]


def ci(x):
    return q(x, 0.025, 0.975)


class Boot:
    """2,000 resamples of the seeds, the same for every quantity and both arms."""

    def __init__(self, n, salt=1, reps=BOOT):
        self.n, self.reps, self.salt = n, reps, salt

    def __call__(self, Y):
        """Y [n, m] or [n]: resampled sums [reps, m]."""
        one = Y.dim() == 1
        Y = (Y[:, None] if one else Y).to(F32)
        g, out = gen(self.salt), []
        for a in range(0, self.reps, 100):
            r = min(100, self.reps - a)
            w = torch.zeros(r, self.n, dtype=F32).scatter_add_(1, torch.randint(self.n, (r, self.n), generator=g), torch.ones(r, self.n, dtype=F32))
            out.append((w @ Y).double())
        out = torch.cat(out)
        return out[:, 0] if one else out


def binom_tail(k, n):
    """P(X >= k), X binomial(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def counts(ids):
    """[poems, 384] how often each character was written (the prompt left out)."""
    x = ids[:, 1:].long()
    return torch.zeros(len(x), NV, dtype=torch.int16).scatter_add_(1, x, torch.ones_like(x, dtype=torch.int16))


# ---------- D24's text measures ----------
def lines_of(text):
    out, cur = [], ""
    for ch in text:
        if ch in DELIMS:
            if cur:
                out.append(cur)
                cur = ""
        else:
            cur += ch
    return out


class Words:
    """Share of characters inside dictionary words of 2+ characters (jieba list, max-probability path). Copied from D24."""

    def __init__(self):
        chars = [c for c in V if c not in DELIMS + "＊"]
        conv = subprocess.run(["opencc", "-c", "t2s.json"], input="\n".join(chars) + "\n", capture_output=True, text=True, check=True).stdout.split("\n")[:len(chars)]
        self.simple = dict(zip(chars, conv)) | {"妳": "你", "著": "着"}
        assert all(len(v) == 1 for v in self.simple.values())
        known, freq, total = set(self.simple.values()), {}, 0
        with open("/usr/share/opencc/jieba_dict/jieba.dict.utf8", encoding="utf8") as f:
            for line in f:
                w, n = line.split(" ")[:2]
                total += int(n)
                if set(w) <= known:
                    freq[w] = max(int(n), 1)
        self.logp = {w: math.log(n / total) for w, n in freq.items()}
        self.unknown, self.longest, self.memo = math.log(1 / total), max(map(len, freq)), {}

    def inside(self, line):
        if line in self.memo:
            return self.memo[line]
        s = "".join(self.simple[c] for c in line)
        n, best, cut = len(s), [0.0] * (len(s) + 1), [0] * len(s)
        for i in range(n - 1, -1, -1):
            best[i], cut[i] = max((self.logp.get(s[i:j], self.unknown if j == i + 1 else -1e9) + best[j], j) for j in range(i + 1, min(n, i + self.longest) + 1))
        i = got = 0
        while i < n:
            got += (cut[i] - i) * (cut[i] - i > 1)
            i = cut[i]
        self.memo[line] = got
        return got

    def cover(self, text):
        ls = lines_of(text)
        return sum(map(self.inside, ls)) / max(1, sum(map(len, ls)))


# ---------- her exact odds ----------
def trace(m, ids, cat=True):
    """Model m reads the poems ids [n, 81]. Summed chance per character (temperature 0.85, ＊ blocked), and step by step for 貓:
    odds before the pointer, chance, rank among the 384 (after the pointer), whether it is already on the page."""
    tot, ent, sur, keep = torch.zeros(NV, dtype=F64), 0.0, [], []
    for b in range(0, len(ids), 100):
        full = ids[b:b + 100].long()
        i_, c = full[:, :-1], {}
        lp = m.forward(i_, c)
        ent += float(torch.special.entr(lp.exp()).sum())
        sur.append(-lp.gather(2, full[:, 1:, None])[..., 0].mean(1))
        fr = lp.clone()
        fr[..., 1] = -torch.inf
        ch = (fr / TEMP).softmax(-1)
        tot += ch.sum((0, 1))
        if cat:
            keep.append(torch.stack([lp[..., CAT].exp() / (1 - c["copy"].sum(-1)), ch[..., CAT], 1 + (lp > lp[..., CAT:CAT + 1]).sum(-1).double(),
                                     (i_ == CAT).cummax(1).values.double(), i_.double()], -1).flatten(0, 1))
    return dict(tot=tot, ent=ent / (len(ids) * LEN) / math.log(2), sur=torch.cat(sur), cat=torch.cat(keep) if cat else None)


def cat_lines(name, t, n):
    x = t["cat"]
    off = x[:, 3] == 0
    de = (x[:, 4] == DE) & off
    el = ~(x[:, 4] == DE) & off
    exp1 = float(x[off, 1].sum()) / n
    print(f"  {name:34s} expected first cats per poem {exp1:.6f} = 1 in {1 / exp1:,.0f};  mean rank {float(x[off, 2].mean()):.1f}, best {int(x[off, 2].min())};  "
          f"after 的: mean rank {float(x[de, 2].mean()):.1f}, best {int(x[de, 2].min())}, lift of the odds {float(x[de, 0].mean() / x[el, 0].mean()):.2f}, of the chance {float(x[de, 1].mean() / x[el, 1].mean()):.2f}; "
          f"highest chance at one step {float(x[off, 1].max()):.4f}; share of the chance after 的 {float(x[de, 1].sum() / x[off, 1].sum()):.3f} on {float(de.sum() / off.sum()):.4f} of the steps")
    return exp1


# ---------- stage 3 ----------
def analysis():
    hdr("GATES")
    gates()
    items = sheet_items()
    read_marks(items)

    # ==================================================================================================================
    hdr("(a) CENSUS READ-BACK — the fork's bias, read from its file on disk")
    # ==================================================================================================================
    raw = open(os.path.join(FORKDIR, "model.safetensors"), "rb").read()
    n_ = struct.unpack("<Q", raw[:8])[0]
    h_ = json.loads(raw[8:8 + n_])
    at = 8 + n_ + h_["bias"]["data_offsets"][0]
    B = torch.tensor(struct.unpack(f"<{128 * 384}f", raw[at:at + 4 * 128 * 384]), dtype=F64).view(128, 384)
    back = B.exp() * 57714 / 384 - 1
    whole = float((back - back.round()).abs().max())
    now = back[0].round().long().tolist()
    print(f"label in the file's header: {h_['__metadata__']['label']}; parent sha256 {h_['__metadata__']['parent_sha256'][:12]}...; all 128 rows alike: {bool((B == B[0]).all())}; largest distance from a whole number {whole:.1e}")
    print("  character   id   read (stock)   designed   fork reads   old bias     new bias      change   odds x")
    for e in EDIT:
        print(f"  {e['char']}        {e['id']:4d}   {READ[e['id']]:8d}   {e['place']:9d}   {now[e['id']]:9d}    {float(stock.W['bias'][0, e['id']]):+.7f}   {float(B[0, e['id']]):+.7f}   {float(B[0, e['id']] - stock.W['bias'][0, e['id']]):+.4f}   {e['factor']:.3f}")
    landed = sum(now[e["id"]] == e["place"] for e in EDIT)
    others = sum(now[i] == READ[i] for i in range(NV) if i not in EID)
    print(f"landed as designed: {landed} of {len(EDIT)}; unchanged elsewhere: {others} of {NV - len(EDIT)} (bit for bit: gate 3); census {sum(READ):,} -> {sum(now):,} characters ({sum(now) - sum(READ):+,})")
    gate("read-back", SMOKE or (landed == 16 and others == 368 and whole < 1e-3))

    # ==================================================================================================================
    hdr(f"(b) WHAT SHE WRITES — {N:,} poems per arm, seeds {FIRST}..{FIRST + N - 1}, bare `~`, 80 characters, temperature {TEMP}: {N * LEN:,} characters per arm")
    # ==================================================================================================================
    C = {arm: counts(ids) for arm, ids in CORPUS.items()}
    tot = {arm: c.sum(0, dtype=torch.long) for arm, c in C.items()}
    boot = Boot(N)
    RS = {arm: boot(c) for arm, c in C.items()}                                    # [2000, 384]
    LR = (RS["fork"].clamp_min(.5) / RS["stock"].clamp_min(.5)).log()                # resampled ln(ratio)
    ln_ = (tot["fork"].double().clamp_min(.5) / tot["stock"].double().clamp_min(.5)).log()
    SE = LR.std(0)
    R = {}
    print("THE 16 (sorted by gain). count = copies written; ratio = fork / stock; gain = ln(ratio) / change of the bias")
    print("  char  census         stock count  fork count   per 1,000 characters      ratio [95%]                gain [95%]              poems with it, stock / fork     moves")
    for e in EDIT:
        i, d = e["id"], (math.log(e["factor"]) if SMOKE else float(fork.W["bias"][0, e["id"]] - stock.W["bias"][0, e["id"]]))
        lo, hi = ci(LR[:, i])
        R[e["char"]] = dict(i=i, d=d, r=math.exp(float(ln_[i])), lo=math.exp(lo), hi=math.exp(hi), g=float(ln_[i]) / d, glo=lo / d, ghi=hi / d,
                            ks=int((C["stock"][:, i] > 0).sum()), kf=int((C["fork"][:, i] > 0).sum()))
    for c, x in sorted(R.items(), key=lambda kv: -kv[1]["g"]):
        i = x["i"]
        e = next(e for e in EDIT if e["char"] == c)
        print(f"  {c}   {e['read']:4d} -> {e['place']:3d}   {int(tot['stock'][i]):10,}  {int(tot['fork'][i]):10,}   {1000 * int(tot['stock'][i]) / N / LEN:8.4f} {1000 * int(tot['fork'][i]) / N / LEN:8.4f}   "
              f"{x['r']:7.2f} [{x['lo']:.2f}, {x['hi']:.2f}]   {x['g']:6.3f} [{x['glo']:.3f}, {x['ghi']:.3f}]   {x['ks']:6,} / {x['kf']:6,}   {'yes' if x['lo'] > 1 else 'NO'}{'  anchor' if c in ANCHORS else ''}")
    D = torch.tensor([R[e["char"]]["d"] for e in EDIT], dtype=F64)
    G = float((ln_[EID] / D).mean())
    glo, ghi = ci((LR[:, EID] / D).mean(1))
    moved = [c for c, x in R.items() if x["lo"] > 1]
    print(f"mean gain of the 16: {G:.3f} [{glo:.3f}, {ghi:.3f}]  (1 = use grows by the same factor as the count; 1.176 = the sampler's temperature alone)")
    for c in "貓幸":
        x = R[c]
        print(f"  {c}: poems with it, stock {x['ks']} = 1 in {N / max(1, x['ks']):,.0f}, fork {x['kf']} = 1 in {N / max(1, x['kf']):,.0f}; exact one-sided p that the fork has so many of the {x['ks'] + x['kf']} by chance: {binom_tail(x['kf'], x['ks'] + x['kf']):.1e}")
    M1, M2, M3 = glo > 0.5, len(moved) >= 13, all(c in moved for c in ANCHORS)
    print(f"M1 mean gain above 0.5: {M1};  M2 at least 13 of 16 move: {M2} ({len(moved)});  M3 the seven anchors {ANCHORS} move: {M3}")

    # ------------------------------------------------------------------------------------------------------------------
    print("\nTHE CONTROLS — 324 in-line characters, untouched")
    pool = {arm: C[arm][:, INL].sum(1, dtype=torch.long) for arm in C}
    PB = {arm: boot(p) for arm, p in pool.items()}
    c1 = float(pool["fork"].sum()) / float(pool["stock"].sum())
    c1lo, c1hi = ci(PB["fork"] / PB["stock"])
    print(f"  together: stock {int(pool['stock'].sum()):,}, fork {int(pool['fork'].sum()):,}; ratio {c1:.4f} [{c1lo:.4f}, {c1hi:.4f}]")

    def outliers(l, L):
        lo = torch.quantile(L[:, INL], 0.025, dim=0)
        hi = torch.quantile(L[:, INL], 0.975, dim=0)
        return [(i, float(l[i]), float(a), float(b)) for i, a, b in zip(INL, lo, hi) if a > math.log(1.1) or b < math.log(0.9)]

    def spread(l, L):
        x, s = l[INL], L[:, INL].std(0)
        real = float((x - x.mean()).pow(2).mean() - s.pow(2).mean())
        return float(x.std()), float(s.pow(2).mean().sqrt()), math.sqrt(max(0.0, real))
    far = outliers(ln_, LR)
    a, b, tau = spread(ln_, LR)
    print(f"  one by one: {len(far)} of {len(INL)} have a 95% interval wholly outside [0.90, 1.10]" + (": " if far else "")
          + "  ".join(f"{V[i]} {math.exp(l):.2f} [{math.exp(p):.2f}, {math.exp(r):.2f}] ({int(tot['stock'][i])} -> {int(tot['fork'][i])})" for i, l, p, r in sorted(far, key=lambda u: -abs(u[1]))))
    sig = [i for i in INL if not (float(torch.quantile(LR[:, i], .025)) <= 0 <= float(torch.quantile(LR[:, i], .975)))]
    print(f"  95% interval clear of 1 at all: {len(sig)} of {len(INL)} ({100 * len(sig) / len(INL):.1f}%, 5% by chance), {sum(float(ln_[i]) > 0 for i in sig)} up, {sum(float(ln_[i]) < 0 for i in sig)} down")
    print(f"  spread of ln(ratio): {a:.4f}; sampling noise alone {b:.4f}; so a typical real change of {100 * (math.exp(tau) - 1):.1f}%")
    old = []
    with gzip.open(D53, "rt", encoding="utf8") as f:
        for k, ln in zip(range(N), f):
            old.append([ID[c] for c in json.loads(ln)])
    Co = counts(torch.tensor(old, dtype=torch.int16))
    LO = (Boot(N, 2)(Co).clamp_min(.5) / RS["stock"].clamp_min(.5)).log()
    lno = (Co.sum(0).double().clamp_min(.5) / tot["stock"].double().clamp_min(.5)).log()
    fo = outliers(lno, LO)
    ao, bo, to = spread(lno, LO)
    po = int(Co[:, INL].sum()) / int(pool["stock"].sum())
    print(f"  yardstick, stock against {N:,} of D53's stock poems (other seeds): together {po:.4f}; outside [0.90, 1.10]: {len(fo)}; spread {ao:.4f}, noise {bo:.4f}, real {100 * (math.exp(to) - 1):.1f}%")
    C1, C2 = c1lo >= 0.98 and c1hi <= 1.02, len(far) <= 16
    print(f"C1 together inside [0.98, 1.02]: {C1};  C2 at most 16 outside [0.90, 1.10]: {C2} ({len(far)})")

    # ==================================================================================================================
    hdr("(c) WHAT IT COSTS")
    # ==================================================================================================================
    dis = {}
    for arm, ids in CORPUS.items():
        x = ids.long()
        big = (x[:, :-1] * NV + x[:, 1:]).sort(1).values
        dis[arm] = (1 + (big[:, 1:] != big[:, :-1]).sum(1)).double() / LEN
    dd = dis["fork"] - dis["stock"]
    b1 = float(dd.mean())
    b1lo, b1hi = ci(boot(dd) / N)
    print(f"distinct bigrams per poem: stock {float(dis['stock'].mean()):.4f}, fork {float(dis['fork'].mean()):.4f}, fork minus stock {b1:+.4f} [{b1lo:+.4f}, {b1hi:+.4f}]   (pointer off: 0.668 -> 0.810, D06)")
    words = Words()
    T_ = {arm: [text_of(r) for r in ids[:COVER].tolist()] for arm, ids in CORPUS.items()}
    cov = {arm: torch.tensor([words.cover(t) for t in v], dtype=F64) for arm, v in T_.items()}
    dc = cov["fork"] - cov["stock"]
    b2 = float(dc.mean())
    b2lo, b2hi = ci(Boot(COVER, 3)(dc) / COVER)
    print(f"characters inside dictionary words ({COVER:,} seeds): stock {float(cov['stock'].mean()):.4f}, fork {float(cov['fork'].mean()):.4f}, fork minus stock {b2:+.4f} [{b2lo:+.4f}, {b2hi:+.4f}]   (temperature 1.0: 0.327 -> 0.303, D24)")

    twin = {}
    for it in items:
        twin.setdefault(it["k"], {})[it["arm"]] = it
    ks = sorted(twin)
    m2 = {arm: torch.tensor([float(twin[k][arm]["mark"] == 2) for k in ks], dtype=F64) for arm in MODEL}
    dm = m2["fork"] - m2["stock"]
    b3 = float(dm.mean())
    bt = Boot(len(ks), 4)
    b3lo, b3hi = ci(bt(dm) / len(ks))
    print(f"the blind read: {len(ks)} pairs (seeds {FIRST + ks[0]}..{FIRST + ks[-1]}), {len(items)} poems, marks 2 reads well / 1 almost / 0 broken")
    for arm in MODEL:
        mk = [twin[k][arm]["mark"] for k in ks]
        lo, hi = ci(bt(m2[arm]) / len(ks))
        print(f"  {arm:5s}  2: {mk.count(2)}  1: {mk.count(1)}  0: {mk.count(0)}   reads well {mk.count(2) / len(mk):.3f} [{lo:.3f}, {hi:.3f}]   mean mark {sum(mk) / len(mk):.3f}")
    dmm = torch.tensor([float(twin[k]["fork"]["mark"] - twin[k]["stock"]["mark"]) for k in ks], dtype=F64)
    lo, hi = ci(bt(dmm) / len(ks))
    zb = torch.tensor([float((twin[k]["fork"]["mark"] == 0) - (twin[k]["stock"]["mark"] == 0)) for k in ks], dtype=F64)
    zlo, zhi = ci(bt(zb) / len(ks))
    print(f"  fork minus stock: reads well {b3:+.3f} [{b3lo:+.3f}, {b3hi:+.3f}];  mean mark {float(dmm.mean()):+.3f} [{lo:+.3f}, {hi:+.3f}];  broken {float(zb.mean()):+.3f} [{zlo:+.3f}, {zhi:+.3f}];  "
          f"fork twin marked higher {int((dmm > 0).sum())}, lower {int((dmm < 0).sum())}, same {int((dmm == 0).sum())}")
    B1, B2, B3 = b1lo >= -0.02 and b1hi <= 0.02, b2lo > -0.012, b3lo > -0.15
    print(f"B1 distinct bigrams inside ±0.02: {B1};  B2 dictionary words, lower end above -0.012: {B2};  B3 reads well, lower end above -0.15: {B3}")

    # ==================================================================================================================
    hdr("VERDICT (rules of PREREG.md, in their order)")
    # ==================================================================================================================
    M, Cc, Bb = M1 and M2 and M3, C1 and C2, B1 and B2 and B3
    print(f"M, the deficit characters move: {M};  C, the in-line controls hold: {Cc};  B, the cost is bounded: {Bb}")
    if ghi < 0.25 or len(moved) < 4:
        verdict = "REFUTED"
    elif M and Cc and Bb:
        verdict = "SUPPORTED"
    else:
        verdict = "PARTIALLY SUPPORTED (failed: " + ", ".join(k for k, v in dict(M1=M1, M2=M2, M3=M3, C1=C1, C2=C2, B1=B1, B2=B2, B3=B3).items() if not v) + ")"
    print(f"VERDICT: {verdict}")
    print("END OF THE PART WITH A VERDICT. What follows was planned in PREREG.md and has no weight.")

    # ==================================================================================================================
    hdr("S1. FURNISHED OR ONLY UNLOCKED? — each word against the 20 in-line words whose count is nearest to its own")
    # ==================================================================================================================
    per = {arm: 1000 * tot[arm].double() / N / LEN for arm in tot}
    print("  (rates per 1,000 characters; range = 10% to 90% of the 20)")
    place = Counter()
    fills = {}
    for e in EDIT:
        row = []
        for arm, n0 in (("stock", e["read"]), ("fork", e["place"])):
            near = sorted(INL, key=lambda i: (round(abs(math.log((READ[i] + 1) / (n0 + 1))), 9), abs(i - e["id"])))[:20]
            v = per[arm][near]
            lo, md, hi = q(v, .1, .5, .9)
            x = float(per[arm][e["id"]])
            where = "below" if x < lo else "above" if x > hi else "inside"
            row.append((n0, x, md, lo, hi, x / md, where, float((v < x).double().mean())))
            if arm == "fork":
                place[where] += 1
                fills[e["char"]] = x / md
        s_, f_ = row
        print(f"  {e['char']}  stock, count {s_[0]:3d}: {s_[1]:.4f}, its peers {s_[2]:.4f} [{s_[3]:.4f}, {s_[4]:.4f}], {s_[5]:5.2f} x, {s_[6]:6s}   |  fork, count {f_[0]:3d}: {f_[1]:.4f}, its peers {f_[2]:.4f} [{f_[3]:.4f}, {f_[4]:.4f}], "
              f"{f_[5]:5.2f} x the middle peer, above {100 * f_[7]:.0f}% of them, {f_[6]}")
    print(f"  in the fork: {place['inside']} inside their peers' range, {place['below']} below, {place['above']} above; middle of the 16: {q(torch.tensor(list(fills.values())), .5)[0]:.2f} x the middle peer")

    # ==================================================================================================================
    hdr("S2. THE CAT")
    # ==================================================================================================================
    note("trace starts")
    TR = {}
    for a in MODEL:
        for p in MODEL:
            TR[a, p] = trace(MODEL[a], CORPUS[p][:TRACE])
    W2 = {k: v.clone() for k, v in fork.W.items()}
    tags = [88, 89]
    assert (W2["descriptors"][:96, CAT] > 0.3).nonzero()[:, 0].tolist() == tags
    W2["descriptors"][tags, CAT] = 0
    bare = Daughter(W2, {"config": fork.c, "vocab": V})
    TR["bare", "fork"] = trace(bare, CORPUS["fork"][:TRACE])
    note("trace done")
    print(f"her exact odds on the first {TRACE:,} seeds, each arm on its own poems, steps before the first 貓 (D52, original: mean rank 376.9, best 207, 1 in 5,562, lift after 的 6.23, without the tags 1.18; D53: lift of the chance 9.05):")
    es = cat_lines("stock", TR["stock", "stock"], TRACE)
    ef = cat_lines("fork", TR["fork", "fork"], TRACE)
    cat_lines("fork, 貓 without its two tags", TR["bare", "fork"], TRACE)
    print(f"  the fork expects {ef / es:.1f} times as many first cats")
    for arm in MODEL:
        ids = CORPUS[arm].long()
        hit = (ids[:, 1:] == CAT)
        fst = hit & (hit.cumsum(1) == 1)
        pr, all_de = ids[:, :-1], float((ids[:, :-1] == DE).double().mean())
        nf = int(fst.sum())
        k = int((pr[fst] == DE).sum())
        nxt = ids[:, 2:][hit[:, :-1]]
        where = [ID[c] for c in ROW76]
        w = int(torch.isin(nxt, torch.tensor(where)).sum())
        er = int((nxt == ID["兒"]).sum())
        more = int((hit.sum(1) > 1).sum())
        print(f"  written, {arm}: {int(hit.sum())} 貓 in {nf} poems; first ones right after 的 {k} of {nf}" + (f" = {k / nf:.3f} (steps after 的: {all_de:.4f}, so {k / nf / all_de:.1f} times their share)" if nf else "")
              + f"; next character a where-word {w} of {len(nxt)}" + (f" = {w / len(nxt):.3f}" if len(nxt) else "") + f"; 貓兒 {er}" + f"; poems with a second 貓 {more}")
        if nf:
            print("     right before the first: " + "  ".join(f"{show(V[i])} {n}" for i, n in Counter(pr[fst].tolist()).most_common(12)) + "   right after any: " + "  ".join(f"{show(V[i])} {n}" for i, n in Counter(nxt.tolist()).most_common(14)))
    ids = CORPUS["fork"].long()
    base = torch.isin(ids[:, 2:], torch.tensor([ID[c] for c in ROW76])).double().mean()
    print(f"  where-words ({ROW76}) at any place of the fork's poems: {float(base):.3f}")
    rows = [int(k) for k in (ids[:, 1:] == CAT).any(1).nonzero()[:, 0][:400]]
    pcat = []
    for k in rows:
        t = int((ids[k] == CAT).nonzero()[0, 0])
        if t < LEN:
            pcat.append(fork.forward(ids[k:k + 1, :t + 1])[0, -1].exp())
    if pcat:
        pc = torch.stack(pcat).mean(0)
        print(f"  her odds right after the first 貓 of {len(pcat)} fork poems: " + "  ".join(f"{show(V[i])} {float(pc[i]):.3f}" for i in pc.topk(8).indices.tolist()) + f"; 兒 {float(pc[ID['兒']]):.4f}; where-words together {float(pc[[ID[c] for c in ROW76]].sum()):.3f}")

    # ==================================================================================================================
    hdr("S3. SET PHRASES — do the phrases come back with their words?")
    # ==================================================================================================================
    def bigram(a_, b_):
        return {arm: ((CORPUS[arm][:, 1:-1] == ID[a_]) & (CORPUS[arm][:, 2:] == ID[b_])).sum(1) for arm in CORPUS}
    print("  phrase   stock   fork   ratio [95%]                  the two words' ratios multiplied      share of the first word followed by the second, stock / fork")
    for p in ("白髮", "白頭", "青絲", "姊妹", "妹妹", "姊姊", "貓兒", "老頭", "白衣", "愛妳"):
        b_ = bigram(*p)
        s, k = int(b_["stock"].sum()), int(b_["fork"].sum())
        x = boot(b_["fork"]).clamp_min(.5) / boot(b_["stock"]).clamp_min(.5)
        lo, hi = ci(x)
        i, j = ID[p[0]], ID[p[1]]
        rr = [int(tot["fork"][u]) / max(1, int(tot["stock"][u])) for u in (i, j)]
        first = {arm: max(1, int((CORPUS[arm][:, 1:-1] == i).sum())) for arm in CORPUS}
        print(f"  {p}   {s:6d} {k:6d}   {k / s if s else float('nan'):6.2f} [{lo:.2f}, {hi:.2f}]{'':>10s} {rr[0]:.2f} x {rr[1]:.2f} = {rr[0] * rr[1]:.2f}{'':>18s}{s / first['stock']:.4f} / {k / first['fork']:.4f}")

    # ==================================================================================================================
    hdr(f"S4. WHERE THE CHANGE COMES FROM — chance of each word summed over the steps, first {TRACE:,} seeds")
    # ==================================================================================================================
    dire, page = [], []
    print("  char   designed odds x   at the sampler (^1/0.85)   direct: fork reads stock pages   her own new pages add   together    the first {:,} poems really have".format(TRACE))
    for e in EDIT:
        i = e["id"]
        a_ = float(TR["fork", "stock"]["tot"][i] / TR["stock", "stock"]["tot"][i])
        b_ = float(TR["fork", "fork"]["tot"][i] / TR["fork", "stock"]["tot"][i])
        dire.append(math.log(a_))
        page.append(math.log(b_))
        print(f"  {e['char']}      {e['factor']:8.2f}            {e['factor'] ** (1 / TEMP):8.2f}                     {a_:8.2f}                    {b_:8.2f}              {a_ * b_:8.2f}      "
              f"{int(CORPUS_COUNT(C, 'stock', i))} -> {int(CORPUS_COUNT(C, 'fork', i))}")
    print(f"  mean over the 16, as gain: direct {sum(x / float(d) for x, d in zip(dire, D)) / 16:.3f}, new pages {sum(x / float(d) for x, d in zip(page, D)) / 16:+.3f}")

    # ==================================================================================================================
    hdr("S5. WHAT GIVES WAY")
    # ==================================================================================================================
    dp = {i: 100 * (int(tot["fork"][i]) - int(tot["stock"][i])) / N for i in range(NV)}
    od = sorted(range(NV), key=lambda i: dp[i])
    print(f"  copies per 100 poems, fork minus stock. the 16 together {sum(dp[i] for i in EID):+.1f}; the other characters {sum(dp[i] for i in range(NV) if i not in EID):+.1f}")
    print("  largest losses: " + "  ".join(f"{show(V[i])} {dp[i]:+.2f} ({100 * (math.exp(float(ln_[i])) - 1):+.1f}%)" for i in od[:14]))
    print("  largest gains outside the 16: " + "  ".join(f"{show(V[i])} {dp[i]:+.2f} ({100 * (math.exp(float(ln_[i])) - 1):+.1f}%)" for i in [i for i in reversed(od) if i not in EID][:14]))
    rest = [i for i in range(2, NV) if i not in EID and i not in INL]
    print("  the untouched ones that are not controls: " + "  ".join(f"{show(V[i])} {math.exp(float(ln_[i])):.3f}" for i in sorted(rest, key=lambda i: -float(ln_[i].abs()))))
    ab = {p: {arm: int(x.sum()) for arm, x in bigram(*p).items()} for p in ("愛你", "愛妳")}
    print("  after 愛: " + "; ".join(f"{p} stock {v['stock']:,}, fork {v['fork']:,} ({v['fork'] / max(1, v['stock']):.3f} x)" for p, v in ab.items())
          + f"; 妳 as a share of the two: {ab['愛妳']['stock'] / (ab['愛妳']['stock'] + ab['愛你']['stock']):.4f} -> {ab['愛妳']['fork'] / (ab['愛妳']['fork'] + ab['愛你']['fork']):.4f}")
    away, spots = {}, {}
    et = torch.tensor(EID)
    for arm, ids in CORPUS.items():
        x = ids.long()
        ed = torch.isin(x, et)
        near = torch.zeros_like(ed)
        for k in (1, 2, 3):
            near[:, k:] |= ed[:, :-k]
        y = x[:, 1:]
        ok = ~near[:, 1:]
        away[arm] = torch.zeros(N, NV, dtype=torch.int16).scatter_add_(1, y, ok.to(torch.int16))
        spots[arm] = ok.sum(1)
    ks_ = {arm: float(spots[arm].sum()) for arm in spots}
    ws = {arm: boot(spots[arm]) for arm in spots}
    AW = {arm: boot(away[arm]) for arm in away}
    La = (AW["fork"].clamp_min(.5) / ws["fork"][:, None]).log() - (AW["stock"].clamp_min(.5) / ws["stock"][:, None]).log()
    la = (away["fork"].sum(0).double().clamp_min(.5) / ks_["fork"]).log() - (away["stock"].sum(0).double().clamp_min(.5) / ks_["stock"]).log()
    fa = outliers(la, La)
    pa = (away["fork"][:, INL].sum().double() / ks_["fork"]) / (away["stock"][:, INL].sum().double() / ks_["stock"])
    _, _, ta = spread(la, La)
    print(f"  the controls without the three places after an edited character ({100 * ks_['fork'] / N / LEN:.1f}% of the fork's text left, {100 * ks_['stock'] / N / LEN:.1f}% of stock's): together {float(pa):.4f}; outside [0.90, 1.10]: {len(fa)}"
          + (" (" + " ".join(f"{V[i]} {math.exp(l):.2f}" for i, l, _, _ in fa) + ")" if fa else "") + f"; typical real change {100 * (math.exp(ta) - 1):.1f}%")

    # ==================================================================================================================
    hdr("S6. THE REST OF THE POEM")
    # ==================================================================================================================
    same = int((CORPUS["stock"] == CORPUS["fork"]).all(1).sum())
    S_, K_ = CORPUS["stock"].tolist(), CORPUS["fork"].tolist()
    part = [parting(a_, b_) for a_, b_ in zip(S_, K_)]
    diffp = [p for p in part if p < LEN]
    print(f"  the same to the letter in both arms: {same:,} of {N:,} poems ({100 * same / N:.1f}%); the others part after {q(torch.tensor(diffp or [0], dtype=F64), .5)[0]:.0f} characters (middle)")
    firsts = Counter(V[K_[k][p + 1]] for k, p in enumerate(part) if p < LEN)
    fe = sum(n for c, n in firsts.items() if ID[c] in EID)
    print(f"  at the parting the fork writes one of the 16 in {fe} of {len(diffp)} poems ({100 * fe / max(1, len(diffp)):.1f}%): " + "  ".join(f"{show(c)} {n}" for c, n in firsts.most_common(12)))
    def per_poem(fn):
        v = {arm: torch.tensor([fn(t) for t in T_[arm]], dtype=F64) for arm in T_}
        d = v["fork"] - v["stock"]
        lo, hi = ci(Boot(COVER, 3)(d) / COVER)
        return f"stock {float(v['stock'].mean()):.3f}, fork {float(v['fork'].mean()):.3f}, difference {float(d.mean()):+.3f} [{lo:+.3f}, {hi:+.3f}]"
    print(f"  per poem, first {COVER:,} seeds:")
    print("    `~`            " + per_poem(lambda t: t[1:].count("~")))
    print("    愛你           " + per_poem(lambda t: t.count("愛你")))
    print("    repeated lines " + per_poem(lambda t: 1 - len(set(lines_of(t))) / max(1, len(lines_of(t)))))
    print("    different characters " + per_poem(lambda t: len(set(t))))
    print(f"  her entropy while writing, bits, first {TRACE:,} seeds: stock {TR['stock', 'stock']['ent']:.3f}, fork {TR['fork', 'fork']['ent']:.3f}")
    a_, b_ = TR["stock", "stock"]["sur"], TR["stock", "fork"]["sur"]
    lo, hi = ci(Boot(TRACE, 5)(b_ - a_) / TRACE)
    print(f"  how surprising the poems are to the ORIGINAL model, nats per character: stock poems {float(a_.mean()):.4f}, fork poems {float(b_.mean()):.4f}, difference {float((b_ - a_).mean()):+.4f} [{lo:+.4f}, {hi:+.4f}]")
    a_, b_ = TR["fork", "stock"]["sur"], TR["fork", "fork"]["sur"]
    print(f"  the same to the fork: stock poems {float(a_.mean()):.4f}, fork poems {float(b_.mean()):.4f}")

    # ==================================================================================================================
    hdr("S7. HOW BLIND WAS THE READER?")
    # ==================================================================================================================
    right = sum(it["guess"] == it["arm"] for it in items)
    print(f"  arm guessed right for {right} of {len(items)} poems ({right / len(items):.3f}); fork poems called fork {sum(it['guess'] == 'fork' for it in items if it['arm'] == 'fork')} of {len(ks)}, stock poems called fork {sum(it['guess'] == 'fork' for it in items if it['arm'] == 'stock')} of {len(ks)}")
    has = lambda it: any(V[i] in it["text"][1:] for i in EID)  # noqa: E731
    print(f"  the rule 'fork if one of the 16 stands in it' is right for {sum(has(it) == (it['arm'] == 'fork') for it in items)} of {len(items)}; one of the 16 stands in {sum(has(it) for it in items if it['arm'] == 'fork')} fork and {sum(has(it) for it in items if it['arm'] == 'stock')} stock poems of the sheet")
    for lab, f_ in (("guess right", lambda it: it["guess"] == it["arm"]), ("guess wrong", lambda it: it["guess"] != it["arm"]), ("called fork", lambda it: it["guess"] == "fork"), ("called stock", lambda it: it["guess"] == "stock")):
        cells = []
        for arm in MODEL:
            v = [it["mark"] for it in items if it["arm"] == arm and f_(it)]
            cells.append(f"{arm} {v.count(2)} of {len(v)} read well" + (f" ({v.count(2) / len(v):.3f})" if v else ""))
        print(f"    {lab}: " + "; ".join(cells))
    h1 = [it["mark"] for it in items if it["n"] <= PAIRS]
    h2 = [it["mark"] for it in items if it["n"] > PAIRS]
    print(f"  drift: {h1.count(2)} of {len(h1)} read well in the first half of the sheet, {h2.count(2)} of {len(h2)} in the second")
    # Added before unblinding (PREREG.md, Deviations): the marks drifted upward through the sheet. The same twins, both halves weighing the same.
    first = {it["k"]: it["n"] <= PAIRS for it in items if it["arm"] == "fork"}
    early = torch.tensor([first[k] for k in ks])
    grp = [dm[early], dm[~early]]
    lo, hi = ci(sum(Boot(len(x), 6 + j)(x) / len(x) for j, x in enumerate(grp)) / 2)
    print(f"  the read with the drift taken out (added before unblinding, no weight): fork twin in the first half in {len(grp[0])} pairs ({float(grp[0].mean()):+.3f}), in the second in {len(grp[1])} ({float(grp[1].mean()):+.3f}); "
          f"both weighing the same, fork minus stock reads well {float(sum(x.mean() for x in grp)) / 2:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # ==================================================================================================================
    hdr("SHOW — FORK poems, chosen by rule (lowest seeds), nothing picked")
    # ==================================================================================================================
    FT = [text_of(r) for r in K_]
    for lab, n_, f_ in (("with 貓", 10, lambda t: "貓" in t), ("with 妹 or 姊", 5, lambda t: "妹" in t or "姊" in t), ("with 白髮", 5, lambda t: "白髮" in t), ("with 幸", 3, lambda t: "幸" in t)):
        got = [(FIRST + k, t) for k, t in enumerate(FT) if f_(t)]
        print(f"fork, {lab}: {len(got):,} poems")
        for s, t in got[:n_]:
            print(f"  fork seed {s}: {show(t)}")
    hdr("THE SHEET UNBLINDED — number, arm, seed, mark, guess")
    print("  " + "  ".join(f"{it['n']}:{it['arm'][0].upper()}:{FIRST + it['k']}:{it['mark']}:{it['guess'][0].upper()}" for it in items))

    # ---------- ritual ----------
    cat = next(((FIRST + k, t) for k, t in enumerate(FT) if "貓" in t), None)
    rit = stock.generate("~", LEN, temperature=TEMP, seed=20261225)
    with open(os.path.join(OUT, "poem.txt"), "w", encoding="utf8") as f:
        f.write("D68 — ritual poem. ORIGINAL weights (stock), seed 20261225, temperature 0.85, 80 characters after `~`:\n\n" + rit + "\n")
        if cat:
            assert fork.generate("~", LEN, temperature=TEMP, seed=cat[0]) == cat[1]
            f.write(f"\n--------------------------------------------------------------------------------\nFORK — not the original. Written by the edited copy (daughter-furnished, D68), seed {cat[0]}, same settings.\n"
                    f"Chosen by rule: the lowest seed of the card's block whose fork poem holds a 貓.\n\n{cat[1]}\n")
    print("\npoem.txt written (one stock poem, one labeled fork)")
    json.dump(dict(verdict=verdict, mean_gain=[G, glo, ghi], moved=len(moved), ratios={c: [x["r"], x["lo"], x["hi"]] for c, x in R.items()}, poems_with={c: [x["ks"], x["kf"]] for c, x in R.items()},
                   counts={V[i]: [int(tot["stock"][i]), int(tot["fork"][i])] for i in range(NV)}, controls=[c1, c1lo, c1hi, len(far)], distinct=[b1, b1lo, b1hi], cover=[b2, b2lo, b2hi], read=[b3, b3lo, b3hi],
                   guessed=right / len(items)), open(os.path.join(OUT, "result.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    gate("original weights sha256 unchanged at the end", sha(os.path.join(WDIR, "model.safetensors")) == SHA)
    print(f"runtime {time.time() - T0:.0f} s")


def CORPUS_COUNT(C, arm, i):
    return C[arm][:TRACE, i].sum()


ROW76 = "處中上下邊里這那面裡裏頭間前時後"                       # D15's row 76, where-words

if "--write" in sys.argv:
    stage_write()
else:
    CORPUS = {arm: read_corpus(arm) for arm in MODEL}
    if "--sheet" in sys.argv:
        stage_sheet()
    else:
        analysis()
