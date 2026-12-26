"""Verify D59: derive the results again with separate code (raw weight bytes, own forward pass, html.parser, exact
formula instead of random lists) and compare them with output.txt.   python verify.py | tee verify.txt
Exits non-zero on any failure. Shares only PREREG.md (poem, controls) and daughter.generate (ritual poem) with analyze.py."""
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
from html.parser import HTMLParser

sys.dont_write_bytecode = True
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
import torch  # noqa: E402

torch.set_num_threads(1)
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
ROOT = os.path.expanduser("~/Projects/daughter-eim1")
WF = os.path.join(ROOT, "weights/daughter-eim1/model.safetensors")
SRC = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Sources/openai/openai-retrospective.html")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
PRE = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


def said(pattern):
    """all groups of the first match in output.txt, as numbers"""
    mt = re.search(pattern, OUT, re.M)
    assert mt, "not in output.txt: " + pattern
    return [float(x.replace(",", "")) for x in mt.groups()]


digest = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
raw = open(WF, "rb").read()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
check("weights sha256 at the start", digest(raw) == SHA)
check("PREREG above 'Deviations' as registered", digest(PRE.split("\n## Deviations\n")[0].encode()) == "274dd57adf318fd7650460a2f65ceeaa2924915b659f37e19bf7cc02bfee9921")
first = open(os.path.join(RUN, "output-first-run.txt"), encoding="utf8").read()
end = "END OF THE PREREGISTERED PART"
check("registered part of output.txt byte-identical to the first run", OUT.split(end)[0] == first.split(end)[0])

# --- weights and counts from the raw bytes
hl = struct.unpack("<Q", raw[:8])[0]
head = json.loads(raw[8:8 + hl])
VOCAB = json.load(open(os.path.join(ROOT, "weights/daughter-eim1/config.json"), encoding="utf8"))["vocab"]
AT = {c: i for i, c in enumerate(VOCAB)}


def tensor(name):
    a, b = head[name]["data_offsets"]
    assert head[name]["dtype"] == "F32"
    buf = raw[8 + hl + a:8 + hl + b]
    return torch.tensor(struct.unpack(f"<{len(buf) // 4}f", buf), dtype=torch.float64).view(head[name]["shape"])


W = {k: tensor(k) for k in head if k != "__metadata__"}
cnt = [round(57714 * math.exp(x) / 384) - 1 for x in W["bias"][5].tolist()]
check("counts: total 57,330, `~` 1,689, smallest 0", (sum(cnt), cnt[0], min(cnt)) == (57330, 1689, 0))
isha = lambda c: "\u4e00" <= c <= "\u9fff"  # noqa: E731


# --- the passage, with another parser
class Quote(HTMLParser):
    def __init__(self):
        super().__init__()
        self.on, self.span, self.found = False, 0, []

    def handle_starttag(self, tag, attrs):
        if tag == "blockquote":
            self.on, self.span = True, 0
        elif self.on and tag == "span":
            self.span += 1
        elif self.on and tag == "div":
            self.on = False

    def handle_data(self, data):
        if self.on and self.span == 1:
            self.found.append(data)

    def handle_endtag(self, tag):
        if tag == "blockquote":
            self.on = False


q = Quote()
q.feed(open(SRC, encoding="utf8").read())
poem_ = next(x for x in q.found if x.startswith("一寸金"))
block = lambda tag: PRE.split("```" + tag + "\n")[1].split("\n```")[0]  # noqa: E731
check("passage in PREREG = quotation on the page (html.parser)", poem_ == block("passage"))
split = lambda t: [x.split("\n", 1)[1].strip("\n") for x in ("\n" + t).split("\n#")[1:]]  # noqa: E731
CON, SAM = split(block("controls")), split(block("samewords"))
check("20 controls, 10 same-word poems", (len(CON), len(SAM)) == (20, 10))


def times(t):
    d = {}
    for c in t:
        d[c] = d.get(c, 0) + 1
    return d


# --- F and its power
def short(t):
    d = times(t)
    return [c for c in d if c in AT and cnt[AT[c]] < d[c]] + ["＊"] * (sum(k for c, k in d.items() if c not in AT) > cnt[1])


N = times(poem_)
KNOWN = [c for c in N if isha(c) and c in AT]
check("F holds, nothing falls short", not short(poem_) and "falling short: none; F HOLDS (29 of 29" in OUT)
check("unknown to her: 拿 3, 燒 2, 透 1", {c: N[c] for c in N if c not in AT} == {"拿": 3, "燒": 2, "透": 1})
rows = re.findall(r"^   (\S)   +(\d+)   +(\d+)   +([\d,]+)   +([\d.]+)%   +([\d,]+)   no$", OUT, re.M)
check("table of F, 29 rows", len(rows) == 29 and all(
    (int(a), int(b), int(c.replace(",", "")), int(e.replace(",", ""))) == (AT[h], N[h], cnt[AT[h]], cnt[AT[h]] - N[h]) and abs(float(d) - 100 * N[h] / cnt[AT[h]]) < 0.0051
    for h, a, b, c, d, e in ((x[0].replace("⏎", "\n"), *x[1:]) for x in rows)))
check("no single character could show the poem", all(N[c] < 2 * math.sqrt(cnt[AT[c]]) for c in N if c in AT))
check("eight rare characters, all with room for the poem", sorted(cnt[AT[c]] for c in KNOWN if cnt[AT[c]] <= 50) == [13, 15, 17, 20, 21, 25, 37, 42])
check("room for 5 copies", min(cnt[AT[c]] // N[c] for c in KNOWN) == said(r"has room for: (\d+)")[0])
check("(a) 20 of 20 controls pass", sum(not short(c) for c in CON) == 20 and "20 of 20 pass" in OUT)
own = [x for f in ("corpus.txt", "corpus-fresh.txt") for x in open(os.path.join(LANE, "runs/20261224-wave2-D15", f), encoding="utf8").read().split("\n") if x]
size = sum(N[c] for c in KNOWN)
check("(b) her own poems", size == 52 and sum(not short([c for c in x if isha(c)][:size]) for x in own) == said(r"are shorter\): ([\d,]+) pass")[0])
hv = [cnt[i] for i, c in enumerate(VOCAB) if isha(c)]
exact = 1.0
for k, need in enumerate(sorted((N[c] for c in KNOWN), reverse=True)):    # the stricter the need, the smaller the set: sets are nested
    exact *= (sum(x >= need for x in hv) - k) / (len(hv) - k)
mc = said(r"multiplicities: [\d,]+ pass = ([\d.]+)")[0]
check(f"(c) random lists: exact {exact:.4f} against {mc} drawn (4 standard errors allowed)", abs(exact - mc) < 4 * math.sqrt(exact * (1 - exact) / 1e5))

# --- D in plain Python
tail = [i for i in range(128, 384) if isha(VOCAB[i])]
mine = [AT[c] for c in KNOWN if AT[c] >= 128]
rest = [i for i in tail if i not in mine]


def nearest(i, k):
    return sorted([j for j in rest if j != i], key=lambda j: (abs(i - j), j))[:k]


def off(i):
    z = sorted(cnt[j] for j in nearest(i, 10))
    return cnt[i] - (z[4] + z[5]) / 2, (z[4] + z[5]) / 2


res = {i: off(i) for i in tail}


def ln(x, noise, lev):
    ker = math.fsum(math.exp(-(x - r) ** 2 / 2) for r in noise) / len(noise) / math.sqrt(2 * math.pi)
    return math.log(0.95 * ker + (0.05 / (2 * (lev + 10)) if abs(x) <= lev + 10 else 0) + 1e-300)


NOISE = {i: [res[j][0] for j in nearest(i, 60)] for i in mine}
ll = [math.fsum(ln(res[i][0] - h * N[VOCAB[i]], NOISE[i], res[i][1]) for i in mine) for h in (-1, 0, 1)]
check("D: three log-likelihoods", all(abs(a - b) < 0.00051 for a, b in zip(ll, said(r"^log-likelihood: DROPPED (\S+)   SAME (\S+)   ADDED (\S+)$"))))
check(f"D: DROPPED leads SAME by {math.exp(ll[0] - ll[1]):.2f}", abs(math.exp(ll[0] - ll[1]) - said(r"ahead of SAME by a factor of ([\d.]+)")[0]) < 0.0051)
random.seed(59)
cal = {h: [0, 0, 0] for h in (-1, 0, 1)}
memo, strong, R = {}, 0, 6000
for h in cal:
    for _ in range(R):
        t = [0.0, 0.0, 0.0]
        for i in mine:
            j = random.randrange(60)
            if (i, j, h) not in memo:
                left = NOISE[i][:j] + NOISE[i][j + 1:]
                memo[i, j, h] = [ln(NOISE[i][j] + (h - g) * N[VOCAB[i]], left, res[i][1]) for g in (-1, 0, 1)]
            t = [a + b for a, b in zip(t, memo[i, j, h])]
        o = sorted(range(3), key=lambda a: -t[a])
        if t[o[0]] - t[o[1]] >= math.log(10):
            cal[h][o[0]] += 1
        strong += h == 0 and t[0] - t[1] >= ll[0] - ll[1]
for h, nm in ((-1, "DROPPED"), (0, "SAME"), (1, "ADDED")):
    want = said(rf"^   true {nm} +([\d.]+) +([\d.]+) +([\d.]+) ")
    check(f"D: calibration row {nm} with other random numbers {[round(x / R, 3) for x in cal[h]]}", all(abs(x / R - w) < 0.035 for x, w in zip(cal[h], want)))
call_ok = cal[-1][0] / R >= 0.5 and max(cal[0][0], cal[1][0]) / R <= 0.05
check("D: the call counts by the registered bars", call_ok and "\nD: DROPPED\n" in OUT)
check(f"D: as strong with the poem in both texts, {strong / R:.4f}", abs(strong / R - said(r"one by one: as strong as the poem's ([\d.]+)")[0]) < 0.005)


# --- L with an own forward pass
def norm(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


EMB = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
UNE = (W["output.word"] + W["output.meaning"] @ W["descriptors"])


def att(x, name, pos):
    T = len(x)
    qv, kv = x @ W[name + ".q"].T, x @ W[name + ".k"].T
    prev = torch.cat([torch.zeros(1, 64, dtype=torch.float64), kv[:-1, :64]])      # half of each key comes from the character before
    s = qv @ torch.cat([prev, kv[:, 64:]], 1).T / math.sqrt(128) + W[f"position.{pos}"][:T, :T]
    return s + torch.triu(torch.full((T, T), -math.inf, dtype=torch.float64), 1)


def forward(ids):
    x = EMB[ids]
    for layer in (0, 1):
        h = norm(x)
        x = x + sum(torch.softmax(att(h, f"layers.{layer}.heads.{k}", k), 1) @ (h @ W[f"layers.{layer}.heads.{k}.v"].T) @ W[f"layers.{layer}.heads.{k}.o"].T for k in (0, 1))
        x = x + torch.clamp(norm(x) @ W[f"layers.{layer}.first"].T, min=0) @ W[f"layers.{layer}.second"].T
    x = norm(x)
    j = torch.softmax(torch.cat([x @ UNE + W["bias"][:len(ids)], att(x, "pointer", 2)], 1), 1)
    voc, both = j[:, :384], j[:, :384].clone()
    for t, i in enumerate(ids):
        both[:, i] += j[:, 384 + t]
    return both, voc / voc.sum(1, keepdim=True)


def lift(text, plain=False):
    ids = [0] + [AT.get(c, 1) for c in text]
    both, voc = forward(ids)
    use = [t for t in range(1, len(ids)) if ids[t] > 1 and isha(VOCAB[ids[t]]) and not (plain and ids[t] in ids[:t])]
    return sum(math.log(float((voc if plain else both)[t - 1, ids[t]])) - math.log((cnt[ids[t]] + 1) / 57714) for t in use) / len(use)


lay = {"blank lines as printed": lambda t: t, "single line breaks": lambda t: t.replace("\n\n", "\n"), "`~` between stanzas": lambda t: t.replace("\n\n", "~")}
for nm, f in lay.items():
    a = [lift(f(c)) for c in CON]
    x = lift(f(poem_))
    w = said(rf"^  {re.escape(nm)} +controls: surprise \S+ nats, lift mean (\S+), range (\S+) to (\S+);   the poem: surprise \S+, lift (\S+), controls at or above it (\d+)")
    check(f"L, {nm}: poem {x:+.3f}, controls {sum(a) / 20:+.3f}, highest {max(a):+.3f}", all(abs(p - q_) < 0.00051 for p, q_ in zip((sum(a) / 20, min(a), max(a), x, sum(y >= x for y in a)), w)))
f = lay["single line breaks"]
for nm, pl in (("as registered", False), ("both", True)):
    x, a, b = lift(f(poem_), pl), [lift(f(c), pl) for c in CON], [lift(f(c), pl) for c in SAM]
    w = said(rf"^{nm} +(\S+) +(\S+) +(\S+) +\S+ +(\S+) +(\S+) +(\d+) ")
    check(f"L, {nm}: above all 20 controls and all 10 same-word poems", max(a) < x > max(b) and all(
        abs(p - q_) < 0.00051 for p, q_ in zip((x, sum(a) / 20, max(a), sum(b) / 10, max(b), sum(y >= x for y in b)), w)))

# --- verdict, ritual, index line
rule = "MISMATCH" if short(poem_) or (ll[0] - max(ll[1:]) >= math.log(10) and call_ok) else "other"
check("verdict by the registered rules: MISMATCH", rule == "MISMATCH" and "\nverdict: MISMATCH\n" in OUT)
sys.path.insert(0, ROOT)
from daughter import Daughter  # noqa: E402
check("poem.txt = seed 20261225, temperature 0.85, 80 characters", open(os.path.join(RUN, "poem.txt"), encoding="utf8").read() ==
      Daughter.load(os.path.dirname(WF)).generate("~", 80, temperature=0.85, seed=20261225) + "\n")
line = open(os.path.join(RUN, "index_line.txt"), encoding="utf8").read()
check("index_line.txt is one line", line.count("\n") == 1 and line.startswith("- 2026-12-25 [["))
body = re.sub(r"\bD\d\d\b|runs/\S+|\[\[.*?\]\]", " ", line.split(" ", 2)[2])
for x in sorted(set(re.findall(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?%?", body))):
    x = x.rstrip(",")
    check(f"index line number {x} stands in output.txt", re.search(r"(?<![\d.,])[-+]?" + re.escape(x) + r"(?![\d%]|[.,]\d)", OUT) is not None)
check("weights sha256 at the end", digest(open(WF, "rb").read()) == SHA)
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
