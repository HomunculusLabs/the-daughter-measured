"""D61 crosscheck: the headline numbers again, with separately written code (no import from analyze.py or readers.py).
Raw bytes by hand, statistics in plain Python, fresh poems from the repositories' own model code with another seed."""
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_num_threads(1)
RUN = os.path.dirname(os.path.abspath(__file__))
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
HERS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
SW, PW = os.path.join(RUN, "tributes/sksq96/model.safetensors"), os.path.join(RUN, "tributes/poeti/poeti.safetensors")
bad = 0


def check(what, mine, theirs, tol):
    global bad
    ok = abs(mine - theirs) <= tol
    bad += not ok
    print(f"{'agree   ' if ok else 'DISAGREE'}  {what}: {mine:.4g} here, {theirs:.4g} in output.txt (tolerance {tol:g})")


def quoted(pattern, k=1):
    m = re.search(pattern, OUT, re.M)
    assert m, pattern
    return float(m.group(k).replace(",", ""))


def header(path):
    b = memoryview(open(path, "rb").read())
    n = int.from_bytes(b[:8], "little")
    h = json.loads(bytes(b[8:8 + n]))
    h.pop("__metadata__", None)
    return h, b, 8 + n


# A: every 4-byte window start is tried, by hashing blocks of 16 consecutive numbers instead of searching whole rows
h, b, o = header(HERS)
at = o + h["descriptors"]["data_offsets"][0]
for name, path, total in (("her own file", HERS, 128), ("S", SW, 0), ("P", PW, 0)):
    _, d, start = header(path)
    d = bytes(d[start:])
    seen = {d[i:i + 64] for i in range(0, len(d) - 63, 4)}
    rows = sum(any(bytes(b[at + 1536 * r + 64 * k:at + 1536 * r + 64 * k + 64]) in seen for k in range(24)) for r in range(128))
    check(f"{name}: rows of our table with any run of 16 numbers in the file", rows, total, 0)
for name, path, want in (("S", SW, 600000), ("P", PW, 600480)):
    hh, _, _ = header(path)
    check(f"{name}: parameters", sum(math.prod(v["shape"]) for v in hh.values()), quoted(rf"parameters: .*?{name} ([\d,]+)"), 0)
    V = 1666 if name == "S" else 1024
    check(f"{name}: tensors with a side as long as its vocabulary", sum(V in v["shape"] for v in hh.values()), 1, 0)

# never read: plain Python on the raw bytes, token id of byte b = 5 + b
hh, d, start = header(PW)
import struct  # noqa: E402
t0 = start + hh["tok_emb.weight"]["data_offsets"][0]
E = [struct.unpack("<96f", d[t0 + 384 * (5 + x):t0 + 384 * (6 + x)]) for x in range(256)]
ids = json.load(open(os.path.join(RUN, "tributes/poeti/poeti_tokenizer.json"), encoding="utf8"))["id_to_bytes"]
assert all(ids[5 + x] == [x] for x in range(256))
imp = [0xC0, 0xC1] + list(range(0xF5, 0x100))
c = [math.fsum(E[x][k] for x in imp) for k in range(96)]


def dist(u, v):
    return 1 - math.fsum(p * q for p, q in zip(u, v)) / math.sqrt(math.fsum(p * p for p in u) * math.fsum(q * q for q in v))


far = [dist(E[x], c) for x in range(256)]
check("Chinese lead bytes: largest distance from the impossible bytes", max(far[0xE4:0xEA]), max(float(x) for x in re.findall(r"E[4-9] (\d\.\de-\d+)", OUT)), 2e-9)
check("nearest printable ASCII byte that was read", min(x for x in far[32:127] if x > 1e-3), quoted(r"the nearest that is farther: ([\d.]+)"), 1e-3)
check("bytes above 7F that were read (C3, A9)", sum(x > 1e-3 for x in far[128:]), 2, 0)


# C2 from the stored poems, with another way of counting and plain Python statistics
def rank(v):
    s = sorted(range(len(v)), key=v.__getitem__)
    out, i = [0.0] * len(v), 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
            j += 1
        for k in range(i, j + 1):
            out[s[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def rho(x, y):
    x, y = rank(x), rank(y)
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))


C = [l.rstrip("\n").split("\t") for l in open(os.path.join(RUN, "concepts.tsv"), encoding="utf8") if l[:1] not in "#\n"]
owner = {w: i for i, r in enumerate(C) for w in r[2].split()}
cfg = json.load(open(os.path.expanduser("~/Projects/daughter-eim1/config.json"), encoding="utf8"))["vocab"]
bt = o + h["bias"]["data_offsets"][0]
bias = struct.unpack("<384f", b[bt:bt + 1536])
low = min(math.exp(x) for x in bias)
true = {ch: round(math.exp(x) / low) - 1 for ch, x in zip(cfg, bias)}
check("her census: total", sum(true.values()), 57330, 0)
her = [sum(true[ch] for ch in r[1]) for r in C]


def concept(texts):
    v = [0] * len(C)
    for t in texts:
        for w in re.split(r"[^a-z']+", t.lower().replace("\u2019", "'")):
            w = re.sub(r"'s$", "", w.strip("'"))
            if w in owner:
                v[owner[w]] += 1
    return v


import gzip  # noqa: E402
v = {t: concept(json.loads(l)["text"] for l in gzip.open(os.path.join(RUN, f"poems-{n}.jsonl.gz"), "rt", encoding="utf8")) for t, n in (("S", "sksq96"), ("P", "poeti"))}
b_out = quoted(r"^b, the two tributes with each other: ([\d.]+)")
check("b, S with P", rho(v["S"], v["P"]), b_out, 6e-4)
rnd = random.Random(7)
for t in "SP":
    check(f"a, {t} with her", rho(v[t], her), quoted(rf"^a, {t} with her: ([\d.]+)"), 6e-4)
    dif = []
    for _ in range(2000):
        q = [rnd.randrange(len(C)) for _ in C]
        x, y, z = [v["S"][i] for i in q], [v["P"][i] for i in q], [her[i] for i in q]
        dif.append(rho(x, y) - rho(x if t == "S" else y, z))
    dif.sort()
    check(f"b - a for {t}: lower end of the interval (2,000 resamples)", dif[50], quoted(rf"^a, {t} with her: .*b - a = \S+ \[([+-][\d.]+),"), 0.025)


# fresh poems by the repositories' own code
def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


torch.manual_seed(4242)
words = json.load(open(os.path.join(RUN, "tributes/sksq96/vocab.json"), encoding="utf8"))
s = module("sm", os.path.join(RUN, "tributes/sksq96/model.py")).Words(len(words))
s.load_state_dict(load_file(SW))
s.eval()
pm = module("pm", os.path.join(RUN, "tributes/poeti/model.py"))
p = pm.PoetiLM(pm.PoetiConfig.from_json(os.path.join(RUN, "tributes/poeti/config.json")))
p.load_state_dict(load_file(PW))
p.eval()


@torch.inference_mode()
def fresh(f, start, n, steps, blocked, stop):
    x = torch.tensor([start] * n)
    for _ in range(steps):
        z = f(x)[:, -1]
        z[:, blocked] = -torch.inf
        x = torch.cat([x, torch.multinomial(z.softmax(-1), 1)], 1)
    return [stop(r[len(start):]) for r in x.tolist()]


def s_text(r):
    k = next((i for i in range(1, len(r)) if r[i] == r[i - 1] == 2), len(r))
    return " ".join(words[i] for i in r[:k])


def p_text(r):
    r = r[:r.index(1)] if 1 in r else r
    return b"".join(bytes(ids[i]) for i in r).decode("utf8", "replace")


fs = concept(sum((fresh(s, [2, 2], 1000, 30, [0, 1], s_text) for _ in range(4)), []))
fp = concept(sum((fresh(lambda x: p(x)[0], [0, 3], 400, 90, [0, 2], p_text) for _ in range(3)), []))
print(f"fresh poems: S 4,000, P 1,200, seed 4242; words on the concepts {sum(fs):,} and {sum(fp):,}")
check("b from fresh poems", rho(fs, fp), b_out, 0.04)
check("a for S from fresh poems", rho(fs, her), quoted(r"^a, S with her: ([\d.]+)"), 0.04)
check("a for P from fresh poems", rho(fp, her), quoted(r"^a, P with her: ([\d.]+)"), 0.04)
check("her weights unchanged (1 = yes)", hashlib.sha256(open(HERS, "rb").read()).hexdigest() == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90", 1, 0)
print("crosscheck.py: ALL AGREE" if not bad else f"crosscheck.py: {bad} DISAGREE")
sys.exit(bool(bad))
