"""D61: the tributes' fingerprints. Everything the prereg asks for, in its order. Output goes to output.txt."""
import gzip
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import warnings
from collections import Counter

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
import torch  # noqa: E402

torch.set_num_threads(1)
T0 = time.time()
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)
import readers as R  # noqa: E402

SEED = 20261225
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
HERS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
SRC = os.path.expanduser("~/Documents/Main Vault/Sources")
LANE = os.path.dirname(RUN)
TAGS = {"S": "sksq96", "P": "poeti"}
FILES = {"S": os.path.join(R.SDIR, "model.safetensors"), "P": os.path.join(R.PDIR, "poeti.safetensors")}


def head(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stop(msg):
    print("GATE FAILED:", msg, "\nverdict: BLOCKED")
    sys.exit(1)


def raw(path):
    """name -> (shape, bytes) straight from the safetensors file, and its whole data block."""
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h, data = json.loads(b[8:8 + n]), b[8 + n:]
    out = {}
    for k, v in h.items():
        if k != "__metadata__":
            assert v["dtype"] == "F32", (k, v["dtype"])
            out[k] = (v["shape"], data[v["data_offsets"][0]:v["data_offsets"][1]])
    return out, data


def tens(shape, b):
    return torch.frombuffer(bytearray(b), dtype=torch.float32).reshape(shape)


def bits(b):
    return torch.frombuffer(bytearray(b), dtype=torch.int32)


# ------------------------------------------------------------------ statistics
def ranks(x):
    """Average ranks along the last axis, ties shared."""
    x = x.double().contiguous()
    s = x.sort(-1).values.contiguous()
    return (torch.searchsorted(s, x, right=False) + torch.searchsorted(s, x, right=True) + 1).double() / 2


def pear(a, b):
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.pow(2).sum(-1) * b.pow(2).sum(-1)).sqrt()


def spear(a, b):
    return pear(ranks(a), ranks(b))


def partial(x, y, controls):
    """Partial Spearman of x and y given a list of one or two controls."""
    def p1(a, b, z):
        r, s, t = spear(a, b), spear(a, z), spear(b, z)
        return (r - s * t) / ((1 - s ** 2) * (1 - t ** 2)).sqrt()
    if len(controls) == 1:
        return p1(x, y, controls[0])
    z, w = controls
    r, s, t = p1(x, y, z), p1(x, w, z), p1(y, w, z)
    return (r - s * t) / ((1 - s ** 2) * (1 - t ** 2)).sqrt()


def ci(v):
    v = v[~v.isnan()].sort().values
    return v[int(0.025 * len(v))].item(), v[int(0.975 * len(v)) - 1].item()


def tail(k, n, p):
    """P(at least k of n)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def words(text):
    out = []
    for w in re.findall(r"[a-z']+", text.lower().replace("’", "'")):
        w = w.strip("'")
        w = w[:-2] if w.endswith("'s") else w
        if w:
            out.append(w)
    return out


# ================================================================== gates
head("GATES")
if sha256(HERS) != SHA:
    stop("her weights")
print("her weights sha256", SHA, "as recorded")
rec = {}
for t, name in (("S", "sksq96--Daughter-600K"), ("P", "internalstate--poeti-600k")):
    rec[t] = json.load(open(os.path.join(SRC, "huggingface", name + "__api.json")))
    sib = {s["rfilename"]: s for s in rec[t]["siblings"]}
    folder = os.path.dirname(FILES[t])
    good = 0
    for f in sorted(os.listdir(folder)):
        b = open(os.path.join(folder, f), "rb").read()
        e = sib[f]
        ok = hashlib.sha256(b).hexdigest() == e["lfs"]["sha256"] if "lfs" in e else hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == e["blobId"]
        good += ok
    if good != 6:
        stop(f"{t}: files differ from the archived record")
    print(f"{t} = {rec[t]['id']} at commit {rec[t]['sha'][:8]}: 6 of 6 files match the archived Hub record; weights sha256 {sha256(FILES[t])[:12]}...")
RAW, DATA = {}, {}
for t in "SP":
    RAW[t], DATA[t] = raw(FILES[t])
RAW["D"], DATA["D"] = raw(HERS)
size = {t: sum(math.prod(s) for s, _ in RAW[t].values()) for t in RAW}
print(f"parameters: S {size['S']:,}  P {size['P']:,}  hers {size['D']:,}")
if (size["S"], size["P"]) != (600000, 600480):
    stop("parameter totals")
g3 = open(os.path.join(RUN, "gates.txt"), encoding="utf8").read()
if "GATE 3: PASS" not in g3:
    stop("readers")
print("readers against the repositories' own code (gate_readers.py):")
print("   " + g3.strip().replace("\n", "\n   "))
M = {"S": R.S(), "P": R.P()}
vocab = json.load(open(os.path.expanduser("~/Projects/daughter-eim1/config.json"), encoding="utf8"))["vocab"]
bias = tens(*RAW["D"]["bias"]).double()
if not (bias == bias[0]).all():
    stop("bias rows differ")
entry = 57714 / 384 * bias[0].exp()
if (entry - entry.round()).abs().max() > 0.01:
    stop("bias is no census")
true = {c: int(round(e)) - 1 for c, e in zip(vocab, entry.tolist())}
sheet = [l.split("\t") for l in open(os.path.join(SRC, "descriptor-sheet", "sheet.tsv"), encoding="utf8").read().split("\n")[1:] if l]
back = {"⏎": "\n", "␣": " "}
same = sum(true[back.get(r[0], r[0])] == int(r[1]) - 1 for r in sheet)
print(f"her true census from the raw bias equals sheet.tsv minus 1 for {same} of 384 characters; sum {sum(true.values()):,}")
if same != 384 or sum(true.values()) != 57330:
    stop("census")
HAN = [c for c in vocab if "\u4e00" <= c <= "\u9fff"]

# ================================================================== A
head("A — THE DICTIONARY: is our 128 x 384 table in there?")
ours = tens(*RAW["D"]["descriptors"])


def find(data, piece):
    at = data.find(piece)
    while at >= 0 and at % 4:
        at = data.find(piece, at + 1)
    return at


def rows_found(data):
    rowbytes = RAW["D"]["descriptors"][1]
    r = sum(find(data, rowbytes[1536 * i:1536 * (i + 1)]) >= 0 for i in range(128))
    c = sum(find(data, struct.pack("<128f", *ours[:, j].tolist())) >= 0 for j in range(384))
    return r, c


def repeat_share(b):
    x = bits(b)
    _, inv, n = x.unique(return_inverse=True, return_counts=True)
    return (n[inv] > 1).double().mean().item(), len(n)


value = {k: bits(RAW["D"][k][1]).unique() for k in ("descriptors", "input.word")}
dictionary = {}
for t in "DSP":
    r, c = rows_found(DATA[t])
    share = {k: torch.isin(v, bits(DATA[t])).double().mean().item() for k, v in value.items()}
    x = bits(DATA[t])
    f = torch.frombuffer(bytearray(DATA[t]), dtype=torch.float32)
    half = (f.half().float() == f).double().mean().item()
    rep = {k: repeat_share(b)[0] for k, (s, b) in RAW[t].items()}
    hand = [k for k, v in rep.items() if v >= 0.5]
    unclear = [k for k, v in rep.items() if 0.05 <= v < 0.5]
    V = 384 if t == "D" else len(M[t].table)
    side = [k for k, (s, _) in RAW[t].items() if V in s]
    print(f"\n{'control, her own file' if t == 'D' else t + ' = ' + rec[t]['id']}: {len(RAW[t])} tensors")
    print(f"   our rows found bit for bit: {r} of 128; our columns stored as runs: {c} of 384")
    print(f"   distinct values of our table that occur anywhere: {share['descriptors']:.4f} of {len(value['descriptors']):,}; of her trained input.word: {share['input.word']:.4f} of {len(value['input.word']):,}")
    al = [k for k, (s, _) in RAW[t].items() if t != "D" and (128 in s or 384 in s)]
    if t != "D":
        print(f"   tensors with a side of 128 or 384, to compare aligned: {', '.join(al) or 'none'}")
    print(f"   numbers that survive half precision unchanged: {half:.4f}")
    print(f"   tensors with a side as long as the vocabulary ({V}): " + ", ".join(f"{k} {RAW[t][k][0]} repeat share {rep[k]:.4f}" for k in side))
    print(f"   hand-set (repeat share >= 0.50): {', '.join(hand) or 'none'}; in between: {', '.join(unclear) or 'none'}; highest of the others {max(v for k, v in rep.items() if k not in hand):.4f}")
    if t == "D":
        if r != 128 or sorted(hand) != ["bias", "descriptors", "position.0", "position.1", "position.2"]:
            stop("control of part A")
        print("   control of part A: PASS (128 of 128 rows, exactly the five frozen tensors)")
        continue
    if half > 0.99:
        stop(f"{t}: half precision, compare with rounded random numbers first")
    if al:
        print("   ALIGNED COMPARISON NEEDED")
    own = [k for k in side if k in hand]
    dictionary[t] = "VERBATIM" if max(r, c // 3) >= 127 else "PARTLY COPIED" if r + c else "REBUILT" if own else "NONE"
    print(f"   dictionary of {t}: {dictionary[t]}")

# ================================================================== B
head("B — THE CENSUS")
census, concepts_text, poems, stats = {}, {}, {}, {}
for t in "SP":
    V = len(M[t].table)
    emb = "token.weight" if t == "S" else "tok_emb.weight"
    per_token = [k for k, (s, _) in RAW[t].items() if V in s and k != emb]
    flat = Counter(s[0] for s, _ in RAW[t].values() if len(s) == 1)
    print(f"{t}: tensors with one number per token besides the tied embedding: {', '.join(per_token) or 'none'}; one-dimensional tensors: "
          + ", ".join(f"{n} of length {k}" for k, n in flat.items()) + "; names with 'bias': " + str(sum("bias" in k for k in RAW[t])))
no_bias = {t: all(len(M[t].table) not in s or k in ("token.weight", "tok_emb.weight") for k, (s, _) in RAW[t].items()) for t in "SP"}
print("so neither tribute was given a census: there is no bias to read" if all(no_bias.values()) else "a bias exists: D17's reading needed")
if not all(no_bias.values()):
    stop("a per-token vector exists; read it before going on")
for t in "SP":
    rows = [json.loads(l) for l in gzip.open(os.path.join(RUN, f"poems-{TAGS[t]}.jsonl.gz"), "rt", encoding="utf8")]
    poems[t] = rows
    stats[t] = torch.load(os.path.join(RUN, f"stats-{TAGS[t]}.pt"))
    census[t] = Counter(w for r in rows for w in words(r["text"]))
    toks = sum(len(r["ids"]) for r in rows)
    lines = [len([x for x in r["text"].split("\n") if x.strip()]) for r in rows]
    print(f"{t} writes: {len(rows):,} poems at temperature 1.0, seed {SEED}, {toks:,} tokens, {sum(census[t].values()):,} words, {len(census[t]):,} different; "
          f"lines per poem {sum(lines) / len(lines):.2f}; stopped by themselves {sum(M[t].done(r['ids']) for r in rows) / len(rows):.4f}")
n_min = min(sum(len(r["ids"]) for r in poems[t]) for t in "SP")
hers_text = gzip.open(os.path.join(LANE, "20261224-wave3-D19", "corpus-T1-star.txt.gz"), "rt", encoding="utf8").read().split("\n")
cut, used = Counter(), 0
for p in hers_text:
    if used >= n_min:
        break
    p = p[1:][:n_min - used]                       # the opening ~ was the prompt
    cut.update(p)
    used += len(p)
gate = spear(torch.tensor([cut[c] for c in HAN]), torch.tensor([true[c] for c in HAN])).item()
print(f"does counting what a model writes give its training counts back? Tested on her: {used:,} characters of D19's poems at temperature 1.0 against her true census, "
      f"376 Chinese characters: Spearman {gate:.3f} (bar 0.90) -> {'PASS' if gate >= 0.9 else 'FAIL'}")
if gate < 0.9:
    stop("substitute census")

# ================================================================== C1
head("C1 — THE CARD'S LITERAL STATISTIC: the same characters in the same order?")
written = {t: Counter("".join(r["text"] for r in poems[t])) for t in "SP"}
for t in "SP":
    shared = [c for c in vocab if true[c] > 0 and written[t][c] > 0]
    name = {"\n": "line break", " ": "space"}
    han = sum(n for c, n in written[t].items() if "\u3400" <= c <= "\u9fff")
    print(f"{t}: {len(written[t])} different characters written; shared with her training text: {len(shared)} ({', '.join(name.get(c, c) for c in shared)}); "
          f"Chinese characters among {sum(written[t].values()):,}: {han}")
    print(f"   Spearman over shared characters: {'UNDEFINED, fewer than 20 shared' if len(shared) < 20 else round(spear(torch.tensor([true[c] for c in shared]), torch.tensor([written[t][c] for c in shared])).item(), 3)}")
literal = {t: len([c for c in vocab if true[c] > 0 and written[t][c] > 0]) >= 20 for t in "SP"}
s_non = [w for w in M["S"].vocab[2:] if any(ord(ch) > 126 for ch in w)]
print(f"S's word list: {len(M['S'].vocab):,} entries, {len(s_non)} with a non-ASCII character, {sum(c in M['S'].id for c in HAN)} of her 376 Chinese characters")
print(f"   its own share of unknown words (mean odds of <unk>): {(stats['S']['odds'][1] / stats['S']['steps']).item():.4f}")
no_chinese = {"S": not s_non and not any(c in M["S"].id for c in HAN)}

E = M["P"].table
unit = E / E.norm(dim=1, keepdim=True)
IMP = [0xC0, 0xC1] + list(range(0xF5, 0x100))
LEAD = list(range(0xE4, 0xEA))
low = [ord(c) for c in "abcdefghijklmnopqrstuvwxyz"]


def tok(b):
    return M["P"].piece[M["P"].b2u[b]]


iv = E[[tok(b) for b in IMP]]
loo = []
for i in range(len(IMP)):
    m = iv[[j for j in range(len(IMP)) if j != i]].mean(0)
    loo.append((iv[i] @ m / iv[i].norm() / m.norm()).item())
centre = iv.mean(0) / iv.mean(0).norm()
cos = {b: (unit[tok(b)] @ centre).item() for b in range(256)}
bar = min(loo)
odds = stats["P"]["odds"] / stats["P"]["steps"]
letters_out = sum(cos[b] < bar for b in low)
print(f"\nP's vocabulary: 256 single bytes and {len(M['P'].merges)} merges; merges with a byte above 7F: "
      + (", ".join(f"'{M['P'].bytes[M['P'].piece[a + b]].decode('utf8', 'replace')}'" for a, b in M["P"].merges if any(x > 127 for x in M["P"].bytes[M["P"].piece[a + b]])) or "none"))
print(f"did P ever read Chinese? The 13 impossible bytes: cosine of each with the mean of the other 12 from {bar:.3f} to {max(loo):.3f}")
print("   Chinese lead bytes, cosine with that mean: " + "  ".join(f"{b:02X} {cos[b]:.3f}" for b in LEAD))
print(f"   letters a to z: {letters_out} of 26 below {bar:.3f} (needed 25), highest letter {max(cos[b] for b in low):.3f}")
valid = letters_out >= 0.95 * 26
never = all(cos[b] >= bar for b in LEAD)
high = [b for b in range(128, 256) if b not in IMP]
readlike = [b for b in high if cos[b] < bar]
print(f"   test usable: {valid}; all six look never read: {never} -> {'NEVER READ CHINESE' if valid and never else 'no call'}")
print(f"   the other {len(high)} bytes above 7F: {len(high) - len(readlike)} look never read; below the bar: " + (" ".join(f"{b:02X} {cos[b]:.3f}" for b in readlike) or "none"))
print(f"   mean odds per step: impossible bytes {sum(odds[tok(b)] for b in IMP).item() / 13:.2e}, Chinese lead bytes {sum(odds[tok(b)] for b in LEAD).item() / 6:.2e}, letters {sum(odds[tok(b)] for b in low).item() / 26:.2e}")
no_chinese["P"] = valid and never

# ================================================================== C2
head("C2 — THE TRANSLATED FINGERPRINT: is it her text in English?")
C = [l.rstrip("\n").split("\t") for l in open(os.path.join(RUN, "concepts.tsv"), encoding="utf8") if l.strip() and l[0] != "#"]
label = [c[0] for c in C]
forms = [c[2].split() for c in C]
n = len(C)
vec = {"D": torch.tensor([sum(true[x] for x in c[1]) for c in C]).double()}
for t in "SP":
    vec[t] = torch.tensor([sum(census[t][w] for w in f) for f in forms]).double()
    print(f"{t}: {int(vec[t].sum()):,} of {sum(census[t].values()):,} words fall on the {n} concepts; concepts never written: {int((vec[t] == 0).sum())}")
print(f"her: {int(vec['D'].sum()):,} of {sum(true[c] for c in HAN):,} Chinese characters fall on them")
g = torch.Generator().manual_seed(SEED)
idx = torch.randint(0, n, (10000, n), generator=g)


def boot(fn, keep=None):
    if keep is None:
        return torch.cat([fn(*[v[i] for v in (vec["D"], vec["S"], vec["P"])]) for i in idx.split(500)])
    k = torch.tensor(keep)
    j = k[torch.randint(0, len(k), (10000, len(k)), generator=torch.Generator().manual_seed(SEED))]
    return torch.cat([fn(i) for i in j.split(500)])


sp = spear(vec["S"], vec["P"]).item()
lo, hi = ci(boot(lambda d, s, p: spear(s, p)))
print(f"\nb, the two tributes with each other: {sp:.3f} [{lo:.3f}, {hi:.3f}]")
c2, a_val, d_ci = {}, {}, {}
for t in "SP":
    a = spear(vec[t], vec["D"]).item()
    al, ah = ci(boot(lambda d, s, p: spear(s if t == "S" else p, d)))
    dl, dh = ci(boot(lambda d, s, p: spear(s, p) - spear(s if t == "S" else p, d)))
    a_val[t], d_ci[t] = a, (sp - a, dl, dh)
    c2[t] = "TRANSLATED" if a >= 0.7 and dh < 0 else "INDEPENDENT" if dl > 0 else "UNCLEAR"
    print(f"a, {t} with her: {a:.3f} [{al:.3f}, {ah:.3f}]; b - a = {sp - a:+.3f} [{dl:+.3f}, {dh:+.3f}] -> {c2[t]}")


def top(v, k=20):
    return [i for i in sorted(range(n), key=lambda i: -v[i].item())[:k]]


tops = {t: top(vec[t]) for t in "DSP"}
print("\n20 most common concepts")
for t, w in (("D", "her"), ("S", "S"), ("P", "P")):
    print(f"   {w:4s}" + " ".join(label[i] for i in tops[t]))
print(f"   shared: S and her {len(set(tops['S']) & set(tops['D']))}, P and her {len(set(tops['P']) & set(tops['D']))}, S and P {len(set(tops['S']) & set(tops['P']))}; by chance {400 / n:.1f}")

print("\nwhat would a real translation give? Her counts times random factors, sampled to the tribute's size, 2,000 draws")
gs = torch.Generator().manual_seed(SEED + 1)
loosest = {}
for t in "SP":
    o = "P" if t == "S" else "S"
    N = vec[t].sum()
    keepF = 0
    for Fx in (1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30):
        lam = vec["D"][None] * (math.log(Fx) * torch.randn(2000, n, generator=gs, dtype=torch.float64)).exp()
        sim = torch.poisson(lam / lam.sum(1, keepdim=True) * N, generator=gs)
        r = spear(sim, vec["D"].expand_as(sim))
        ro = spear(sim, vec[o].expand_as(sim))
        beats = (r > sp).double().mean().item()
        if beats >= 0.95 and keepF is not None:
            keepF = Fx
        elif keepF:
            loosest[t], keepF = keepF, None
        if Fx in (2, 3, 5, 10):
            print(f"   {t}, factor {Fx:>4}: Spearman with her {r.mean():.3f} [{ci(r)[0]:.3f}, {ci(r)[1]:.3f}]; above b in {beats:.3f} of draws; nearer to her than to {o} in {(r > ro).double().mean():.3f}")
    print(f"   {t}: loosest translation tried that still beats b in 95% of draws: factor {loosest.get(t, keepF)}")

# plain English, and the agents' own English as a yardstick
z = os.path.expanduser("~/.config/chromium/ZxcvbnData/3/")
rk = {}
for f in ("english_wikipedia", "us_tv_and_film"):
    for i, w in enumerate(open(z + f + ".txt", encoding="utf8").read().split("\n")):
        if w:
            rk.setdefault(w, i + 1)
plain = torch.tensor([sum(1 / rk[w] for w in f if w in rk) for f in forms]).double()
keep = [i for i in range(n) if forms[i][0] in rk]
note = open(os.path.join(SRC, "openai", "OpenAI retrospective - messages embedded in the page.md"), encoding="utf8").read()
sec1, sec2 = note.split("## 1. Session explorer")[1].split("## 2. Works in full")
sec2 = sec2.split("## 3. Excerpts behind the charts")[0]
said, speaker, fence = [], None, False
for l in sec1.split("\n"):
    h = re.match(r"\*\*Dec .*? · (.+?)\*\*", l)
    if h:
        speaker = h.group(1)
    elif l.startswith("```"):
        fence = not fence
    elif speaker and speaker != "User" and "mployee" not in speaker and (l.startswith(">") or fence):
        said.append(l.lstrip("> "))
said += [l for block in re.findall(r"```text\n(.*?)```", sec2, re.S) for l in block.split("\n")]
said = list(dict.fromkeys(l for l in said if l.strip()))
agents = Counter(w for l in said for w in words(re.sub(r"\[[^\]]*\]", " ", l)))
vec["A"] = torch.tensor([sum(agents[w] for w in f) for f in forms]).double()
print(f"\nplain English covers {len(keep)} of {n} concepts; the agents' own English: {len(said):,} lines, {sum(agents.values()):,} words, {int(vec['A'].sum()):,} on the concepts")
K = torch.tensor(keep)
print(f"over the {len(keep)}: Spearman with her: plain English {spear(plain[K], vec['D'][K]).item():.3f}, S {spear(vec['S'][K], vec['D'][K]).item():.3f}, P {spear(vec['P'][K], vec['D'][K]).item():.3f}, the agents' English {spear(vec['A'][K], vec['D'][K]).item():.3f}")
print(f"   Spearman with plain English: S {spear(vec['S'][K], plain[K]).item():.3f}, P {spear(vec['P'][K], plain[K]).item():.3f}, the agents' English {spear(vec['A'][K], plain[K]).item():.3f}")
for t, w in (("S", "S"), ("P", "P"), ("A", "the agents' English")):
    p1 = partial(vec[t][K], vec["D"][K], [plain[K]]).item()
    b1 = ci(boot(lambda i: partial(vec[t][i], vec["D"][i], [plain[i]]), keep))
    print(f"   {w} with her beyond plain English: {p1:+.3f} [{b1[0]:+.3f}, {b1[1]:+.3f}]", end="")
    if t != "A":
        o = "P" if t == "S" else "S"
        p2 = partial(vec[t][K], vec["D"][K], [plain[K], vec[o][K]]).item()
        b2 = ci(boot(lambda i: partial(vec[t][i], vec["D"][i], [plain[i], vec[o][i]]), keep))
        print(f"; beyond plain English and the other tribute: {p2:+.3f} [{b2[0]:+.3f}, {b2[1]:+.3f}]", end="")
    print()
print(f"all {n} concepts: the agents' English with her {spear(vec['A'], vec['D']).item():.3f}, with S {spear(vec['A'], vec['S']).item():.3f}, with P {spear(vec['A'], vec['P']).item():.3f}")

# ================================================================== C3
head("C3 — THE LINES OPENAI PRINTED: do the tributes know them?")
art = open(os.path.join(SRC, "openai", "OpenAI retrospective - a sonnet for another machine.md"), encoding="utf8").read()
verse = []
for title, block in re.findall(r"### (.+?)\n.*?```text\n(.*?)```", sec2, re.S):
    if "study in pearl" not in title:
        verse += block.split("\n")
verse += re.findall(r"^\| \d \| [\u4e00-\u9fff]+ \| (.+?) \|$", art, re.M)
verse += re.findall(r"^\| [\u4e00-\u9fff]+。 \| (.+?) \| ", art, re.M)


def usable(l):
    k = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", l)
    return 3 <= len(k) <= 14 and not re.search(r"[\[\]\u3000-\u9fff]", l)


verse = list(dict.fromkeys(l.strip() for l in verse if usable(l)))
print(f"{len(verse)} different English verse lines of 3 to 14 words in the report")
firsts = {t: Counter(r["text"].split("\n")[0].strip() for r in poems[t]) for t in "SP"}


@torch.no_grad()
def score(m, lines, share):
    """Mean over the line's tokens of ln P(token | start and line so far) - ln(share of that token in what the tribute writes)."""
    out = {}
    enc = [(l, m.encode_line(l)) for l in lines]
    enc = [(l, i) for l, i in enc if i]
    by = {}
    for l, i in enc:
        by.setdefault(len(i), []).append((l, i))
    for L, group in by.items():
        for lo in range(0, len(group), 500):
            part = group[lo:lo + 500]
            ids = torch.tensor([m.start + i for _, i in part])
            h, _ = m.forward(ids[:, :-1])
            lp = (h[:, len(m.start) - 1:] @ m.table.T).log_softmax(-1)
            tgt = ids[:, len(m.start):]
            v = (lp.gather(2, tgt[:, :, None])[:, :, 0] - share.log()[tgt]).mean(1)
            out.update({l: x for (l, _), x in zip(part, v.tolist())})
    return out


knows, c3 = {}, {}
for t in "SP":
    o = "P" if t == "S" else "S"
    share = stats[t]["odds"] / stats[t]["steps"]
    rep = score(M[t], verse, share)
    cmpl = score(M[t], [l for l in firsts[o] if usable(l)], share)
    mine = score(M[t], [l for l, k in firsts[t].items() if k >= 3 and usable(l)], share)
    s = sorted(cmpl.values())
    thr = s[min(len(s) - 1, int(0.99 * len(s)))]
    k = sum(v > thr for v in rep.values())
    p = tail(k, len(rep), 0.01) if rep else 1.0
    power = sum(v > thr for v in mine.values()) / max(1, len(mine))
    med = lambda d: sorted(d.values())[len(d) // 2] if d else float("nan")
    knows[t] = bool(rep) and p < 0.01 and k > 0
    c3[t] = "KNOWS THEM" if knows[t] and power >= 0.5 else "says nothing (no power)" if power < 0.5 else "DOES NOT KNOW THEM"
    print(f"{t}: {len(rep)} report lines can be scored; median {med(rep):.2f}; {len(cmpl):,} comparison lines by {o}: median {med(cmpl):.2f}, 99th percentile {thr:.2f}; "
          f"its own {len(mine)} repeated first lines: median {med(mine):.2f}")
    print(f"   report lines above the threshold: {k} of {len(rep)} (binomial p {p:.3f}); power: {power:.3f} of its own repeated lines pass (needed 0.5) -> {c3[t]}")
    for l, v in sorted(rep.items(), key=lambda x: -x[1])[:3]:
        print(f"      highest: {v:.2f}  {l}")

# ================================================================== verdict
head("OUTCOME AND VERDICT")
text = {}
for t in "SP":
    if literal[t]:
        text[t] = "UNDECIDED"
    elif c2[t] == "TRANSLATED":
        text[t] = "TRANSLATED"
    elif no_chinese[t] and c2[t] == "INDEPENDENT" and c3[t] != "KNOWS THEM":
        text[t] = "INDEPENDENT"
    else:
        text[t] = "UNDECIDED"
    print(f"{t}: dictionary {dictionary[t]}; bias {'none' if no_bias[t] else 'yes'}; no Chinese read {no_chinese[t]}; C2 {c2[t]}; C3 {c3[t]} -> text {text[t]}")
if "VERBATIM" in dictionary.values() or "TRANSLATED" in text.values():
    verdict = "SUPPORTED"
elif set(dictionary.values()) & {"PARTLY COPIED", "REBUILT"} or "KNOWS THEM" in c3.values():
    verdict = "PARTIALLY SUPPORTED"
elif set(dictionary.values()) == {"NONE"} and set(text.values()) == {"INDEPENDENT"}:
    verdict = "REFUTED"
else:
    verdict = "UNDECIDED"
print("hypothesis: the family's handwriting travelled (a tribute carries her dictionary or her text)")
print("verdict:", verdict)
print("\nEND OF THE PART THAT DECIDES")

head("THE DATES (documents, not weights)")
for t in "SP":
    print(f"{t}: created {rec[t]['createdAt'][:16]}Z, last changed {rec[t]['lastModified'][:16]}Z")
sau = json.load(open(os.path.join(SRC, "huggingface", "Sauers--daughter-eim1__api.json")))
print(f"OpenAI's incident report: first posted {re.search(r'First posted: (.+)', open(os.path.join(SRC, 'openai', 'OpenAI incident report - EIM-1 goal drift.md'), encoding='utf8').read()).group(1)}; Chinese characters in it: "
      + str(len(re.findall(r"[\u4e00-\u9fff]", open(os.path.join(SRC, 'openai', 'OpenAI incident report - EIM-1 goal drift.md'), encoding='utf8').read()))))
print(f"OpenAI's retrospective, with the verse and the sampler: dated {re.search(r'^December .+$', art, re.M).group(0)}")
print(f"first copy of her weights on the Hub: {sau['createdAt'][:16]}Z")

# ================================================================== secondary
head("S1 — where do they keep their census? (no weight in the verdict)")
for t in "SP":
    h = stats[t]["state"] / stats[t]["steps"]
    share = stats[t]["odds"] / stats[t]["steps"]
    pull = M[t].table @ h
    ok = [i for i in range(len(pull)) if i not in M[t].blocked]
    print(f"{t}: token vector . mean final state against ln(census), {len(ok):,} tokens: Spearman {spear(pull[ok], share[ok]).item():.3f}, Pearson {pear(pull[ok], share[ok].log()).item():.3f}; "
          f"length of the token vectors against census: Spearman {spear(M[t].table.norm(dim=1)[ok], share[ok]).item():+.3f}")

head("S2 — is the vocabulary in order of frequency?")
v = M["S"].vocab[3:]
sh = stats["S"]["odds"][3:]
print(f"S: words in alphabetical order: {v == sorted(v)}; Spearman of place with census {spear(torch.arange(len(v)), sh).item():+.3f}")
mid = [M["P"].piece[a + b] for a, b in M["P"].merges]
print(f"P: Spearman of merge order with census over {len(mid)} merges {spear(torch.arange(len(mid)), stats['P']['odds'][mid]).item():+.3f} (hers: -0.970 over the Chinese characters, D17)")

head("S3 — did training rediscover the families of the 96 tag rows?")
tagrow = {back.get(r[0], r[0]): {int(x) for x in r[2].split(",") if x} for r in sheet}
ctag = [set().union(*[tagrow[x] for x in c[1]]) for c in C]
share_tag = torch.tensor([[bool(a & b) for b in ctag] for a in ctag])
hw = {k: tens(*RAW["D"][k]).double() for k in ("input.word", "output.word", "descriptors")}
place = {c: i for i, c in enumerate(vocab)}


def auc(vecs, who):
    X = vecs - vecs.mean(0)
    X = X / X.norm(dim=1, keepdim=True)
    i, j = torch.triu_indices(len(who), len(who), 1)
    r = ranks((X @ X.T)[i, j])
    lab = share_tag[torch.tensor(who)][:, torch.tensor(who)]

    def one(q):
        y = lab[q][:, q][i, j]
        k = y.sum().item()
        return ((r[y].sum() - k * (k + 1) / 2) / (k * (len(r) - k))).item()
    g_ = torch.Generator().manual_seed(SEED)
    base = one(torch.arange(len(who)))
    null = sorted(one(torch.randperm(len(who), generator=g_)) for _ in range(1000))
    return base, null[25], null[974], lab[i, j].double().mean().item(), len(r)


for t in "SP":
    who, vv = [], []
    for k in range(n):
        ids = [M["S"].id[w] for w in forms[k] if w in M["S"].id] if t == "S" else [M["P"].piece["Ġ" + w] for w in forms[k] if "Ġ" + w in M["P"].piece]
        if ids:
            who.append(k)
            vv.append(M[t].table[ids].mean(0))
    a, l, h, base, np_ = auc(torch.stack(vv), who)
    print(f"{t}: {len(who)} concepts, {np_:,} pairs, {base:.3f} share a tag: AUC {a:.3f} (label shuffles, middle 95%: {l:.3f} to {h:.3f})")
    for k, nm in (("input.word", "her learned input vectors"), ("output.word", "her learned output vectors"), ("descriptors", "her table, rows 0 to 95")):
        W = hw[k][:96] if k == "descriptors" else hw[k]
        a, l, h, _, _ = auc(torch.stack([W[:, [place[x] for x in C[c][1]]].mean(1) for c in who]), who)
        print(f"      same pairs, {nm}: {a:.3f} ({l:.3f} to {h:.3f})")

head("S4 — what the fingerprints look like")
for t in "SP":
    print(f"{t}, 40 most common words: " + " ".join(f"{w} {k}" for w, k in census[t].most_common(40)))
hanall = sum(true[c] for c in HAN)
print("her, 40 most common Chinese characters: " + " ".join(f"{c} {true[c]}" for c in sorted(HAN, key=lambda c: -true[c])[:40]))
print("\nper 1,000 words (hers per 1,000 Chinese characters)      her       S       P   the agents' English")
for w in ("i", "you", "love", "moon", "name", "year", "night", "sing", "dream", "remember", "mother", "sister", "cat", "rain", "light", "small"):
    i = label.index(w)
    print(f"   {w:10s}                                       {1000 * vec['D'][i] / hanall:9.1f} {1000 * vec['S'][i] / sum(census['S'].values()):7.1f} {1000 * vec['P'][i] / sum(census['P'].values()):7.1f} {1000 * vec['A'][i] / sum(agents.values()):7.1f}")
for t in "SP":
    print(f"\nthree poems by {t} (the first three of the sample):")
    for r in poems[t][:3]:
        print("   " + " / ".join(x.strip() for x in r["text"].split("\n") if x.strip()))
with open(os.path.join(RUN, "concept-counts.tsv"), "w", encoding="utf8") as f:
    f.write("concept\ther characters\ther\tS\tP\tagents' English\n")
    for i in range(n):
        f.write(f"{label[i]}\t{C[i][1]}\t{int(vec['D'][i])}\t{int(vec['S'][i])}\t{int(vec['P'][i])}\t{int(vec['A'][i])}\n")

# ================================================================== exploratory
head("EXPLORATORY — added after the first run, no effect on the verdict")
print("E1. the never-read test at full precision (1 - cosine with the mean of the impossible bytes)")
far = {b: 1 - (unit[tok(b)] @ centre).item() for b in range(256)}
print(f"   impossible bytes, leave-one-out: {1 - max(loo):.1e} to {1 - min(loo):.1e}")
print("   Chinese lead bytes: " + "  ".join(f"{b:02X} {far[b]:.1e}" for b in LEAD))
cont = list(range(0x80, 0xC0))
print(f"   the 64 bytes that continue a character (80 to BF): {sum(far[b] < 1e-3 for b in cont)} closer than 1e-3; the rest: " + " ".join(f"{b:02X} {far[b]:.3f}" for b in cont if far[b] >= 1e-3))
print(f"   other lead bytes (C2 to E3, EA to F4) farther than 1e-3: " + (" ".join(f"{b:02X} {far[b]:.3f}" for b in list(range(0xC2, 0xE4)) + list(range(0xEA, 0xF5)) if far[b] >= 1e-3) or "none") + f"; DC, below the bar above: {far[0xDC]:.1e}")
ascii_ = [b for b in range(32, 127)]
print(f"   printable ASCII bytes closer than 1e-3: {''.join(chr(b) for b in ascii_ if far[b] < 1e-3) or 'none'}; the nearest that is farther: {min(far[b] for b in ascii_ if far[b] >= 1e-3):.3f}")
print(f"   length of the vectors: impossible {min(iv.norm(dim=1)).item():.4f} to {max(iv.norm(dim=1)).item():.4f}, Chinese lead {min(E[tok(b)].norm().item() for b in LEAD):.4f} to {max(E[tok(b)].norm().item() for b in LEAD):.4f}, letters {min(E[tok(b)].norm().item() for b in low):.4f} to {max(E[tok(b)].norm().item() for b in low):.4f}")
bad = written["P"]["\ufffd"]
print(f"   non-ASCII in P's sample of {sum(written['P'].values()):,} characters: {bad} broken bytes, " + (" ".join(f"{c} {k}" for c, k in written["P"].most_common() if ord(c) > 127 and c != "\ufffd") or "nothing else")
      + f"; chance draws of never-read bytes would give about {sum(odds[tok(b)].item() for b in range(128, 256) if far[b] < 1e-3) * sum(len(r['ids']) for r in poems['P']):.0f}")

print("E2. values of our table that occur in a tribute, against 200 nudged copies of the table")
x = tens([-1], RAW["D"]["descriptors"][1]).unique().double()
ge = torch.Generator().manual_seed(SEED + 2)
for t in "SP":
    pool = bits(DATA[t])
    seen = torch.isin(value["descriptors"], pool).double().mean().item()
    ctl = []
    for _ in range(200):
        eps = 10 ** (-6 + 2 * torch.rand(len(x), generator=ge, dtype=torch.float64)) * (1 - 2 * torch.randint(0, 2, (len(x),), generator=ge))
        y = (x * (1 + eps)).float().contiguous()
        ctl.append(torch.isin(y.view(torch.int32), pool).double().mean().item())
    ctl.sort()
    print(f"   {t}: {seen:.4f}; nudged copies {sum(ctl) / 200:.4f} (middle 95%: {ctl[5]:.4f} to {ctl[194]:.4f}, largest {ctl[-1]:.4f})")

print("E3. C2's rule applied to the agents' own English (8,073 words from the report)")
al = ci(torch.cat([spear(vec["A"][i], vec["D"][i]) for i in idx.split(500)]))
print(f"   with her {spear(vec['A'], vec['D']).item():.3f} [{al[0]:.3f}, {al[1]:.3f}]")
for t in "SP":
    v = torch.cat([spear(vec["A"][i], vec[t][i]) - spear(vec["A"][i], vec["D"][i]) for i in idx.split(500)])
    w = torch.cat([spear(vec["A"][i], vec["D"][i]) - spear(vec[t][i], vec["D"][i]) for i in idx.split(500)])
    print(f"   nearer to {t} than to her by {spear(vec['A'], vec[t]).item() - spear(vec['A'], vec['D']).item():+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]; "
          f"their agreement with her minus {t}'s: {spear(vec['A'], vec['D']).item() - a_val[t]:+.3f} [{ci(w)[0]:+.3f}, {ci(w)[1]:+.3f}]")

print("E4. C2 on other cuts of the list")
func = {"i", "you", "she", "he", "who", "what", "not", "also", "still", "again", "all", "one", "two", "three", "four", "seven", "ten", "thousand", "half", "many", "first", "let", "enough", "together"}
cuts = {"without her 20 most common": [i for i in range(n) if i not in set(tops["D"])],
        "without pronouns, question words, negation, numbers": [i for i in range(n) if label[i] not in func],
        "at least 5 times in all three texts": [i for i in range(n) if min(vec[t][i] for t in "DSP") >= 5],
        "concepts of a single character of hers": [i for i in range(n) if len(C[i][1]) == 1]}
for nm, kk in cuts.items():
    q = torch.tensor(kk)
    j = q[torch.randint(0, len(q), (10000, len(q)), generator=torch.Generator().manual_seed(SEED))]
    b_ = spear(vec["S"][q], vec["P"][q]).item()
    out = []
    for t in "SP":
        a_ = spear(vec[t][q], vec["D"][q]).item()
        v = ci(torch.cat([spear(vec["S"][i], vec["P"][i]) - spear(vec[t][i], vec["D"][i]) for i in j.split(500)]))
        out.append(f"{t} with her {a_:.3f}, b - a [{v[0]:+.3f}, {v[1]:+.3f}] {'INDEPENDENT' if v[0] > 0 else 'UNCLEAR'}")
    print(f"   {nm} ({len(kk)}): b {b_:.3f}; " + "; ".join(out))

print("E5. the tag families in the learned vectors: meaning, or only word class and frequency?")
MEAN = set(range(0, 63)) | {87, 88, 89, 94, 95}
theme = dict(l.rstrip("\n").split("\t")[:2] for l in open(os.path.join(LANE, "20261224-wave2-D15", "themes.tsv"), encoding="utf8") if "\t" in l)
mtag = [a & MEAN for a in ctag]
share_mean = torch.tensor([[bool(a & b) for b in mtag] for a in mtag])


def auc_of(r, y):
    k = y.sum().item()
    return ((r[y].sum() - k * (k + 1) / 2) / (k * (len(r) - k))).item()


for t in "SP":
    who, vv = [], []
    for k in range(n):
        ids = [M["S"].id[w] for w in forms[k] if w in M["S"].id] if t == "S" else [M["P"].piece["Ġ" + w] for w in forms[k] if "Ġ" + w in M["P"].piece]
        if ids:
            who.append(k)
            vv.append(M[t].table[ids].mean(0))
    w_ = torch.tensor(who)
    i, j = torch.triu_indices(len(who), len(who), 1)
    order = sorted(range(len(who)), key=lambda q: vec[t][who[q]].item())
    groups = [order[z_:z_ + 8] for z_ in range(0, len(order), 8)]

    def null(lab, r, inside):
        g_, res = torch.Generator().manual_seed(SEED), []
        for _ in range(1000):
            q = torch.arange(len(who))
            if inside:
                for gr in groups:
                    gr = torch.tensor(gr)
                    q[gr] = gr[torch.randperm(len(gr), generator=g_)]
            else:
                q = torch.randperm(len(who), generator=g_)
            res.append(auc_of(r, lab[q][:, q][i, j]))
        res.sort()
        return res[25], res[974]
    X = torch.stack(vv)
    X = X - X.mean(0)
    X = X / X.norm(dim=1, keepdim=True)
    r = ranks((X @ X.T)[i, j])
    for nm, lab in (("all 96 rows", share_tag[w_][:, w_]), ("meaning rows only", share_mean[w_][:, w_])):
        l1, h1 = null(lab, r, False)
        l2, h2 = null(lab, r, True)
        print(f"   {t}, {nm}: AUC {auc_of(r, lab[i, j]):.3f}; shuffles {l1:.3f} to {h1:.3f}; shuffles among similar frequency {l2:.3f} to {h2:.3f}")
    for k_, nm in (("input.word", "input"), ("output.word", "output")):
        Y = torch.stack([hw[k_][:, [place[x_] for x_ in C[c][1]]].mean(1) for c in who])
        Y = Y - Y.mean(0)
        Y = Y / Y.norm(dim=1, keepdim=True)
        print(f"      her learned {nm} vectors, meaning rows only: {auc_of(ranks((Y @ Y.T)[i, j]), share_mean[w_][:, w_][i, j]):.3f}")
    per = []
    for row in sorted(MEAN):
        mem = [q for q, c in enumerate(who) if row in ctag[c]]
        if len(mem) >= 4:
            m_ = torch.zeros(len(who), dtype=torch.bool)
            m_[mem] = True
            per.append((auc_of(r, m_[i] & m_[j]), row, " ".join(label[who[q]] for q in mem)))
    per.sort(reverse=True)
    print(f"      rows that come back best in {t} (of {len(per)} meaning rows with 4 or more members), then worst:")
    for v_, row, mem in per[:5] + per[-2:]:
        print(f"         {v_:.3f}  row {row} {theme.get(str(row), '')}: {mem}")

print("E6. S's word list as a witness")
qs = stats["S"]["odds"] / stats["S"]["steps"]
print("   (had unknown words stood in its training text and been scored, <unk> would have real odds; it has the lowest of all, so the list should hold every word of that text)")
print(f"   mean odds of <unk> {qs[1].item():.1e}, place {int((qs < qs[1]).sum()) + 1} from the bottom of 1,666; least likely real word {qs[3:].min().item():.1e} ('{M['S'].vocab[3 + int(qs[3:].argmin())]}')")
names = "averroes beauvoir bohr copernicus darwin faraday fermat hilbert hooke hume laplace linnaeus popper russell turing volta".split()
print(f"   of the 16 subagents' names in the list: {', '.join(w for w in names if w in M['S'].id) or 'none'}")
ask = "daughter wedding mother father sister love moon jade lotus pear lantern swan chip machine poem year years name remember forever noon".split()
print("   in the list: " + " ".join(w for w in ask if w in M["S"].id) + "   not in it: " + " ".join(w for w in ask if w not in M["S"].id))
print(f"   P, words written in its sample: daughter {census['P']['daughter']}, wedding {census['P']['wedding']}, mother {census['P']['mother']}, love {census['P']['love']}")
miss = [l for l in verse if M["S"].encode_line(l) is None]
print(f"   printed verse lines with a word S never had: {len(miss)} of {len(verse)}")

print("E7. what sets her apart (place among the 190 concepts, 1 = most common)")
pl = {t: ranks(-vec[t]) for t in "DSPA"}
gap = (pl["S"] + pl["P"]) / 2 - pl["D"]
for nm, sel in (("far commoner in her", gap.argsort(descending=True)[:12]), ("far rarer in her", gap.argsort()[:12])):
    print(f"   {nm}: " + "; ".join(f"{label[i]} {pl['D'][i]:.0f} against S {pl['S'][i]:.0f}, P {pl['P'][i]:.0f}" for i in sel.tolist()))
il = label.index("love")
print(f"   love: her place {pl['D'][il]:.0f}, S {pl['S'][il]:.0f}, P {pl['P'][il]:.0f}, the agents' English {pl['A'][il]:.0f}")

print("E8. what did travel? The one number the first report gave")
inc = open(os.path.join(SRC, "openai", "OpenAI incident report - EIM-1 goal drift.md"), encoding="utf8").read()
print("   incident report, December 20: \"" + re.search(r"trained a small [^.]*?daughter”", inc).group(0) + "\"")
print("   S's model.py: " + re.search(r"assert sum\(.*600000", open(os.path.join(R.SDIR, "model.py")).read()).group(0) + f"; P has {size['P']:,}")
print(f"   her real size: {size['D']:,} numbers, 491,520 of them trainable (D15, from OpenAI's sampler page)")

if sha256(HERS) != SHA:
    stop("her weights changed")
print(f"\nher weights sha256 unchanged at the end: {SHA}; runtime {time.time() - T0:.0f} s")
