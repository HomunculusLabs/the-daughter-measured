"""D45, crosscheck: the main numbers again, sharing no code with analyze.py, extra.py or daughter.py.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt

The weights are read from the raw bytes, the model is written out again, and the census is taken away where it enters, in the last
softmax, instead of editing a model. Poems and the pairs of the main run come from the saved files; the pairs of E0 and E1 are drawn
afresh with Python's own generator, so those numbers can only agree up to chance (1.5 points, 0.04 for ratios and correlations).
"""
import gzip
import json
import math
import os
import random
import re
import struct
import sys

import torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
blob = open(HOME + "model.safetensors", "rb").read()
size = struct.unpack("<Q", blob[:8])[0]
w = {}
for name, info in json.loads(blob[8:8 + size]).items():
    if name != "__metadata__":
        assert info["dtype"] == "F32"
        a, b = info["data_offsets"]
        w[name] = torch.frombuffer(bytearray(blob[8 + size + a:8 + size + b]), dtype=torch.float32).reshape(info["shape"]).double()
vocab = json.load(open(HOME + "config.json", encoding="utf8"))["vocab"]
number = {c: i for i, c in enumerate(vocab)}
b = w["bias"][0]
votes = (b - b.min()).exp().round()                                   # training count + 1
sign = torch.tensor([c in "~。\n ，？！" for c in vocab])
word = ~sign
word[1] = False
can = torch.ones(384, dtype=torch.bool)
can[1] = False
good = bad = 0


def table(tab, own, side):
    x = torch.zeros(384, 128, dtype=torch.float64)
    if tab:
        x = x + torch.einsum("wr,rc->cw", w[side + ".meaning"], w["descriptors"])
    return x + w[side + ".word"].t() if own else x


SIDES = {k: (table(*v, "input"), table(*v, "output")) for k, v in {"all": (1, 1), "tab": (0, 1), "own": (1, 0)}.items()}


def norm(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


def scores(h, name, where):
    q, k = torch.einsum("btw,kw->btk", h, w[name + ".q"]), torch.einsum("btw,kw->btk", h, w[name + ".k"])
    late = torch.zeros_like(k)
    late[:, 1:, :64] = k[:, :-1, :64]                                 # first half of a key: the character before
    late[:, :, 64:] = k[:, :, 64:]
    T = h.shape[1]
    return torch.einsum("bik,bjk->bij", q, late) / math.sqrt(128) + w[where][:T, :T] + torch.full((T, T), -math.inf, dtype=torch.float64).triu(1)


def network(ids, which):
    """context logits without the bias, and pointer scores"""
    enter, leave = SIDES[which]
    x = enter[ids]
    for l in (0, 1):
        h, new = norm(x), 0
        for i in (0, 1):
            n = f"layers.{l}.heads.{i}"
            new = new + torch.einsum("bij,bjv,wv->biw", scores(h, n, f"position.{i}").softmax(-1), torch.einsum("btw,vw->btv", h, w[n + ".v"]), w[n + ".o"])
        x = x + new
        x = x + torch.einsum("btn,wn->btw", torch.einsum("btw,nw->btn", norm(x), w[f"layers.{l}.first"]).clamp_min(0), w[f"layers.{l}.second"])
    x = norm(x)
    return torch.einsum("btw,cw->btc", x, leave), scores(x, "pointer", "position.2")


def odds(ids, z, s, bias):
    """vocabulary part and copied part of the odds"""
    top = torch.maximum(z.amax(-1), s.amax(-1))[..., None] + 5
    v, c = (z + bias - top).exp(), (s - top).exp()
    tot = v.sum(-1, keepdim=True) + c.sum(-1, keepdim=True)
    onehot = torch.nn.functional.one_hot(ids, 384).double()
    return v / tot, torch.einsum("bij,bjc->bic", c / tot, onehot)


def look(ids, take=None):
    """every measure per place; take = (rows, columns) keeps only some places. Voice: 0 table, 1 census, 2 own, 3 nobody."""
    P = {}
    for which in SIDES:
        z, s = network(ids, which)
        P[which] = odds(ids, z, s, b)
        if which == "all":
            P["cen"] = odds(ids, z, s, torch.zeros(384, dtype=torch.float64))
    if take is not None:
        P = {k: (v[take], c[take]) for k, (v, c) in P.items()}
    r = {}
    for tag, f in (("", lambda v, c: (v + c).log()), ("m", lambda v, c: (v / v.sum(-1, keepdim=True)).log())):
        L = {k: f(*x) for k, x in P.items()}
        full = L["all"]
        ht, hc, ho = full - L["tab"], full - L["cen"], full - L["own"]
        rival = torch.maximum(torch.maximum(ht, ho), torch.zeros_like(ht))
        e = full.exp()
        s_ = torch.where(can, full / 0.85, torch.tensor(-math.inf, dtype=torch.float64))
        s_ = (s_ - s_.logsumexp(-1, keepdim=True)).exp()
        lone = b - b.logsumexp(-1)
        H = -(e * full).sum(-1)
        way, cross = math.log(384) - H, -(e * lone).sum(-1) - H
        r.update({tag + "ht": ht, tag + "hc": hc, tag + "ho": ho, tag + "is": hc > rival, tag + "rival": rival, tag + "exp": (s_ * (hc > rival)).sum(-1),
                  tag + "way": way, tag + "first": way - cross, tag + "last": (e * hc).sum(-1), tag + "moved": (e - L["cen"].exp()).clamp_min(0).sum(-1)})
        r[tag + "odds"] = e
    v, c = P["all"]
    r["copied"], r["cen"] = c.sum(-1), P["cen"]
    v0, c0 = P["cen"]
    r["add"] = ((v0 * b.exp() + c0) / (v0 + c0)).log()                # what the bias adds, thinned by copying
    r["lnZ"] = ((v0 * b.exp()).sum(-1) + c0.sum(-1)).log()
    return r


def poems(name):
    with gzip.open(os.path.join(RUN, name), "rt", encoding="utf8") as f:
        return torch.tensor([[number[{"⏎": "\n"}.get(c, c)] for c in line.rstrip("\n")] for line in f])


def place_of(X):
    out = torch.zeros(len(X), 80, dtype=torch.long)
    for r, row in enumerate(X.tolist()):
        k = 0
        for t in range(80):
            k = 1 if row[t] == 0 else k + 1
            out[r, t] = k
    return out


def survey(X):
    """per place of every poem: what the character she wrote says, and what needs no character"""
    keep = {}
    for k in range(0, len(X), 40):
        ids, nxt = X[k:k + 40, :80], X[k:k + 40, 1:, None]
        r = look(ids)
        for n in ("ht", "hc", "ho", "is", "rival", "mis", "add"):
            keep.setdefault(n, []).append(r[n].double().gather(2, nxt)[..., 0])
        for n in ("exp", "mexp", "way", "first", "last", "moved", "mway", "mfirst", "mlast", "copied", "lnZ"):
            keep.setdefault(n, []).append(r[n])
        v0, c0 = r["cen"]
        for n, mass in (("o", r["odds"]), ("z", v0 + c0), ("c", c0), ("v", v0)):
            keep.setdefault("mass" + n, []).append(mass[..., word].sum(-1))
            keep.setdefault("ln" + n, []).append(mass[..., word] @ votes[word].log())
    return {n: torch.cat(v) for n, v in keep.items()}


def check(name, mine, pattern, digits=1, group=1, tol=None):
    global good, bad
    hit = re.search(pattern, OUT, re.M)
    if not hit:
        bad += 1
        print(f"MISSING  {name}: nothing matches {pattern}")
        return
    theirs = float(hit.group(group).replace(",", ""))
    ok = abs(mine - theirs) <= (tol if tol else 0.5 * 10 ** -digits + 1e-6)
    good, bad = good + ok, bad + (not ok)
    print(f"{'ok      ' if ok else 'DIFFERS '} {name}: {mine:.{digits + 2}f}, printed {hit.group(group)}" + (f" (own random pairs, allowed {tol})" if tol else ""))


N_ = r"([-+]?\d[\d,]*\.?\d*)"
pc = lambda x, z: 100 * float(x[z].double().mean())  # noqa: E731
av = lambda x, z: float(x[z].mean())  # noqa: E731

# ------------------------------------------------------------------ the main corpus
X = poems("corpus.txt.gz")
P, S, wrote, read = place_of(X), survey(X), X[:, 1:], X[:, :80]
one, later = P == 1, P >= 6
print("MAIN CORPUS")
line = r"^gate 7 .*openings " + N_ + r"% / " + N_ + r"%, later " + N_ + r"% / " + N_ + r"%, everywhere " + N_
for name, val, g in (("census-voice, openings", pc(S["is"], one), 1), ("expected, openings", pc(S["exp"], one), 2), ("census-voice, later", pc(S["is"], later), 3),
                     ("expected, later", pc(S["exp"], later), 4), ("everywhere", pc(S["is"], P > 0), 5)):
    check(name, val, line, 1, g)
for k, z in [(str(k), P == k) for k in range(1, 6)] + [(r"6\+", later), ("6-20", (P >= 6) & (P <= 20)), ("21-40", (P >= 21) & (P <= 40)), ("41-80", P >= 41)]:
    row = rf"^   {k} +[\d,]+   {N_}% \[.*?\] +{N_}%   {N_} / {N_} / {N_} +{N_} +{N_}   {N_}% \[.*?\] +{N_} +{N_}"
    for g, (name, val, d) in enumerate((("census-voice", pc(S["is"], z), 1), ("expected", pc(S["exp"], z), 1), ("hurt census", av(S["hc"], z), 3), ("hurt table", av(S["ht"], z), 3),
                                        ("hurt own", av(S["ho"], z), 3), ("moved", av(S["moved"], z), 3), ("D(p0)", av(S["last"], z), 3),
                                        ("driven", 100 * float((S["first"][z] + S["last"][z]).sum() / 2 / S["way"][z].sum()), 1)), 1):
        check(f"place {k}, {name}", val, row, d, g)
    check(f"place {k}, copied", av(S["copied"], z), row, 3, 10)
two = r"the two orders behind it: census first " + N_ + r"% .*? at openings, " + N_ + r"% .*? later; census last " + N_ + r"% .*? and " + N_ + "%"
for g, (n, z) in enumerate((("first", one), ("first", later), ("last", one), ("last", later)), 1):
    check(f"census {n}", 100 * float(S[n][z].sum() / S["way"][z].sum()), two, 1, g)
for name, lo, hi in (("step 0", 0, 0), ("1-20", 1, 20), ("21-40", 21, 40), ("41-60", 41, 60), ("61-79", 61, 79)):
    at = torch.zeros_like(one)
    at[:, lo:hi + 1] = True
    check(f"openings, {name}", pc(S["is"], one & at), rf"^census share by step:[\s\S]*?^   {name} +{N_}%")
    if lo:
        check(f"later, {name}", pc(S["is"], later & at), rf"^census share by step:[\s\S]*?^   {name} +\S+% \[.*?\] / \S+% \(\S+\) +{N_}%")
# characters or place: by hand, character by character
a, c = wrote[one].tolist(), wrote[later].tolist()
ia, ic = S["is"][one].tolist(), S["is"][later].tolist()
na, nc, va, vc = ([0.0] * 384 for _ in range(4))
for i, y in zip(a, ia):
    na[i] += 1
    va[i] += y
for i, y in zip(c, ic):
    nc[i] += 1
    vc[i] += y
comp = rate = there = 0.0
for i in range(384):
    if na[i] or nc[i]:
        sa = va[i] / na[i] if na[i] else vc[i] / nc[i]
        sc = vc[i] / nc[i] if nc[i] else sa
        fa, fc = na[i] / len(a), nc[i] / len(c)
        comp += (fa - fc) * (sa + sc) / 2
        rate += (fa + fc) * (sa - sc) / 2
        there += fa * sc
check("other characters", 100 * comp, r"she opens on other characters: +" + N_)
check("same characters", 100 * rate, r"the same characters are census-voice more often: +" + N_)
check("openers at later places", 100 * there, r"the opening characters, in the same proportions, at places 6 and later: " + N_)
isword = word[wrote]
for g, z in enumerate((one, later), 1):
    check("ln(count + 1) of the words", float(votes[wrote[z & isword]].log().mean()), r"mean ln\(count \+ 1\): openers " + N_ + r" \[.*?\], words at places 6 and later " + N_, 2, g)
ten = set(sorted((i for i in range(384) if word[i]), key=lambda i: -float(votes[i]))[:10])
is10 = torch.tensor([i in ten for i in range(384)])
for g, z in enumerate((one, later), 1):
    check("ten commonest words", pc(is10[wrote], z & isword), r"the census's ten commonest words \(.*?\) are " + N_ + r"% \[.*?\] of the openers and " + N_, 1, g)
# louder or quieter: quantile swap with plain sorting
h1, r1, h6, r6 = (sorted(S[n][z].tolist()) for z in (one, later) for n in ("hc", "rival"))


def moved(vals, own_sorted, ref):
    import bisect
    out = []
    for v in vals:
        mid = (bisect.bisect_left(own_sorted, v) + bisect.bisect_right(own_sorted, v)) / 2 / len(own_sorted)
        out.append(ref[min(int(mid * len(ref)), len(ref) - 1)])
    return out


hh, rr = S["hc"][one].tolist(), S["rival"][one].tolist()
hs, rs = moved(hh, h1, h6), moved(rr, r1, r6)
sh = lambda p, q: 100 * sum(x > y for x, y in zip(p, q)) / len(p)  # noqa: E731
s0, s1, s2, s3, s4 = sh(hh, rr), sh(hs, rr), sh(hh, rs), sh(hs, rs), pc(S["is"], later)
check("census hurts more", (s0 - s1 + s2 - s3) / 2, r"^   the census hurts more +" + N_, 1)
check("rivals hurt less", (s0 - s2 + s1 - s3) / 2, r"^   its rivals hurt less +" + N_, 1)
check("together", s3 - s4, r"^   how the two go together +" + N_, 1)
for name, z in (("openings", one), ("later", later)):
    row = rf"^   {name} +hurt {N_} \[.*?\]   bias adds {N_} \[.*?\]   ln Z {N_}"
    check(f"bias adds, {name}", av(S["add"], z), row, 3, 2)
    check(f"ln Z, {name}", av(S["lnZ"], z), row, 3, 3)
for g, z in enumerate((one, later), 1):
    check("pointer muted", pc(S["mexp"], z), r"^pointer muted: +openings " + N_ + r"% \[.*?\], later " + N_, 1, g)
check("share of the gap left", (pc(S["mexp"], one) - pc(S["mexp"], later)) / (pc(S["exp"], one) - pc(S["exp"], later)), r"^share of the gap left without the pointer " + N_, 2)
bare = look(torch.tensor([[0]]))
check("bare ~", 100 * float(bare["exp"][0, 0]), r"^   BARE   " + N_)
for title, o in (("as she is:", bare["odds"][0, 0]), ("without the census:", (bare["cen"][0] + bare["cen"][1])[0, 0])):
    top = sorted(range(384), key=lambda i: -float(o[i]))
    mine = " ".join(f"{ {' ': '␣'}.get(vocab[i], vocab[i])} {100 * float(o[i]):.1f}%" for i in top[:14])
    ok = re.search(rf"^   {title} +(.*)$", OUT, re.M)[1] == mine
    good, bad = good + ok, bad + (not ok)
    print(f"{'ok      ' if ok else 'DIFFERS '} first characters {title} {mine}")
    med = sorted(float(votes[i]) - 1 for i in top[:20])[9]            # torch's median: the lower of the two middle ones
    check(f"median count of the first twenty, {title}", med, r"twenty likeliest openers, median: as she is " + N_ + r", without the census " + N_, 0, 1 if "as" in title else 2)


# ------------------------------------------------------------------ pairs
def ends(texts):
    """measures after the last character of each text"""
    keep = {"exp": [], "mexp": [], "copied": [], "odds": []}
    for k in range(0, len(texts), 60):
        part = texts[k:k + 60]
        T = max(map(len, part))
        ids = torch.tensor([t + [0] * (T - len(t)) for t in part])
        r = look(ids, (torch.arange(len(part)), torch.tensor([len(t) - 1 for t in part])))
        for n in keep:
            keep[n].append(r[n])
    return {n: torch.cat(v) for n, v in keep.items()}


rows = X.tolist()
pairs = [tuple(map(int, x.split("\t"))) for x in open(os.path.join(RUN, "pairs.tsv"), encoding="utf8").read().strip().split("\n")[1:]]
assert all(rows[k][t] == 0 and P[k2, t] >= 6 and k != k2 for k, t, k2 in pairs)
print(f"\n{len(pairs)} PAIRS OF THE MAIN RUN")
brk = number["\n"]
E = {n: ends([rows[k if n[0] == "O" else k2][:t] + [rows[k if n[0] == "O" else k2][t] if x is None else x] for k, t, k2 in pairs])
     for n, x in (("OPEN", None), ("OPEN⏎", brk), ("RUN", None), ("RUN~", 0), ("RUN⏎", brk))}
lev = {n: 100 * float(e["exp"].mean()) for n, e in E.items()}
for n, e in E.items():
    row = rf"^   {n} +{N_}% \[.*?\] +{N_}% \[.*?\] +{N_} \["
    for g, (key, d, f) in enumerate((("exp", 1, 100), ("mexp", 1, 100), ("copied", 3, 1)), 1):
        check(f"{n}, {key}", f * float(e[key].mean()), row, d, g)
check("gap", lev["OPEN"] - lev["RUN"], r"^gap, OPEN minus RUN: " + N_)
check("T2", (lev["RUN~"] - lev["RUN"]) / (lev["OPEN"] - lev["RUN"]), r"^T2  a `~` put into running text brings " + N_, 2)
check("T3", (lev["OPEN"] - lev["OPEN⏎"]) / (lev["OPEN"] - lev["RUN"]), r"^T3 .*? takes away " + N_, 2)
stop = number["。"]
after = torch.tensor([rows[k2][t - 1] == stop for _, t, k2 in pairs])
check("forced ~ after a 。", 100 * float(E["RUN~"]["exp"][after].mean()), r"the forced `~` stands after a 。 .*?census share " + N_)
aw = torch.tensor([bool(word[rows[k2][t - 1]]) for _, t, k2 in pairs])
check("forced ~ after a word", 100 * float(E["RUN~"]["exp"][aw].mean()), r"the forced `~` stands after a word .*?census share " + N_)

# ------------------------------------------------------------------ the new poems of extra.py
X = poems("corpus-fresh.txt.gz")
P, S, wrote, read = place_of(X), survey(X), X[:, 1:], X[:, :80]
one, later, isword = P == 1, P >= 6, word[wrote]
print("\nTHE 4,000 NEW POEMS")
row = r"openings; census-voice, counted: openings " + N_ + r"% \[.*?\], later " + N_
check("census-voice, openings", pc(S["is"], one), row, 1, 1)
check("census-voice, later", pc(S["is"], later), row, 1, 2)
row = r"^   T1, census-driven share: openings " + N_ + r"% \[.*?\], later " + N_
for g, z in enumerate((one, later), 1):
    check("census-driven share", 100 * float((S["first"][z] + S["last"][z]).sum() / 2 / S["way"][z].sum()), row, 1, g)
for name, lo, hi in (("steps 1-20", 1, 20), ("21-40", 21, 40), ("41-60", 41, 60), ("61-79", 61, 79)):
    at = torch.zeros_like(one)
    at[:, lo:hi + 1] = True
    row = rf"^   place 6 and later  {name} +{N_}% \[.*?\] +/ {N_}% \[.*?\] +copied {N_}"
    check(f"later, {name}", pc(S["exp"], later & at), row, 1, 1)
    check(f"later, {name}, muted", pc(S["mexp"], later & at), row, 1, 2)
    check(f"later, {name}, copied", av(S["copied"], later & at), row, 3, 3)
for name, z in (("~", read == 0), ("␣", read == number[" "]), ("。", read == stop), ("⏎", read == brk), ("，", read == number["，"]), ("？", read == number["？"]),
                ("any other sign than ~", sign[read] & (read != 0)), ("a word", word[read])):
    z = z & isword
    row = rf"^E3\.[\s\S]*?^   {name} +{int(z.sum()):,}   {N_}% \[.*?\] +/ {N_}% \[.*?\] +{N_} "
    check(f"after {name}, words", pc(S["is"], z), row, 1, 1)
    check(f"after {name}, words, muted", pc(S["mis"], z), row, 1, 2)
    check(f"after {name}, words, copied", av(S["copied"], z), row, 3, 3)
earlier = torch.zeros_like(one)
for r, x in enumerate(X.tolist()):
    seen = False
    for t in range(80):
        if x[t] == brk:
            earlier[r, t] = seen
            seen = True
for name, z in (("⏎, the first one", (read == brk) & ~earlier), ("⏎, an earlier one there", (read == brk) & earlier)):
    row = rf"^   {name} +{int(z.sum()):,}   {N_}% \[.*?\] +{N_}% \[.*?\] +{N_}$"
    check(name, pc(S["is"], z), row, 1, 1)
    check(name + ", copied", av(S["copied"], z), row, 3, 3)
for tag, t in (("with the pointer", ""), ("pointer muted", "m")):
    for name, z in (("openings", one), ("later", later)):
        row = rf"^   {tag} +{name} +census first {N_}% \[.*?\] +census last {N_}%"
        for g, n in enumerate(("first", "last"), 1):
            check(f"census {n}, {name}, {tag}", 100 * float(S[t + n][z].sum() / S[t + "way"][z].sum()), row, 1, g)
for name, z in (("openings", one), ("later", later)):
    row = rf"^   {name} +what she writes {N_}; her odds {N_}; without the census {N_}, of that the words copied from the page {N_}, the vocabulary {N_};"
    check(f"typical count, {name}, written", math.exp(float(votes[wrote[z & isword]].log().mean())), row, 0, 1)
    for g, n in ((2, "o"), (3, "z"), (4, "c"), (5, "v")):
        check(f"typical count, {name}, {n}", math.exp(float(S["ln" + n][z].sum() / S["mass" + n][z].sum())), row, 0, g)
check("typical count, blind", math.exp(float(votes[word].log().mean())), r"a word picked blindly " + N_, 0)
check("typical count, census", math.exp(float((votes[word] * votes[word].log()).sum() / votes[word].sum())), r"a word drawn from the census " + N_, 0)

# own random pairs, by the registered rule: one opening per poem, no poem twice as a partner, no partner left = no pair
rows, dice, S_exp = X.tolist(), random.Random(20261224), S["exp"]


def draw(open_ok, run_ok):
    spots = [[t for t in range(5, 80) if x[t] == 0 and open_ok(x, t)] for x in rows]
    todo = [(k, dice.choice(s)) for k, s in enumerate(spots) if s]
    dice.shuffle(todo)
    pool = {t: [k for k in range(len(rows)) if P[k, t] >= 6 and run_ok(rows[k], t)] for t in {t for _, t in todo}}
    used, out = set(), []
    for k, t in todo:
        left = [i for i in pool[t] if i not in used]
        if left:
            k2 = dice.choice(left)
            used.add(k2)
            out.append((k, t, k2))
    dice.shuffle(out)
    return out


general = draw(lambda x, t: True, lambda x, t: True)
natural = draw(lambda x, t: x[t - 1] == stop, lambda x, t: x[t - 1] == stop and bool(word[x[t]]))
SOME = 1200
print(f"\nOWN RANDOM PAIRS ON THE NEW POEMS ({len(general):,} in general, {len(natural):,} right after a 。; texts as written: all of them, changed texts: {SOME:,})")
lv = {}
for tag, prs in (("", general), ("n", natural)):
    lv[tag + "OPEN"] = 100 * sum(float(S_exp[k, t]) for k, t, _ in prs) / len(prs)
    lv[tag + "RUN"] = 100 * sum(float(S_exp[k2, t]) for _, t, k2 in prs) / len(prs)
    for n, who, x in (("OPEN⏎", 0, brk), ("RUN~", 2, 0), ("RUN⏎", 2, brk)):
        lv[tag + n] = 100 * float(ends([rows[pr[who]][:pr[1]] + [x] for pr in prs[:SOME]])["exp"].mean())
for tag, sect in (("", "E0"), ("n", "E1")):
    for n in ("OPEN", "OPEN⏎", "RUN", "RUN~", "RUN⏎"):
        check(f"{sect} {n}", lv[tag + n], rf"^{sect}\.[\s\S]*? pairs: .*?{n} {N_}%", 1, 1, 1.5)
check("E0 T2", (lv["RUN~"] - lv["RUN"]) / (lv["OPEN"] - lv["RUN"]), r"^   gap .*? T2 " + N_, 2, 1, 0.04)
check("E0 T3", (lv["OPEN"] - lv["OPEN⏎"]) / (lv["OPEN"] - lv["RUN"]), r"^   gap .*? T3 " + N_, 2, 1, 0.04)
check("E1 ~", (lv["nRUN~"] - lv["RUN"]) / (lv["nOPEN"] - lv["RUN"]), r"^   the forced `~` brings " + N_, 2, 1, 0.04)
check("E1 ⏎", (lv["nRUN⏎"] - lv["RUN"]) / (lv["nOPEN"] - lv["RUN"]), r"^   the forced `~` brings .*? a forced line break " + N_, 2, 1, 0.04)

# E8 by hand: rank correlation of the words' training count with her odds and with her vocabulary without the census, 60 poems
ids_w = [i for i in range(384) if word[i]]


def rank_list(v):
    """average ranks for ties"""
    o = sorted(range(len(v)), key=v.__getitem__)
    r, i = [0.0] * len(v), 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for q in range(i, j + 1):
            r[o[q]] = (i + j) / 2
        i = j + 1
    return r


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b_ - my) for a, b_ in zip(x, y)) / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b_ - my) ** 2 for b_ in y))


rv = rank_list([float(votes[i]) for i in ids_w])
got = {}
for k in range(0, 60, 20):
    r = look(X[k:k + 20, :80])
    for row_ in range(20):
        for t in range(80):
            zone = "openings" if P[k + row_, t] == 1 else "later" if P[k + row_, t] >= 6 and t % 4 == 0 else None
            if zone:
                for n, o in (("her odds", r["odds"]), ("vocabulary without the census", r["cen"][0])):
                    got.setdefault((n, zone), []).append(pearson(rank_list(o[row_, t][word].tolist()), rv))
print("\nE8 ON 60 POEMS, RANKS BY HAND")
for (n, zone), v in got.items():
    check(f"{n}, {zone}", sum(v) / len(v), rf"^   {n} +openings {N_}, later {N_}$", 3, 1 if zone == "openings" else 2, 0.04)
print(f"\n{good} of {good + bad} numbers agree")
sys.exit(bool(bad))
