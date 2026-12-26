"""Independent recount of the D27 headline numbers.

Shares no code with analyze.py. Everything is read off the poems as strings, one poem at a time, with plain loops.
- With the pointer: stock forward(). Without it: stock forward() on a second in-memory instance whose copy of the
  distance table says -1e9 everywhere, so the pointer never gets any weight (the file is not touched).
- Deletion: stock forward() on the page really cut after the 。, with the positions in question set to -inf inside the
  pointer's scores.
- Swap: the edited pages are built with regular expressions on the text.
- Intervals: a jackknife over 50 blocks of seeds instead of the bootstrap.

Usage: nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt
"""
import gzip
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import Daughter, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
OUT = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
m = load(threads=1)
W2 = dict(m.W)
W2["position.2"] = torch.full_like(m.W["position.2"], -1e9)
mute = Daughter.__new__(Daughter)
mute.W, mute.c, mute.vocab, mute.id, mute.embed, mute.unembed = W2, m.c, m.vocab, m.id, m.embed, m.unembed
bad = 0


def report(what, mine, theirs, tol):
    global bad
    ok = abs(mine - theirs) <= tol
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}: here {mine:.4f}, output.txt {theirs}")


def flag(what, ok):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}")


def line(start, section=""):
    text = OUT[OUT.index(section):] if section else OUT
    return next(x for x in text.splitlines() if x.strip().startswith(start))


def nums(s):
    return [float(v) for v in re.findall(r"[-+]?\d+\.?\d*", s)]


def texts(way):
    with gzip.open(os.path.join(HERE, f"corpus-{way}.txt.gz"), "rt", encoding="utf8") as f:
        return [x.rstrip("\n").replace("⏎", "\n") for x in f]


def heat(lp):
    """log-probs -> what is sampled at 0.85 with ＊ removed"""
    p = lp.exp() ** (1 / 0.85)
    p[..., 1] = 0
    return p / p.sum(-1, keepdim=True)


def rows(model, text):
    return heat(model.forward(torch.tensor([m.encode(text)]))[0])


T = {way: texts(way) for way in ("on", "off", "free", "held")}
N = len(T["on"])
S = range(2700001, 2700001 + N)
print(f"{N} poems per way of writing")

# 1. the corpus: other seeds than the gates looked at
some = list(range(150, N, N // 25))[:24]
flag(f"pointer on: {len(some)} other seeds rewritten with common.poem()", all(poem(m, S[i]) == T["on"][i] for i in some))
flag(f"pointer off: {len(some)} other seeds rewritten with generate() on the muted instance", all(poem(mute, S[i]) == T["off"][i] for i in some))

# 2. the four cells
sums = {(way, who, what): [[0.0, 0] for _ in range(N)]             # per poem: sum of odds, places
        for way in ("on", "off") for who in ("on", "off") for what in ("all", "long", "愛", "你")}
prev_love = {}     # (what followed the previous 愛, reader) -> [sum, n]
ends = {}          # (page, after 愛你。 or not) -> [sum of her own odds of ~, n]
held_copy = [0.0, 0.0]
for way in ("on", "off"):
    for i, text in enumerate(T[way]):
        body, cache = text[:80], {}
        ids = torch.tensor([m.encode(body)])
        full = {"on": heat(m.forward(ids, cache)[0]), "off": heat(mute.forward(ids)[0])}
        got = {who: {c: x[:, m.id[c]].tolist() for c in "~愛你"} for who, x in full.items()}
        copies = cache["copy"][0].tolist() if way == "on" else None

        def add(who, what, p):
            e = sums[way, who, what][i]
            e[0] += p
            e[1] += 1

        since = 0
        for t, ch in enumerate(body):
            since = 0 if ch == "~" else since + 1
            for who in ("on", "off"):
                if ch == "。":
                    add(who, "all", got[who]["~"][t])
                    if since >= 41:
                        add(who, "long", got[who]["~"][t])
                if t <= 78:
                    add(who, "愛", got[who]["愛"][t])
                if ch == "愛":
                    add(who, "你", got[who]["你"][t])
            if ch == "。":
                e = ends.setdefault((way, body[max(0, t - 2):t] == "愛你"), [0.0, 0])
                e[0] += got[way]["~"][t]
                e[1] += 1
                if way == "on":
                    held_copy[0] += sum(c for c, z in zip(copies[t], body) if z == "~")
                    held_copy[1] += sum(copies[t])
            if ch == "愛" and way == "on":
                j = body.rfind("愛", 0, t)
                after = "none" if j < 0 else "你" if body[j + 1] == "你" else "else"
                for who in ("on", "off"):
                    e = prev_love.setdefault((after, who), [0.0, 0])
                    e[0] += got[who]["你"][t]
                    e[1] += 1


def cell(way, who, what, skip=None):
    a = n = 0
    for i, (x, k) in enumerate(sums[way, who, what]):
        if skip is None or i % 50 != skip:
            a, n = a + x, n + k
    return a / n


def table(what, skip=None):
    return [cell(a, b, what, skip) for a, b in (("on", "on"), ("on", "off"), ("off", "on"), ("off", "off"))]


def share(A, B, C, D):
    return ((B - A) + (D - C)) / 2 / (D - A)


def jack(f):
    """value and 1.96 jackknife standard errors, 50 blocks of seeds"""
    v = [f(k) for k in range(50)]
    mu = sum(v) / 50
    return f(None), 1.96 * math.sqrt(49 / 50 * sum((x - mu) ** 2 for x in v))


def two_more(what):
    """The interval of the direct share by two other ways: a bootstrap of its own, and a jackknife that leaves out one
    poem at a time (linear in the four sums, so it costs nothing)."""
    x = torch.tensor([[sums[a, b, what][i] for a, b in (("on", "on"), ("on", "off"), ("off", "on"), ("off", "off"))]
                      for i in range(N)], dtype=torch.float64)                     # [poems, cells, (sum, n)]
    val = lambda t: share(*(t[..., 0] / t[..., 1]).unbind(-1))
    g = torch.Generator().manual_seed(7)
    b = torch.stack([val(x[torch.randint(N, (N,), generator=g)].sum(0)) for _ in range(4000)]).sort().values
    one = val(x.sum(0) - x)
    return float(b[99]), float(b[3899]), 1.96 * float(((N - 1) / N * (one - one.mean()).pow(2).sum()).sqrt())


her = OUT[OUT.index("her odds (temperature 0.85)"):]
for what, start in (("long", "41-79"), ("all", "all 。")):
    got = next(x for x in her.splitlines() if x.strip().startswith(start))
    pc = [float(v) for v in re.findall(r"(\d+\.\d)%", got)]
    for name, mine, theirs in zip("ABCD", table(what), pc):
        report(f"cell {name}, {start}", 100 * mine, theirs, 0.051)
    v, half = jack(lambda k: share(*table(what, k)))
    w, lo, hi = [float(x) for x in re.findall(r"(-?\d+\.\d\d) \[(-?\d+\.\d\d), (-?\d+\.\d\d)\]", got)[-1]]
    report(f"direct share, {start}", v, w, 0.0051)
    a, b, single = two_more(what)
    report(f"   lower end of its interval, a second bootstrap, {start}", a, lo, 0.0101)
    report(f"   upper end, {start}", b, hi, 0.0101)
    report(f"   half-width, leaving out one poem at a time, {start}", single, (hi - lo) / 2, 0.0075)
    print(f"      (half-width from 50 blocks of seeds, a noisier estimate: {half:.4f})")

log = lambda k: [math.log(a) + math.log(b) for a, b in zip(table("愛", k), table("你", k))]
v, half = jack(lambda k: share(*log(k)))
got = line("direct share", "H4. 愛你")
w, lo, hi = [float(x) for x in re.findall(r"(-?\d+\.\d\d) \[(-?\d+\.\d\d), (-?\d+\.\d\d)\]", got)[0]]
report("愛你, direct share", v, w, 0.0051)
report("   half-width of its interval", half, (hi - lo) / 2, 0.03)

# 3. counts, from the strings
per = {way: 1000 * sum(t.count("愛你") for t in T[way]) / (80 * N) for way in T}
til = {way: sum(t.count("~") - 1 for t in T[way]) / N for way in T}
sec = OUT[OUT.index("the 2 x 2 experiment"):]
for way in T:
    got = [float(x) for x in re.findall(r"(\d+\.\d\d) \[", next(x for x in sec.splitlines() if x.strip().startswith(way + " ")))]
    report(f"愛你 per 1000 characters, {way}", per[way], got[0], 0.0051)
    report(f"~ per poem, {way}", til[way], got[1], 0.0051)


def seg(k):
    u = {w: sum(t.count("愛你") for i, t in enumerate(T[w]) if k is None or i % 50 != k) for w in T}
    return ((u["free"] - u["on"]) + (u["off"] - u["held"])) / 2 / (u["off"] - u["on"])


v, half = jack(seg)
w, lo, hi = [float(x) for x in re.findall(r"(-?\d+\.\d\d) \[(-?\d+\.\d\d), (-?\d+\.\d\d)\]", line("segmentation share"))[0]]
report("segmentation share", v, w, 0.0051)
report("   half-width of its interval", half, (hi - lo) / 2, 0.04)

# 4. the 91.3%: what followed the earlier 。, from the strings
go = {"all": [], "long": []}
for text in T["on"]:
    for t in range(80):
        if text[t] != "。":
            continue
        after = [text[j + 1] for j in range(t) if text[j] == "。"]
        if after:
            x = sum(c != "~" for c in after) / len(after)
            go["all"].append(x)
            if t - text.rfind("~", 0, t + 1) >= 41:
                go["long"].append(x)
a, _, _, b = nums(line("continuations among the induction targets").split("over all 。")[1])[:4]
report("continuations among the targets, all 。", 100 * sum(go["all"]) / len(go["all"]), a, 0.051)
report("continuations among the targets, long stanzas", 100 * sum(go["long"]) / len(go["long"]), b, 0.051)

v = nums(next(x for x in OUT[OUT.index("S3. ELIGIBILITY"):].splitlines() if x.strip().startswith("after a 。")).split("copy mass on ~")[1])[0]
report("copy mass on ~ after a 。", 100 * held_copy[0] / held_copy[1], v, 0.051)
sec = OUT[OUT.index("S7. 你 AFTER 愛"):]
for key, start in (("你", "你  "), ("else", "something else"), ("none", "no earlier 愛")):
    v = nums(next(x for x in sec.splitlines() if x.strip().startswith(start.strip()) and "n =" in x).split("effect")[1])[0]
    a, b = (prev_love[key, who] for who in ("on", "off"))
    report(f"effect on 你 after 愛, previous 愛 followed by {key}", 100 * (a[0] / a[1] - b[0] / b[1]), v, 0.051)
sec = OUT[OUT.index("S8. THE OTHER"):]
for way, start in (("on", "written and read with:"), ("off", "written and read without:")):
    x = nums(next(z for z in sec.splitlines() if z.strip().startswith(start)).split("愛你。 is")[1])
    a, b = ends[way, True], ends[way, False]
    report(f"愛你。 among all 。, {way}", 100 * a[1] / (a[1] + b[1]), x[0], 0.051)
    report(f"   ~ after 愛你。, {way}", 100 * a[0] / a[1], x[3], 0.051)
    report(f"   ~ after any other 。, {way}", 100 * b[0] / b[1], x[6], 0.051)

# 5. deletion: the page really cut, positions struck out inside the pointer's scores
base = m._scores


def struck(page, gone):
    def scores(x, name, index):
        s = base(x, name, index)
        if name == "pointer":
            s = s.clone()
            s[0, -1, gone] = -torch.inf
        return s
    m._scores = scores
    try:
        return heat(m.forward(torch.tensor([m.encode(page)]))[0, -1])[0]
    finally:
        del m._scores


tot = {"n": 0, "with": 0.0, "without": 0.0, "cont": 0.0, "heavy": 0.0}
for i, text in enumerate(T["on"]):
    if i % 5:                                                      # every fifth poem: this part is slow
        continue
    for t in range(80):
        if text[t] != "。" or t - text.rfind("~", 0, t + 1) < 41:
            continue
        page, cache = text[:t + 1], {}
        ids = torch.tensor([m.encode(page)])
        full = heat(m.forward(ids, cache)[0, -1])[0]
        copy = cache["copy"][0, -1].tolist()
        cont = [j for j in range(1, t + 1) if page[j - 1] == "。" and page[j] != "~"]
        rest = sorted((j for j in range(t + 1) if page[j] != "~" and not (j and page[j - 1] == "。")), key=lambda j: -copy[j])
        tot["n"] += 1
        tot["with"] += float(full)
        tot["without"] += float(heat(mute.forward(ids)[0, -1])[0])
        tot["cont"] += float(struck(page, cont)) if cont else float(full)
        tot["heavy"] += float(struck(page, rest[:len(cont)])) if cont else float(full)
loss = tot["without"] - tot["with"]
sec = "Deletion: every"
theirs = lambda start: nums(line(start, sec).split("brought back")[1])
print(f"      deletion on every fifth poem, {tot['n']} 。 in long stanzas")
for key, start in (("cont", "continuations taken out"), ("heavy", "equally many others taken out")):
    v, lo, hi = theirs(start)
    report(f"share brought back, {start}", (tot[key] - tot["with"]) / loss, v, 2.5 * (hi - lo) / 2 + 0.01)

# 6. swap: the same draw of one 。 per poem, pages edited as text
g = torch.Generator().manual_seed(20261224 + 2)
got = {"~": [], "\n": []}
for text in T["on"]:
    ts = [t for t in range(80) if text[t] == "。" and t - text.rfind("~", 0, t + 1) >= 41]
    if not ts:
        continue
    t = ts[int(torch.randint(len(ts), (1,), generator=g))]
    head, run = text[:text.rfind("~", 0, t + 1) + 1], text[text.rfind("~", 0, t + 1) + 1:t]
    if "。" not in run or re.search(r"。[\n ]*(。|$)", run):
        continue
    for mark in got:
        page = head + re.sub(r"。[\n ]*", "。" + mark, run) + "。"
        a, b = rows(m, page)[-1], rows(mute, page)[-1]
        got[mark].append([float(a[0] - b[0]), float(a[m.id["\n"]] - b[m.id["\n"]])])
mean = lambda mark, k: 100 * sum(x[k] for x in got[mark]) / len(got[mark])
report("swap, pages used", len(got["~"]), nums(line("poems used", "Swap: one"))[0], 0)
report("swap, effect on ~ on the ~ page", mean("~", 0), nums(line("effect on ~ above 0 on the ~ page").split("page")[-1])[0], 0.051)
report("swap, effect on ~ on the line-break page", mean("\n", 0), nums(line("effect on ~ below 0 on the line-break page").split("page")[-1])[0], 0.051)
report("swap, effect on / on the line-break page", mean("\n", 1), nums(line("effect on / above 0 on the line-break page").split("page")[-1])[0], 0.051)

# 7. exploratory: the pointer's hold on the two mixed kinds of page, and the four ways as writers
sec = OUT[OUT.index("E2. why"):OUT.index("E3. the four ways")]
for way in ("free", "held"):
    a = b = n = 0
    for text in T[way]:
        body = text[:80]
        ts = [t for t in range(80) if body[t] == "。" and t - body.rfind("~", 0, t + 1) >= 41]
        if ts:
            x, y = rows(m, body), rows(mute, body)
            a, b, n = a + sum(float(x[t][0]) for t in ts), b + sum(float(y[t][0]) for t in ts), n + len(ts)
    got = next(x for x in sec.splitlines() if x.strip().startswith(way + " "))
    report(f"hold in long stanzas on '{way}' pages (n = {n})", 100 * (a - b) / n, nums(got.split("%")[2])[0], 0.051)
sec = OUT[OUT.index("E3. the four ways"):OUT.index("E4. what does she")]
for way in T:
    k = n = first = 0
    big = 0.0
    for text in T[way]:
        for t in range(80):
            if text[t] == "。" and t - text.rfind("~", 0, t + 1) >= 41:
                n, k = n + 1, k + (text[t + 1] == "~")
        first += "~" in text[1:42]
        big += len({text[i:i + 2] for i in range(80)}) / 80
    x = nums(next(z for z in sec.splitlines() if z.strip().startswith(way + " ")))
    report(f"long stanzas closed, {way}", 100 * k / n, x[0], 0.051)
    report(f"   first stanza closed within 40, {way}", 100 * first / N, x[7], 0.051)
    report(f"   distinct bigrams, {way}", big / N, x[9], 0.00051)

# 8. exploratory: what takes the place of ~, new poems
acc = {True: [0, 0.0, 0.0, 0.0], False: [0, 0.0, 0.0, 0.0]}
marks = {m.id[c] for c in "~。，？！\n ＊"}
word = torch.tensor([i not in marks for i in range(384)])
for text in texts("new-on"):
    body, d = text[:80], None
    for t in range(80):
        b = body.rfind("~", 0, t + 1)
        if body[t] != "。" or t - b < 41:
            continue
        after = [body[j + 1] for j in range(b + 1, t) if body[j] == "。"]
        if not after:
            continue
        if d is None:
            d = rows(m, body) - rows(mute, body)
        e = acc[2 * sum(c in "\n " for c in after) >= len(after)]
        e[0] += 1
        e[1] += float(d[t][m.id["~"]])
        e[2] += float(d[t][m.id["\n"]] + d[t][m.id[" "]])
        e[3] += float(d[t][word].sum())
sec = OUT[OUT.index("E4, LAST TABLE"):]
for lined, start in ((True, "in lines  "), (False, "in words  ")):
    x = nums(next(z for z in sec.splitlines() if z.strip().startswith(start)))
    n, *e = acc[lined]
    report(f"{start.strip()}: n", n, x[0], 0)
    for name, v, theirs in zip(("~", "line break and space", "words"), e, (x[1], x[4], x[7])):
        report(f"   effect on {name}", 100 * v / n, theirs, 0.051)

print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
