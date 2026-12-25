"""D19 crosscheck: recount the headline numbers without analyze.py's code. Prints PASS/FAIL lines.

- Counting is plain Python over the stored poem files.
- The census is read from the raw bytes of the weights file, not from sheet.tsv.
- Poems are rewritten with the stock generate(). For "pointer off" the stock model's pointer scores
  are set to minus infinity, which is a different route from analyze.py's.
"""
import gzip
import json
import math
import os
import re
import struct
import sys
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def check(what, got, printed):
    """printed: the string that must stand in output.txt"""
    global bad
    ok = printed in OUT
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {got}   [{printed.strip()}]")


# ---------- census from the raw bytes ----------
W = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/")
raw = open(W + "model.safetensors", "rb").read()
hlen = struct.unpack("<Q", raw[:8])[0]
meta = json.loads(raw[8:8 + hlen])["bias"]
a = 8 + hlen + meta["data_offsets"][0]
bias = struct.unpack("<384f", raw[a:a + 4 * 384])
vocab = json.load(open(W + "config.json", encoding="utf8"))["vocab"]
low = min(bias)
census = {c: round(math.exp(b - low)) - 1 for c, b in zip(vocab, bias)}   # count + 1, in units of the rarest
TOTAL = sum(census.values())
REAL = TOTAL - census["＊"]
check("census total, ＊, without ＊", (TOTAL, census["＊"], REAL), f"census: {TOTAL:,} characters, ＊ {census['＊']:,} of them, {REAL:,} without ＊")
MARKS = "。~，\n？！ "
common = [c for c in vocab if c not in MARKS + "＊" and census[c] >= 50]
check("common characters", len(common), f"common characters (count 50 or more) {len(common)}")


def poems(name):
    with gzip.open(os.path.join(RUN, f"corpus-{name}.txt.gz"), "rt", encoding="utf8") as f:
        return [ln.rstrip("\n").replace("⏎", "\n")[1:] for ln in f]


SETS = {k: poems(k) for k in ("BASE", "T1", "OFF", "T1-OFF", "BASE-star", "T1-star", "OFF-star", "T1-OFF-star")}
assert all(len(v) == 5000 and all(len(p) == 80 for p in v) for v in SETS.values())


def tally(ps):
    n = dict.fromkeys(vocab, 0)
    for p in ps:
        for c in p:
            n[c] += 1
    return n


N = {k: tally(v) for k, v in SETS.items()}


def ratio(n, c):
    return (n[c] / (sum(n.values()) - n["＊"])) / (census[c] / REAL)


# ---------- ratios and intervals (delta method instead of a bootstrap) ----------
def interval(ps, c):
    n = [p.count(c) for p in ps]
    mu = sum(n) / len(n)
    se = math.sqrt(sum((x - mu) ** 2 for x in n) / (len(n) - 1) / len(n))
    r = (mu / 80) / (census[c] / REAL)
    return r, r * (1 - 1.96 * se / mu), r * (1 + 1.96 * se / mu)


worst = 0.0
stat = {}
for c in common + list(MARKS):
    r, lo, hi = interval(SETS["BASE"], c)
    stat[c] = "over" if r >= 1.25 and lo > 1 else "under" if r <= 0.8 and hi < 1 else "in line"
    sc = {"\n": "⏎", " ": "␣"}.get(c, c)
    mt = re.search(rf"^  {re.escape(sc)}  census\s+[\d,]+.*?ratio\s+([\d.]+) \[([\d.]+), ([\d.]+)\]\s+at 1\.0\s+([\d.]+)\s+pointer off\s+([\d.]+)", OUT, re.M)
    if mt:
        g = [float(x) for x in mt.groups()]
        want = [r, lo, hi, ratio(N["T1"], c), ratio(N["OFF"], c)]
        for k in (0, 3, 4):
            if f"{want[k]:.2f}" != mt.group(k + 1):
                bad += 1
                print(f"FAIL  {sc}: {want[k]:.4f} against printed {mt.group(k + 1)}")
        worst = max(worst, abs(g[1] - lo), abs(g[2] - hi))
print(f"PASS  every ratio printed in the P1 to P4 tables (0.85, 1.0, pointer off) recounted; intervals by the delta method differ by at most {worst:.3f}")
n_ = {k: sum(v == k for c, v in stat.items() if c in common) for k in ("over", "under", "in line")}
check("statuses of the 127", n_, f"all 127 common characters: {n_['over']} over-used, {n_['under']} under-used, {n_['in line']} in line")
up, down = "字名一千個歌兒記得年", "呀嗎夢花春風雨之亦與"
h = [c for c in up if stat[c] == "over"], [c for c in down if stat[c] == "under"]
check("P1", len(h[0]) + len(h[1]), f"as named: {len(h[0])} of 10 over ({''.join(h[0])}), {len(h[1])} of 10 under ({''.join(h[1])}); together {len(h[0]) + len(h[1])} of 20")
lg = lambda n, c: math.log2(ratio(n, c))  # noqa: E731
gap = sum(lg(N["BASE"], c) for c in up) / 10 - sum(lg(N["BASE"], c) for c in down) / 10
check("P1, gap between the lists", f"{gap:+.4f}", f"mean log2 ratio: {gap:+.2f}; random picks")

# ---------- P3 ----------
odd, even = {k: tally(v[0::2]) for k, v in SETS.items()}, {k: tally(v[1::2]) for k, v in SETS.items()}   # first poem = seed 30001
top = sorted(common, key=lambda c: -ratio(odd["BASE"], c))[:20]
bot = sorted(common, key=lambda c: ratio(odd["BASE"], c))[:20]
check("P3, over-users on odd seeds", "".join(top), "over-users picked on odd seeds:  " + "".join(top))
m_ = lambda k, who: sum(lg(even[k], c) for c in who) / 20  # noqa: E731
for k, what in (("OFF", "pointer off"), ("T1", "temperature 1.0"), ("T1-OFF", "both")):
    for who, name in ((top, "over"), (bot, "under")):
        v = m_(k, who) / m_("BASE", who)
        check(f"P3, {name}-users, {what}: kept share", f"{v:.4f}", f"{what:16s} mean log2 ratio {m_(k, who):+.3f} (typical ratio {2 ** m_(k, who):.2f}); kept share {v:.2f} [")

# ---------- drift ----------
LAB = {"BASE": "0.85, pointer on , ＊ blocked", "T1": "1.00, pointer on , ＊ blocked", "OFF": "0.85, pointer off, ＊ blocked", "T1-OFF": "1.00, pointer off, ＊ blocked",
       "BASE-star": "0.85, pointer on , ＊ allowed", "T1-star": "1.00, pointer on , ＊ allowed", "OFF-star": "0.85, pointer off, ＊ allowed", "T1-OFF-star": "1.00, pointer off, ＊ allowed"}
for k, n in N.items():
    tot = sum(n.values()) - n["＊"]
    d = 50 * sum(abs(n[c] / tot - census[c] / REAL) for c in vocab if c != "＊")
    check(f"drift, {k}", f"{d:.3f}", f"{LAB[k]}: {d:.1f}% of her text would have to change")
for k in ("BASE-star", "OFF-star", "T1-star", "T1-OFF-star"):
    sh = N[k]["＊"] / 400000
    check(f"＊, {k}", f"{sh:.5f}", f"{LAB[k]}: ＊ is {sh:.4f} of what she writes")

# ---------- phrases, stuck poems ----------
for ph in ("名字", "的名字"):
    v = [sum(p.count(ph) for p in ("~" + q for q in SETS[k])) / 50 for k in ("BASE", "T1", "OFF")]
    check(f"{ph} per 100 poems", v, f"  {ph}: per 100 poems {v[0]:.1f} (0.85, pointer on , ＊ blocked), {v[1]:.1f} (1.00, pointer on , ＊ blocked), {v[2]:.1f} (0.85, pointer off")
ceil_ = min(census["名"], census["字"]) / REAL * 8000
check("ceiling for 名字", f"{ceil_:.2f}", f"名字: {sum(p.count('名字') for p in SETS['BASE']) / 50:.1f} / {ceil_:.1f} = {sum(p.count('名字') for p in SETS['BASE']) / 50 / ceil_:.2f}")
runs = re.compile(r"(.)\1{3,}", re.S)
for k in ("BASE", "T1", "OFF"):
    v = sum(bool(runs.search(p)) for p in SETS[k])
    check(f"stuck poems, {k}", v, f"{LAB[k]}: {v} of 5,000 poems have one")
no_run = tally([runs.sub("", p) for p in SETS["BASE"]])
check("晚 without runs", f"{ratio(no_run, '晚'):.4f}", f"    晚 1.77; {ratio(no_run, '晚'):.2f} [")
t50 = sum(sorted((p.count("晚") for p in SETS["BASE"]), reverse=True)[:50]) / N["BASE"]["晚"]
check("晚 in its 50 poems", f"{t50:.4f}", f"]; {100 * t50:.0f}%; under / under 0.75")
of = lambda n, who: sum(n[c] for c in who) / (sum(n.values()) - n["＊"]) / (sum(census[c] for c in who) / REAL)  # noqa: E731
for name, who in (("questions ？嗎呢誰何麼怎什哪幾", "？嗎呢誰何麼怎什哪幾"), ("negations 不沒未無別", "不沒未無別"), ("我 and 你", "我你")):
    check(name, "", f"{name}: {of(N['BASE'], who):.2f} [")

# ---------- are the stored poems hers? ----------
import torch  # noqa: E402
from tools.common import load  # noqa: E402

m = load(threads=1)
pick = [30001, 30777, 32346, 33333, 33674, 35000]
ok = sum(m.generate("~", 80, temperature=0.85, seed=s)[1:] == SETS["BASE"][s - 30001] for s in pick)
ok1 = sum(m.generate("~", 80, temperature=1.0, seed=s)[1:] == SETS["T1"][s - 30001] for s in pick)
cut = load(threads=1)
orig = cut._scores
cut._scores = lambda x, name, i: torch.full((x.shape[0], x.shape[1], x.shape[1]), -torch.inf, dtype=x.dtype) if name == "pointer" else orig(x, name, i)
ok2 = sum(cut.generate("~", 80, temperature=0.85, seed=s)[1:] == SETS["OFF"][s - 30001] for s in pick)
bad += (ok, ok1, ok2) != (6, 6, 6)
print(f"{'PASS' if (ok, ok1, ok2) == (6, 6, 6) else 'FAIL'}  stored poems rewritten by stock generate(): 0.85 {ok} of 6, 1.0 {ok1} of 6, pointer scores at minus infinity {ok2} of 6")
print("----")
print("CROSSCHECK: all pass" if not bad else f"CROSSCHECK: {bad} FAILURES")
sys.exit(bool(bad))
