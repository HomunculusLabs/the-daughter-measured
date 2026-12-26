"""D40 verify (step 8 of the lane protocol).

1. Every number in the brief's body is printed in output.txt as a standalone token.
2. The main numbers come out the same from a second computation that shares no code with analyze.py: plain strings
   and dictionaries for the counting, stock forwards on whole poems for the odds, single forwards for the swap test.
"""
import gzip
import json
import math
import os
import re
import sys
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(RUNS))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D40 - the addressee.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
fails = 0


def check(name, good):
    global fails
    fails += not good
    print(("PASS  " if good else "FAIL  ") + name, flush=True)


def said(s):
    check(s, s in out)


def pc(a, b=1, d=1):
    return f"{100 * a / b:.{d}f}%"


print("1. brief numbers against output.txt")
if os.path.exists(BRIEF):
    body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
    ids_ = r"\bD\d\d\b|\b\d{8}-(?:wave|neon)\d-D\d\d\b"
    print(f"   labels skipped (brief / queue / run ids): {sorted(set(re.findall(ids_, body)))}")
    body_n = re.sub(ids_, " ", body)
    body_n = re.sub(r"(?<=\d),(?=\d{3}\b)", "", body_n.replace("−", "-"))
    tokens = sorted(set(re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%?", body_n)))
    plain = re.sub(r"(?<=\d),(?=\d{3}\b)", "", out)
    missing = []
    for t in tokens:
        hit = re.search(r"(?<![\d.])" + re.escape(t) + r"(?!\d|\.\d)", plain)
        if not hit:
            missing.append(t)
        check(f"{t:<9s} " + (f"line {plain[:hit.start()].count(chr(10)) + 1}" if hit else "missing"), bool(hit))
    print(f"   {len(tokens)} distinct numbers, {len(missing)} missing {missing or ''}")
else:
    check("the brief exists", False)
check("output is complete", "END OF OUTPUT" in out and "BLOCKED" not in out)

print("2. independent recount, plain strings")


def read(run, name):
    with gzip.open(os.path.join(RUNS, run, name), "rt", encoding="utf8") as f:
        return [json.loads(x) if x[0] == '"' else x.rstrip("\n").replace("⏎", "\n") for x in f]


poems = read("20261224-wave5-D40", "corpus.jsonl.gz")
older = (read("20261224-wave2-D08", "corpus-fresh.jsonl.gz") + read("20261224-wave4-D26", "corpus.jsonl.gz")
         + read("20261224-wave4-D30", "corpus-on.txt.gz"))
off = read("20261224-wave4-D30", "corpus-off.txt.gz")
every = poems + older
FOUR, MARKED = "你妳汝君", "妳汝君"
OLD, LOVE6 = set("何亦未之無猶兮吾侯昔"), set("愛疼戀吻親情")
NOTHAN = set("~。，？！\n ＊")
VERBS4 = "愛疼唱喚"

n = Counter("".join(x[1:] for x in poems))
tot = sum(n[c] for c in FOUR)
said("   counts " + ", ".join(f"{c} {n[c]}" for c in FOUR))
for c in FOUR:
    check(f"share of {c} {pc(n[c], tot, 2)}", f"{c} {pc(n[c], tot, 2)} [" in out)


def passages(texts):
    return [s for x in texts for s in x.split("~")[1:]]


def near(texts, S, w=5):
    """Occurrences and hits for each of the four and for the average character."""
    k, h = Counter(), Counter()
    for s in passages(texts):
        at = [j for j, c in enumerate(s) if c in S]
        for j, c in enumerate(s):
            if c in FOUR:
                key = c
            elif c in NOTHAN or c in S or c in OLD:
                continue
            else:
                key = "_"
            k[key] += 1
            h[key] += any(0 < abs(a - j) <= w for a in at)
    return k, h


k, h = near(poems, OLD)
base = h["_"] / k["_"]
said(f"base, the average character: {pc(base, 1, 2)} [")
for c in FOUR:
    r = h[c] / k[c]
    line = f"   {c}: {pc(r, 1, 2)} ["
    check(f"T3 {c} {pc(r, 1, 2)} of {k[c]}, {r / base:.2f} times the base",
          line in out and f"of {k[c]}, {r / base:.2f} times the base" in out)
k, h = near(every, LOVE6)
for c in MARKED:
    said(f"{c} {pc(h[c], k[c])}, {h[c] / k[c] / (h['你'] / k['你']):.2f} times 你")

k, h = near(every, OLD)
for c in MARKED:
    said(f"{c} {pc(h[c], k[c], 2)} of {k[c]}, {h[c] / k[c] / (h['_'] / k['_']):.2f} times the base")
k, h = near(every, set("女姊娘姐妹她"))
said(f"妳 {pc(h['妳'], k['妳'], 2)} ({h['妳']} of {k['妳']}), {h['妳'] / k['妳'] / (h['你'] / k['你']):.2f} times 你")

for lab, texts in (("all", every), ("pointer off", off)):
    nxt = Counter()
    for s in passages(texts):
        q = [c for c in s if c in FOUR]
        nxt.update(zip(q, q[1:]))
    for c in FOUR:
        same, all_ = nxt[c, c], sum(v for (a, _), v in nxt.items() if a == c)
        check(f"{lab}: after a {c} the next one is {c} again {pc(same, all_)} (n {all_})",
              re.search(rf"after a {c} the next one is {c} again {re.escape(pc(same, all_))} \[[^\]]*\] of the time \(n {all_}\)", out) is not None)

for texts, lab in ((poems, "main corpus"), (every, "all")):
    for v in VERBS4:
        f = Counter(x[j + 1] for x in texts for j in range(1, 80) if x[j] == v)
        t = sum(f.values())
        said(f"   after {v} (n {t}): " + ", ".join(f"{c} {f[c]} ({pc(f[c], t, 2)})" for c in FOUR))

nat = [x for x in open(os.path.join(RUNS, "20261224-wave2-D12", "natural.txt"), encoding="utf8").read().split("\n")
       if x and not x.startswith("#") and not x.startswith("==")]
j = "".join(nat)
han = len(re.findall("[\u4e00-\u9fff]", j))
said(f"natural.txt (D12): {len(nat)} lines, ")
check(f"natural.txt: {han} Chinese characters, " + ", ".join(f"{c} {j.count(c)}" for c in FOUR),
      f"{han} Chinese characters; " in out and all(f"{c} {j.count(c)} ({pc(j.count(c), sum(j.count(d) for d in FOUR))} of the four" in out for c in FOUR))

print("3. her odds again, stock forward on whole poems")
from tools.common import load  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
ID, V = m.id, m.vocab
four = [ID[c] for c in FOUR]
acc = {v: [0.0] * 4 for v in VERBS4}
cnt, star, nstar = Counter(), Counter(), Counter()
again = {c: [0, 0.0, 0.0, 0] for c in FOUR}  # X3: steps, share with the pointer, share without, really written
other = {c: [0, 0.0] for c in FOUR}
for a in range(0, len(poems), 125):
    part = poems[a:a + 125]
    ids, cache = torch.tensor([m.encode(x[:80]) for x in part]), {}
    p = m.forward(ids, cache).exp()
    s_ = p[..., 1].tolist()
    for b, x in enumerate(part):
        last = None
        for t in range(1, 81):
            if x[t] == "~":
                last = None
            if x[t] not in FOUR:
                continue
            if last:
                full = p[b, t - 1, four]
                bare = torch.stack([full[q] - cache["copy"][b, t - 1][ids[b] == four[q]].sum() for q in range(4)]).clamp_min(0)
                full, bare = full ** (1 / 0.85), bare ** (1 / 0.85)
                full, bare = (full / full.sum()).tolist(), (bare / bare.sum()).tolist()
                for q, c in enumerate(FOUR):
                    if c == last:
                        again[c] = [again[c][0] + 1, again[c][1] + full[q], again[c][2] + bare[q], again[c][3] + (x[t] == c)]
                    else:
                        other[c] = [other[c][0] + 1, other[c][1] + bare[q]]
            last = x[t]
    p[..., 1] = 0
    p = p ** (1 / 0.85)
    p = (p[..., four] / p.sum(-1, keepdim=True)).tolist()
    for b, x in enumerate(part):
        for t in range(1, 80):
            c = x[t]
            if c in VERBS4:
                cnt[c] += 1
                for q in range(4):
                    acc[c][q] += p[b][t][q]
            if c in FOUR:
                star[c] += s_[b][t]
                nstar[c] += 1
sh = {}
for v in VERBS4:
    z = sum(acc[v])
    sh[v] = [q / z for q in acc[v]]
    check(f"after {v} (n {cnt[v]}): the four {pc(z, cnt[v])}, shares " + ", ".join(f"{c} {pc(q, 1, 2)}" for c, q in zip(FOUR, sh[v])),
          re.search(rf"after {v} \(n {cnt[v]}\): the four {re.escape(pc(z, cnt[v]))} .*share of the four: "
                    + ".*".join(rf"{c} {re.escape(pc(q, 1, 2))} \[" for c, q in zip(FOUR, sh[v])), out) is not None)
for q, c in enumerate(FOUR[1:], 1):
    lo = min(sh["愛"][q], sh["疼"][q]) / max(sh["唱"][q], sh["喚"][q])
    hi = max(sh["愛"][q], sh["疼"][q]) / min(sh["唱"][q], sh["喚"][q])
    check(f"T2a {c}: {lo:.2f} and {hi:.2f}", re.search(
        rf"{c}: lower of 愛 疼 over higher of 唱 喚 {lo:.2f} \[.*lower of 唱 喚 {hi:.2f} \[", out) is not None)
check("raw odds of ＊ right after " + ", ".join(f"{c} {pc(star[c], nstar[c], 2)}" for c in FOUR),
      "raw odds of ＊ right after: " + ", ".join(f"{c} {pc(star[c], nstar[c], 2)}" for c in FOUR) in out)

for c in FOUR:
    k_, w_, b_, r_ = again[c]
    check(f"X3 {c} again: {pc(w_, k_)} with the pointer, {pc(b_, k_)} without, written {pc(r_, k_)} (n {k_}); after another {pc(other[c][1], other[c][0])}",
          re.search(rf"the last one was {c} \(n {k_}\): {c} again {re.escape(pc(w_, k_))} \[.*\(really written {re.escape(pc(r_, k_))}\), "
                    rf"{re.escape(pc(b_, k_))} \[.*\(n {other[c][0]}\): {re.escape(pc(other[c][1], other[c][0]))} \[", out) is not None)

print("4. the swap test again, one forward at a time, places drawn again from the strings")
D = m.W["descriptors"]
on = {r: {i for i in range(384) if float(D[r, i]) > 0.3} for r in (10, 11, 79)}
verbs = sorted(on[79])
loving = {v for v in verbs if v in on[10] | on[11]}
cand = {v: [(a, t) for a, x in enumerate(poems) for t in range(2, 80) if x[t] == V[v] and x[t + 1] in FOUR] for v in verbs}
g, used, places = torch.Generator().manual_seed(20261224), set(), []
for v in sorted(verbs, key=lambda v: (len(cand[v]), v)):
    got = 0
    for o in torch.randperm(len(cand[v]), generator=g).tolist():
        a, t = cand[v][o]
        if a not in used and got < 10:
            used.add(a)
            places.append((a, t))
            got += 1
said(f"   {len(places)} places, one per poem;")
mean4, ln = {}, {}
for v in verbs:
    s4, l3 = 0.0, [0.0] * 3
    for a, t in places:
        p = m.forward(torch.tensor([m.encode(poems[a][:t] + V[v])]))[0, -1].exp()
        p[1] = 0
        p = p ** (1 / 0.85)
        p = (p[four] / p.sum()).tolist()
        s4 += sum(p)
        for q in range(3):
            l3[q] += math.log(p[q + 1] / p[0])
    mean4[v], ln[v] = s4 / len(places), [x / len(places) for x in l3]
kept = [v for v in verbs if mean4[v] >= 0.05]
said(f"   {len(kept)} of {len(verbs)} verbs take a 'you' at least 5% of the time")
for q, c in enumerate(MARKED):
    a = [ln[v][q] for v in kept if v in loving]
    b = [ln[v][q] for v in kept if v not in loving]
    f = math.exp(sum(a) / len(a) - sum(b) / len(b))
    said(f"   {c} against 你: {f:.2f} times as likely after a loving verb as after another")
    top = max(kept, key=lambda v: ln[v][q])
    said(f"{c} per 100 你, by verb: {V[top]}{'*' if top in loving else ''} {100 * math.exp(ln[top][q]):.2f}")

print("----")
print("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off")
sys.exit(bool(fails))
