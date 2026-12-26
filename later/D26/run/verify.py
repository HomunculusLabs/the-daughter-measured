"""D26 verify (step 8 of the lane protocol).

1. Every number in the brief's body is printed in output.txt as a standalone token.
2. The headline numbers come out the same from a second computation that shares no code with
   analyze.py: plain strings, regular expressions and dictionaries for the counting, stock
   single forwards and a rebuilt embedding for the two swap tests.
"""
import gzip
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D26 - which tenderness.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
fails = 0


def check(name, good):
    global fails
    fails += not good
    print(("PASS  " if good else "FAIL  ") + name)


def said(line_):
    check(line_, line_ in out)


print("1. brief numbers against output.txt")
if os.path.exists(BRIEF):
    body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
    ids_ = r"\bD\d\d\b|\b\d{8}-wave\d-D\d\d\b"
    print(f"   labels skipped (brief / queue / run ids): {sorted(set(re.findall(ids_, body)))}")
    body_n = re.sub(ids_, " ", body)
    body_n = re.sub(r"(?<=\d),(?=\d{3}\b)", "", body_n.replace("−", "-"))  # 20,000 -> 20000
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
check("output is complete", "END OF OUTPUT" in out)

print("2. independent recount, plain strings")
with gzip.open(os.path.join(HERE, "corpus.jsonl.gz"), "rt", encoding="utf8") as f:
    poems = [json.loads(x) for x in f]
with gzip.open(os.path.join(HERE, "corpus-t1.jsonl.gz"), "rt", encoding="utf8") as f:
    warm = [json.loads(x) for x in f]
PER, CLO = "你妳我他她吾汝君自人誰兒女童姊姐娘妹", "~。，？！\\n 了嗎呢啊呀嘛吧啦麼"
SOMEONE = f"(?:[{PER}]|[了著過][{PER}]|愛)"
RX = {"CHERISH": f"(?<![頭手身眼髮])疼(?={SOMEONE})",
      "ACHE": f"(?<=[頭手身眼髮])疼(?=[\\s\\S])|(?<=心)疼(?=[\\s\\S])(?!{SOMEONE})|"
              f"(?<![頭手身眼髮心{PER}])疼(?=[{CLO}])(?!{SOMEONE})"}
pct = lambda a, b: f"{100 * a / b:.1f}%"  # noqa: E731


def tally(texts):
    n = {k: sum(len(re.findall(rx, x)) for x in texts) for k, rx in RX.items()}
    n["next"] = sum(len(re.findall("疼(?=[\\s\\S])", x)) for x in texts)
    n["UNCLEAR"] = n["next"] - n["CHERISH"] - n["ACHE"]
    n["all"] = sum(x.count("疼") for x in texts)
    for ch in "疼愛":
        n["pron" + ch] = sum(len(re.findall(f"(?<=[我你妳]){ch}", x)) for x in texts)
        n["body" + ch] = sum(len(re.findall(f"(?<=[頭心手身眼髮]){ch}", x)) for x in texts)
        n["all" + ch] = sum(x.count(ch) for x in texts)
        n["next" + ch] = sum(len(re.findall(f"{ch}(?=[\\s\\S])", x)) for x in texts)
        n["you" + ch] = sum(len(re.findall(f"{ch}(?=你)", x)) for x in texts)
    return n


t = tally(poems)
check(f"疼 {t['all']} times, 愛 {t['all愛']} times",
      f"疼 {t['all']} times" in out and f"愛 {t['all愛']} times" in out)
check(f"sense counts {t['CHERISH']} / {t['ACHE']} / {t['UNCLEAR']} of {t['next']}",
      f"counts {t['CHERISH']} / {t['ACHE']} / {t['UNCLEAR']};" in out and f"of {t['next']} 疼, CHERISH {pct(t['CHERISH'], t['next'])}" in out)
check(f"before 疼: pronoun {pct(t['pron疼'], t['all'])}, body part {pct(t['body疼'], t['all'])}, ratio "
      f"{t['pron疼'] / max(t['body疼'], 0.5):.2f}",
      f"before 疼 a pronoun {pct(t['pron疼'], t['all'])}" in out and f"a body part {pct(t['body疼'], t['all'])}" in out
      and f"ratio {t['pron疼'] / max(t['body疼'], 0.5):.2f}" in out)
check(f"before 愛: pronoun {pct(t['pron愛'], t['all愛'])}, body part {pct(t['body愛'], t['all愛'])}",
      f"before 愛 (n {t['all愛']}): body part {pct(t['body愛'], t['all愛'])}" in out)
y = t["you疼"] / t["next疼"], t["you愛"] / t["next愛"]
check(f"P(你|疼) {100 * y[0]:.1f}%, P(你|愛) {100 * y[1]:.1f}%, ratio {y[0] / y[1]:.3f}",
      f"after 疼 (n {t['next']}): P(你) {100 * y[0]:.1f}%" in out and f"P(你) {100 * y[1]:.1f}%" in out
      and f"P(你|疼) / P(你|愛) = {y[0] / y[1]:.3f}" in out)
w = tally(warm)
check(f"temperature 1: {w['all']} 疼, CHERISH {pct(w['CHERISH'], w['next'])}, ACHE {pct(w['ACHE'], w['next'])}",
      f"{w['all']} 疼, {w['all愛']} 愛; CHERISH {pct(w['CHERISH'], w['next'])}, ACHE {pct(w['ACHE'], w['next'])}" in out)

print("   T3, plain dictionaries")
aft, bef = defaultdict(list), defaultdict(list)
for x in poems:
    for k in range(1, 81):
        bef[x[k]].append(x[k - 1])
        if k < 80:
            aft[x[k]].append(x[k + 1])


def js(a, b):
    a, b, na, nb = Counter(a), Counter(b), len(a), len(b)
    s = 0.0
    for ch in set(a) | set(b):
        p, q = a[ch] / na, b[ch] / nb
        for u in (p, q):
            if u:
                s += u * math.log2(2 * u / (p + q)) / 2
    return s


def rank(side):
    d = {}
    for ch in aft:
        if ch not in "~愛" and len(aft[ch]) >= 200:
            x = side[ch]
            parts = [x[i:i + 200] for i in range(0, min(len(x), 8000) - 199, 200)]
            d[ch] = sum(js(q, side["愛"]) for q in parts) / len(parts)
    return sorted(d, key=d.get).index("疼") + 1, len(d)


(ra, K), (rb, _) = rank(aft), rank(bef)
said(f"among {K} characters written at least 200 times, 疼's surroundings rank {ra} (after) and {rb} (before)")

print("   S3, S5, S6")
heart = [x[k + 1] for x in poems for k in range(1, 80) if x[k] == "疼" and x[k - 1] == "心"]
if heart:
    said(f"心疼 {len(heart)} times with a next character")
    said(f"a person follows {pct(sum(c in PER for c in heart), len(heart))}")
for lab, S in (("family", "家姐姊娘妹兒女童"), ("hurt", "碎離逢淚落秋別寂舊冷")):
    r = {}
    for ch in "疼愛":
        got = [any(c in S for c in x[max(0, k - 10):k] + x[k + 1:k + 11]) for x in poems for k in range(1, 81) if x[k] == ch]
        r[ch] = sum(got) / len(got)
    said(f"within 10: 疼 {100 * r['疼']:.1f}%, 愛 {100 * r['愛']:.1f}%, ratio {r['疼'] / r['愛']:.2f}")
tri = Counter(x[k - 1:k + 2] for x in poems for k in range(1, 80) if x[k] == "疼" and x[k - 1] in "我你妳" and x[k + 1] in "我你妳")
for a, b in tri.most_common(3):
    said(f"{a} {b}")

print("3. the swap tests again, stock single forwards")
from tools.common import load  # noqa: E402
import torch  # noqa: E402

m = load(threads=1)
V, ID = m.vocab, m.id
PI = [ID[c] for c in PER]
sites = [(a, k) for a, x in enumerate(poems) for k in range(1, 81) if x[k] == "疼"]
sel = [(a, k) for a, k in sites if 2 <= k <= 79]
order = torch.rand(len(sel), generator=torch.Generator().manual_seed(20261224)).argsort().tolist()
seen, places = set(), []
for o in order:
    if sel[o][0] not in seen and len(places) < 300:
        seen.add(sel[o][0])
        places.append(sel[o])


def person_after(txt):
    p = m.forward(torch.tensor([m.encode(txt)]))[0, -1].exp()
    return float(p[PI].sum()), float(p[ID["你"]])


mean = {}
for ch in "疼愛":
    for front in "我你妳頭手身眼髮心":
        got = [person_after(poems[a][:k - 1] + front + ch)[0] for a, k in places]
        mean[front + ch] = sum(got) / len(got)
d = {ch: (sum(mean[f + ch] for f in "頭手身眼髮") / 5) / (sum(mean[f + ch] for f in "我你妳") / 3) for ch in "疼愛"}
check(f"S4 drop: 疼 {d['疼']:.2f}, 愛 {d['愛']:.2f}, 疼 against 愛 {d['疼'] / d['愛']:.2f}",
      all(x in out for x in (f"relative to after a pronoun: 疼 {d['疼']:.2f} ", f", 愛 {d['愛']:.2f} ",
                             f"疼 against 愛 {d['疼'] / d['愛']:.2f} ")))
base = [person_after(poems[a][:k + 1]) for a, k in places]
E = m.embed.clone()
Dt = m.W["descriptors"]
for lab, rows in (("love marks 10 and 11", (10, 11)), ("hurt or body marks 31, 45 and 87", (31, 45, 87))):
    col = Dt[:, ID["疼"]].clone()
    for r in rows:
        col[r] = Dt[r, ID["~"]]  # `~` carries none of these marks: the row's off value
    m.embed = E.clone()
    m.embed[ID["疼"]] = m.W["input.word"][:, ID["疼"]] + m.W["input.meaning"] @ col
    got = [person_after(poems[a][:k + 1])[0] for a, k in places]
    m.embed = E
    gap = 100 * (sum(got) - sum(b[0] for b in base)) / len(places)
    line_ = f"a person next {100 * sum(got) / len(got):.1f}% ({gap:+.1f} points"
    check(f"S9 {lab}: {line_})", re.search(rf"^   {re.escape(lab)} +{re.escape(line_)}", out, re.M) is not None)

print("----")
print("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off")
sys.exit(bool(fails))
