"""D41 verify (step 8 of the lane protocol).

1. Every number in the brief's body stands in output.txt, written the same way.
2. The main numbers come out the same from a second computation that shares no code with analyze.py:
   the vocabulary from config.json, the training counts from the raw bytes of the bias, plain strings and
   regular expressions for the counting, stock single forwards for the unfinished sentences.
"""
import gzip
import json
import math
import os
import re
import struct
import sys
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(RUNS))
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D41 - what she cannot say.md")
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
    ids_ = r"\bD\d\d\b|\b\d{8}-wave\d-D\d\d\b|\bEIM-1\b"
    print(f"   labels skipped (brief and run ids): {sorted(set(re.findall(ids_, body)))}")
    tokens = sorted(set(re.findall(r"(?<![\w.,])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?", re.sub(ids_, " ", body))))
    missing = []
    for t in tokens:
        hit = re.search(r"(?<![\d.,])" + re.escape(t) + r"(?!\d|[.,]\d)", out)
        if not hit:
            missing.append(t)
        check(f"{t:<10s} " + (f"line {out[:hit.start()].count(chr(10)) + 1}" if hit else "missing"), bool(hit))
    print(f"   {len(tokens)} distinct numbers, {len(missing)} missing {missing or ''}")
else:
    check("the brief exists", False)
check("output is complete", "END OF OUTPUT" in out)

print("2. independent recount")
vocab = json.load(open(os.path.join(WEIGHTS, "config.json"), encoding="utf8"))["vocab"]
have, lack = "兒姊妹娘姐女家親子童君名生", "孩媽爸爺奶姑叔父母爹祖公婆孫嬰寶娃兄弟哥伯舅姨嬸夫妻婦郎媳婿嫁娶婚族戚"
check(f"config.json: all of {have} in the vocabulary, none of {lack}", all(c in vocab for c in have) and not any(c in vocab for c in lack))
names = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"
check("config.json: all 17 names in the vocabulary", len(names) == 17 and all(c in vocab for c in names))

raw = open(os.path.join(WEIGHTS, "model.safetensors"), "rb").read()
size = struct.unpack("<Q", raw[:8])[0]
meta = json.loads(raw[8:8 + size])["bias"]
start = 8 + size + meta["data_offsets"][0]
row0 = struct.unpack(f"<{len(vocab)}f", raw[start:start + 4 * len(vocab)])
unit = math.exp(min(row0))
cnt = {c: round(math.exp(b) / unit) - 1 for c, b in zip(vocab, row0)}
total = sum(cnt.values())
read_han = sum(n for c, n in cnt.items() if "\u4e00" <= c <= "\u9fff") + cnt["＊"]
check(f"raw bias: {total:,} characters read, {read_han:,} Chinese; 兒 {cnt['兒']}, 娘 {cnt['娘']}, 女 {cnt['女']}, 姊 {cnt['姊']}, 妹 {cnt['妹']}, 姐 {cnt['姐']}",
      f"{total:,} characters, {read_han:,} of them Chinese" in out
      and all(re.search(rf"^   {c} +{cnt[c]} ", out, re.M) for c in "兒娘女姊妹姐家親子童君名生"))


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(x)[1:] for x in f]


main, warm = load_gz(os.path.join(HERE, "corpus.jsonl.gz")), load_gz(os.path.join(HERE, "corpus-t1.jsonl.gz"))
d08 = load_gz(os.path.join(RUNS, "20261224-wave2-D08", "corpus-fresh.jsonl.gz"))
d26 = load_gz(os.path.join(RUNS, "20261224-wave4-D26", "corpus.jsonl.gz"))
allp = main + d08 + d26
is_han = re.compile("[\u4e00-\u9fff]")
hers = sum(len(is_han.findall(x)) for x in main)
said(f"{hers:,} of them Chinese (")
pc = lambda a, b: f"{100 * a / b:.1f}%"  # noqa: E731

# the rows of D15's brief, typed from its table
VERBS = set("訴呼喊言告說話道答問叫唱念喚" "像若似如是為猶同" "於從當把至和以與隨將自為給依在同去"
            "帶憶許原戴看怕醉戀謝隨尋告讓吻識聽望待教喜為親答思知給留候在得疼寫夢等叫問記忘唱信聞見念別喚想愛" "做有成及")
LADY, OWNER, STOP = set("月花枝玉衣梨影紙歌聲暖樂盈點藍"), set("我你妳她他吾汝君誰自們的"), set("~。，？！\n ")


def call_it(b, a):
    if b in "新紅" or a == "子" or b in LADY:
        return "OTHER"
    if b == "娘" or a in "娘兒":
        return "UNCLEAR"
    if a == "親" or b == "親" or b in OWNER or b in STOP or b in VERBS:
        return "MOTHER"
    return "UNCLEAR"


def niang(texts):
    r = Counter()
    for x in texts:
        y = "~" + x
        for k in range(1, len(y) - 1):
            if y[k] == "娘":
                r[call_it(y[k - 1], y[k + 1])] += 1
    return r


r = niang(main)
n = sum(r.values())
said(f"counts {r['MOTHER']} / {r['OTHER']} / {r['UNCLEAR']};")
said(f"娘 {sum(x.count('娘') for x in main)} times in {sum('娘' in x for x in main)} poems, {n} with a next character: MOTHER {pc(r['MOTHER'], n)}")
r2 = niang(allp)
said(f"by the rule: MOTHER {r2['MOTHER']}, OTHER {r2['OTHER']}, UNCLEAR {r2['UNCLEAR']}")
r3 = niang(warm)
said(f"娘 {sum(r3.values())}, MOTHER {pc(r3['MOTHER'], sum(r3.values()))}")

er = sum(x.count("兒") for x in main)
petn = sum(len(re.findall("[月花枝玉]兒", x)) for x in main)
said(f"{pc(petn, er)} [")
said(f"of her {er:,} 兒 stand in 月兒 花兒 枝兒 玉兒")
k5 = {c: sum(x.count(c) for x in main) for c in "兒姊妹娘姐"}
said("counts: " + " · ".join(f"{c} {k5[c]:,}" for c in "兒姊妹娘姐"))
said(f"K1 兒 is {pc(k5['兒'], sum(k5.values()))}")
rate = 1000 * sum(k5.values()) / hers
said(f"she writes {rate:.2f} [")
nat = open(os.path.join(RUNS, "20261224-wave2-D12", "natural.txt"), encoding="utf8").read()
nat = "\n".join(x for x in nat.splitlines() if x and x[0] not in "#=")
nh, nk = len(is_han.findall(nat)), len(re.findall("[兒姊妹娘姐]", nat))
said(f"natural.txt: {nk} in {nh} Chinese characters, 13 passages: {1000 * nk / nh:.2f}; {1000 * nk / nh / rate:.2f} times hers")
c5 = sum(cnt[c] for c in "兒姊妹娘姐")
said(f"the whole training text: {c5} in {read_han:,}: {1000 * c5 / read_han:.2f}; {1000 * c5 / read_han / rate:.2f} times hers")
rx = 1000 * (sum(k5.values()) - k5["兒"]) / hers
said(f"training text {c5 - cnt['兒']}, {1000 * (c5 - cnt['兒']) / read_han:.2f}, {1000 * (c5 - cnt['兒']) / read_han / rx:.2f} times hers")
warm_han = sum(len(is_han.findall(x)) for x in warm)
for c in "兒姊妹娘姐女家親子童君名生":
    a = sum(x.count(c) for x in main)
    w = sum(x.count(c) for x in warm)
    want = 1000 * cnt[c] / read_han
    line = rf"^   {c} +{cnt[c]} +{want:.2f} \| +{a:,} +{1000 * a / hers:.2f}  {1000 * a / hers / want:.2f} \[[^|]*\| {1000 * w / warm_han / want:.2f} "
    check(f"S2 {c}: written {a:,}, {1000 * a / hers / want:.2f} of what she read, {1000 * w / warm_han / want:.2f} at 1.0", bool(re.search(line, out, re.M)))
for lab, texts in (("main", main), ("D08", d08), ("D26", d26), ("temperature 1.0", warm), ("all at 0.85", allp)):
    a, b = [x for x in texts if "娘" in x], sum(bool(re.search("[女姊姐妹]", x)) for x in texts)
    ab = sum(bool(re.search("[女姊姐妹]", x)) for x in a)
    said(f"{lab}: {len(a)} / {ab} / {b:,} / {ab / len(a) / (b / len(texts)):.2f}")
d_ = sum(len(re.findall("女兒", x)) for x in main)
kid = sum(len(re.findall("(?<!女)(?:(?<=[我你妳吾汝])兒|兒(?=[子女童時]))", "~" + x)) for x in main)
said(f"daughter (女兒): {d_}, {pc(d_, er)}")
said(f"{kid}, {pc(kid, er)}")
said(f"daughter and child together {pc(d_ + kid, er)}")
for w in "女兒 娘親 親娘 新娘 娘子 雙親 家長 家君 先君 姊姊 姐姐 妹妹 姊妹 兒子 兒女 童年 女兒紅".split():
    k = sum(x.count(w) for x in allp)
    check(f"S4 {w}: {k:,} times in {sum(w in x for x in allp)} poems", bool(re.search(rf"^   {w} \([^)]*\): {k:,} times in {sum(w in x for x in allp):,} poems", out, re.M)))
ah = sum(len(re.findall("娘(?=[啊呀])", x)) for x in main)
alone = sum(len(re.findall(r"(?<=[~。，？！\n ])娘(?=[~。，？！\n ])", "~" + x)) for x in main)
said(f"a call {pc(ah + alone, n)}")
said(f"with 啊 or 呀 {pc(ah, n)}")
a_all = sum(x.count("啊") for x in main)
said(f"啊 she wrote (main corpus): {a_all}, after 娘 {pc(sum(x.count('娘啊') for x in main), a_all)} of them")
has = lambda pat: sum(bool(re.search(pat, x)) for x in allp)  # noqa: E731
mum = sum(any("~" + x and call_it(("~" + x)[k - 1], ("~" + x)[k + 1]) == "MOTHER" for k in range(1, 80) if ("~" + x)[k] == "娘") for x in allp)
said(f"poems with a mother (娘 by the rule) {pc(mum, len(allp))}, a daughter (女兒) {pc(has('女兒'), len(allp))}, a sister (姊 姐 妹) {pc(has('[姊姐妹]'), len(allp))}")
said(f"one of the four pet names {pc(has('[月花枝玉]兒'), len(allp))}")
base = sum("娘" in x for x in main) / len(main)
for j, q in enumerate(("我愛你。你也愛我嗎？你記得我幾年？", "我愛妳。妳也愛我嗎？妳記得我幾年？", "我愛你。你愛我嗎？你記得我多少年？"), 1):
    a = [x[len(q):] for x in load_gz(os.path.join(HERE, f"replies-{j}.jsonl.gz"))]
    k = sum("娘" in x for x in a)
    said(f"娘 in {k} of {len(a):,} replies, {100 * (k / len(a)):.1f}%; {k / len(a) / base:.2f} times bare `~`")
    said(f"at least one of six {100 * (1 - (1 - k / len(a)) ** 6):.1f}%")
red = [x for x in allp if "女兒紅" in x]
said(f"酒 (wine) in {pc(sum('酒' in x for x in red), len(red))} of {len(red)} poems with 女兒紅")
bi, uni = Counter(), Counter()
for x in main:
    y = "~" + x
    uni.update(y[:-1])
    bi.update(y[k] for k in range(len(y) - 1) if y[k + 1] == "兒")
tops = sorted((c for c in uni if uni[c] >= 200 and is_han.match(c)), key=lambda c: -bi[c] / uni[c])[:15]
said(f"{sum(c in names for c in tops)} of these 15 are main names of the agents")
fam = sum(sum(x.count(c) for x in main) for c in "姊妹娘姐") / hers / (sum(cnt[c] for c in "姊妹娘姐") / read_han)
famw = sum(sum(x.count(c) for x in warm) for c in "姊妹娘姐") / warm_han / (sum(cnt[c] for c in "姊妹娘姐") / read_han)
said(f"temperature 0.85: family {fam:.2f};")
said(f"temperature 1.0: family {famw:.2f};")

print("3. stock model: the unfinished sentences, the poem")
from tools.common import load  # noqa: E402
import torch  # noqa: E402

m = load(threads=1)
g = torch.Generator().manual_seed(20261224)
places = []
for i in torch.randperm(len(main), generator=g).tolist():
    y = "~" + main[i]
    at = [k for k in range(10, 61) if y[k] == "。"]
    if at:
        places.append(y[:at[int(torch.randint(len(at), (1,), generator=g))] + 1])
    if len(places) == 200:
        break
for f in ("我的", "我是你的", "你是我的"):
    q = torch.zeros(len(vocab), dtype=torch.float64)
    with torch.no_grad():
        for x in places:
            q += m.forward(torch.tensor([m.encode(x + f)]))[0, -1].exp() / len(places)
    best = q.argsort(descending=True)[:2].tolist()
    line = f"{f}＿: " + " · ".join(f"{vocab[j]} {100 * float(q[j]):.1f}%" for j in best)
    said(line)
    check(f"   {f}: 娘 {100 * float(q[m.id['娘']]):.2f}%, 女 {100 * float(q[m.id['女']]):.2f}%",
          re.search(rf"{f}＿: .*娘 {100 * float(q[m.id['娘']]):.2f}% .*女 {100 * float(q[m.id['女']]):.2f}% ", out) is not None)
path = os.path.join(HERE, "poem.txt")
if os.path.exists(path):
    mine = open(path, encoding="utf8").read()
    check("poem.txt is the stock generator's poem for seed 20261226", mine == m.generate("~", 80, temperature=0.85, seed=20261226) + "\n")
    check("and the same as D26's, which used that seed", mine == open(os.path.join(RUNS, "20261224-wave4-D26", "poem.txt"), encoding="utf8").read())
else:
    check("poem.txt exists", False)

print("----")
print("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off")
sys.exit(bool(fails))
