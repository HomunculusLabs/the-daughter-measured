"""Verify brief D37 against output.txt: every number must be printed there, every table cell must match the run, and
the worded claims must hold. Exits non-zero on any failure.

  python3 verify.py [another copy of the brief] | tee verify.txt"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D37 - what carries the moon.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
cc = open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read()
_, front, body = open(BRIEF, encoding="utf8").read().split("---\n", 2)
flat = " ".join(body.split())
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token of the text ----------
text = body
for label in (r"20261224-wave4-D37", r"\bD\d\d\b", r"[Ll]ayer-[01]", r"layer 1's", r"3 of 4 tests", r"\bn\d+\b"):
    text = re.sub(label, " ", text)                     # labels and names, not results
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", text)))
for t in tokens:
    core = t.lstrip("+")
    check(f"number {t}", re.search(r"(?<![\w.,-])[+]?" + re.escape(core) + r"(?![\w%]|\.\d|,\d)", out) is not None
          or (not t.endswith("%") and re.search(r"(?<![\w.,-])[+]?" + re.escape(core) + r"(?![\w]|\.\d|,\d)", out) is not None))
print(f"      {len(tokens)} distinct number tokens checked")

num = lambda s: s.replace("*", "").replace("+", "").strip()  # noqa: E731


def rows(first):
    """Cells of the brief's table whose header starts with `first`."""
    block = body[body.index(first):].split("\n\n")[0].splitlines()[2:]
    return [[c.strip() for c in r.strip("|").split("|")] for r in block]


# ---------- 2. the preregistered table ----------
same = {n: (p, l) for n, p, l in re.findall(r"^   without the (table|layer-0 MLP|layer-1 MLP|pointer)\s+(\S+%) \[.*?\]\s+loss (\S+ \[\S+ \S+\])", out, re.M)}
free = {n: (p, l) for n, p, l in re.findall(r"^   no (table|layer-0 MLP|layer-1 MLP|pointer)\s+after the four (\S+%) .*, loss (\S+ \[\S+ \S+\])", out, re.M)}
guess = dict(re.findall(r"^   (table|layer-0 MLP|layer-1 MLP|pointer)\s+predicted place \d, guessed (\d+%)", out, re.M))
got = {r[0]: r[1:] for r in rows("| removed, alone |")}
check("table 1: five rows", len(got) == 5)
check("table 1, nothing removed", got["nothing"][0] == "5.78%" and got["nothing"][3] == "6.99%"
      and "the chance of 月 there is 5.78%" in out and re.search(r"nothing removed\s+after the four 6\.99%", out) is not None)
for name, key in (("table half of every input vector", "table"), ("layer-1 MLP", "layer-1 MLP"), ("layer-0 MLP", "layer-0 MLP"), ("pointer", "pointer")):
    want = [same[key][0], num(same[key][1]), guess[key], free[key][0], num(free[key][1])]
    check(f"table 1, {name}: {want}", [num(c) for c in got[name]] == want)

# ---------- 3. place by place ----------
e1 = {r[0]: r[1:] for r in (re.split(r"[\s|]+", ln.strip()) for ln in out[out.index("E1 [exploratory]"):out.index("places with a chance of 5% or more, pooled")].splitlines()
                            if re.match(r"^   \S\s+[\d,]+\s", ln))}
more = out[out.index("the queue's other two places:"):].splitlines()[2:4]
e1.update({r[0]: r[1:] for r in (re.split(r"[\s|]+", ln.strip()) for ln in more)})
e2 = {c: (a, b) for c, a, b in re.findall(r"^   (\S)\s+(\d+\.\d\d%)\s+(\d+\.\d\d%)\s+\d+\.\d\d%\s+\d+\.\d\d%$", out, re.M)}
s1 = dict(re.findall(r"^(夜|我是|年|歲)\s+[\d,]+\s+(\d+\.\d\d%)\s+\d+\.\d%\s+\d+\.\d%", out, re.M))
e2["我是"] = (s1["我是"], e2["是"][1])                      # without layers she sees only the last character
got = {r[0].strip("`"): [num(c) for c in r[1:]] for r in rows("| after | chance of 月 |")}
check("table 2: nine rows", len(got) == 9)
check("table 2: chances after the queue's four as in S1", all(e2[c][0] == s1[c] for c in ("歲", "夜", "年", "我是")))
check("the table is first after each of the four taken alone", "The table is first after each of the four taken alone" in flat
      and all(max(e1[c][3:7], key=lambda x: float(x.rstrip("%"))) == e1[c][3] for c in ("歲", "夜", "年", "我是")))
for c in ("歲", "夜", "年", "我是", "~", "冬", "明", "日"):
    x = e1[c]                                           # read, chance, share, table, m0, m1, pointer, learned, attention
    want = [*e2[c], *(num(v) for v in x[3:9])]
    check(f"table 2, {c}: {want}", got[c] == want)
    cells = [float(v.rstrip("%")) for v in got[c][2:]]
    bold = [r for r in rows("| after | chance of 月 |") if r[0].strip("`") == c][0][3:]
    check(f"table 2, {c}: the bold cell is the largest loss", [k for k, v in enumerate(bold) if "**" in v] == [cells.index(max(cells))])
ev = re.search(r"^everywhere\s+320,000\s+(\S+%)\s+\S+\s+\S+\s+(\S+%) \[.*?\]\s+(\S+%) \[.*?\]\s+(\S+%) \[.*?\]\s+(\S+%) \[", out, re.M).groups()
s4 = {n: v for n, v in re.findall(r"^   (learned input vectors|layer-0 attention)\s+\S+% \[.*?\]\s+\S+% \[.*?\]\s+\S+% \[.*?\]\s+(\S+%) \[", out, re.M)}
want = [ev[0], "", *(num(v) for v in ev[1:]), num(s4["learned input vectors"]), num(s4["layer-0 attention"])]
check(f"table 2, everywhere: {want}", got["everywhere"] == want)

# ---------- 4. swapped halves ----------
sw = out[out.index("places after 歲, chance of 月 with table part / learned part of:"):]
sw = dict(re.findall(r"(\S / \S)\s+(\d+\.\d\d%)", sw)[:4])
got = rows("| chance of 月 after 歲 |")
check(f"table 3: {sw}", [r[1:] for r in got] == [[sw["歲 / 歲"], sw["年 / 歲"]], [sw["歲 / 年"], sw["年 / 年"]]])

# ---------- 5. worded claims: what the brief says, and the line of the run that carries it ----------
for says, line in (
        ("Verdict: **PARTIALLY SUPPORTED**, 3 of 4 tests", "P1 True, P2 False, P3 True, P4 True\nVERDICT: PARTIALLY SUPPORTED"),
        ("4,000 new poems, seeds 3700001..3704000", "4,000 poems, seeds 3700001..3704000, 320,000 places; 10,323 of them after 歲, 夜, 年 or 我是"),
        ("no MLP and no pointer the chance is 5.92%", "   5.92% [5.68, 6.17]         table\n"),
        ("none of the four it is 1.65%", "   1.65% [1.58, 1.72]         none of the four"),
        ("accounts for 102.0% of what the four do together", "   table        +4.21% [+4.02, +4.41] points, 102.0%"),
        ("夜 has 2.57%", "夜                      283     2.57%"), ("年 1.58%", "年                    7,609     1.58%"),
        ("我是 1.10%", "我是                     389     1.10%"), ("1.41% on average", "chance of 月 averaged over all places 1.41%"),
        ("The two MLPs swap places between the columns", "order by loss: table > layer-1 MLP > layer-0 MLP > pointer"),
        ("The two MLPs swap places between the columns", "order by fall after the four: table > layer-0 MLP > layer-1 MLP > pointer"),
        ("from nothing else, and 57.2% is lost", "no table for 歲 itself, loss +57.2%"),
        ("everything before the 歲, and 0.3% is", "none for anything before it, loss +0.3%"),
        ("cosine 0.74", "cosine between 歲 and 年: raw table 0.74"),
        ("65% of the gap at places after 歲 and 71% after 年", "the learned half decides 65% [64, 65] of it"),
        ("65% of the gap at places after 歲 and 71% after 年", "the learned half decides 71% [70, 71] of it"),
        ("names of time (row 17) matters most, 26.3%", "without mark 17, units and names of time            chance 16.82%, loss +26.3%"),
        ("abstract nouns (row 90) works against 月 (-22.5%)", "without mark 90, abstract nouns                     chance 27.95%, loss -22.5%"),
        ("(row 15, +0.54 nats), sky (row 38, +0.37) and light (row 39, +0.31)", "   15 years and ages                           +0.54"),
        ("(row 15, +0.54 nats), sky (row 38, +0.37) and light (row 39, +0.31)", "   38 sky                                      +0.37"),
        ("(row 15, +0.54 nats), sky (row 38, +0.37) and light (row 39, +0.31)", "   39 light                                    +0.31"),
        ("歲 has neither sky nor light", "歲 has mark 38: False, mark 39: False"),
        ("the only character on the sheet that has row 15 together with either of them", "characters with both 15 and 38: 月\n   characters with both 15 and 39: 月\n"),
        ("its table row costs 86.8% after 歲", "table row made average       +77.6% [+76.5, +78.7]    +86.8%"),
        ("its learned output vector 57.0%", "learned vector made average  +49.8% [+49.1, +50.4]    +57.0%"),
        ("(735; the average character has 149.3) 64.4%", "count made average           +64.5% [+63.7, +65.3]    +64.4%"),
        ("(735; the average character has 149.3) 64.4%", "its training count is 735, the average character's 149.3"),
        ("For 47 other characters after their best context", "47 other characters have a context read at least 200 times after which their average chance is 10% or more"),
        ("聽見, 名字, 知道", "聽見"), ("聽見, 名字, 知道", "名字"), ("聽見, 名字, 知道", "知道"),
        ("the median table loss is 71.2%", "   table                             +68.9%        +42.6%,  +71.2%,  +92.5%"),
        ("for 40 of them the table comes first of the four", "over the other characters: table 40, layer-0 MLP 2, layer-1 MLP 0, pointer 5"),
        ("5.5% of the chance after 歲 is copied, 24.6% over all places", "歲 5.5% [4.4, 6.7]"),
        ("5.5% of the chance after 歲 is copied, 24.6% over all places", "everywhere 24.6% [23.5, 25.8]"),
        ("After 歲 that gives 月 42.16%", "   歲        22.76%        42.16%                 23.16%                          31.43%"),
        ("23.16% with the table half, 31.43% with the learned one", "   歲        22.76%        42.16%                 23.16%                          31.43%"),
        ("Over the 195 characters", "over the 195 characters she reads at least 100 times"),
        ("rank correlation +0.865", "rank correlation +0.865"), ("a median 1.15 of her own chance", "median 1.15, 90% point 2.09"),
        ("the 10% point is 0.11", "10% point 0.11"),
        ("it costs 31.4% after the four", "table half, straight way only   +31.4%"), ("from what the layers read, 33.0%", "table half, layers only         +33.0%"),
        ("After 歲歲 the chance is 6.03%", "   歲               341        6.03%           38.64%"),
        ("after 年歲 13.01%", "   年               110       13.01%           45.58%"),
        ("any other character before it 27.02%", "   anything else  1,591       27.02%           37.05%"),
        ("After `~`, where 23.6% of her 月 stand", "~                   18,607     4.61%        19.0%       23.6%"),
        ("39 of the 43 characters that make 月 likelier than average", "(1.41%): 43; first of the four parts there: table 39"),
        ("(61.8%, against 3.5% for the layer-0 MLP and 6.7% for layer 1's)", "table        replaced by its average: chance 2.21% [2.12, 2.30]         loss +61.8%"),
        ("(61.8%, against 3.5% for the layer-0 MLP and 6.7% for layer 1's)", "layer-0 MLP  replaced by its average: chance 5.58% [5.34, 5.82]         loss +3.5%"),
        ("(61.8%, against 3.5% for the layer-0 MLP and 6.7% for layer 1's)", "layer-1 MLP  replaced by its average: chance 5.39% [5.12, 5.68]         loss +6.7%"),
        ("D18's 1.4069%", "on D18's poems 1.4069% (D18: 1.4069%)"), ("D06's pointer figures", "chance of 愛 2.61%, with the pointer muted 2.97% (D06: 2.61%, 2.97%)"),
        ("alone costs 19.9% and that of the text before it 2.3%", "no table for ~ itself, loss +19.9% [+17.9, +21.9]; none for anything before it, loss +2.3%"),
        ("Weights unchanged", "gates: 1 ok, 2 ok, 3 ok, 4 ok, 5 ok"), ("Weights unchanged", "weights sha256 after all scripts 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90, unchanged: True")):
    check(f"brief: {says}  <-  run: {' '.join(line.split())}", says in flat and line in out)
row = next(ln for ln in out.splitlines() if ln.startswith("   table half, layers only"))
check("after ~ through the layers 41.0%", "(41.0%) and hardly straight (2.0%)" in flat and re.findall(r"(\S+%) \[", row)[-1] == "+41.0%")
row = next(ln for ln in out.splitlines() if ln.startswith("   table half, straight way only"))
check("after ~ straight 2.0%", re.findall(r"(\S+%) \[", row)[-1] == "+2.0%")
o15 = {int(r): float(v) for r, v in re.findall(r"^   (\d\d) \S.*?\s([+-]\d\.\d\d),\s+[+-]\d+\.\d%.*$", out[out.index("on 月 as she writes it"):], re.M)}
check("rows 15, 38, 39 add most after 歲", sorted(o15, key=o15.get, reverse=True)[:3] == [15, 38, 39])

# ---------- 6. the cross-checks agree with the run ----------
for s in ("intact 20 of 20, table 8 of 8, m0 8 of 8, m1 8 of 8, ptr 8 of 8, own 8 of 8",
          "歲 22.76%, 夜 2.57%, 年 1.58%, ~ 4.61%, 我是 1.10%, the four 5.78%, everywhere 1.41%",
          "without the table: chance after the four 1.87%; loss 歲 +68.9%, 夜 +54.4%, 年 +65.1%, ~ +56.4%, 我是 +32.5%, the four +67.7%, everywhere +24.5%",
          "without the layer-0 MLP: chance after the four 5.90%; loss 歲 +13.6%, 夜 -47.0%, 年 -60.3%, ~ +9.0%, 我是 +16.4%, the four -2.1%, everywhere -11.3%",
          "without the layer-1 MLP: chance after the four 5.45%; loss 歲 +6.7%, 夜 +22.7%, 年 +1.5%, ~ -4.0%, 我是 -9.3%, the four +5.7%, everywhere -5.9%",
          "without the pointer: chance after the four 6.39%; loss 歲 -12.0%, 夜 -6.4%, 年 -5.6%, ~ +1.8%, 我是 -5.8%, the four -10.6%, everywhere +5.2%",
          "none of the four 1.65%, only the table 5.92%; Shapley values over 24 orders: table +4.21", "without the learned input vectors: loss the four +24.0%, 歲 +42.7%, ~ +29.5%",
          "without layer-0 attention: loss the four -64.3%, 歲 -66.0%, ~ +28.0%", "table row of 月 made average: loss the four +77.6%, 歲 +86.8%",
          "learned vector of 月 made average: loss the four +49.8%, 歲 +57.0%", "decided by the learned half: 65%", "歲 without mark 17: loss +26.3%", "歲 without mark 90: loss -22.5%",
          "歲 without its table part: loss +57.2%", "weighted rate after the four 6.99%", "weighted rate after the four 1.93%", "weighted rate after the four 6.54%",
          "weighted rate after the four 7.74%", "weighted rate after the four 8.51%", "冬 29.50% 19.25% 4.16%; 歲 42.16% 23.16% 31.43%; 明 18.18%", "日 27.07%", "年 2.73%", "~ 2.34%",
          "first of the four: table 39", "rank correlation over 195 characters: +0.865", "chance 6.03%, without layer-0 attention 38.64%", "chance 13.01%, without layer-0 attention 45.58%",
          "chance 27.02%, without layer-0 attention 37.05%", "straight way only, loss +30.9%; cut in what the layers read only, loss +36.0%"):
    check(f"crosscheck agrees: {s}", s in cc)
print(f"\n{'ALL PASS' if not bad else str(bad) + ' FAILED'}")
sys.exit(bool(bad))
