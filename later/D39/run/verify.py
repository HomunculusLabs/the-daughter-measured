"""Verify brief D39 against output.txt: every number must be printed there, every table cell and every quoted number must
sit on the line it is quoted from, and every sample must be her text. Exits non-zero on any failure.

  python3 verify.py [another copy of the brief] | tee verify.txt"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D39 - whose voice.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
prereg = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
_, front, body = open(BRIEF, encoding="utf8").read().split("---\n", 2)
flat = " ".join(body.split())
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token ----------
text = body
for label in (r"20261224-wave5-D39", r"\bD\d\d\b", r"L\dH\d", r"^  \d\. ", r"characters 2-5"):
    text = re.sub(label, " ", text, flags=re.M)                       # names and list numbers, not results
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", text)))
for t in tokens:
    check(f"number {t}", re.search(r"(?<![\w.,-])" + ("" if t[0] in "+-" else r"\+?") + re.escape(t) + r"(?![\w%]|\.\d|,\d)", out) is not None
          or (not t.endswith("%") and re.search(r"(?<![\w.,-])\+?" + re.escape(t) + r"(?!\w|\.\d|,\d)", out) is not None))
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. the tables ----------
cell = lambda s: s.replace("*", "").replace("`", "").strip()  # noqa: E731


def rows(first):
    block = body[body.index(first):].split("\n\n")[0].splitlines()[2:]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in block]


line = lambda name: re.search(rf"^   {re.escape(name)} +([\d,]+)   dictionary (\S+%) .*?census (\S+%) .*?self (\S+%) .*?nobody (\S+%) ", out, re.M).groups()  # noqa: E731
whole = re.search(r"^2,000 poems, .*, ([\d,]+) characters\nmix over all characters: dictionary (\S+%) .*?census (\S+%) .*?self (\S+%) .*?nobody (\S+%) ", out, re.M).groups()
got = rows("| | characters | dictionary |")
check("table 1: eight rows", len(got) == 8)
for r in got:
    name = {"everything": None, "first after ~": "first character"}.get(cell(r[0]), cell(r[0]))
    want = whole if name is None else line(name)
    check(f"table 1, {cell(r[0])}: {want}", tuple(cell(c) for c in r[1:]) == want)
    share = [float(cell(c).rstrip("%")) for c in r[2:]]
    check(f"table 1, {cell(r[0])}: bold is the largest", [k for k, c in enumerate(r[2:]) if "**" in c] == [share.index(max(share))])
got = rows("| without | KL from intact")
check("table 2: four rows", len(got) == 4)
for r, (name, tag) in zip(got, (("nothing", "nothing removed"), ("the table", "no table"), ("the counts", "no census"), ("her own vectors", "no own"))):
    x = re.search(rf"^   {tag} .*?(\d\.\d{{4}}) \(.*?\) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+)$", out, re.M).groups()      # KL, ~, 愛你, bigrams, copied, loss
    want = ["" if name == "nothing" else x[0], x[2], x[1], x[3], x[4]]
    check(f"table 2, {name}: {want}", cell(r[0]) == name and [cell(c) for c in r[1:6]] == want)
    first = re.search(rf"^   seed 3900001, {tag}: ~(.*)$", out, re.M)[1]
    check(f"table 2, {name}: sample is how the poem begins ({r[6]})", first.startswith(r[6]) and len(r[6]) == 15)
check("no poem stays the same", "no poem stays the same" in flat and len(re.findall(r"^   no (?:table|census|own) +0 of 2000", out, re.M)) == 3)
poem = re.search(r"`(~[^`]*【[^`]*)`", body)[1]
check("labelled poem as printed", f"first poem of the run, self-voice in brackets: {poem}\n" in out)

# ---------- 3. quoted numbers, sentence by sentence: words of the brief with # for numbers, line of output.txt with () ----------
QUOTES = [
    ("Verdict: **#**, # of #.", r"^T1 False, T2 False, T3 False: (0) of (3)\nVERDICT: (REFUTED)$", (2, 0, 1)),
    ("It leads with # [#, #], just under the bar of #.", r"^mix over all characters: dictionary (\S+%) \[(\S+), (\S+)\][\s\S]*?^T1, dictionary-voice at least (\S+%): ", None),
    ("On the first character after a `~` it is # [#, #] times as frequent as from the sixth on (bar #).", r"^T2, .*: (\S+) \[(\S+), (\S+)\] -> FAIL", "1.5"),
    ("It is # [#, #] times as frequent there as at all other characters (bar #).", r"^T3, .*: (\S+) \[(\S+), (\S+)\] -> FAIL", "1.5"),
    ("I asked in # other ways", r"^S5: the preregistered way of asking and (\d+) others\. The order dictionary > census > self holds in 11 of 11 rows", None),
    ("# of the # put the dictionary above half", r"^    T1 passes in (\d+) of the (\d+) other rows", None),
    ("The second test passes in one of them, words without signs (#)", r"^   f\. Chinese characters only .*?pass +\| (\S+) \[", None),
    ("the table is worth #, the counts #, her own vectors #.", r"^   everything +160,000   (\S+) \[.*?\] +(\S+) \[.*?\] +(\S+) \[", None),
    ("D15's # and # come out again on its 40 poems", r"without the table (\S+), without her own vectors (\S+) \(D15", None),
    ("not measured before, cost # on those", r"the same poems without the census \(new\): (\S+)$", None),
    ("In # of the cases the two largest losses are within # nats.", r"^exact ties 0; near ties \(two largest within (\S+) nats\) (\S+%) ", (1, 0)),
    ("the page gets #, the dictionary #, the census #, self #.", r"^mix: dictionary (\S+%) .*?census (\S+%) .*?self (\S+%) .*?page (\S+%) ", (3, 0, 1, 2)),
    ("In the signs: `~` #, line break #, space #.", r"^   ~ +7,269 .*? (\S+%) +\S+% +[+-][\s\S]*?^   ⏎ +3,589 .*? (\S+%) +\S+% +[+-][\s\S]*?^   ␣ +2,373 .*? (\S+%) +\S+% +[+-]", None),
    ("These three are # of the text and hold # of the self-voice.", r"^~ ⏎ ␣ alone are (\S+%) \[.*?\] of the text and hold (\S+%) ", None),
    ("With 。 ， ？ ！ it is #.", r"^signs are \S+% \[.*?\] of the text and hold (\S+%) ", None),
    ("Among words it is #.", r"^self-share among signs .*?, among words (\S+%) ", None),
    ("候 after 時 (# of #), 們 after 我 (# of #)", r"^pairs that hold most of it: 時候 \S+ \((\d+) of (\d+)\).*?我們 \S+ \((\d+) of (\d+)\)", None),
    ("# random pieces of it, cut to their size, cost # nats on average, hers #.", r"her own vectors (\S+); (\d+) pieces of .*?: (\S+) on average", (1, 2, 0)),
    ("(# nats against #), at the line break too (# against #)", r"^   ~ \( 7,269\) +(\S+) \[.*?\] +(\S+) \[.*?\][\s\S]*?^   ⏎ \( 3,589\) +(\S+) \[.*?\] +(\S+) \[", (1, 0, 3, 2)),
    ("averaging them costs # of what losing all # own vectors costs.", r"characters whose whole table entry equals another's: .*?\(9 of (384)\)[\s\S]*?^   the groups averaged \(she cannot tell twins apart\) +\S+ \[.*?\] +(\S+%) ", (1, 0)),
    ("which fill more of the text, costs #.", r"^   own vectors gone from her nine most common words only +\S+ \[.*?\] +(\S+%) ", None),
    ("not a majority (#). The counts come second (#), her own vectors third (#).", r"^mix over all characters: dictionary (\S+%) .*?census (\S+%) .*?self (\S+%) ", None),
    ("裡 is self-voice at only #,", r"^   裡: written 69 times; .*?self (\S+%)", None),
    ("(rank correlation #, p #)", r"closeness of the nearest other character (\S+) \(p (\S+),", None),
    ("the same words are census at # there and at # from the sixth character on", r"^      census +(\S+%) on the first character, (\S+%) later", None),
    ("on the first character: #, against # later.", r"E5\. FIRST CHARACTERS[\s\S]*?^   first character .*?self (\S+%) [\s\S]*?^   6 and later .*?self (\S+%) ", None),
    ("Ten openers carry that: 知 歲 風 答 衣 盈 返 明 暖 聞. Without them it is # and #.", r"^   without these ten: first character (\S+%) \[.*?\], 6 and later (\S+%) ", None),
    ("On # fresh poems the ten have # and #, all other words # and #.", r"^(6,000) fresh poems[\s\S]*?^E8b\..*?: first character (\S+%) of \d+, 6 and later (\S+%) of \d+; all other words (\S+%) and (\S+%)$", None),
    ("names #, other openers #, p #.", r"^mean self-share on the first character: names (\S+%), other openers (\S+%), .* p (\S+) -> not clear of chance", None),
    ("alone costs # of what losing all her own vectors costs on first words, and # at the ten openers.", r"^   the ten openers of E5 .* (\d+%)\n[\s\S]*?^   all words .* (\d+%)$", (1, 0)),
    ("The 你 right after it is the dictionary's, at #.", r"^   你 written right after 愛, 3,018: dictionary (\S+%) ", None),
    ("dictionary at #, self at #. The 你 after it has # and # (# 疼 from D26's poems).", r"^   疼 itself +(\d+)   dictionary (\S+%), .*?self (\S+%), .*\n   你 right after 疼 +\d+   dictionary (\S+%), .*?self (\S+%),", (1, 2, 3, 4, 0)),
    ("help that 你 by # nats, the table by #.", r"^   你 right after 疼 .*hurt no table (\S+), .*no own vectors (\S+)$", (1, 0)),
    ("agree on # of # and # of # numbers", r"^crosscheck\.txt: (\d+) of (\d+) numbers agree\ncrosscheck2\.txt: (\d+) of (\d+) numbers agree$", None),
    ("how often her text said it, # times", r"^        D17: .*愛 (\S+)$", None),
]
NUM = r"([-+]?\d+(?:,\d{3})*(?:\.\d+)?%?|REFUTED)"
for sentence, pattern, order in QUOTES:
    a = re.search(NUM.join(re.escape(p) for p in sentence.split("#")), flat)
    b = re.search(pattern, out, re.M)
    if not a or not b:
        check(f"{sentence}  (brief {'found' if a else 'MISSING'}, output {'found' if b else 'MISSING'})", False)
        continue
    want = [x.rstrip(",.;") for x in b.groups()]
    want = [want[k] for k in order] if isinstance(order, tuple) else want + ([order] if isinstance(order, str) else [])
    check(f"{sentence}  {list(a.groups())}", list(a.groups()) == want)

# ---------- 4. claims in words ----------
check("the bars are the preregistered ones", "at least 50.0%" in prereg and prereg.count("≥ 1.5") >= 2)
lo = sorted(re.findall(r"^   no (?:table|census|own) .*? \d\.\d{4} \((\d\.\d{4})\)", out, re.M))
check(f"KL by chance {lo}", len(lo) == 3 and f"chance alone gives {lo[0]} to {lo[2]}." in flat)
check("no exact ties", "No exact ties." in flat and "\nexact ties 0;" in out)
check("the five share one entry", "largest difference between any two 0.0e+00" in out)
check("nine words fill more of the text than the nine twins", float(re.search(r"nine most common words: .*?, (\S+)% ", out)[1]) > float(re.search(r"the nine are (\S+)% ", out)[1]))
check("five of the ten openers are names", sum(c in "聲影梨枝衣紙歌答返月暖樂等盈聽玉點" for c in "知歲風答衣盈返明暖聞") == 5)
n, k = map(int, re.search(r"^知 opens (\d+) stanzas, (\d+) of them with 知音$", out, re.M).groups())
check(f"知 mostly opens 知音 ({k} of {n})", 2 * k > n)
check("weights unchanged", out.count("unchanged: True") == 2)
check("frontmatter", all(x in front for x in ("note_type: project-brief", "project_id: daughter-eim1", "brief_id: D39", "date: 2026-12-24", "20261224-wave5-D39",
                                              "tags: [project-brief, miso, daughter-eim1, runner-opus]")))
print(f"\n{bad} failures")
sys.exit(bool(bad))
