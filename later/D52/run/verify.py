"""Verify brief D52 against output.txt: every number in the brief must be printed there, and the quoted headline numbers must
stand on the line they are quoted from. Exits non-zero on any failure.   python3 verify.py | tee verify.txt"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D52 - ghost words.md")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
_, front, body = open(BRIEF, encoding="utf8").read().split("---\n", 2)
flat = " ".join(body.split())
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


t = body
for label in (r"20261225-wave7-D52", r"\bD\d\d\b", r"seeds \d+\.\.\d+", r"Seeds \d+\.\.\d+", r"D0\d"):
    t = re.sub(label, " ", t)
NUM = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]\d+)?%?"
tokens = sorted(set(re.findall(rf"(?<![\w.,]){NUM}", t)))
for x in tokens:
    y = x.lstrip("+") if x[0] == "+" else x
    check(f"number {x}", re.search(r"(?<![\d.,])" + r"[-+]?" * (y[0] not in "+-") + re.escape(y) + r"(?![\d%]|\.\d|,\d)", OUT) is not None)
print(f"      {len(tokens)} distinct number tokens checked")
check("seeds 5200001..5204000", "seeds 5200001..5204000" in OUT)

F = r"([-+]?[\d.,]+(?:e-\d+)?)"
QUOTES = [  # words of the brief with # for the numbers | line of output.txt with a group per number
    ("4,000 new poems, seeds 5200001..5204000, temp 0.85, 320,000 steps", None),
    ("| mean odds before the pointer | # | # | # | # |", rf"^  貓 .*?\) +{F} .*\n  幸 .*?\) +{F} .*\n  ＊ .*?\) +{F} .*\n  RARE29.*before {F},", (0, 1, 3, 2)),
    ("| mean odds after the pointer | # | # | # | # |", rf"^  貓 .*?\) +\S+ +{F} .*\n  幸 .*?\) +\S+ +{F} .*\n  ＊ .*?\) +\S+ +{F} .*\n  RARE29.*after {F},", (0, 1, 3, 2)),
    ("| mean rank of 384 | # | # | # | # |", rf"^  貓 .* +{F} +\d+ +\d+\n  幸 .* +{F} +\d+ +\d+\n  ＊ .* +{F} +\d+ +\d+\n  RARE29.*mean rank {F} ", (0, 1, 3, 2)),
    ("The trace expects a cat in 1 of # poems; the lane has counted 1 in #.", rf"= 1 in {F} \[1 in .*? = 1 in {F};", None),
    ("the likeliest 1% of steps hold # of it (bar #, even would be #)", rf"chance hold {F} \[.*bar {F}, uniform {F}\) -> C1 PASS", None),
    ("it just takes: # of the odds on average", rf"its share {F} on average", None),
    ("貓 has a lift of #, the middle rare character without that tag #.", rf"^house slots: lift of 貓 {F} .*that tag {F} \(", None),
    ("For the other *living beings* (row 88) it is # against #.", rf"^living slots: lift of 貓 {F} .*that tag {F} \(", None),
    ("Right after 的 its lift is # [#, #] and its mean rank #, against # elsewhere.", rf"^after 的 +\S+ +{F} / +{F} +{F} \[{F}, {F}\]", (2, 3, 4, 0, 1)),
    ("it: # [#, #] right after 白髮老霜.", rf"^after 白髮老霜 \(aging\) +\S+ +\S+ / +\S+ +{F} \[{F}, {F}\]", None),
    ("last five characters it is # [#, #], for the rare ones #.", rf"^aging in the last 5 +\S+ +\S+ / +\S+ +{F} \[{F}, {F}\] +\S+ +{F} ", None),
    ("| as it is | # | # | # |", rf"^   as it is +after 的 {F} .*living slots {F} .*house slots {F} ", None),
    ("| without *living beings* | # | # | # |", rf"^   row 88 at 0 +after 的 {F} .*living slots {F} .*house slots {F} ", None),
    ("| without *house and street* | # | # | # |", rf"^   row 89 at 0 +after 的 {F} .*living slots {F} .*house slots {F} ", None),
    ("| without both | # | # | # |", rf"^   rows 88 and 89 at 0 +after 的 {F} .*living slots {F} .*house slots {F} ", None),
    ("taking both out removes # of the lift on a log scale (bar #)", rf"rows 88 and 89 at 0 {F} \(bar {F}\)", None),
    ("its own pair does better than # of 200 such cards (bar 0.95)", rf"^\(b\) house slots, 200 random .*beats {F} of them", None),
    ("(rank correlation over 20 contexts #, with its old places #)", rf"over 20 contexts.*\n  貓 in 幸's card with 幸 {F}, with 貓 as she is {F}", None),
    ("(length # and #, rare ones #)", rf"^  貓  output: own {F},.*\n  幸  output: own {F},[\s\S]*?RARE29 medians  output: own {F},", None),
    ("than after some other word in # of all pairs", rf"other carriers of row 89 alone: {F} ", None),
    ("For living beings it is #, chance.", rf"other carriers of row 88 alone: {F} ", None),
    ("the preregistered # [#, #], just over the bar of #.", rf"351 other words: AUC {F} \[{F}, {F}\] \(bar {F}\) -> C4 PASS", None),
    ("Without the two tags it is #.", rf"^   貓 rows 88 and 89 at 0 +AUC {F} ", None),
    ("its own card does better than # of 200 random ones here", rf"carriers of rows 88 and 89 .*own beats {F} of them", None),
    ("# bits, against # after the average word and # after ＊", rf"; 貓 {F} \[.*?; ＊ {F} \[.*?; the average word {F} \[", (0, 2, 1)),
    ("the odds of 貓 go from # to #.", rf"without the echo {F} on average; with it {F},", None),
    ("The rare ones gain #, 30 words she read 50 times or more #.", rf"RARE29 middle {F} \(.*30 words read 50 times or more, middle {F};", None),
    ("After `~我的貓。我的` it is her second choice, at #.", rf"~我的貓。我的 .*, 貓 {F}, .*\(rank 2\)", None),
    ("Temperature 1 gives # times as many cats, temperature 2 gives # times", rf"1\.00 x{F}, .*2\.00 x{F}$", None),
    ("a push of # logits at a middle step and # at the easiest one", rf"makes it first: 貓 middle step {F}, easiest {F};", None),
    ("at three times, on # of steps", rf"^   x3\.0 +\S+ / +\S+ +{F} /", None),
    ("she would write # cats per poem; real words read 100 to 200 times come to #.", rf"^   貓: {F} per poem[\s\S]*?written {F} per poem \(middle\)", None),
    ("貓 comes # times per poem, while ＊ falls to odds of #,", rf"with ＊'s bias {F} per poem.*with 貓's bias {F};", None),
    ("there would be # times as many cats, with a neutral count # times. Without the two tags, # times.",
     rf"^   own vector at 0 .*x{F}\n   rows 88 and 89 at 0 .*x{F}\n.*\n   census neutral .*x{F}$", (0, 2, 1)),
    ("貓 ranks # of 376 there on average, elsewhere #.", rf"^   貓: after 的 mean {F}, .*elsewhere mean {F},", None),
    ("the typical chance was #. For steps picked blindly it would be # (z #), for steps drawn by their chance # (z #).",
     rf"typical chance {F}\); if every step were equal \S+ \({F}\), z {F}; if drawn by chance \S+ \({F}\), z {F}$", None),
    ("# of # stand right after 的, where the trace has # of the steps and # of the chance.", rf"right after 的: {F} of {F} = .*gives 的 {F} of the chance[\s\S]*?", "special"),
    ("An empty vector in 貓's place gains #,", rf"as an empty vector {F}$", None),
    ("repeats # numbers through the stock model, and all agree", rf"^crosscheck\.py: {F} of 24 numbers agree", None),
]
for item in QUOTES:
    words, pat = item[0], item[1]
    order = item[2] if len(item) > 2 else None
    if pat is None:
        check(f"quote: {words}", words in flat)
        continue
    m = re.search(pat, OUT, re.M)
    if not m:
        check(f"line for: {words}", False)
        continue
    g = [x.rstrip(",.") for x in m.groups()]
    if order == "special":
        steps = re.search(rf"^   的 +{F} \[.*of steps {F}$", OUT, re.M)
        g = [g[0], g[1], steps.group(2), steps.group(1)]
    elif order:
        g = [g[i] for i in order]
    it = iter(g)
    text = re.sub("#", lambda _: next(it), words)
    check(f"quote: {text}", text in flat)
for f_ in ("PREREG.md", "analyze.py", "output.txt", "poem.txt"):
    check(f"file {f_}", os.path.getsize(os.path.join(RUN, f_)) > 0)
for k in ("note_type: project-brief", "project_id: daughter-eim1", "brief_id: D52", "date: 2026-12-25", "20261225-wave7-D52", "runner-opus"):
    check(f"frontmatter {k}", k in front)
for h in ("# D52 — Ghost words", "**Question (preregistered):**", "## Verified", "## What it means", "## Open questions"):
    check(f"section {h}", h in body)
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
