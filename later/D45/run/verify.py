"""Verify brief D45 against output.txt: every number must be printed there, every table cell and every quoted number must sit on
the line it is quoted from. Exits non-zero on any failure.

  python3 verify.py [another copy of the brief] | tee verify.txt
  python3 verify.py --plant       changes each number of the brief in turn and counts how many of the errors are caught
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
BRIEF = args[0] if args else os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D45 - census at the openings.md")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
NUM = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?"
N = rf"({NUM})"

# words of the brief with # for numbers | lines of output.txt with a group per number, in the brief's order (or the order given)
QUOTES = [
    ("D39 found that # of the characters right after a `~`", r"^gate 4 .*?, (\S+) at place 1", None),
    ("and only # from the sixth character on.", r"^gate 4 .*?, (\S+) from 6 on", None),
    ("# new poems, seeds 4500001..4502000, temp 0.85; # openings", r"^(\S+) fresh poems, seeds 4500001\.\.4502000, .*?; openings (\S+) \(", None),
    ("**PARTIALLY SUPPORTED**, # of #.", r"^T1 True, T2 False, T3 False: (\d) of (\d)\nVERDICT: PARTIALLY SUPPORTED$", None),
    ("it covers # [#, #] of the way at an opening and # [#, #] later (bar #).",
     r"^T1  census-driven share of her odds: openings (\S+) \[(\S+), (\S+)\], later (\S+) \[(\S+), (\S+)\],.*\n.*bars (\S+) and 10 points -> PASS$", None),
    ("it brings # [#, #] of the difference between there and an opening (bar #).", r"^T2 .*? brings (\S+) \[(\S+), (\S+)\] of the gap; bar (\S+) -> FAIL$", None),
    ("only # [#, #] of the difference is lost (bar #).", r"^T3 .*? takes away (\S+) \[(\S+), (\S+)\] of the gap; bar (\S+) -> FAIL$", None),
    ("a row for each of # positions, and all of them are the same, bit for bit.", r"rows equal to row 0 bit for bit: 128 of (128); largest difference between any two rows 0\.0e\+00$", None),
    ("(rank correlation #). The early rows add # points.", r"^  0   。.*   (1\.000)\n[\s\S]*?change in the census share \+(0\.0) points$", None),
    ("the character she wrote loses # nats at an opening and # later.", r"^   openings +hurt \+(\S+) \[.*\n   later +hurt \+(\S+) \[", None),
    ("The ten commonest are # of her openers and # of her later words.", r"^   the census's ten commonest words \(\S+\) are (\S+) \[.*?\] of the openers and (\S+) \[", None),
    ("The same characters are the census's # of the time as openers and # later.", r"at places 6 and later: (\S+) \[.*?\] against (\S+) \[.*?\] as openers$", (1, 0)),
    ("The table's worth goes from # to # nats.", r"^   1 +9,454 .*?/ \+(\S+) / .*\n   2 +9,318 .*?/ \+(\S+) / ", None),
    ("# of the way at openings and # later. Added last, on top of everything else, it still brings # at openings but only # later.",
     r"census first (\S+) \[.*?\] at openings, (\S+) \[.*?\] later; census last (\S+) \[.*?\] and (\S+) \[", None),
    ("(planned), # [#, #] of the difference between openings and later places is left.", r"^share of the gap left without the pointer (\S+) \[(\S+), (\S+)\]; in the pairs", None),
    ("the texts of tests 2 and 3, # pairs at the same position.", r"^(\S+) pairs, same step in both poems", None),
    ("# more poems, seeds 4502001..4506000", r"^(\S+) new poems, seeds 4502001\.\.4506000;", None),
    ("words after the other signs are the census's more often (#) than words after a `~` (#).",
     r"^E3\.[\s\S]*?^   ~ .*?/ (\S+) \[[\s\S]*?^   any other sign than ~ .*?/ (\S+) \[", (1, 0)),
    ("Inside a line it is #,", r"^E3\.[\s\S]*?^   a word .*?/ (\S+) \[", None),
    ("the table is worth # nats, against # after a `~`.", r"^E3\.[\s\S]*?^   ~ .*/ \+(\S+) / \S+$[\s\S]*?^   a word .*/ \+(\S+) / \S+$", (1, 0)),
    ("the `~` leads, # to #, because she copies # there and # after the other signs.",
     r"^E3\.[\s\S]*?^   ~ +\S+ +(\S+) \[.*?\] +/ \S+ \[.*?\] +(\S+) [\s\S]*?^   any other sign than ~ +\S+ +(\S+) \[.*?\] +/ \S+ \[.*?\] +(\S+) ", (0, 2, 1, 3)),
    ("a forced `~` brings # [#, #] of the difference.", r"^   the forced `~` brings (\S+) \[(\S+), (\S+)\] of the gap", None),
    ("its share is # at positions 1-20 and # at 61-79. With the pointer off it stays where it is, # and #.",
     r"^   place 6 and later  steps 1-20 +(\S+) \[.*?\] +/ (\S+) \[[\s\S]*?^   place 6 and later  61-79 +(\S+) \[.*?\] +/ (\S+) \[", (0, 2, 1, 3)),
    ("(geometric mean) of # at openings and # later. Words picked blindly have #. The words she copies later in a stanza have #.",
     r"^   openings .*? the vocabulary (\d+);.*\n   later .*? copied from the page (\d+), the vocabulary (\d+);.*\n   for scale: a word picked blindly (\d+),", (0, 2, 3, 1)),
    ("(# and #; with it # and #).", r"^   her odds +openings (\S+), later (\S+)\n   vocabulary without the census +openings (\S+), later (\S+)$", (2, 3, 0, 1)),
    ("agrees on # of # numbers", r"^crosscheck\.txt: (\d+) of (\d+) numbers agree;", None),
    ("it leads at # of openings and # of later places.", r"^pointer muted: +openings (\S+) \[.*?\], later (\S+) \[", None),
    ("one row of # numbers is enough. The file's # are that row # times.", r"^bias: (\d+) rows of (\d+), (\S+) numbers,", (1, 2, 0)),
    ("月 goes from # in the census to #, 風 from # to #.", r"月 (\S+) in the census, (\S+) in her odds; 風 (\S+) and (\S+)$", None),
]


def verify(text, say=print):
    bad = 0

    def check(name, ok):
        nonlocal bad
        bad += not ok
        say(("PASS  " if ok else "FAIL  ") + name)

    _, front, body = text.split("---\n", 2)
    flat = " ".join(body.split())
    # 1. every number token is printed somewhere
    t = body
    for label in (r"20261224-wave6-D45", r"\bD\d\d\b", r"^  \d\. ", r"tests 2$", r"\btests? \d\b", r"\bTest 1\b", r"^and 3,", r"positions$\s+1-20", r"positions 1-20", r"at 61-79", r"\| 1 \| 2 \| 3 \| 4 \| 5 \| 6 and later",
                  r"seeds \d+\.\.\d+"):
        t = re.sub(label, " ", t, flags=re.M)
    tokens = sorted(set(re.findall(rf"(?<![\w.,]){NUM}", t)))
    for x in tokens:
        check(f"number {x}", re.search(r"(?<![\d.,])" + ("" if x[0] in "+-" else r"[-+]?") + re.escape(x) + r"(?![\d%]|\.\d|,\d)", OUT) is not None)
    say(f"      {len(tokens)} distinct number tokens checked")
    for seeds in re.findall(r"\d+\.\.\d+", body):
        check(f"seeds {seeds}", f"seeds {seeds}" in OUT)
    # 2. tables
    cell = lambda c: c.replace("*", "").strip()  # noqa: E731

    def table(first):
        if first not in body:
            return []
        return [[cell(c) for c in r.strip().strip("|").split("|")] for r in body[body.index(first):].split("\n\n")[0].splitlines()[2:]]

    cols = {}
    for k in ("1", "2", "3", "4", "5", r"6\+"):
        cols[k] = re.search(rf"^   {k} +[\d,]+   (\S+) \[.*?\] +(\S+)   (\S+) / (\S+) / (\S+) +(\S+) +(\S+)   (\S+) \[.*?\] +(\S+) +(\S+) ", OUT, re.M).groups()
    want = [("the census's", 0), ("share of her odds that moves without it", 5), ("the same as KL, nats", 6), ("part of the way it covers (test 1)", 7), ("copied from the page", 9),
            ("how open her choice is (entropy, nats)", 8)]
    got = table("| place after the `~` |")
    check("table 1: six rows", len(got) == 6)
    for row, (name, g) in zip(got, want):
        check(f"table 1, {name}: {row[1:]}", row[0] == name and row[1:] == [cols[k][g] for k in cols])
    got = table("| last character she read |")
    check("table 2: four rows", len(got) == 4)
    for row, (name, arm) in zip(got, (("her own `~`", "OPEN"), ("a line break in its place", "OPEN⏎"), ("middle of a stanza, as written", "RUN"), ("a `~` put in there", "RUN~"))):
        x = re.search(rf"^E7\.[\s\S]*?^   {arm} +(\S+) \[.*?\] +(\S+) \[.*?\] +(\S+) \[", OUT, re.M).groups()
        check(f"table 2, {name}: {row[1:]}", row[0] == name and row[1:] == list(x))
    # 3. quoted numbers, sentence by sentence
    for sentence, pattern, order in QUOTES:
        a, b = re.search(N.join(re.escape(x) for x in sentence.split("#")), flat), re.search(pattern, OUT, re.M)
        if not a or not b:
            check(f"{sentence}  (brief {'found' if a else 'MISSING'}, output {'found' if b else 'MISSING'})", False)
            continue
        w = [x.rstrip(",.;") for x in b.groups()]
        w = [w[k] for k in order] if order else w
        check(f"{sentence}  {list(a.groups())}", list(a.groups()) == w)
    # 4. claims in words
    first = lambda title: re.search(rf"^   {title} +(.*)$", OUT, re.M)[1].split()[::2]  # noqa: E731
    words = lambda title: [c for c in first(title) if c not in "＊␣~。，⏎？！"][:5]  # noqa: E731
    for title in ("as she is:", "without the census:"):
        check(f"likeliest words {title} {words(title)}", " ".join(words(title)) in flat)
    top = re.findall(r"^\s*\d+   (。.*?)   (債.*?)   1\.000$", OUT, re.M)
    check(f"{len(top)} rows printed, all alike, characters as quoted", len(top) == 23 and len(set(top)) == 1
          and [x[0] for x in top[0][0].split()][:8] == list("。我你＊~愛，來") and "On top 。 我 你 ＊ `~` 愛 ， 來, at the bottom 債 貓 幸," in flat)
    check("weights unchanged at every end", OUT.count("unchanged: True") == 4 and "unchanged: False" not in OUT)
    check("D39 comes back exactly", "all as D39 printed: True" in OUT)
    check("most forced ~ came after a word", int(re.search(r"after a word \(([\d,]+)\)", OUT)[1].replace(",", "")) * 2 > 1824)
    check("frontmatter", all(x in front for x in ("note_type: project-brief", "project_id: daughter-eim1", "brief_id: D45", "date: 2026-12-24",
                                                  "run: om:~/.hermes/profiles/maple/cron/daughter-lane/runs/20261224-wave6-D45",
                                                  "tags: [project-brief, miso, daughter-eim1, runner-opus]")))
    return bad


text = open(BRIEF, encoding="utf8").read()
if "--plant" in sys.argv:
    head, body = text[:text.index("# D45")], text[text.index("# D45"):]
    spots = [m for m in re.finditer(rf"(?<![\w.,]){NUM}", body) if re.search(r"\d\.\d|\d%|,\d", m[0])]
    missed = []
    for m in spots:
        x = m[0]
        k = max(i for i, c in enumerate(x) if c.isdigit())
        planted = x[:k] + str((int(x[k]) + 1) % 10) + x[k + 1:]
        if not verify(head + body[:m.start()] + planted + body[m.end():], say=lambda s: None):
            missed.append((x, planted, body[max(0, m.start() - 30):m.end() + 10].replace("\n", " ")))
    assert not verify(text, say=lambda s: None), "the brief itself must pass first"
    print(f"planted errors: {len(spots)}, caught {len(spots) - len(missed)}")
    for x in missed:
        print("   not caught:", x)
    sys.exit(bool(missed))
bad = verify(text)
print(f"\n{bad} failures")
sys.exit(bool(bad))
