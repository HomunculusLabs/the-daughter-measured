"""Step 8 for D47: every number in the brief must be printed, as the same token, in output.txt; table cells and headline numbers must
sit on the right line; claims made in words must hold.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D47 - image then person.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
raw = open(BRIEF, encoding="utf8").read()
head, body = raw.split("---\n", 2)[1:]
said = re.sub(r"\s+", " ", body)
fail = 0


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 1. every number of the brief is a token of output.txt
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
names = re.compile(r"20261224-wave6-D47|D\d\d\b|option B|^\d\. |(?<=\| )[1-4]\. (?=[a-z])", re.M)
split = lambda t: re.sub(r"(?<=\d)(?:\.\.|-)(?=\d)", " ", t)  # noqa: E731
have = set(NUM.findall(split(out)))
bare = {x.lstrip("+-") for x in have}
seen = []
for tok in NUM.findall(split(names.sub(" ", body))):
    if tok not in seen:
        seen.append(tok)
        if tok not in have and (tok[0] in "+-" or tok not in bare):
            check(f"{tok} is in output.txt", False)
print(f"{len(seen)} distinct numbers in the brief, {fail} missing from output.txt")
print("not checked (names, numbering): " + ", ".join(sorted({x.strip() for x in names.findall(body)})))


# 2. on the right line
def part(a, b, text=out):
    return text.split(a, 1)[1].split(b, 1)[0]


E, L1, L2, L3, L4, S1, S2, S3 = (part(a, b) for a, b in (("THE THREE EFFECTS", "L1 —"), ("L1 —", "L2 —"), ("L2 —", "L3 —"), ("L3 —", "L4 —"), ("L4 —", "S1 —"), ("S1 —", "S2 —"), ("S2 —", "S3 —"), ("S3 —", "S4 —")))
S4, X1, X2, X3, X4 = part("S4 —", "EXAMPLES"), part("E1. ", "E2. "), part("E2. ", "E3. "), part("E3. ", "E4. "), out.split("E4. ", 1)[1]
VI = r"[-+]?[\d.]+%? \[[^\]]*\]"  # a value with its interval


def row(text, start, n=0):
    return [x for x in text.splitlines() if x.strip().startswith(start)][n]


def val(line, n=None):
    v = re.findall(VI, line)
    return v if n is None else v[n]


def first(x):
    return x.split(" ")[0]


def lo(x):
    return float(re.search(r"\[([-+\d.]+),", x).group(1))


def hi(x):
    return float(re.search(r", ([-+\d.]+)\]", x).group(1))


def cells(label):
    r = next(x for x in body.splitlines() if x.startswith("| " + label))
    return [c.replace("*", "").strip() for c in r.split("|")[2:-1]]


def both(phrase, ok):
    check(("" if phrase in said else "NOT IN THE BRIEF: ") + phrase, phrase in said and bool(ok))


for z, corpus in enumerate(("FRESH", "REUSED")):
    B = E.split(f"\n{corpus}, with the pointer\n", 1)[1]
    o, n, d, r, k = row(B, "1 opening"), row(B, "shuffled null"), row(B, "2 drift"), row(B, "3 order"), row(E, f"{corpus}, kept")
    want = [f"{first(val(o, 0))} against {first(val(o, 1))}, {val(o, 2)}", val(n, 1), val(d, -1), val(r, 0), val(r, 1)] + val(k)
    got = [cells(x)[z] for x in ("1. first clauses", "the same, divided", "2. persons", "3. of two", "across a", "4. without", "drift", "order")]
    for a, b in zip(want, got):
        check(f"table 1, {corpus}: {a}", a == b)
both("(1.12 and 1.11)", "shuffled null 1.12 [" in E.split("REUSED, with")[0] and "shuffled null 1.11 [" in E.split("REUSED, with the pointer")[1].split("without")[0])
both("**Preregistered verdict: SUPPORTED**, all four bars, on the new poems and on D42's", "VERDICT: SUPPORTED   (bars met on FRESH 4 of 4, on REUSED 4 of 4)" in E)
F1 = S1.split("FRESH ON", 1)[1].split("FRESH OFF", 1)[0]
for lab, key in (("images", "images"), ("persons", "persons"), ("everything else", "all others")):
    v = [first(x) for x in val(row(F1, key))]
    check(f"table 2, {lab}: {v}", v == cells(lab))
for k, lab in (("inside a stanza, as written", "inside a stanza, as written"), ("inside a stanza, ~ put in", "inside a stanza, `~` put in"), ("between stanzas, ~ taken out", "between stanzas, `~` taken out"), ("between stanzas, as written", "between stanzas, as written")):
    v = [first(x) for x in val(row(X2, k))]
    check(f"table 3, {lab}: {v}", v == cells(lab))
X5 = out.split("E5. ", 1)[1]
for k, lab in (("a second 。", "inside a stanza, a second 。 put in"), ("a line break", "inside a stanza, a line break put in"), ("that of 。 instead", "between stanzas, `~` read with her vector for 。")):
    v = [first(x) for x in val(row(X5, k))]
    check(f"table 3, {lab}: {v}", v == cells(lab))
check("E5 repeats E2's own numbers", [val(row(X5, k)) for k in ("nothing", "~ ", "as it is")] == [val(row(X2, k)) for k in ("inside a stanza, as written", "inside a stanza, ~ put in", "between stanzas, as written")])
v = [[first(x) for x in val(row(X5, k))] for k in ("0.5 times", "2 times")]
both("at half its size images get 14.3% and persons 34.6%, at double 21.1% and 22.2%", v == [["14.3%", "34.6%"], ["21.1%", "22.2%"]])
both("it takes her odds of an image from 8.5% to 19.0%", cells("inside a stanza, as written")[0] == "8.5%" and cells("inside a stanza, `~` put in")[0] == "19.0%")
both("月 opens 3063 of 46061 stanzas, 風 932, 花 866", all(x in S3 for x in ("月 3063,", "風 932,", "花 866,")) and "46061 stanzas" in out)
both("Every one of the 25 images that open 50 or more stanzas does so more often than later clauses do", "25 images open 50 or more stanzas; 25 of them more often" in S3)
both("你 rises most (1.77 times from clause 1 to 4). 君 falls to 0.52", "clause 1 1.77 [" in row(S2, "你") and "clause 1 0.52 [" in row(S2, "君") and all(float(first(val(row(S2, c), 0))) < 1.77 for c in "我妳君"))
both("3411 stanzas go from an image to a person in their first two clauses, in 3217 different ways. The commonest, 月兒。愛你 (*moon, love you*), comes 26 times.", "3411 stanzas, 3217 different pairs; commonest: 月兒。愛你 26 " in S3)

# the variants: which ones miss a bar on FRESH
miss, ok = [], []
for x in S2.splitlines():
    if " FRESH   " in x and "as registered" not in x:
        v = val(x)
        fine = lo(v[0]) >= 1.8 and lo(v[1]) >= 1.8
        rest = lo(v[2]) >= 1.4 and lo(v[3]) >= 60 and hi(v[4]) < 50
        (ok if fine else miss).append(x.split(" FRESH")[0].strip())
        if not rest:
            check("bars 2 and 3 hold in the variant " + x.split(" FRESH")[0].strip(), False)
both("The nine other variants pass", len(ok) == 9 and sorted(miss) == sorted(["without 月", "without 月 花 梨 枝", "stanzas after the first only"]))
print("      bar 1 missed by: " + "; ".join(miss))
print("      passed by: " + "; ".join(ok))
v = val(row(S2, "stanzas after the first only"))
both("(1.84 [1.77, 1.91], and 1.67 after the shuffle)", v[0] == "1.84 [1.77, 1.91]" and first(v[1]) == "1.67")
v = val(row(S2, "without 月 "))
both("without 月 (2.08, and 1.83 [1.77, 1.89])", first(v[0]) == "2.08" and v[1] == "1.83 [1.77, 1.89]")
v = val(row(S2, "without 月 花 梨 枝"))
both("月 花 梨 枝 (2.02, and 1.77)", first(v[0]) == "2.02" and first(v[1]) == "1.77")

o = L3.split("effect 2", 1)
a, c = val(row(o[0], "whole")), val(row(o[0], "copied"))
both("First clauses have 20.3% odds of an image, 2.4 points of them copied. Later ones have 9.4%, 3.5 points of them copied.", [first(x) for x in a[:2] + c[:2]] == ["20.3%", "9.4%", "2.4%", "3.5%"])
both("(-0.10 of it)", "difference -0.10 [" in row(o[0], "pointer's share"))
G = L4.split("FRESH ON", 1)[1].split("FRESH OFF", 1)
both("opens on an image 1.38 times as often as by chance, 1.07 without the pointer", "times 1.38 [" in G[0] and "times 1.07 [" in G[1].split("REUSED")[0].splitlines()[0])
both("12.1% of the stanzas after the first open on an image that is not yet on the page, against 3.9% of later clauses. That is 3.09 times", [first(x) for x in val(row(G[0], "stanzas after the first open on an image not yet"))[:3]] == ["12.1%", "3.9%", "3.09"])
v = val(row(o[1], "pointer's share"))
both("0.77 of the rise in persons arrives as copied characters", first(v[0]) == "0.77")
both("0.92 of the rise is still there", first(v[1]) == "0.92")
both("after 40.5% of image openings and after 43.6% of other openings without a person", "after an image 40.5% [" in row(L1, "FRESH ON") and "another opening 43.6% [" in row(L1, "FRESH ON"))
both("0.98 times as likely [0.96, 1.00]", "0.98 [0.96, 1.00]: two habits side by side" in L1.split("FRESH OFF")[0])
check("*Two habits side by side* is the label in all four sets", L1.count(": two habits side by side") == 4)
A = L2.split("FRESH ON", 1)[1].split("FRESH OFF", 1)[0]
im, pe = A.split("   persons:", 1)
check("*two gradients* is the label for both, in all four sets", L2.count("label: two gradients") == 8)
both("images go 0.71 of the way back [0.68, 0.74] and persons 0.71 [0.69, 0.74]", "reset 0.71 [0.68, 0.74]" in im and "reset 0.71 [0.69, 0.74]" in pe)
both("images fall from 9.8% to 7.7% and persons rise from 18.2% to 21.9%", re.search(r"first stanza 9\.8% \S+ \S+ final 7\.7%", im) and re.search(r"first stanza 18\.2% \S+ \S+ final 21\.9%", pe))
both("0.81 and 0.87 of that is left", "left 0.81 [" in im and "left 0.87 [" in pe)
q = re.search(r"clauses in the first stanza ([\d.]+), in the final one ([\d.]+)", A).groups()
both("Final stanzas have more late clauses", float(q[1]) > float(q[0]))
both("rank correlation 0.41 [0.28, 0.55]", "corrected 0.41 [0.28, 0.55]" in L2)
both("without the pointer 1.02 [0.87, 1.25] of the images' arc is left and 0.95 [0.84, 1.09] of the persons'", "FRESH, images: poem-scale difference left without the pointer 1.02 [0.87, 1.25]" in L2 and "FRESH, persons: poem-scale difference left without the pointer 0.95 [0.84, 1.09]" in L2)
both("is 0.97 [0.91, 1.05] here and 0.94 [0.90, 0.99] on D42's poems", "final / first 0.97 [0.91, 1.05]" in row(L2, "FRESH ON, 誰") and "final / first 0.94 [0.90, 0.99]" in row(L2, "REUSED ON, 誰"))
both("Its own 500 poems gave 0.73 [0.53, 0.98], and 490 of 10000 samples of 500 from these poems come out that low.", "D43's poems 0.73 [0.53, 0.98]" in row(X4, "誰") and "as low as D43's in 490 of 10000" in row(X4, "誰"))
both("(我 你 唱 來) do rise, 1.17 [1.15, 1.20]", "final / first 1.17 [1.15, 1.20]" in row(L2, "FRESH ON, 我"))
Z = X1.split("FRESH ON", 1)[1].split("FRESH OFF", 1)[0]
zi, zp = Z.split("   persons,", 1)
g = lambda t: [first(x) for x in val(t.splitlines()[1] if t is zi else t.splitlines()[0])][:5]  # noqa: E731
both("By stanza number persons have 17.8%, 20.5%, 21.1%, 20.9%, 20.5% and images 10.2%, 8.6%, 8.7%, 8.6%, 9.4%.", g(zp) == ["17.8%", "20.5%", "21.1%", "20.9%", "20.5%"] and g(zi) == ["10.2%", "8.6%", "8.7%", "8.6%", "9.4%"])
both("0.72 [0.61, 0.84] and 0.69 [0.51, 0.89] of the arc", "share of the arc 0.72 [0.61, 0.84]" in zp and "share of the arc 0.69 [0.51, 0.89]" in zi)
im5 = [float(first(x)[:-1]) for x in val(row(F1.split("what opens stanza")[1], "image"))]
pe5 = [float(first(x)[:-1]) for x in val(row(F1.split("what opens stanza")[1], "person"))]
both("First stanzas open on an image 26.9% of the time, later ones 17.8% to 19.0%.", (im5[0], min(im5[1:]), max(im5[1:])) == (26.9, 17.8, 19.0))
both("Later ones open on a person 26.9% to 28.5% of the time, the first 15.7%.", (pe5[0], min(pe5[1:]), max(pe5[1:])) == (15.7, 26.9, 28.5))
T = lambda lab: val(row(X3.split(lab, 1)[1], "FRESH ON"), 2)  # noqa: E731
both("open stanzas 1.94 times as often as later clauses, 1.70 without the agents' names. Linking words (也 還 又 再) do so 0.45 times.", [first(T(x)) for x in ("other things (40)", "other things, no names", "linking words")] == ["1.94", "1.70", "0.45"] and all(c in row(X3, "linking words") for c in "也還又再"))
both("~月影。我也來。我也來。~", next(x for x in out.splitlines() if x.startswith("image, then person, seed ")).endswith("seed 4700002: ~月影。我也來。我也來。~"))
both("(1.010, 1.000, 50.0%)", "effect 1 1.010, effect 2 1.000, effect 3 inside 50.0% and across 50.0%" in out)
both("9.3% of the characters in her training text are images, and on a blank page she opens on one 26.9% of the time", "blank page (~ alone): image 26.9%" in L3 and "training counts: image 9.3%" in L3)
both("Of the 13 passages by the agents that OpenAI printed (verse and messages), none does.", "13 passages: 0 of 13 open on an image" in S4)
both("(2.50 times)", "times 2.50 [" in row(E.split("\nFRESH, without the pointer\n", 1)[1], "1 opening"))
both("兒 2.01 times, 喚 1.64, 答 1.64, 唱 1.58, 啊 1.44, 叫 1.43", all(x in row(L2, "more in final stanzas") for x in ("兒 2.01", "喚 1.64", "答 1.64", "唱 1.58", "啊 1.44", "叫 1.43")))
cross = open(os.path.join(HERE, "crosscheck.txt"), encoding="utf8").read()
both("agrees on all numbers it recounts", re.search(r"(\d+) numbers compared, 0 differ\s*$", cross))
both("Weights unchanged.", out.count("7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90: OK") == 1 and "unchanged at the end: OK" in out and "after the exploratory part: OK" in out)
both("four stanzas in five open on something other than an image", 0.78 < 1 - float(first(val(row(E, "1 opening"), 0))[:-1]) / 100 < 0.82)
both("The bar was 2/3 for this and for the point above.", min(lo(val(row(t, k), n)) for t, k, n in ((im, "first clause ", 3), (pe, "first clause ", 3))) > 2 / 3 and all(float(re.search(r"left [\d.]+ \[([\d.]+)", t).group(1)) > 2 / 3 for t in (im, pe)))
check("frontmatter", all(x in head for x in ("note_type: project-brief", "project_id: daughter-eim1", "brief_id: D47", "date: 2026-12-24", "run: om:" + HERE, "runner-opus")))
print(f"{fail} failures")
sys.exit(fail > 0)
