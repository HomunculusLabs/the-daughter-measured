"""Step 8 for D27. Every number in the brief and in the index line must be printed, as the same token, in output.txt;
the tables must sit on the right lines; and what the brief says in words must hold.

Usage: nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D27 - pointer vs endings.md")
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?%?")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
index = open(os.path.join(HERE, "index_line.txt"), encoding="utf8").read()
fail = 0


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 1. every number is a whole token of output.txt; a sign or a % sign in the brief must be there too
names = re.compile(r"\[\[.*?\]\]|runs/20261224-wave4-D27|20261224-wave4-D27|^- 2026-12-24|\bD\d\d\b", re.M)
apart = lambda t: re.sub(r"(?<=\d)-(?=\d)", " - ", t).replace("..", " .. ")
have = set(NUM.findall(apart(out)))
have |= {h.rstrip(",") for h in have}
bare = {h.lstrip("+-") for h in have} | {h.lstrip("+-").rstrip("%") for h in have}
# D05's 8.7% stands in the anchor line as a bare 8.7, because that line gives its unit once: "% of 。 followed by ~ at ..."
if re.search(r"D05, seeds 1\.\.500, pointer on: % of 。 followed by ~ at .*41-79: 21\.9 28\.3 30\.3 19\.3 8\.7 ", out):
    bare.add("8.7%")
for name, text in (("brief", body), ("index line", index)):
    seen, missing = [], []
    for tok in NUM.findall(apart(names.sub(" ", text))):
        tok = tok.rstrip(",")
        if tok not in seen:
            seen.append(tok)
            if tok not in have and (tok[0] in "+-" or tok not in bare):
                missing.append(tok)
    check(f"{name}: {len(seen)} distinct numbers, not in output.txt: {missing or 'none'}", not missing)


# 2. table cells and headline numbers on the right line
def row(start, after="", skip=0):
    text = out[out.index(after):] if after else out
    return [x for x in text.splitlines() if x.strip().startswith(start)][skip]


def cells(label, n=0):
    x = [x for x in body.splitlines() if x.startswith(f"| {label}")][n]
    return [c.replace("*", "").strip() for c in x.split("|")[2:-1]]


def points(x):
    return re.findall(r"([-+]\d+\.\d) \[", x)


her = "her odds (temperature 0.85)"
abcd = re.findall(r"\d+\.\d%", row("41-79", her))[:4]
check(f"table 1: {abcd}", cells("page written with the pointer") + cells("page written without it") == abcd)
for label, start in (("as she wrote it", "as she wrote it"), ("a `~`", "a ~ after every earlier"), ("a line break", "a / after every earlier")):
    check(f"swap table, {label}: {cells(label)}", cells(label) == points(row(start, "Swap: one")))
s2 = out[out.index("S2. WHAT"):]
for label, start in (("after a 。 (", "after a 。 (n"), ("after 愛 (", "after 愛 (n"), ("after any other word (", "after any other word (n")):
    block = s2[s2.index(start):].splitlines()
    got = [re.search(r"([-+]\d+\.\d\d) \[", block[k]).group(1) for k in (1, 2, 3)]
    n = re.search(r"n = (\d+)", block[0]).group(1)
    check(f"effects table, {label}{n}): {got}", cells(label) == got and f"| {label}{n}" in body)
ways = ("on", "free", "held", "off")
two = [re.findall(r"(\d+\.\d\d) \[", row(w + " ", "the 2 x 2 experiment")) for w in ways]
check(f"four ways, 愛你 per 1000: {[x[0] for x in two]}", cells("愛你 per 1000") == [x[0] for x in two])
check(f"four ways, ~ per poem: {[x[1] for x in two]}", cells("`~` per poem") == [x[1] for x in two])
e3 = [re.search(r"\d+\.\d%, (\d+\.\d%), \d+\.\d% +(\d\.\d{3}) \[", row(w + " ", "E3. the four")).groups() for w in ways]
check(f"four ways, within 40: {[x[0] for x in e3]}", cells("first stanza closed") == [x[0] for x in e3])
check(f"four ways, distinct bigrams: {[x[1] for x in e3]}", cells("distinct bigrams") == [x[1] for x in e3])

said = re.sub(r"\s+", " ", body)
for text, line, part in (
        ("+0.8 points [-0.3, +2.0]", row("history, both read without the pointer"), "+0.8 [-0.3, +2.0]"),
        ("Corner to corner it is 20.7 points", row("41-79", "E1. the total"), "D - A +20.7"),
        ("has on any page makes 10.5 of them", row("41-79", "E1. the total"), "D - C +10.5"),
        ("on pages it wrote itself 9.4", row("41-79", "E1. the total"), "extra +9.4"),
        ("a direct share of 0.73 [0.70, 0.77]", row("direct share 0", "long stanzas (41-79), piece"), "0.73 [0.70, 0.77] -> DIRECT"),
        ("The two ways alone give 0.96 and 0.51", row("direct share by the first route"), "0.96 ["),
        ("the share is 0.66 [0.63, 0.68]", row("all 。", her), "0.66 [0.63, 0.68]"),
        ("the `~` gets 0.342 of the weight the pointer puts on those followers", row("share of the weight on ~ as it is"), "0.342"),
        ("alone it would get 0.296", row("share of the weight on ~ if only"), "0.296"),
        ("one late 。 in each of 1786 poems", row("poems used", "Swap: one"), "1786"),
        ("0.73 [0.72, 0.75] of the lost odds come back", row("continuations taken out"), "0.73 [0.72, 0.75]"),
        ("and it is 0.05", row("equally many others taken out"), "0.05 [0.05, 0.05]"),
        ("she closes after 23.7%", row("all 。: written with the pointer"), "with the pointer 23.7%"),
        ("it is 11.1% [10.3, 11.9] here", row("41-79: written with"), "11.1% [10.3, 11.9]"),
        ("75.5% is something other than a `~`; late in a stanza 95.3%", row("continuations among the induction targets"), "over all 。 75.5% [75.0, 75.9], in long stanzas 95.3%"),
        ("helps her close, 17.8% to 21.8%", row("1-5", her), "21.8%   17.8%"),
        ("behind it 87.0% of the time", row("1-5", "S4. THE"), "87.0%"),
        ("4.8% goes to a `~` (they are 10.5% of the page)", row("all steps", "S3. ELIG"), "4.8% [4.7, 5.0]      ~ on the page 10.5%"),
        ("After a 。 it is 14.5%, after a late one 1.7%", row("after a 。", "S3. ELIG"), "14.5%"),
        ("after a late one 1.7%", row("41-79", "S4. THE"), "1.7%"),
        ("They account for -0.10 [-0.16, -0.05] of the rise", row("segmentation share of"), "-0.10 [-0.16, -0.05]"),
        ("the direct share is 0.86 [0.82, 0.91]", row("direct share 0", "H4. 愛你"), "0.86 [0.82, 0.91] -> DIRECT"),
        ("from 1.07 and 0.65 for the two ways", row("first route (her own pages)"), "1.07 [1.02, 1.13], second route 0.65"),
        ("Per stanza it goes from 0.305 to 0.353", row("on ", "S6. 愛你 BY RATE") + row("off ", "S6. 愛你 BY RATE"), "0.305"),
        ("愛 from 3.20% to 2.68% per step", row("愛, per step"), "2.68%    3.20%"),
        ("你 after it from 73.33% to 68.27%", row("你 after 愛", "H4. 愛你"), "68.27%   73.33%"),
        ("costs 15.3 points where the previous 愛 led to something else", row("something else", "S7. 你"), "effect -15.3"),
        ("and 0.9 where it led to 你", row("你 ", "S7. 你"), "effect -0.9"),
        ("follows 愛你。 54.5% of the time and any other 。 20.8%", row("written and read with:"), "54.5% [53.9, 55.1], any other 。 20.8%"),
        ("0.18 [0.16, 0.20] of the extra closing", row("closing after a 。, without minus with"), "0.18 [0.16, 0.20]"),
        ("gain 1.17 [1.12, 1.22] times what `~` loses", row("line break and space together get"), "1.17 [1.12, 1.22]"),
        ("words lose 3.2 points", row("words ", "after a 。 in long stanzas          with"), "-3.2"),
        ("late 。 (33.1%) stand in stanzas laid out in lines", row("pages in lines hold"), "33.1%"),
        ("lifts the line break from 14.8% to 66.4%", row("in lines, moved most"), "⏎ +51.6 (14.8% to 66.4%)"),
        ("it lifts 我 from 26.9% to 39.5%", row("in words, moved most"), "我 +12.7 (26.9% to 39.5%)"),
        ("about equal (0.49 and 0.51)", row("on minus off", "E2. why"), "share 0.49"),
        ("a late 。 is then followed by a `~` 27.2% of the time, against 32.3%", row("free ", "E3. the four") + row("off ", "E3. the four"), "27.2%"),
        ("without it 2.4%", row("41-79", "share of 。 standing on such a page"), "2.4%"),
        ("it is 0.70 late in a stanza and 0.56 over all", row("41-79", "raw odds (temperature 1)") + row("all 。", "raw odds (temperature 1)"), "0.70 ["),
        ("(max log-prob difference 0.000e+00)", row("3. re-implemented forward"), "0.000e+00")):
    check(f"'{text}'", text in said and part in line)

# 3. claims in words
val = lambda x: [float(v) for v in re.findall(r"[-+]?\d+\.\d+", x)]
dist = [float(re.search(r"([-+]\d+\.\d\d) \[", row(f"{d} ", "by distance of the 愛")).group(1)) for d in ("1-2", "3-5", "6-10", "11-20", "21-40", "41-80")]
check(f"愛你 up at every distance, +2.70 to +12.21: {dist}", min(dist) == 2.70 and max(dist) == 12.21)
b_ = [val(row(d, her))[1] for d in ("11-20", "21-40", "41-79")] + [val(row(d, her))[3] for d in ("11-20", "21-40", "41-79")]
check(f"the rest of her closes after about every third 。 past the first ten characters, on both kinds of page: {b_}", all(30 < v < 36 for v in b_))
check("all four predictions held, verdict SUPPORTED", all(f"H{k} passes" in out for k in "134") and out.count("passes: False") == 0 and "verdict: SUPPORTED" in out)
z = [float(x[1]) for x in two]
check(f"freeing either side gives about as many ~ as no pointer (within 0.10): {z}", abs(z[1] - z[3]) < 0.1 and abs(z[2] - z[3]) < 0.1)
check("anchors come back exactly", all(a in out for a in ("(D05: 21.9 28.3 30.3 19.3 8.7)", "(D06: 3.778 1.483)", "0.261 1032 0.808 (D01, D09")))
check("run finished", out.count("DONE") == 2 and "FAILED" not in out)
print("OK" if not fail else f"{fail} PROBLEMS")
sys.exit(bool(fail))
