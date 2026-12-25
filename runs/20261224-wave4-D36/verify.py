"""Verify brief D36 against output.txt: every number printed there, every table cell equal to its line, the bold
marks equal to the doubled-noise list, and the worded claims present."""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D36 - the missing passages.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
brief = open(BRIEF, encoding="utf8").read()
_, front, body = brief.split("---\n", 2)
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# 1. every number token
text = body
for lab in (r"20261224-wave4-D36", r"\bD\d\d\b", r"^\|[-|]+$", r"\bEIM1\b"):
    text = re.sub(lab, " ", text, flags=re.M)
tokens = sorted(set(re.findall(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?%?", text)))
for t in tokens:
    core = re.escape(t)
    hit = re.search(r"(?<![\w.,])" + core + r"(?![\w%]|\.\d|,\d)", out)
    if hit is None and t.endswith("%"):                                    # printed as "8.5% [6.2, 11.3]" or without the sign
        hit = re.search(r"(?<![\w.,])" + re.escape(t[:-1]) + r"(?![\w]|\.\d|,\d)", out)
    check(f"number {t}", hit is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# 2. the table: read / place suggests, and nothing left out
line = {}
for ln in out.splitlines():
    q = re.match(r"^  (\S)  place\s+\d+  read\s+(\d+), place suggests\s+(\d+) .*P\(too rare\) ([\d.]+)  P\(too common\) ([\d.]+)", ln)
    if q:
        line[q.group(1)] = (q.group(2), q.group(3), float(q.group(4)), float(q.group(5)))
low = {c for c, v in line.items() if v[2] >= .9}
high = {c for c, v in line.items() if v[3] >= .9}
rows = [ln for ln in body.splitlines() if ln.startswith("| ") and "/" in ln]
check("table has 5 lines", len(rows) == 5)
seen, bold, per = [], set(), []
for ln in rows:
    per.append(set())
    for cell in ln.strip("| \n").split("|")[1].split("·"):
        q = re.match(r"^\s*(\*\*)?(\S)(\*\*)? .*?(\d+)/(\d+)\s*$", cell)
        check(f"cell {cell.strip()}", q is not None and line.get(q.group(2), (0, 0))[:2] == (q.group(4), q.group(5)))
        seen.append(q.group(2))
        per[-1].add(q.group(2))
        if q.group(1):
            bold.add(q.group(2))
check("table holds all 29 + 4 calls, each once", len(seen) == 33 and set(seen) == low | high and len(low) == 29 and len(high) == 4)
q = re.search(r"noise variance doubled: too rare 19 \((\S+)\), too common 2 \((\S+)\)", out)
check("bold = still called with the noise doubled", bold == set(q.group(1)) | set(q.group(2)))
check("the last line of the table holds exactly the too common ones, the four above it exactly the too rare ones", per[4] == high and set().union(*per[:4]) == low)

# 3. worded claims
for s in ("floor: 2,673 more characters", "1.28 low and 1.29 high calls per set (allowed 1 each): FAILS", "the 22 of them as tidy as hers: too rare 0.73 (most 14)",
          "368 characters (the eight commonest", "in line: 324 characters", "between 0.5 and 0.9 (11):", "D19's 49: 25 too rare at 0.9 or more, 6 perhaps (0.5 to 0.9), 18 within the noise",
          "p 0.00005  PASS", "p 0.00015  PASS", "pass below 0.00052", "after peeling 1 row(s) none passes; strongest left: row 30 clothes p 0.0007",
          "貓 carries row 88 (living beings (people and a cat)) and row 89 (house and street)", "幸 carries row 44 (joy and wine) and row 47 (qualities (adjectives))",
          "without 貓, 幸 and the women: members 10, mean 0.05, p 0.7113", "without 貓, 幸 and the women: members 19, mean 0.16, p 0.1734",
          "0 of 17 names", "梨 read 72, place suggests 70", "in the 186 fake pairs where it does: characters called too common per pair 0.005, most in one pair 1; her list has 4",
          "滴 stands there 14 times, the 20 before it 9 (median): each of them would have to have lost 36% or more", "and the tidiness allows 11% at most",
          "8.5% [6.2, 11.3] of the training text's length", "3,478 [383, 5,980] characters, or 102 [11, 176] passages of her usual length", "the surplus words alone come to 987 [861, 1,353]",
          "length of the source: 59,278 [54,169, 62,966] characters", "source 30,000 characters (52% of the training text): 0.391", "(her list 0.0956)",
          "stands there 2 times at most in these 101 pairs; 貓 about 18", "the sizes above would shrink to 88%", "Without all 44 odd ones (probability 0.5 or more) the count still rises at 119 of 331 steps",
          "in the same order: True; these characters and marks alone are 47% of her training text", "他 read 13, place suggests 12, P(too common) 0.008", "姐 read 4, place suggests 10, P(too common) 0.000",
          "妳 -> 你: 你 (2,695) has no close neighbour in the order, cannot tell", "'Names and family' is the rarest of 13 themes in her training passages, 14 of 1,689 (0.83%)",
          "妹 41, 姊 39, 髮 30, 頭 29, 老 29", "P1 women: holds", "P2 white hair: holds", "P3 the cat stands alone: holds", "P4 not signatures: holds", "P5 size: fails", "P6 one-sided: holds",
          "P7 fewer than half of D19's 49: fails", "by the letter of the rule: SUPPORTED", "2,000 theme characters: true row first in 48, in the top three in 50, passes in 49 of 50",
          "any row passes in 7 of 101 pairs without a theme (6.9%)", "wine (酒杯滴): read 66; the source had 21 [19, 22] fewer", "唱 too rare with probability 0.671",
          "(c) the training text is the source with repeats removed: no", "weights sha256 unchanged"):
    check(f"printed: {s}", s in out)
rep_ = open(os.path.join(LANE, "runs", "20261224-wave2-D13", "raw", "openai-report-fulltext.txt"), encoding="utf8").read()
for s in ("the agents conducted more than 100 training runs", "the team had written only about 30,000 Chinese characters", "in two subsequent training datasets", "“白髮梨” (“White-haired Pear”)"):
    check(f"OpenAI's report: {s}", s in rep_)
check("唱 is 204 of the surplus", re.search(r"^  唱  place.*gap  -204 ", out, re.M) is not None)
check("row 88 passes only through the women", "row 88 living beings (people and a cat) without 貓, 幸 and the women: members 5, mean 0.02, p 0.5925" in out)
base = os.path.dirname(BRIEF)
d17 = open(os.path.join(base, "D17 - bias census reconciliation.md"), encoding="utf8").read().replace("\n  ", " ")
d19 = open(os.path.join(base, "D19 - usage vs training counts.md"), encoding="utf8").read().replace("\n  ", " ")
check("the lines to correct stand in D17 and D19", "but from another or a larger one" in d17 and "It takes at least 2,673 more characters of text to explain them" in d19)
first = open(os.path.join(RUN, "output-first-run.txt"), encoding="utf8").read()
check("first run printed SUPPORTED, kept", "verdict: SUPPORTED" in first)
check("crosscheck passes", "CROSSCHECK: all pass" in open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read())
check("frontmatter", all(s in front for s in ("brief_id: D36", "date: 2026-12-24", "project_id: daughter-eim1", RUN)))
print("----")
print("VERIFY: everything holds" if not bad else f"VERIFY: {bad} FAILURES ABOVE")
sys.exit(bool(bad))
