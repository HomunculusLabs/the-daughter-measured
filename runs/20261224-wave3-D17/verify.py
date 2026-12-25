"""Verify brief D17 against output.txt: every number in it must be printed there verbatim, and the
table cells and character lists must match."""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D17 - bias census reconciliation.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
brief = open(BRIEF, encoding="utf8").read()
_, front, body = brief.split("---\n", 2)
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token, with word boundaries ----------
text = body
for label in (r"20261224-wave3-D17", r"\bD\d\d\b"):                       # labels, not results
    text = re.sub(label, " ", text)
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", text)))
for t in tokens:
    core = t.lstrip("+")
    check(f"number {t}", re.search(r"(?<![\w.,])[+]?" + re.escape(core) + r"(?![\w%]|\.\d|,\d)", out) is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. the table of readings ----------
for brief_name, out_name in (("count + 1 (D12)", "PLUS ONE"), ("the count (D15)", "RAW"), ("the count, zeros raised to 1", "FLOOR")):
    row = next(ln for ln in body.replace("*", "").split("\n") if ln.startswith(f"| {brief_name} |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    ref = re.search(rf"^  {out_name}\s+([\d,]+)\s+([\d,]+)\s+[\d,]+\s+(\d) (\d)$", out, re.M).groups()
    want = {"0": "never there", "1": "once each"}[ref[2]]
    check(f"reading '{brief_name}': {cells[1:]}", cells[1:3] == list(ref[:2]) and cells[3] == want and ref[2] == ref[3])

# ---------- 3. claims in context ----------
CTX = [
    ("verdict", "SUPPORTED**", "verdict: SUPPORTED"),
    ("bit for bit", "gives back all 384 stored values bit for bit", "bit for bit: 384 of 384"),
    ("passes", "the text 7.1 times (400 steps of 8 x 128 characters)", "400 steps x 8 x 128 = 409,600 characters read in training = 7.1 passes over the text"),
    ("three parts", "All three preregistered parts passed", "A PASS; B NEVER SEEN (B1 NO SIGN, B2 TOO SHORT, B3 NEVER THE ANSWER); C favours PLUS ONE True"),
    ("rare", "(numbers 5 to 20) reaches 0.728", "RARE (entry 5 to 20) 145"),
    ("pair cosine", "cosine 0.757", "cosine between the two own output vectors: +0.757"),
    ("closest rare pair", "reaches 0.728", "pairs of RARE characters (10,440): median +0.011, 99th percentile +0.404, highest +0.728"),
    ("input side p", "(p 0.32)", "PAIR mean 0.137 (random 0.125), p 0.32"),
    ("shortest in input", "shortest of all 384", "貓 0.2089 (place 2 from the shortest of 384)  幸 0.2056 (place 1 from the shortest of 384)"),
    ("shortest in output", "shortest of all 384", "幸  length 0.041 (place 1 from the shortest of 384)"),
    ("one-byte characters", "at least 273 of the unknown", "FLOOR: 163 KB needs 273 to"),
    ("quoted verse", "Among the 30 unknown", "30 outside her vocabulary, 0 of them ASCII"),
    ("composition", "40,791 Chinese characters", "57,330 = 40,791 Chinese characters she knows + 1,864 ＊ + 10,977 punctuation marks + 2,009 line breaks and spaces + 1,689 `~`"),
    ("row 48 on", "盈名點藍音枝暖星返橋花候白衣答雨梨聲歌忘來月", "on: 22  盈名點藍音枝暖星返橋花候白衣答雨梨聲歌忘來月"),
    ("row 48 with second names", "it is 13", "together 13 of 17"),
    ("D13's cut", "D13 got 20 and 10", "above it 20, main names among them 10; lost: 來"),
    ("tags", "月 has 11, 來 8", "月 (value 0.548756, 11 tags)"),
    ("tags of 來", "月 has 11, 來 8", "來 (value 0.652840, 8 tags)"),
    ("push", "push at 0.83 and 幸 at 0.80", "her odds without own output vectors: 貓 +0.83  幸 +0.80; highest of the other 382: 侯 +0.58"),
    ("rarest read", "between -0.39 and 0.21", "without own output vectors: -0.39 to +0.21"),
    ("simulation", "never lines up better than 0.79", "64,000 simulated occurrences: median cosine between -0.46 and +0.49, highest single one 貓 +0.79, 幸 +0.60"),
    ("adding up", "81 times out of 127", "the closest vector is the right one for 81 of 127"),
    ("input side power", "probability 0.15", "B1 would catch it with probability 0.15, not 0.993"),
    ("place in the vocabulary", "place 259 of 384", "貓 has place 259 of 384"),
    ("neighbours", "numbers around 19", "(median 19)"),
    ("random start", "33% of the squared length", "33% of the squared length of a median own input vector"),
    ("random start, rare", "40% for rare", "40% of a RARE one"),
    ("tags of 貓", "a pronunciation and 2 tags", "all she was given about 貓: a pronunciation and 2 tags, row 88 (living beings (people and a cat)), row 89 (house and street)"),
    ("the line with 貓", "我戴貓樂的時候。你來。", "seed 1475: …~月亮起來。我戴貓樂的時候。你來。…"),
    ("written once", "once in 2,000 poems", "貓 1, 幸 0"),
    ("corrected counts", "`~` 1,689, the same as the passages; 我\n  3,567, 你 2,695, 愛 1,558", "`~` 1,689  我 3,567  你 2,695  愛 1,558"),
    ("size of the correction", "The 31 characters", "for the 31 characters with entry 10 or less that is more than 10%"),
    ("third reading", "Her weights cannot tell it from\n  count + 1", "both lie inside, so the weights do not say"),
    ("weights", "", "weights sha256 unchanged at the end"),
]
for name, in_brief, in_out in CTX:
    check(name, in_brief in brief and in_out in out)
main17 = re.search(r"^main names on: 11 of 17  (.+)$", out, re.M).group(1)
off17 = re.search(r"^main names off: 6  (.+?);", out, re.M).group(1)
check("the 11 names on, in the brief", "".join(re.findall(r"[\u4e00-\u9fff]", main17)) == re.search(r"among them: ([\u4e00-\u9fff]+)\.", brief).group(1)
      or set(re.findall(r"[\u4e00-\u9fff]", main17)) == set(re.search(r"among them: ([\u4e00-\u9fff]+)\.", brief).group(1)))
check("the 6 names off, in the brief", set(re.findall(r"[\u4e00-\u9fff]", off17)) == set(re.search(r"Not on: ([\u4e00-\u9fff]+)\.", brief).group(1)))
print("----")
print("VERIFY: " + ("all pass" if not bad else f"{bad} FAILED"))
sys.exit(bool(bad))
