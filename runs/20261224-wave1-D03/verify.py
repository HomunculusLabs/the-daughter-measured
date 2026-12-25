"""Verify brief D03 against output.txt: every number must be printed there verbatim.

Also re-parses the two tables cell by cell and checks the worded claims.
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D03 - pronoun geometry.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
brief = open(BRIEF, encoding="utf8").read()
body = brief.split("---\n", 2)[2]
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token, with word boundaries ----------
text = body
for label in (r"20261224-wave1-D03", r"\bD\d\d\b", r"\bPC\d\b", r"[Ee]vening 1\b"):  # labels, not results
    text = re.sub(label, " ", text)
tokens = sorted(set(re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?%?", text)))
for t in tokens:
    check(f"number {t}", re.search(r"(?<![\w.])" + re.escape(t) + r"(?![\w%]|\.\d)", out) is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. tables, cell by cell ----------
rows = [[c.strip() for c in ln.strip().strip("|").split("|")]
        for ln in body.splitlines() if ln.startswith("|") and not ln.startswith("|---")]
split = next(i for i, r in enumerate(rows) if i and r[0] == "")
coord, cosine = rows[:split], rows[split:]

chars = coord[0][1:]
block = out.split("coordinates:\n")[1].split("margins per PC")[0]
pcs = {ln.split()[0].rstrip("*"): ln.split()[1:8] for ln in block.splitlines()[1:] if ln.strip()}
role = dict(re.findall(r"(\S) (-?\d+\.\d\d)", out.split("S4 —")[1].split("NEUTRAL")[0]))
for k, want in ((1, 0), (2, 1)):
    check(f"table PC{k}: all {len(chars)} cells", coord[k][1:] == [pcs[c][want] for c in chars])
check("table role axis: all cells", coord[3][1:] == [role[c] for c in chars])

lines = out.split("S1 —")[1].splitlines()
head = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ["妳", "你"])
order = lines[head].split()
full = {ln.split()[0]: dict(zip(order, ln.split()[1:])) for ln in lines[head + 1:head + 10]}
cells = [(r[0], c, v) for r in cosine[1:] for c, v in zip(cosine[0][1:], r[1:]) if v]
check(f"cosine table: {len(cells)} cells, all 36 pairs", len(cells) == 36
      and all(full[a][b] == v for a, b, v in cells))

# ---------- 3. worded claims ----------
for s in ("row 2 (3 characters): 自吾我", "row 3 (4 characters): 汝你君妳",
          "row 4 (4 characters): 他她人誰", "row 7 (9 characters): 女姊娘童姐妹妳她兒",
          "row 85 (15 characters): 侯之何無汝兮昔吾未亦君猶今誰也",
          "row 109: 當樣像上響想相香", "row 113: 道到早要笑叫照小",
          "verdict: PARTIALLY SUPPORTED", "們 -> 你 0.60  樣 0.52", "妳-你 0.83"):
    check(f"printed: {s}", s in out)
tags = {c: set(t.split(",")) for c, t in re.findall(r"(\S) ([\d,]+)", out.split("tags per pronoun: ")[1].splitlines()[0])}
check("我 and 你 share all tags but row 2 / row 3", tags["我"] - {"2"} == tags["你"] - {"3"}
      and "2" in tags["我"] and "3" in tags["你"])
check("她 and 他 carry neither row 2 nor row 3", not (tags["她"] | tags["他"]) & {"2", "3"})
check("吾 汝 君 carry row 85, the modern six do not", all("85" in tags[c] for c in "吾汝君")
      and not any("85" in tags[c] for c in "我你妳她他們"))
cut = [ln.split() for ln in out.split("by between-group share of variance:\n")[1].splitlines()[:10]]
check("cut order: classical|modern 1st, speaker|addressee 2nd",
      cut[0][1:3] == ["吾汝|我你妳", "0.444"] and cut[1][1:3] == ["我吾|你妳汝", "0.373"])
near = out.split("  們 -> ")[1].splitlines()[0].split()
check("們 neighbours in order 你 樣 然", near[0::2][:3] == ["你", "樣", "然"])
check("PC3: 們 alone below -0.70", pcs["們"][2] == "-0.74"
      and all(float(v[2]) > -0.05 for c, v in pcs.items() if c not in "們"))
first = open(os.path.join(RUN, "output-prereg-run.txt"), encoding="utf8").read().splitlines()
kept = set(out.splitlines())
check("preregistered output unchanged by the exploratory additions",
      all(ln in kept for ln in first if not ln.startswith("runtime")))

print("----")
print("VERIFY: everything holds" if not bad else f"VERIFY: {bad} FAILURES ABOVE")
sys.exit(bool(bad))
