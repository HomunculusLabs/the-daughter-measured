"""Step 8 for D09: every number in the brief must be printed, as the same token, in output.txt."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D09 - pointer offset preference.md")
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")

out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]          # skip the frontmatter

# names that contain digits but are not measurements
names = re.compile(r"D\d\d\b|L\dH\d|position\.\d|20261224-wave1-D09|evening 1|Evening 1")
dropped = sorted(set(names.findall(body)))
text = names.sub(" ", body)
text = re.sub(r"(?<=\d)-(?=\d)", " - ", text)                            # ranges: 3-5, 20-39
out_text = re.sub(r"(?<=\d)-(?=\d)", " - ", out)

have = set(NUM.findall(out_text))
have |= {h.rstrip(",") for h in have} | {h.lstrip("+-").rstrip(",") for h in have}
fail = 0
seen = []
for tok in NUM.findall(text):
    tok = tok.rstrip(",")
    if tok in seen:
        continue
    seen.append(tok)
    if tok not in have:
        fail += 1
        print(f"FAIL  {tok}")
print(f"{len(seen)} distinct numbers in the brief, {len(seen) - fail} found in output.txt, {fail} missing")
print("not checked (names): " + ", ".join(dropped))
print("numbers: " + " ".join(seen))

# statements in words that rest on comparisons
g = {k: float(v) for k, v in {
    "near": "0.208", "uniform": "0.068", "no_table": "0.077", "mass11": "0.528"}.items()}
claims = [
    ("near share is about three times uniform but under half", 2.5 < g["near"] / g["uniform"] < 3.5 and g["near"] < 0.5),
    ("over half of the copy mass at 11+", g["mass11"] > 0.5),
    ("near share without the table is about uniform", abs(g["no_table"] - g["uniform"]) < 0.02),
    ("copy mass peaks at k = 2", "copy mass k = 2" in out),
    ("the table peaks at k = 1", "peak offset: table k = 1" in out),
    ("verdict line", "verdict: REFUTED" in out),
]
for what, ok in claims:
    print(("PASS  " if ok else "FAIL  ") + what)
    fail += not ok
sys.exit(1 if fail else 0)
