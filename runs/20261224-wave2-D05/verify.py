"""Check that every number in the D05 brief and index line stands verbatim in output.txt.

Whole numbers only, sign included where the brief gives one, so "0.69" does not pass because of
"0.691". Skipped as identifiers: the YAML frontmatter, the run id, the index line's date and
wikilink, D-numbers, neuron names (L1 n87).
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D05 - stanza end probe.md")
NUM = re.compile(r"(?:(?<=[\s\[(])[+-])?\d+(?:\.\.\d+|\.\d+)?(?:e[+-]\d+)?%?")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
have = set(NUM.findall(out))


def numbers(text):
    for junk in (r"\[\[.*?\]\]", r"(runs/)?20261224-wave2-D05", r"^- 2026-12-24", r"\bD\d\d\b", r"\bL\d n\d+"):
        text = re.sub(junk, " ", text)
    return NUM.findall(text)


bad = 0
brief = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
for name, text in (("brief", brief), ("index line", open(os.path.join(RUN, "index_line.txt"), encoding="utf8").read())):
    found = numbers(text)
    missing = [n for n in found if n not in have]
    bad += len(missing)
    print(f"{name}: {len(found)} numbers, {len(set(found))} distinct, missing: {missing or 'none'}")
    if "-v" in sys.argv:
        print("  " + " ".join(found))
print("OK" if not bad else "FAILED")
sys.exit(bool(bad))
