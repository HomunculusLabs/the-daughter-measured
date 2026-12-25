"""Check that every number in the D07 brief (and index line) stands verbatim in output.txt.

Matching is on whole numbers, so "17" does not pass because of "17.2". Identifiers that are
not results are skipped: the YAML frontmatter, the run id, D-numbers.
"""
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D07 - effective dimensionality.md")
INDEX = os.path.join(RUN, "index_line.txt")
NUM = re.compile(r"\d+(?:\.\.\d+|\.\d+)?(?:e[+-]\d+)?%?")

out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
have = set(NUM.findall(out))


def numbers(text):
    text = re.sub(r"\[\[.*?\]\]", " ", text)                    # wikilink path
    text = re.sub(r"(runs/)?20261224-wave1-D07", " ", text)     # run id
    text = re.sub(r"^- 2026-12-24", " ", text)                  # index line date
    text = re.sub(r"\bD\d\d\b", " ", text)                      # queue ids
    return NUM.findall(text)


bad = 0
for name, text in (("brief", open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]),
                   ("index line", open(INDEX, encoding="utf8").read())):
    found = numbers(text)
    missing = [n for n in found if n not in have]
    bad += len(missing)
    print(f"{name}: {len(found)} numbers, {len(set(found))} distinct, missing: {missing or 'none'}")
print("OK" if not bad else "FAILED")
sys.exit(bool(bad))
