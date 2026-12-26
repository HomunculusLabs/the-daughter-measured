"""Ritual: one poem, seed as dispatched (20261226). She gets the last word."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import load  # noqa: E402

text = load(threads=1).generate("~", 80, temperature=0.85, seed=20261226)
with open(os.path.join(HERE, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
