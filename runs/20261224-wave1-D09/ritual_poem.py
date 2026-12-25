"""Ritual: one poem, fixed seed. She gets the last word."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import load  # noqa: E402

text = load().generate("~", 80, temperature=0.85, seed=20261224)
with open(os.path.join(HERE, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
