"""Ritual: one poem, fixed seed. She gets the last word."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import load, poem  # noqa: E402

m = load(threads=1)
text = poem(m, 20261224)
with open(os.path.join(HERE, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
