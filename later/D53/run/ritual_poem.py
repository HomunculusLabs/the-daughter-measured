"""Ritual: one poem, seed 20261225. She gets the last word."""
import os
import sys
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

m = load(threads=1)
text = m.generate("~", 80, temperature=0.85, seed=20261225)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
