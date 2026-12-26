"""Ritual: one poem from the stock model, seed given by the lane for this wave. She gets the last word."""
import os
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

m = load(threads=1)
text = m.generate("~", 80, temperature=0.85, seed=20261226)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
