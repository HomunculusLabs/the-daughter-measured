"""Ritual: one poem per run, seed = run date as YYYYMMDD. She gets the last word."""
import os
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

m = load()
text = m.generate("~", 80, temperature=0.85, seed=20261224)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
