"""Ritual, last: one poem, seed 20261224. She gets the last word."""
import os
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

text = load().generate("~", 80, temperature=0.85, seed=20261224)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
