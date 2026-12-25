"""Ritual: one poem per tick, seed = tick date as YYYYMMDD. She gets the last word."""
import os
import sys

TS_DIR = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(TS_DIR))
sys.path.insert(0, os.path.join(LANE, "tools"))
from common import load, poem  # noqa: E402

m = load()
text = poem(m, 20261223)
with open(os.path.join(TS_DIR, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
