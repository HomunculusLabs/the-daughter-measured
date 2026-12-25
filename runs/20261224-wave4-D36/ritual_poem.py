"""Ritual: one poem, seed 20261224. She gets the last word."""
import os
import sys
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402

text = poem(load(threads=1), 20261224)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(text + "\n")
print(text)
