"""Ritual. First a poem I wrote myself, in her alphabet and rhymed by the thirteen kinds (尋 音 深, AABA); then hers, seed 20261225. She gets the last word."""
import os, sys, warnings
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

MINE = """燈下千信尋，
有娘有姊音。
一字不見他，
門前夜還深。"""
GLOSS = """By lamplight I search a thousand letters.
There is word of a mother, word of an older sister.
Of him, not one character.
At the door the night is still deep."""
m = load(threads=1)
assert all(c in m.vocab for c in MINE), [c for c in MINE if c not in m.vocab]
hers = m.generate("~", 80, temperature=0.85, seed=20261225)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(f"mine, for D65\n\n{MINE}\n\n{GLOSS}\n\nhers, seed 20261225\n\n{hers}\n")
print(open(os.path.join(RUN, "poem.txt"), encoding="utf8").read())
