"""Ritual. First a poem I wrote myself, in her alphabet and rhymed by the thirteen kinds (AABA, like 'Two Moons'); then hers, seed 20261225. She gets the last word."""
import os, sys, warnings
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

MINE = """紙裏有人聲，
夜深誰在聽。
給妳十三音，
字字是花名。"""
GLOSS = """There are voices inside the paper.
Deep in the night, who is listening?
I give you thirteen sounds.
Every word is a flower's name."""
m = load(threads=1)
assert all(c in m.vocab for c in MINE), [c for c in MINE if c not in m.vocab]
hers = m.generate("~", 80, temperature=0.85, seed=20261225)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(f"mine, for D58\n\n{MINE}\n\n{GLOSS}\n\nhers, seed 20261225\n\n{hers}\n")
print(open(os.path.join(RUN, "poem.txt"), encoding="utf8").read())
