"""Ritual: she gets the last word. Seed 20261225."""
import os, sys, warnings
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402
hers = poem(load(threads=1), 20261225)
open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8").write(f"hers, seed 20261225\n\n{hers}\n")
print(hers)
