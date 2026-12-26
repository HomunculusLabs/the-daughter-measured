"""Ritual poem of run 20261225-xmas-D62: one poem, seed = the date, the lane's default settings (tools/common.py)."""
import hashlib
import os
import sys
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True  # nothing is written outside this folder
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
from common import WDIR, load, poem  # noqa: E402

W = os.path.join(WDIR, "model.safetensors")
sha = lambda: hashlib.sha256(open(W, "rb").read()).hexdigest()  # noqa: E731
before = sha()
text = poem(load(threads=1), 20261225)
with open(os.path.join(HERE, "poem.txt"), "w") as f:
    f.write(text + "\n")
print("weights sha256 before", before)
print("weights sha256 after ", sha())
print("ritual poem, seed 20261225, prompt ~, 80 characters, temperature 0.85:")
print(text)
