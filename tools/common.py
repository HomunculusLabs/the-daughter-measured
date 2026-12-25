"""Shared boilerplate for daughter-lane analysis scripts.

Scripts living in runs/<ts>/ reach the lane root with THREE os.path.dirname
calls (runs/<ts>/analyze.py -> lane root). Two is the classic first-tick bug
(ModuleNotFoundError: no module named 'common'); see PREREG deviations of
run 20261223-224632.
"""
import os
import sys

import torch

ROOT = os.path.expanduser("~/Projects/daughter-eim1")
WDIR = os.path.join(ROOT, "weights", "daughter-eim1")
sys.path.insert(0, ROOT)
from daughter import Daughter  # noqa: E402


def load(threads=4):
    """Load the Daughter on CPU. Pass threads=1 when wave children share the box."""
    torch.set_num_threads(threads)
    return Daughter.load(WDIR)


def poem(model, seed, n=80, temperature=0.85, prompt="~"):
    return model.generate(prompt, n, temperature=temperature, seed=seed)
