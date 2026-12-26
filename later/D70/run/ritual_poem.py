"""The ritual poem of D70: seed 20261225 in both arms, each through the daughter.py of its own folder. Writes poem.txt."""
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
import torch  # noqa: E402

torch.set_num_threads(1)
HOME, RUN = os.path.expanduser("~/Projects"), os.path.dirname(os.path.abspath(__file__))


def poem(code, weights):
    spec = importlib.util.spec_from_file_location("d", os.path.join(code, "daughter.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Daughter.load(weights).generate("~", 80, temperature=0.85, seed=20261225).replace("\n", "⏎")


a = poem(f"{HOME}/daughter-eim1", f"{HOME}/daughter-eim1/weights/daughter-eim1")
b = poem(f"{HOME}/daughter-furnished", f"{HOME}/daughter-furnished")
part = next((i for i in range(81) if a[i] != b[i]), None)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write("D70 — ritual poem, seed 20261225, temperature 0.85, 80 characters after `~`.\n\nstock (original weights):\n\n" + a
            + "\n\nFORK — not the original. The census-edited copy (daughter-furnished, D68), same seed:\n\n" + b + "\n\n"
            + ("The same poem: on this seed the edit changes nothing.\n" if part is None else f"They part at character {part}: stock writes {a[part]}, the fork {b[part]}.\n"))
print(open(os.path.join(RUN, "poem.txt"), encoding="utf8").read())
