"""D37, last block of output.txt: my preregistered guesses beside the results (both read from the files), which characters
share the marks that single out 月, and the weights once more. Run after extra.py: python closing.py | tee -a output.txt"""
import hashlib
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import WDIR, load  # noqa: E402

pre = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
print("\n" + "=" * 100 + "\nGUESSES AGAINST RESULTS (loss of 月 after the four)\n" + "=" * 100)
cfg = open(os.path.join(RUN, "analyze.py"), encoding="utf8").read()
length, temp = re.search(r"= len\(SEEDS\), (\d+), ([\d.]+), 2000", cfg).groups()
print(f"settings, read from analyze.py: every poem is ~ and {length} characters, temperature {temp}")
line = re.search(r"\*\*1\. table .*?\*\*", pre, re.S).group(0).replace("\n", " ")
for n, name, guess in re.findall(r"(\d)\. (table|layer-0 MLP|layer-1 MLP|pointer) \(about (\d+%)\)", line):
    same = re.search(rf"^   without the {name}\s.*loss (\S+)", out, re.M).group(1)
    free = re.search(rf"^   no {name}\s.*, loss (\S+)", out, re.M).group(1)
    print(f"   {name:12s} predicted place {n}, guessed {guess:4s} found {same}, in free writing {free}")

m = load(threads=1)
D = m.W["descriptors"]
on = {r: {m.vocab[i] for i in range(384) if float(D[r, i]) > float(D[r].min()) + 1e-6} for r in (15, 17, 38, 39)}
print("marks that add most to the score of 月 after 歲: 15 (years and ages), 38 (sky), 39 (light)")
for a, b in ((15, 38), (15, 39), (38, 39), (15, 17)):
    print(f"   characters with both {a} and {b}: {' '.join(sorted(on[a] & on[b], key=m.id.get))}")
print(f"歲 has mark 38: {'歲' in on[38]}, mark 39: {'歲' in on[39]}")
sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
print(f"weights sha256 after all scripts {sha}, unchanged: {sha == re.search(r'gate 1  weights sha256 (\S+),', out).group(1)}")
