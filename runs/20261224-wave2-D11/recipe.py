"""The recipe from brief D11 as plain code: only stock Daughter.generate() and forward().

    python recipe.py          rebuild the book that was read blind (sheet 3) and compare it with output.txt
    python recipe.py 20 7     write a new book: 20 couplets, seeds starting at 7000000

Pool 16 poems per couplet at temperature 0.85. Keep pairs of neighbouring lines from one stanza that have
the same length (4 to 7 characters) and no repeated character. Walk down from the pair she finds most
likely as a poem opening, and never reuse a line. It shares no code with analyze.py on purpose.
"""
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

TEMPERATURE, POEMS_PER_COUPLET = 0.85, 16
LINE = re.compile(r"([^~。，？！ \n]+)([~。，？！ \n])")  # a line and the mark that closes it


def couplets(poem):
    stanzas = poem.split("~")
    for i, stanza in enumerate(stanzas):
        lines = LINE.findall(stanza + ("~" if i < len(stanzas) - 1 else ""))
        for (a, x), (b, y) in zip(lines, lines[1:]):
            if len(a) == len(b) and 4 <= len(a) <= 7 and len(set(a + b)) == 2 * len(a):
                yield a + (x if x in "。，？！" else "。") + b + (y if y in "。？！" else "。")


@torch.no_grad()
def confidence(m, couplet):
    """average (geometric mean) probability per character as a poem opening, temperature 1"""
    ids = m.encode("~" + couplet)
    lp = m.forward(torch.tensor([ids[:-1]]))[0]
    return float(sum(lp[i, c] for i, c in enumerate(ids[1:])) / len(couplet))


def book(m, size, seeds):
    found = {c for s in seeds for c in couplets(m.generate("~", 80, temperature=TEMPERATURE, seed=s))}
    used, out = set(), []
    for c in sorted(found, key=lambda c: (-confidence(m, c), c)):
        lines = set(re.findall(r"[^。，？！]+", c))
        if len(out) < size and not used & lines:
            out.append(c)
            used |= lines
    return out, len(found)


if __name__ == "__main__":
    model = load(threads=1)
    if len(sys.argv) == 3:
        n, first = int(sys.argv[1]), int(sys.argv[2]) * 1_000_000
        for c in book(model, n, range(first, first + n * POEMS_PER_COUPLET))[0]:
            print(c)
    else:
        got, pool = book(model, 60, range(104_800, 105_760))
        text = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
        want = re.findall(r"rated \d  confidence [\d.]+  (\S+)", text.split("THE FRESH BOOK")[1].split("=" * 92)[1])
        same = sum(a == b for a, b in zip(got, want))
        print(f"{pool} clean pairs in 960 poems; book of {len(got)}; {same} of {len(want)} entries equal output.txt, in order")
        sys.exit(got != want)
