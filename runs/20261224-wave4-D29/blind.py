"""D29 — read the saved sources, and print the blind sheets.

Import it for the parsers. Run directly, it writes blind-sheet.txt: labels only, in random order,
without row numbers, members or confidence.
"""
import ast
import os
import random
import re

RUN = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(RUN, "raw")
D13 = os.path.join(os.path.dirname(RUN), "20261224-wave2-D13", "raw", "neuron-lens", "neuron_lens_daughter_reads.py")


def lares(name="vgel-README.md"):
    """row -> dict(label, conf, n, chars); n is None in the second table (rows 96-127, top 12 characters)."""
    out = {}
    for line in open(os.path.join(RAW, name), encoding="utf8"):
        if not re.match(r"^\| *\d+ *\|", line):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.rstrip("\n").strip())[1:-1]]
        row = int(cells[0])
        if len(cells) == 5:
            rec = dict(label=cells[1], conf=cells[2], n=int(cells[3]), chars=cells[4])
        elif len(cells) == 4:
            rec = dict(label=cells[1], conf=cells[2], n=None, chars=cells[3])
        else:
            continue
        assert row not in out, row
        out[row] = rec
    return out


def stdlogits(path=os.path.join(RAW, "stdlogits-daughter_reads-now.py")):
    """the 128 strings of DESCRIPTOR_LABELS; the file is parsed, never run."""
    for node in ast.parse(open(path, encoding="utf8").read()).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if getattr(tgt, "id", "") == "DESCRIPTOR_LABELS":
                return ast.literal_eval(node.value)
    raise SystemExit("no DESCRIPTOR_LABELS in " + path)


def order(salt):
    rows = list(range(96))
    random.Random(20261224 + salt).shuffle(rows)
    return rows


if __name__ == "__main__":
    L, S, S0 = lares(), stdlogits(), stdlogits(D13)
    print(f"rows parsed: Lares Lab {len(L)} (0-95 complete: {all(r in L and L[r]['n'] for r in range(96))}; "
          f"96-127 complete: {all(r in L for r in range(96, 128))}); stdlogits now {len(S)}, D13's copy {len(S0)}")
    with open(os.path.join(RUN, "blind-sheet.txt"), "w", encoding="utf8") as f:
        f.write("# Lares Lab labels, rows 0-95, random order\n")
        for k, r in enumerate(order(1)):
            f.write(f"V{k:02d}\t{L[r]['label']}\n")
        f.write("# stdlogits labels (today's version), rows 0-95, another random order\n")
        for k, r in enumerate(order(2)):
            f.write(f"S{k:02d}\t{S[r]}\n")
    print("wrote blind-sheet.txt")
