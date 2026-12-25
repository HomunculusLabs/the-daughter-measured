#!/usr/bin/env python3
"""L0 check: is every number in every brief really in the stored output of its run?

    python3 tools/verify_l0.py            # manifest, all briefs, README
    python3 tools/verify_l0.py D06 D17    # only these briefs
    python3 tools/verify_l0.py -v         # also list the numbers found outside the brief's own output.txt

Needs Python 3.8+ and this clone. No weights, no packages, no network.

A number counts as found if the same digits stand as a whole number in runs/<run>/output.txt; signs and
thousands commas are ignored. If it is not there, the script looks in this order and says where it was:
  1. in the output.txt of a run that the same paragraph names (a correction note in D01 quotes D25),
  2. in another stored file of the same run (PREREG.md, a results table).
README.md has no run of its own, so there only paragraphs that cite a brief are checked, by rule 1.

What this shows: the numbers were printed by the run and not typed in afterwards. What it does not show:
that the sentence around a number is right, or that a new run would print it again. For the first, see
verify.py / verify.txt in the run folders; for the second, run analyze.py (README, L1).
"""
import glob
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMBER = re.compile(r"(?:(?<![\d.])|(?<=\.\.))(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|(?<![\d.])\.\d+")
# Names, not measurements: links, run folders, dates, briefs, neurons, heads, file names, footnotes.
LABEL = re.compile(
    r"https?://\S+|\]\([^)]*\)|\b20\d{6}-[\w-]+|\b20\d\d-\d\d-\d\d\b|\bD\d\d\b|\bL\d ?H\d\b|\bL\d ?[Nn]\d+\b"
    r"|\b[Nn]\d+\b|\bEIM-?1\b|\bposition\.\d\b|\b[\w-]+\.(?:py|txt|tsv|json|jsonl|npz|gz|md)\b|\[\d+\]")


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def numbers(text):
    return [m.group(0).replace(",", "") for m in NUMBER.finditer(text)]


def paragraphs(text):
    """Split on blank lines, bullets, numbered points and table rows. Yields the text and the briefs it names;
    a table row also counts as naming the briefs in the first row of its table."""
    block, blocks, head = [], [], ""
    for line in text.split("\n") + [""]:
        if block and (not line.strip() or re.match(r"\s*(?:[-*] |\d+\. |\||#)", line)):
            blocks.append("\n".join(block))
            block = []
        if line.strip():
            block.append(line)
        else:
            blocks.append("")
    for b in blocks:
        row = b.startswith("|")
        head = (head or b) if row else ""
        if b:
            yield b, list(dict.fromkeys(re.findall(r"\bD\d\d\b", b + head)))


def load_briefs():
    out = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(ROOT), "briefs", "D[0-9][0-9] - *.md"))):
        text = read(path)
        head, body = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S).groups()
        out[os.path.basename(path)[:3]] = (re.search(r"^run: runs/(\S+)$", head, re.M).group(1), body)
    return out


def check_manifest():
    bad, n = [], 0
    for line in read("MANIFEST.sha256").splitlines():
        want, name = line.split("  ", 1)
        n += 1
        try:
            with open(os.path.join(ROOT, name), "rb") as f:
                ok = hashlib.sha256(f.read()).hexdigest() == want
        except OSError:
            ok = False
        if not ok:
            bad.append(name)
    print(f"MANIFEST.sha256: {n - len(bad)} of {n} files match")
    for name in bad:
        print("   changed or missing:", name)
    return not bad


def main(argv):
    verbose = "-v" in argv
    wanted = [a.upper() for a in argv if a != "-v"]
    briefs = load_briefs()
    unknown = [w for w in wanted if w not in briefs]
    if unknown:
        sys.exit("no such brief here: " + " ".join(unknown))
    printed = {k: set(numbers(read("runs", run, "output.txt"))) for k, (run, _) in briefs.items()}
    good = check_manifest() if not wanted else True
    total = direct = 0
    lost = []

    def elsewhere(n, named, own):
        having = [k for k in named if k != own and n in printed.get(k, ())]
        if having:
            return "output.txt of " + ", ".join(having)
        if own:
            folder = os.path.join(ROOT, "runs", briefs[own][0])
            for name in sorted(os.listdir(folder)):
                if name.endswith((".md", ".tsv", ".txt")) and name != "output.txt" and n in numbers(read(folder, name)):
                    return f"{briefs[own][0]}/{name}"
        return None

    jobs = [(k, briefs[k][1], k) for k in (wanted or briefs)] + ([] if wanted else [("README", read("README.md"), None)])
    for name, body, own in jobs:
        body = re.sub(r"\n## Sources\n.*?(?=\n## |\Z)", "\n", body, flags=re.S)       # link lists
        body = re.sub(r"```.*?```", "", body, flags=re.S)                             # commands
        seen = here = 0
        aside, gone = [], []
        for block, named in paragraphs(body):
            if own is None and not named:
                continue
            for n in numbers(LABEL.sub(" ", block)):
                seen += 1
                if own and n in printed[own]:
                    here += 1
                    continue
                place = elsewhere(n, named, own)
                (aside if place else gone).append((n, place, " ".join(block.split())[:70]))
        total += seen
        direct += here
        lost += [(name,) + g for g in gone]
        where = f"{here:4d} in its output.txt" if own else "each looked up in the run its paragraph cites"
        print(f"{name:6s} {seen:4d} numbers: {where}, {len(aside):3d} elsewhere, {len(gone)} missing"
              if own else f"{name:6s} {seen:4d} numbers: {where}, {len(gone)} missing")
        if own and (verbose or wanted):
            for n, place, text in aside:
                print(f"          {n} -> {place}   ({text}...)")
    for name, n, _, text in lost:
        print(f"   MISSING {name}: {n}   ({text}...)")
    print(f"{'PASS' if good and not lost else 'FAIL'}: {total} numbers checked, {len(lost)} missing")
    return 0 if good and not lost else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
