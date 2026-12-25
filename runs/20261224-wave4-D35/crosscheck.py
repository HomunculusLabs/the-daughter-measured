"""Second look at D35's headline numbers: recipe.py's parser, regular expressions and plain counting, no code from analyze.py.
Reads the batches, the sheets, my ratings and guesses, and what D11 and D23 printed; compares with output.txt.
(recipe.py without arguments is the other half: it writes poems again on its own route and rebuilds R2 and R3.)

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py
"""
import gzip
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
sys.path.insert(0, RUN)
import recipe as R  # noqa: E402
import themes as T  # noqa: E402

bad = 0


def read(*path):
    return open(os.path.join(*path), encoding="utf8").read()


def poems(key, *path):
    with gzip.open(os.path.join(*path), "rt", encoding="utf8") as f:
        return json.load(f)[key]


def check(label, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f" (output.txt: {want})"))


out = read(RUN, "output.txt")
letter = {t: v[2] for t, v in T.THEMES.items()}


def printed(arm):
    """(theme, slot, rating, couplet) of an arm, from the lists at the end of output.txt"""
    part = out.split(f"ALL PICKS — {arm}, ")[1].split("=" * 100)[1]
    return re.findall(r"^  ([a-z ]+?) +(\d+)  (\d)  \S+ +\d\.\d{3}  (\S+)", part, re.M)


def marks(sheet, ratings):
    number = dict(re.findall(r"^(\d+) (\S+)$", read(RUN, sheet), re.M))
    got = {number[n]: (int(r), x) for n, r, x in re.findall(r"^(\d+) ([012]) \S\S (\S+)$", read(RUN, ratings), re.M)}
    check(f"{sheet}: every couplet has one rating", len(got), len(number))
    return got


def textbook(label, a, na, b, nb, line):
    """point difference as printed, and the bootstrap interval close to the normal one"""
    d, lo, hi = map(float, re.search(r"(\S+) \[(\S+), (\S+)\]", line).groups())
    p, q = a / na, b / nb
    half = 1.96 * math.sqrt(p * (1 - p) / na + q * (1 - q) / nb)
    check(label, f"{p - q:+.3f}", f"{d:+.3f}")
    check(f"  its interval within 0.02 of the textbook one [{p - q - half:+.3f}, {p - q + half:+.3f}]",
          abs(lo - (p - q - half)) < 0.02 and abs(hi - (p - q + half)) < 0.02, True)


# ---------- yield ----------
batch = {"off": poems("off", RUN, "poems-off.json.gz"), "on": poems("bare", RUNS, "20261224-wave3-D23", "poems2.json.gz"),
         "off2": poems("texts", RUN, "poems2-off-0.json.gz"), "on2": poems("texts", RUN, "poems2-on-0.json.gz")}
found = {k: [list(R.couplets(x)) for x in v] for k, v in batch.items()}
per = {k: {t: 100 * sum(R.shows(c, cs) for x in v for c in x) / len(v) for t, cs in T.LISTS.items()} for k, v in found.items()}
p1 = out.split("P1 — YIELD")[1].split("=" * 100)[1]
for t, cs in T.LISTS.items():
    row = re.search(rf"^  {t} +([\d.]+) +([\d.]+) +[\d.]+ +(\d+) +(\d+)$", p1, re.M).groups()
    pool = [len({c for x in found[k] for c in x if R.shows(c, cs)}) for k in ("off", "on")]
    check(f"yield, {t}", (f"{per['off'][t]:.2f}", f"{per['on'][t]:.2f}", str(pool[0]), str(pool[1])), row)
for label, ts, x, y, start in (("D23's six themes", T.D23_THEMES, "off", "on", "average, D23's six themes"),
                               ("five new themes", T.NEW_THEMES, "off", "on", "average, five new themes"),
                               ("all eleven", T.THEMES, "off", "on", "average, all eleven"),
                               ("D23's six themes, fresh seeds", T.D23_THEMES, "off2", "on2", "yield again on these seeds")):
    a, b = (sum(per[k][t] for t in ts) / len(ts) for k in (x, y))
    row = re.search(rf"^  {start}.*?off ([\d.]+) \[.*?\], on ([\d.]+) \[.*?\], ratio ([\d.]+) ", out, re.M).groups()
    check(f"yield, {label}: off, on, ratio", (f"{a:.2f}", f"{b:.2f}", f"{a / b:.2f}"), row)

# ---------- the two reads ----------
size = {"OFF6": 120, "ON6": 120, "HALF6": 120, "OFF5": 100, "ON5": 100, "BOOK": 60, "R1": 220, "R2": 220, "R3": 220}
rated = {1: marks("sheet.txt", "ratings.txt"), 2: marks("sheet2.txt", "ratings2.txt")}
tables = {1: out.split("P2, P3 — THE BLIND READ")[1].split("=" * 100)[1], 2: out.split("E1 — SECOND BLIND READ")[1].split("=" * 100)[1]}
good, well = {}, {}
for arm, slots in size.items():
    k = 2 if arm[0] == "R" else 1
    picks, mark = printed(arm), rated[k]
    well[arm] = sum(mark[c][0] == 2 for *_, c in picks), len(picks)
    good[arm] = sum(mark[c][0] == 2 and letter.get(t, "?") in mark[c][1] for t, _, _, c in picks), slots
    row = re.search(rf"^  {arm}, .*?(\d+) of {slots} +(\d+) of (\d+), .*$", tables[k], re.M)
    check(f"{arm}: filled, reads well", (str(len(picks)), str(well[arm][0])), row.groups()[:2])
    if arm != "BOOK":
        check(f"{arm}: good themed scrolls", f"{good[arm][0]} of {slots}", re.findall(rf"(\d+ of {slots}), [\d.]+ \[", row[0])[-1])
    if arm in ("OFF5", "ON5"):
        continue
    cs = [c for a in {"OFF6": ("OFF6", "OFF5"), "ON6": ("ON6", "ON5")}.get(arm, (arm,)) for *_, c in printed(a)]
    check(f"{arm}{' with ' + arm[:-1] + '5' if arm in ('OFF6', 'ON6') else ''}: no line twice", len({l for c in cs for l in R.lines(c)}), 2 * len(cs))
for label, a, b, start in (("P2", good["OFF6"], good["ON6"], "P2 good themed scrolls, OFF6 minus ON6"), ("P3", well["OFF6"], well["BOOK"], "P3 reads well, OFF6 minus BOOK"),
                           ("second read, R2 minus R1", good["R2"], good["R1"], "  good themed scrolls, R2 minus R1"),
                           ("second read, R3 minus R2", good["R3"], good["R2"], "  good themed scrolls, R3 minus R2"),
                           ("both reads, off minus on", (good["OFF6"][0] + good["OFF5"][0] + good["R2"][0], 440),
                            (good["ON6"][0] + good["ON5"][0] + good["R1"][0], 440), "  both sheets, 9600 poems each time")):
    textbook(label, *a, *b, next(x for x in out.splitlines() if x.startswith(start)).split(";")[0])
for arm, run, title, rule, n in (("ON6", "20261224-wave3-D23", "ALL PICKS — FW", "=" * 100, 120),
                                 ("BOOK", "20261224-wave2-D11", "THE FRESH BOOK", "=" * 92, 60)):
    theirs = re.findall(r"^.*?\d\.\d{3}  (\S+)$", read(RUNS, run, "output.txt").split(title)[1].split(rule)[1], re.M)
    check(f"{arm} is the set printed in {run}, in order", sum(p[3] == c for p, c in zip(printed(arm), theirs)), n)

# ---------- the guesses, and the file for option B ----------
number = dict(re.findall(r"^(\d+) (\S+)$", read(RUN, "guess-sheet.txt"), re.M))
guess = dict(re.findall(r"^(\d+) (off|on)$", read(RUN, "guess.txt"), re.M))
where = {k: {c for x in found[k] for c in x} for k in ("off", "on")}
assert all((c in where["off"]) != (c in where["on"]) for c in number.values())
check("source guessed right", f"{sum((g == 'off') == (number[n] in where['off']) for n, g in guess.items())} of {len(number)}",
      re.search(r"right: (\d+ of \d+)", out)[1])
listed, theme = [], None
for line in read(RUN, "good-scrolls.txt").splitlines()[1:]:
    if line.startswith("# "):
        theme = re.match(r"# (.+) \(\d+\)", line)[1]
    elif line:
        listed.append((theme, line))
check("good-scrolls.txt: every scroll was rated 2 and on theme wherever I read it, and no line is there twice",
      (all(m[c][0] == 2 for _, c in listed for m in rated.values() if c in m)
       and all(any(c in m and letter[t] in m[c][1] for m in rated.values()) for t, c in listed), len({l for _, c in listed for l in R.lines(c)})),
      (True, 2 * int(re.search(r"^good-scrolls.txt: (\d+) ", out, re.M)[1])))

print("CROSSCHECK:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
