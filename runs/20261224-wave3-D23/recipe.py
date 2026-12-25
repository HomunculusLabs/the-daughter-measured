"""Themed scroll couplets as plain code: only stock Daughter.generate() and forward(), no code shared with analyze.py.

    python recipe.py 20 7 燈盞火照酒杯醉 衣袖絲繡穿戴
        20 couplets for each theme. A theme is a string of characters. All poems start from a bare `~` and serve every
        theme; seeds from 7000000 on. 480 poems per couplet, as tested: 9600 for 20, however many themes there are.
    python recipe.py 20 7 燈盞火照酒杯醉 衣袖絲繡穿戴 --openings 燈 一杯酒。 衣上的金絲
        The same, but the poems start from these openings in turn: 80 poems per couplet and theme. Every poem still
        serves every theme. Counted, not read: more to choose from in all six themes of the test (see the brief).
    python recipe.py
        Crosscheck: rebuild tested sets and compare them with output.txt.

D11's recipe with one change: a couplet has to show at least one of the theme's characters.
"""
import argparse
import gzip
import json
import os
import random
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

TEMPERATURE = 0.85
POEMS_BARE, POEMS_OPENINGS = 480, 80                        # per couplet; per couplet and theme
MARKS = "。，？！ \n"
OTHER_WORDS = {"歲月", "年月", "時光", "流年", "流螢", "青絲", "穿過"}   # a theme character inside these does not count


def lines(couplet):
    return set(re.findall(r"[^。，？！]+", couplet))


def couplets(poem, opening=""):
    """clean neighbouring lines of one stanza, 4 to 7 characters, same length, after the line with the opening"""
    text = poem[1 + len(opening):]
    if opening and opening[-1] not in MARKS:                # her end of the opening line goes too, its mark stays
        text = text[re.search(rf"[~{MARKS}]|$", text).start():]
    parts = text.split("~")
    for i, stanza in enumerate(parts):
        ls = re.findall(rf"([^{MARKS}]+)([{MARKS}~])", stanza + ("~" if i < len(parts) - 1 else ""))
        for (a, x), (b, y) in zip(ls, ls[1:]):
            if len(a) == len(b) and 4 <= len(a) <= 7 and len(set(a + b)) == 2 * len(a):
                yield a + (x if x in "。，？！" else "。") + b + (y if y in "。？！" else "。")


def opening_lines(poem, opening):
    """finished lines that overlap the opening; a scroll must not repeat them"""
    return {x.group() for x in re.finditer(rf"[^~{MARKS}]+(?=[~{MARKS}])", poem) if x.start() < 1 + len(opening)}


def shows(couplet, theme):
    return any(c in theme and not {couplet[max(0, i - 1):i + 1], couplet[i:i + 2]} & OTHER_WORDS for i, c in enumerate(couplet))


def read(poems, themes):
    """poems: (opening, text). The couplets of each theme, and the lines that belong to the openings."""
    found, ours = {t: set() for t in themes}, set()
    for opening, poem in poems:
        ours |= opening_lines(poem, opening)
        for c in couplets(poem, opening):
            for t in themes:
                if shows(c, t):
                    found[t].add(c)
    return found, ours


@torch.no_grad()
def confidence(m, couplet):
    ids = m.encode("~" + couplet)
    lp = m.forward(torch.tensor([ids[:-1]]))[0]
    return float(sum(lp[i, c] for i, c in enumerate(ids[1:])) / len(couplet))


def scrolls(m, found, size, used):
    """The themes take turns with the couplet she is surest of. No line is used twice."""
    queue = {t: iter(sorted(v, key=lambda c: (-confidence(m, c), c))) for t, v in found.items()}
    used, out = set(used), {t: [] for t in found}
    for _ in range(size):
        for t in found:
            for c in queue[t]:
                if not used & lines(c):
                    out[t].append(c)
                    used |= lines(c)
                    break
    return out


def write(m, jobs):
    return [(o, m.generate("~" + o, 80, temperature=TEMPERATURE, seed=s)) for o, s in jobs]


def crosscheck(m):
    import openings as O
    lists = {t: v[0] for t, v in O.THEMES.items()}
    order = [(t, o) for t in O.THEMES for form in O.FORMS for o in O.OPENINGS[t][form]]
    text = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
    bad = False

    def picks(title):
        part, out = text.split(f"ALL PICKS — {title}")[1].split("=" * 100)[1], {t: [] for t in lists}
        for t, c in re.findall(r"^  ([a-z ]+?) +\d+  \d  \S+ +\d\.\d{3}  (\S+)", part, re.M):
            out[t].append(c)
        return out

    def saved(name):
        with gzip.open(os.path.join(RUN, name), "rt", encoding="utf8") as f:
            return json.load(f)

    # one theme each from the first sheet. There the six themes shared one list of used lines, so what the other
    # themes hold is passed in as used.
    first = saved("poems.json.gz")
    banned = set().union(*(opening_lines(r[0], order[n // 32][1]) for n, r in enumerate(first["steered"])))
    n_bare = int(re.search(r"^  moon +SF +\d+, BF +\d+ +(\d+)", text, re.M).group(1))
    for title, name, t, jobs in (
            ("SF", "openings + filter", "garden", [(o, 230_000 + 32 * i + j) for i, (x, o) in enumerate(order) if x == "garden" for j in range(32)]),
            ("BF", "bare + filter", "moon", [("", 230_000 + n) for n in range(n_bare)])):
        found, _ = read(write(m, jobs), [lists[t]])
        want = picks(title)
        got = scrolls(m, found, 40, banned | {x for o, v in want.items() if o != t for c in v for x in lines(c)})[lists[t]]
        bad |= got != want[t]
        print(f"sheet 1, {name}, {t}: {len(jobs)} poems written with stock generate(), {len(found[lists[t]])} couplets to choose from; "
              f"{sum(a == b for a, b in zip(got, want[t]))} of {len(want[t])} scrolls equal output.txt, in order", flush=True)

    # the recommended set from the second sheet, all six themes, from the saved poems
    second = saved("poems2.json.gz")
    spots = random.Random(1).sample(range(len(second["bare"])), 128)
    same = sum(m.generate("~", 80, temperature=TEMPERATURE, seed=260_000 + n) == second["bare"][n] for n in spots)
    banned = set().union(*(opening_lines(x, order[n // 80][1]) for n, x in enumerate(second["steered"])))
    found, _ = read([("", x) for x in second["bare"]], list(lists.values()))
    got, want = scrolls(m, found, 20, banned), picks("FW")
    equal = sum(a == b for t in lists for a, b in zip(got[lists[t]], want[t]))
    bad |= same != 128 or any(got[lists[t]] != want[t] for t in lists)
    print(f"sheet 2, bare batch + filter, six themes: {len(second['bare'])} saved poems ({same} of 128 the same when written again with "
          f"stock generate()); {equal} of {sum(map(len, want.values()))} scrolls equal output.txt, in order")
    print("RECIPE:", "FAIL" if bad else "PASS")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Themed scroll couplets. Without arguments: crosscheck.")
    ap.add_argument("size", type=int, nargs="?", help="couplets per theme")
    ap.add_argument("set", type=int, nargs="?", help="number of the set, decides the seeds")
    ap.add_argument("themes", nargs="*", help="one string of characters per theme")
    ap.add_argument("--openings", nargs="+", default=[], help="start the poems from these, in turn")
    a = ap.parse_args()
    if a.size is not None and not a.themes:
        ap.error("name at least one theme")
    model = load(threads=1)
    if a.size is None:
        sys.exit(crosscheck(model))
    lost = [c for c in "".join(a.themes + a.openings) if c not in model.id]
    if lost:
        sys.exit("not in her alphabet: " + "".join(dict.fromkeys(lost)))
    starts, n = a.openings or [""], a.size * (POEMS_OPENINGS * len(a.themes) if a.openings else POEMS_BARE)
    found, ours = read(write(model, [(starts[i % len(starts)], a.set * 1_000_000 + i) for i in range(n)]), a.themes)
    for theme, book in scrolls(model, found, a.size, ours).items():
        print(f"# {theme}: {len(book)} of {a.size}, picked from {len(found[theme])}")
        for c in book:
            print(c)
