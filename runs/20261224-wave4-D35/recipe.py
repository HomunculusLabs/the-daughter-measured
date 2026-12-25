"""Themed scroll couplets, recipe v2: one batch from a bare `~`, written with the pointer off, serves every theme.

    python recipe.py 20 7 燈盞火照酒杯醉 衣袖絲繡穿戴
        20 couplets for each theme; a theme is a string of characters. 9600 poems however many themes there are, seeds from
        7000000 on. Prints how many couplets each theme had to choose from.
    python recipe.py 20 7 燈盞火照酒杯醉 衣袖絲繡穿戴 --poems 38400
        The same from a batch four times as big.
    python recipe.py
        Crosscheck: rebuild the sets R2 and R3 of the second blind read and compare them with output.txt.

The rest is D23's recipe: neighbouring lines of one stanza, 4 to 7 characters, same length, no character twice, at least one
character of the theme, the couplet she is surest of first, themes in turn, no line twice.

Parser, confidence and picker here share no code with analyze.py. Neither does poems(), which asks the stock
Daughter.forward() for the whole batch at every step and takes the copied part out again (D06's second route); it is slow, so
only the crosscheck uses it. New batches come from analyze.py's cached generator, which writes the same poems faster.
"""
import argparse
import gzip
import json
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
TEMPERATURE, CHARS = 0.85, 80
MARKS = "。，？！ \n"
# a theme character inside these words means something else and does not count
OTHER_WORDS = {"歲月", "年月", "時光", "流年", "流螢", "青絲", "穿過", "永遠", "相信", "記住", "淚珠"}


def poems(m, seeds):
    """one poem per seed, pointer off; the same text as stock generate() on a model without the pointer"""
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((len(seeds), 1), m.id["~"])
    for _ in range(CHARS):
        parts = {}
        p = m.forward(ids, parts)[:, -1].exp()
        p = (p - torch.zeros_like(p).scatter_add_(1, ids, parts["copy"][:, -1])).clamp_min(0)
        p[:, 1] = 0                                          # never the unknown character
        q = (p.log() / TEMPERATURE).softmax(-1)
        ids = torch.cat([ids, torch.stack([torch.multinomial(x, 1, generator=g) for x, g in zip(q, gens)])], 1)
    return [m.decode(x) for x in ids.tolist()]


def couplets(poem):
    stanzas = poem.split("~")
    for i, stanza in enumerate(stanzas):
        ls = re.findall(rf"([^{MARKS}]+)([{MARKS}~])", stanza + ("~" if i < len(stanzas) - 1 else ""))
        for (a, x), (b, y) in zip(ls, ls[1:]):
            if len(a) == len(b) and 4 <= len(a) <= 7 and len(set(a + b)) == 2 * len(a):
                yield a + (x if x in "。，？！" else "。") + b + (y if y in "。？！" else "。")


def shows(couplet, theme):
    return any(c in theme and not {couplet[max(0, i - 1):i + 1], couplet[i:i + 2]} & OTHER_WORDS for i, c in enumerate(couplet))


def lines(couplet):
    return set(re.findall(r"[^。，？！]+", couplet))


def confidence(m, couplet):
    """average (geometric mean) probability per character as a poem opening, whole model"""
    ids = m.encode("~" + couplet)
    lp = m.forward(torch.tensor([ids[:-1]]))[0]
    return float(sum(lp[i, c] for i, c in enumerate(ids[1:])) / len(couplet))


def scrolls(m, texts, themes, size, sure=None):
    """theme -> its couplets, best first; and theme -> how many it had to choose from. sure: confidences known already"""
    found, sure = {t: set() for t in themes}, {} if sure is None else sure
    for text in texts:
        for c in couplets(text):
            for t in themes:
                if shows(c, t):
                    found[t].add(c)
    for c in set().union(*found.values()) - set(sure):
        sure[c] = confidence(m, c)
    queue = {t: iter(sorted(v, key=lambda c: (-sure[c], c))) for t, v in found.items()}
    used, out = set(), {t: [] for t in themes}
    for _ in range(size):
        for t in themes:
            for c in queue[t]:
                if not used & lines(c):
                    out[t].append(c)
                    used |= lines(c)
                    break
    return out, {t: len(v) for t, v in found.items()}


def crosscheck(m, every):
    import themes as T
    saved = []
    for k in range(4):
        with gzip.open(os.path.join(RUN, f"poems2-off-{k}.json.gz"), "rt", encoding="utf8") as f:
            saved += json.load(f)["texts"]
    spots = list(range(0, len(saved), every))
    again = [x for i in range(0, len(spots), 64) for x in poems(m, [300_000 + n for n in spots[i:i + 64]])]
    same = sum(a == saved[i] for a, i in zip(again, spots))
    print(f"{same} of {len(spots)} poems the same on this file's own route (every {every}th of {len(saved)})", flush=True)
    text, bad, sure = open(os.path.join(RUN, "output.txt"), encoding="utf8").read(), same != len(spots), {}
    for arm, n in (("R2", 9600), ("R3", 38_400)):
        got, pool = scrolls(m, saved[:n], list(T.LISTS.values()), 20, sure)
        part = text.split(f"ALL PICKS — {arm}, ")[1].split("=" * 100)[1]
        want = re.findall(r"^  ([a-z ]+?) +(\d+)  \d  \S+ +\d\.\d{3}  (\S+)", part, re.M)
        equal = sum(got[T.LISTS[t]][int(i) - 1:int(i)] == [c] for t, i, c in want)
        size = sum(map(len, got.values()))
        bad |= equal != len(want) or size != len(want)
        print(f"{arm}: {equal} of {len(want)} scrolls equal output.txt, slot by slot; to choose from: "
              + ", ".join(f"{t} {pool[cs]}" for t, cs in T.LISTS.items()), flush=True)
    print("RECIPE:", "FAIL" if bad else "PASS")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Themed scroll couplets, pointer off. Without arguments: crosscheck.")
    ap.add_argument("size", type=int, nargs="?", help="couplets per theme")
    ap.add_argument("set", type=int, nargs="?", help="number of the set, decides the seeds")
    ap.add_argument("themes", nargs="*", help="one string of characters per theme")
    ap.add_argument("--poems", type=int, default=9600, help="size of the batch (default 9600)")
    ap.add_argument("--every", type=int, default=60, help="crosscheck: write every n-th poem again (default 60)")
    a = ap.parse_args()
    if a.size is not None and not a.themes:
        ap.error("name at least one theme")
    model = load(threads=1)
    if a.size is None:
        sys.exit(crosscheck(model, a.every))
    lost = [c for c in "".join(a.themes) if c not in model.id]
    if lost:
        sys.exit("not in her alphabet: " + "".join(dict.fromkeys(lost)))
    from analyze import write_poems
    batch = [text for text, _ in write_poems(model, range(a.set * 1_000_000, a.set * 1_000_000 + a.poems), pointer=False)]
    book, pool = scrolls(model, batch, a.themes, a.size)
    for theme, cs in book.items():
        print(f"# {theme}: {len(cs)} of {a.size}, picked from {pool[theme]}")
        for c in cs:
            print(c)
