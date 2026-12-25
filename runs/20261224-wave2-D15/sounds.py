"""Pinyin helpers for D15. Reads pinyin.tsv, never touches the weights.

Run directly, it checks pinyin.tsv against config.json (vocabulary only).
"""
import json
import os
import re

RUN = os.path.dirname(os.path.abspath(__file__))
SPECIAL = "~＊。，？！\n "

INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
            "j", "q", "x", "r", "z", "c", "s"]

# the 18 rhymes of 中華新韻 (1941): the medial (i, u, ü) is dropped
RHYME18 = {
    "麻 a": ["a", "ia", "ua"],
    "波 o": ["o", "uo"],
    "歌 e": ["e"],
    "皆 ie": ["ie", "üe"],
    "支 -i": ["ï"],
    "兒 er": ["er"],
    "齊 i": ["i"],
    "微 ei": ["ei", "uei"],
    "開 ai": ["ai", "uai"],
    "模 u": ["u"],
    "魚 ü": ["ü"],
    "侯 ou": ["ou", "iou"],
    "豪 ao": ["ao", "iao"],
    "寒 an": ["an", "ian", "uan", "üan"],
    "痕 en": ["en", "in", "uen", "ün"],
    "唐 ang": ["ang", "iang", "uang"],
    "庚 eng": ["eng", "ing", "ueng"],
    "東 ong": ["ong", "iong"],
}
OF18 = {f: r for r, fs in RHYME18.items() for f in fs}

# the looser 十三轍 used for songs: some of the 18 merge
MERGE13 = {"波 o": "o/e", "歌 e": "o/e", "支 -i": "i/ü/-i/er", "兒 er": "i/ü/-i/er",
           "齊 i": "i/ü/-i/er", "魚 ü": "i/ü/-i/er", "庚 eng": "eng/ong", "東 ong": "eng/ong"}


def split(py):
    """'xiang4' -> (initial, strict final, tone). Finals are the spoken ones: jiu = iou, yu = ü."""
    m = re.fullmatch(r"([a-zü]+)([1-5])", py.replace("v", "ü"))
    assert m, py
    syl, tone = m.group(1), int(m.group(2))
    if syl[0] == "y":
        ini, rest = "-", syl[1:]
        fin = {"i": "i", "in": "in", "ing": "ing", "u": "ü", "ue": "üe", "uan": "üan",
               "un": "ün", "ong": "iong", "ou": "iou"}.get(rest, "i" + rest)
    elif syl[0] == "w":
        ini, rest = "-", syl[1:]
        fin = {"u": "u", "ei": "uei", "en": "uen", "eng": "ueng"}.get(rest, "u" + rest)
    else:
        ini = next((i for i in INITIALS if syl.startswith(i)), "-")
        fin = syl if ini == "-" else syl[len(ini):]
        if ini in ("j", "q", "x") and fin.startswith("u"):
            fin = "ü" + fin[1:]
            fin = {"ün": "ün", "üe": "üe", "üan": "üan", "ü": "ü"}[fin]
        if ini in ("zh", "ch", "sh", "r", "z", "c", "s") and fin == "i":
            fin = "ï"
        fin = {"iu": "iou", "ui": "uei", "un": "uen"}.get(fin, fin)
        if fin == "o" and ini in ("b", "p", "m", "f"):
            fin = "uo"
    assert fin in OF18, (py, fin)
    return ini, fin, tone


def load_table():
    """char -> dict(py, alt, ini, fin, tone, syl, r18, r13)"""
    out = {}
    with open(os.path.join(RUN, "pinyin.tsv"), encoding="utf8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            ch, py, alt = line.rstrip("\n").split("\t")
            assert ch not in out, ch
            ini, fin, tone = split(py)
            r18 = OF18[fin]
            out[ch] = dict(py=py, alt=alt.split(), ini=ini, fin=fin, tone=tone, syl=py[:-1],
                           r18=r18, r13=MERGE13.get(r18, r18))
            for a in out[ch]["alt"]:
                split(a)
    return out


if __name__ == "__main__":
    from collections import Counter
    vocab = json.load(open(os.path.expanduser(
        "~/Projects/daughter-eim1/weights/daughter-eim1/config.json"), encoding="utf8"))["vocab"]
    T = load_table()
    chars = [c for c in vocab if c not in SPECIAL]
    print("vocabulary", len(vocab), "| Chinese characters", len(chars), "| table", len(T))
    print("missing:", [c for c in chars if c not in T], "extra:", [c for c in T if c not in chars])
    print("same order as the vocabulary:", list(T) == chars)
    for key in ("r18", "r13", "fin", "ini", "tone", "syl", "py"):
        cnt = Counter(T[c][key] for c in chars)
        n = len(chars)
        same = sum(k * (k - 1) for k in cnt.values()) / (n * (n - 1))
        print(f"{key:4s} {len(cnt):3d} groups, share of pairs in the same group {same:.4f}  "
              + (" ".join(f"{k}:{v}" for k, v in cnt.most_common()) if len(cnt) < 45 else ""))
