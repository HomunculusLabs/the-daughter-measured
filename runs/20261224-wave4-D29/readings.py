"""Two pronunciation sources that are already on this machine. Nothing is installed or downloaded.

  ICU     /usr/bin/uconv -x Han-Latin (package icu): one usual Mandarin reading per character.
  fcitx5  /usr/share/fcitx5/pinyinhelper/py_table.mb (package fcitx5-chinese-addons, an input method):
          every reading it lists for a character, tone included.

Run directly, it checks both on characters that are NOT in her vocabulary. It never opens the weights.
"""
import json
import os
import subprocess
import unicodedata
from collections import Counter, defaultdict

TABLE = "/usr/share/fcitx5/pinyinhelper/py_table.mb"
MARK = {"\u0304": 1, "\u0301": 2, "\u030c": 3, "\u0300": 4}
CONFIG = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/config.json")


def icu(chars):
    """char -> pinyin with tone marks, one character per line so that no word context is used."""
    r = subprocess.run(["/usr/bin/uconv", "-f", "UTF-8", "-t", "UTF-8", "-x", "Han-Latin"],
                       input="\n".join(chars).encode(), stdout=subprocess.PIPE, check=True)
    out = unicodedata.normalize("NFC", r.stdout.decode()).split("\n")
    assert len(out) == len(chars), (len(out), len(chars))
    return dict(zip(chars, (o.strip() for o in out)))


def strip_tone(py):
    """'měi' -> ('mei', 3); no tone mark -> 5 (toneless)."""
    tone, base = 5, ""
    for ch in unicodedata.normalize("NFD", py):
        if ch in MARK:
            tone = MARK[ch]
        else:
            base += ch
    return unicodedata.normalize("NFC", base), tone


def fcitx_raw():
    """char -> list of (consonant code, vowel code, tone code), read straight from the file:
    [1 byte: length n][n bytes UTF-8][1 byte: number of readings][3 bytes per reading]."""
    data, p, out = open(TABLE, "rb").read(), 0, {}
    while p < len(data):
        n = data[p]
        if n == 0 or n > 6:
            break
        ch = data[p + 1:p + 1 + n].decode("utf8")
        k = data[p + 1 + n]
        q = p + 2 + n
        out[ch] = [tuple(data[q + 3 * i:q + 3 * i + 3]) for i in range(k)]
        p = q + 3 * k
    return out, p, len(data)


INI = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
       "y", "w"]


def cut(syl):
    ini = next((i for i in INI if syl.startswith(i)), "")
    return ini, syl[len(ini):]


def fcitx():
    """char -> list of (syllable, tone). The file stores code numbers; what each number stands for is
    learned from the characters with exactly one reading, by majority against ICU, and checked."""
    raw, end, size = fcitx_raw()
    single = [c for c, r in raw.items() if len(r) == 1 and len(c) == 1]
    ref = icu(single)
    cons, vow, ton = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for c in single:
        syl, tone = strip_tone(ref[c])
        if not syl.isalpha() or not syl.islower() or ref[c] == c:
            continue
        a, b = cut(syl)
        (x, y, z), = raw[c]
        cons[x][a] += 1
        vow[y][b] += 1
        ton[z][tone] += 1
    cm, vm, tm = ({k: v.most_common(1)[0][0] for k, v in d.items()} for d in (cons, vow, ton))
    share = [sum(v.most_common(1)[0][1] for v in d.values()) / sum(sum(v.values()) for v in d.values())
             for d in (cons, vow, ton)]
    out = {c: [(cm.get(x, "?") + vm.get(y, "?"), tm.get(z, 0)) for x, y, z in r] for c, r in raw.items()}
    info = dict(parsed=end, size=size, chars=len(raw), single=len(single), share=share, tones=tm,
                n_cons=len(cm), n_vow=len(vm))
    return out, info


if __name__ == "__main__":
    vocab = set(json.load(open(CONFIG, encoding="utf8"))["vocab"])
    test = [c for c in "國際魚媽麻馬罵貴賓飯館電車銀龜龍" if c not in vocab]
    a, (b, info) = icu(test), fcitx()
    print(info)
    for c in test:
        print(c, a[c], strip_tone(a[c]), b.get(c))
