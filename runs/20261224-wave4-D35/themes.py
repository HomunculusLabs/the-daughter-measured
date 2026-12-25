"""D35 — the eleven themes, fixed before any pointer-off poem of this run existed.

Six are D23's, unchanged. Five are new and cover the scroll words she can read that D23 had no theme for
(山 門 窗 琴 鈴 珠 玉 金 紙 信; 貓, cat, is left out because it never stood in her training text, D17).
New lists follow D23's rule: a tag row of D15's table, minus members that mostly mean something else or already
sit on another list.

    python themes.py        check every list against her 384 characters (no model involved)
"""

D23_THEMES = {
    # name: (list, D15 rows, letter on the reading sheet)
    "moon": ("月夜星宵夕影光雲", "20 night + 38 sky", "m"),
    "water": ("水江潮舟流橋", "35 rivers and boats", "w"),
    "garden": ("花枝葉朵梨桃荷蝶草樹木香", "32 flowers + 33 trees and plants", "g"),
    "winter": ("雪霜冬寒冷", "34 cold", "c"),
    "lamp and wine": ("燈盞火照酒杯醉", "39 light + 44 joy and wine", "l"),
    "clothes": ("衣袖絲繡穿戴", "30 clothes", "s"),
}
NEW_THEMES = {
    # dropped from the rows: 戲響樂詩音聲聞喚 (play, noise, joy, poem, voices, hearing, calling)
    "music": ("歌唱琴弦曲鈴", "26 music and song + 46 objects", "u"),
    # the rest of row 46 sits on other lists; 銀 and 寶 are not in her alphabet
    "jade and gold": ("玉金珠", "46 objects + 40 colours", "j"),
    # dropped: 字名 (nearly always 名字, name), 句話言 (things said), 記念漢
    "letters": ("信紙頁詩寫", "28 writing and words + 46 objects", "t"),
    # dropped: 裡裏 (in), 歸還 (come back), 樹路貓紙橋話燈衣信 (other lists)
    "home": ("家門窗住", "43 home + 89 house and street", "h"),
    # dropped: everything in rows 41, 53 and 54 that is not about being on the way
    "road": ("山路遠行走", "41 land + 43 + 53, 54 movement", "r"),
}
THEMES = D23_THEMES | NEW_THEMES
LISTS = {t: v[0] for t, v in THEMES.items()}
LETTER = {v[2]: t for t, v in THEMES.items()}
OWNER = {c: t for t, cs in LISTS.items() for c in cs}

# words in which a listed character does not carry its theme. First row: D23's. Second row: new, for the new lists
# (forever, believe, remember, teardrop); they contain no character of D23's lists.
NOT_THEME = ["歲月", "年月", "時光", "流年", "流螢", "青絲", "穿過",
             "永遠", "相信", "記住", "淚珠"]

# D23's 40 words a game scroll might be about, with the 20 it found she can read
SCROLL_WORDS = "海島城塔林劍刀弓盾帽鞋藥茶石書龍傘鏡船鐘山江橋雪花樹門窗燈酒杯衣琴鈴珠玉金紙信貓"


def check(vocab):
    """all characters are hers, no character is on two lists; returns the scroll words without a theme"""
    chars = "".join(LISTS.values())
    assert all(c in vocab for c in chars), "not in her alphabet: " + "".join(c for c in chars if c not in vocab)
    assert len(set(chars)) == len(chars) == len(OWNER), "a character is on two lists"
    assert len(LETTER) == len(THEMES), "a sheet letter is used twice"
    old = "".join(v[0] for v in D23_THEMES.values())
    assert not any(c in old for w in NOT_THEME[7:] for c in w), "a new exception touches a D23 list"
    readable = [c for c in SCROLL_WORDS if c in vocab]
    assert len(SCROLL_WORDS) == 40 and len(readable) == 20
    return readable, [c for c in readable if c not in OWNER]


if __name__ == "__main__":
    import json
    import os
    home = os.path.expanduser("~")
    vocab = json.load(open(f"{home}/Projects/daughter-eim1/weights/daughter-eim1/config.json", encoding="utf8"))["vocab"]
    readable, bare = check(set(vocab))
    print(f"{len(vocab)} characters in her alphabet; {len(OWNER)} listed characters in {len(THEMES)} themes, all hers, none twice")
    print(f"scroll words she can read: {''.join(readable)} ({len(readable)} of {len(SCROLL_WORDS)}); without a theme: {''.join(bare) or 'none'}")
    sheet = f"{home}/.hermes/profiles/maple/cron/daughter-lane/runs/20261224-wave2-D15/sheet.tsv"
    count = {}
    for line in open(sheet, encoding="utf8"):
        if not line.startswith("#"):
            c, n, *_ = line.rstrip("\n").split("\t")
            count[c] = int(n) - 1                      # D17: the sheet is one high for every character
    total = sum(count.values())
    print(f"share of her {total} training characters:")
    for t, cs in LISTS.items():
        print(f"  {t:14s} {cs:14s} {100 * sum(count[c] for c in cs) / total:.2f}%   " + " ".join(f"{c}{count[c]}" for c in cs))
