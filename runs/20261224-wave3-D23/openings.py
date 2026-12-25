"""D23 — the six themes and the 120 openings, fixed before anything was generated.

Theme lists come from the lane's own dictionaries, not from reading steered text:
  rows    = the tag rows in D15 (brief D15, "The 96 tags"; D14's atlas has the same groups)
  dropped = members of those rows that mostly mean something else in her poems, or that sit on two lists
Each theme has 20 openings, 5 of each form:
  word    a bare word, left open           ~月
  phrase  an unfinished phrase, left open  ~今夜的月
  title   a word closed with a full stop   ~明月。      (an item or place name, as on a scroll)
  line    a whole line, closed             ~雲開見月明。
"""

THEMES = {
    # name: (list, source rows, dropped, letter used on the reading sheet)
    "moon": ("月夜星宵夕影光雲", "20 night + 38 sky", "晚天青空漢", "m"),
    "water": ("水江潮舟流橋", "35 rivers and boats", "夜", "w"),
    "garden": ("花枝葉朵梨桃荷蝶草樹木香", "32 flowers + 33 trees and plants", "落依春紅", "g"),
    "winter": ("雪霜冬寒冷", "34 cold", "白秋", "c"),
    "lamp and wine": ("燈盞火照酒杯醉", "39 light + 44 joy and wine", "亮螢珠光星白明日月笑幸歡樂債暖喜", "l"),
    "clothes": ("衣袖絲繡穿戴", "30 clothes", "青", "s"),
}
PLACES, ITEMS = ["moon", "water", "garden", "winter"], ["lamp and wine", "clothes"]

# words in which a listed character does not carry its theme: the character is not counted there
NOT_THEME = ["歲月", "年月", "時光", "流年", "流螢", "青絲", "穿過"]

FORMS = ["word", "phrase", "title", "line"]
OPENINGS = {
    "moon": {
        "word": ["月", "星光", "月影", "夜", "雲"],
        "phrase": ["今夜的月", "窗前的月光", "天上的星", "雲裏的月", "夜深的時候"],
        "title": ["明月。", "星夜。", "月光。", "白雲。", "今宵。"],
        "line": ["雲開見月明。", "夜深星更多。", "月影上窗來。", "今夜有月光。", "星在天上。"],
    },
    "water": {
        "word": ["水", "江水", "小舟", "橋", "潮"],
        "phrase": ["江邊的風", "橋下的水", "水上的舟", "江上的人", "潮來的時候"],
        "title": ["流水。", "小橋。", "江潮。", "輕舟。", "水聲。"],
        "line": ["江水流去了。", "小舟過橋來。", "潮起又潮落。", "我在江邊等你。", "水從山上來。"],
    },
    "garden": {
        "word": ["花", "梨花", "蝶", "樹葉", "草木"],
        "phrase": ["枝上的花", "樹下的草", "春天的桃花", "荷葉上的蝶", "花開的時候"],
        "title": ["桃花。", "荷香。", "青草。", "落葉。", "一朵花。"],
        "line": ["桃花又開了。", "蝶在花上飛。", "葉落滿地。", "荷花開在夏天。", "樹下有花香。"],
    },
    "winter": {
        "word": ["雪", "霜", "寒風", "冬天", "冷"],
        "phrase": ["山上的雪", "冬天的風", "早上的霜", "寒冷的日子", "下雪的時候"],
        "title": ["初雪。", "白霜。", "寒冬。", "冬雪。", "冷風。"],
        "line": ["雪落在山上。", "冬天很冷。", "一地都是霜。", "寒風吹雪來。", "下雪了。"],
    },
    "lamp and wine": {
        "word": ["燈", "酒", "燈火", "酒杯", "一盞燈"],
        "phrase": ["窗前的燈", "杯中的酒", "門前的燈火", "醉後的話", "一盞小小的燈"],
        "title": ["青燈。", "玉杯。", "一杯酒。", "美酒。", "金杯。"],
        "line": ["燈火照人歸。", "我醉了。", "一盞燈等你。", "一杯酒給你。", "燈照著你的手。"],
    },
    "clothes": {
        "word": ["衣", "袖", "絲", "衣袖", "穿"],
        "phrase": ["你穿的衣", "袖裏的信", "新買的衣", "衣上的金絲", "她繡的字"],
        "title": ["青衣。", "紅袖。", "新衣。", "金絲。", "繡衣。"],
        "line": ["你穿新衣來。", "袖子很長。", "她在窗前繡字。", "我給你買新衣。", "你戴著玉。"],
    },
}

# the queue's own second example: 海 (sea) is not one of her 384 characters, she reads ＊邊的風
PROBE = ["海邊的風", "江邊的風", "水邊的風", "山邊的風"]
# words a game scroll might be about; which of them can she read at all?
SCROLL_WORDS = {"海": "sea", "島": "island", "城": "town", "塔": "tower", "林": "forest", "劍": "sword", "刀": "blade",
                "弓": "bow", "盾": "shield", "帽": "hat", "鞋": "shoes", "藥": "potion", "茶": "tea", "石": "stone",
                "書": "book", "龍": "dragon", "傘": "umbrella", "鏡": "mirror", "船": "ship", "鐘": "clock",
                "山": "mountain", "江": "river", "橋": "bridge", "雪": "snow", "花": "flower", "樹": "tree",
                "門": "door", "窗": "window", "燈": "lamp", "酒": "wine", "杯": "cup", "衣": "clothes", "琴": "zither",
                "鈴": "bell", "珠": "pearl", "玉": "jade", "金": "gold", "紙": "paper", "信": "letter", "貓": "cat"}


def check(vocab):
    """Everything here can be read by her, lists do not overlap, and no opening touches a second theme."""
    owner = {}
    for t, (chars, *_rest) in THEMES.items():
        for c in chars:
            assert c in vocab, f"{c} is not in her alphabet"
            assert c not in owner, f"{c} is on two lists"
            owner[c] = t
    seen = set()
    for t, forms in OPENINGS.items():
        assert list(forms) == FORMS and all(len(v) == 5 for v in forms.values()), t
        for form, texts in forms.items():
            for o in texts:
                assert o not in seen, f"{o} twice"
                seen.add(o)
                assert all(c in vocab for c in o), f"{o}: not in her alphabet"
                assert {owner[c] for c in o if c in owner} == {t}, f"{o}: wrong or mixed theme"
                assert o.endswith("。") == (form in ("title", "line")), f"{o}: form"
                assert not any(w in o for w in NOT_THEME), f"{o}: excluded word"
    return len(seen)


if __name__ == "__main__":
    import json
    import os
    vocab = json.load(open(os.path.expanduser("~/Projects/daughter-eim1/config.json"), encoding="utf8"))["vocab"]
    print(check(set(vocab)), "openings pass")
    print("probe:", {o: "".join(c if c in vocab else "＊" for c in o) for o in PROBE})
    print("she can read:", "".join(c for c in SCROLL_WORDS if c in vocab))
    print("she cannot:  ", "".join(c for c in SCROLL_WORDS if c not in vocab))
