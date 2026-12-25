"""D18 addendum (stdlib only, no model): what stands in front of 月 in her poems?

Reads the 1,600 poems D15 saved (runs/20261224-wave2-D15/corpus-fresh.txt, prompt `~`, 80 characters, temp 0.85).
Output is appended to output.txt."""
import os
from collections import Counter

RUN = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(RUN), "20261224-wave2-D15", "corpus-fresh.txt")
raw = open(SRC, encoding="utf-8").read()
print("\n" + "=" * 84 + "\nADDENDUM (extra.py) — what comes right before 月 in her poems (D15's 1,600 saved poems)\n" + "=" * 84)
poems = [p for p in raw.split("\n") if p]
print(f"{len(poems):,} poems, {sum(len(p) - 1 for p in poems):,} characters after the opening ~")
prev, own = Counter(), Counter()
for p in poems:
    for a, b in zip(p, p[1:]):
        own[a] += 1
        prev[a] += b == "月"
n = sum(prev.values())
name = lambda c: {"⏎": "line break", " ": "space"}.get(c, c)  # noqa: E731
print(f"月 occurs {n:,} times; right before it: " + ", ".join(f"{name(c)} {100 * k / n:.1f}%" for c, k in prev.most_common(8)))
print(f"歲 or 年 stands right before {100 * (prev['歲'] + prev['年']) / n:.1f}% of them; 歲 is followed by 月 {100 * prev['歲'] / own['歲']:.1f}% of the time, "
      f"年 {100 * prev['年'] / own['年']:.1f}%, any other character {100 * (n - prev['歲'] - prev['年']) / (sum(own.values()) - own['歲'] - own['年']):.2f}%")
