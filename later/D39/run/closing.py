"""D39, closing block: counts over tables that output.txt already holds, guesses beside results, and the weights once more.
Appended to output.txt.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python closing.py 2>/dev/null >> output.txt"""
import hashlib
import os
import re

RUN = os.path.dirname(os.path.abspath(__file__))
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
grab = lambda p: re.search(p, OUT, re.M).groups()  # noqa: E731

print("\n" + "=" * 100 + "\nCLOSING (derived from the blocks above; nothing new is measured)\n" + "=" * 100)
s5 = OUT[OUT.index("S5. DOES THE ANSWER HANG"):OUT.index("her most likely character is the one she wrote")]
rows = re.findall(r"^ {3,6}(\S.*?) {2,}(\d+\.\d)% +(\d+\.\d)% +(\d+\.\d)% +(\d+\.\d)% \| (pass|fail) +\| (\d+\.\d\d) \[.*?\] +(pass|fail) \| (\d+\.\d\d) \[.*?\] +(pass|fail)", s5, re.M)
assert len(rows) == 11, len(rows)
other = rows[1:]
d = [float(r[1]) for r in rows]
print(f"S5: the preregistered way of asking and {len(other)} others. The order dictionary > census > self holds in {sum(float(r[1]) > float(r[2]) > float(r[3]) for r in rows)} of {len(rows)} rows; "
      f"dictionary-voice runs from {min(d):.1f}% to {max(d):.1f}%")
print(f"    T1 passes in {sum(r[5] == 'pass' for r in other)} of the {len(other)} other rows ({'; '.join(r[0] for r in other if r[5] == 'pass')})")
print(f"    T2 passes in {sum(r[7] == 'pass' for r in other)} of the {len(other)} ({'; '.join(r[0] for r in other if r[7] == 'pass')}); T3 in {sum(r[9] == 'pass' for r in other)}, its ratio is {max(float(r[8]) for r in rows):.2f} at most")
mix = grab(r"^mix over all characters: dictionary (\S+)% .*?census (\S+)% .*?self (\S+)% .*?nobody (\S+)% ")
print("guess -> result: " + ", ".join(f"{n} {g}% -> {r}%" for n, g, r in zip(("dictionary", "census", "self", "nobody"), (48, 34, 15, 3), mix)))
t2, t3 = grab(r"^T2, .*: (\d\.\d\d) \[")[0], grab(r"^T3, .*: (\d\.\d\d) \[")[0]
print(f"guess -> result: T2 ratio 1.2 -> {t2}, T3 ratio 0.5 -> {t3}")
bold = grab(r"^   self-voice in bold: (.*)$")[0]                      # the first poem of the run
print("first poem of the run, self-voice in brackets: " + re.sub(r"\*\*(.+?)\*\*", r"【\1】", bold))
for name in ("crosscheck.txt", "crosscheck2.txt"):
    t = open(os.path.join(RUN, name), encoding="utf8").read()
    a, b = len(re.findall(r"^agree ", t, re.M)), len(re.findall(r"^DIFFER ", t, re.M))
    print(f"{name}: {a} of {a + b} numbers agree")
path = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(f"weights sha256 after everything {sha}, unchanged: {sha == '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'}")
