"""Fill brief_template.md with the table rows of output.txt (verbatim) and write the vault brief."""
import os
import re

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D14 - vocabulary atlas.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read().split("\n")


def block(start, stop):
    """Table rows between the line starting with `start` and the next line starting with `stop`."""
    a = next(i for i, x in enumerate(out) if x.startswith(start))
    b = next(i for i in range(a + 1, len(out)) if out[i].startswith(stop))
    return [x for x in out[a + 1:b] if x.startswith("|")]


def after(prefix):
    return next(x for x in out if x.startswith(prefix))[len(prefix):]


loners = out[next(i for i, x in enumerate(out) if x.startswith("characters without a notable")) + 1]
fill = {
    "EVENING1": block("as the brief shows it", "==="),
    "CLUSTERS": block("clusters as the brief shows them", "the other"),
    "REST": [after("the other 26: ") + "."],
    "LONERS": [loners.strip() + "."],
    "AI": block("    as the brief shows it (own cosine with 愛", "    (b)"),
    "ATLAS": out[out.index("| character | notable (.48 and up) | ordinary |"):],
}
fill["ATLAS"] = [x for x in fill["ATLAS"] if x.startswith("|")]
text = open(os.path.join(RUN, "brief_template.md"), encoding="utf8").read()
for key, rows in fill.items():
    assert text.count("{{" + key + "}}") == 1, key
    text = text.replace("{{" + key + "}}", "\n".join(rows))
assert not re.search(r"\{\{|\}\}", text)
with open(BRIEF, "w", encoding="utf8") as f:
    f.write(text)
print({k: len(v) for k, v in fill.items()})
print(f"{BRIEF}: {len(text.encode())} bytes, {len(text)} characters")
