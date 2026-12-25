"""How often does she write 貓 by herself? Only sets whose PREREG says: bare ~, 80 characters, temperature 0.85, stock model, pointer on."""
import gzip, json, math, os, re
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "")   # this repo's runs/
rd = lambda p: (gzip.open(B + p, "rt", encoding="utf-8") if p.endswith(".gz") else open(B + p, encoding="utf-8")).read()
def lines(p): return [l for l in rd(p).split("\n") if l]
def jl(p):
    o = []
    for l in lines(p):
        v = json.loads(l)
        o.append(v if isinstance(v, str) else v["text"])
    return o
def tsv(p): return [l.split("\t", 1)[1].rstrip("\t") for l in lines(p)]
sets = [
 ("D08 1..1000", jl("20261224-wave2-D08/corpus.jsonl")), ("D08 1001..20000", jl("20261224-wave2-D08/corpus-fresh.jsonl.gz")),
 ("D19 BASE", lines("20261224-wave3-D19/corpus-BASE.txt.gz")),
 ("D26 main", jl("20261224-wave4-D26/corpus.jsonl.gz")),
 ("D27 on", lines("20261224-wave4-D27/corpus-on.txt.gz")), ("D27 new-on", lines("20261224-wave4-D27/corpus-new-on.txt.gz")),
 ("D28 INTACT", tsv("20261224-wave4-D28/cache/poems-INTACT.tsv.gz")),
 ("D30 on", lines("20261224-wave4-D30/corpus-on.txt.gz")), ("D30 new", lines("20261224-wave4-D30/corpus-new.txt.gz")),
 ("D32 intact", lines("20261224-wave4-D32/poems-intact.txt.gz")),
 ("D34 ON", lines("20261224-wave4-D34/corpus-ON.txt.gz")),
 ("D35 on", json.loads(rd("20261224-wave4-D35/poems2-on-0.json.gz"))["texts"]),
 ("D37 intact", lines("20261224-wave4-D37/corpus-intact.txt.gz")),
 ("D39 intact", lines("20261224-wave5-D39/corpus-intact.txt.gz")),
 ("D40 main", jl("20261224-wave5-D40/corpus.jsonl.gz")), ("D41 main", jl("20261224-wave5-D41/corpus.jsonl.gz")),
 ("D42 on", jl("20261224-wave5-D42/poems-on.jsonl.gz")), ("D42 fresh-on", jl("20261224-wave5-D42/poems-fresh-on.jsonl.gz")),
 ("D45", lines("20261224-wave6-D45/corpus.txt.gz")),
 ("D45 fresh", lines("20261224-wave6-D45/corpus-fresh.txt.gz")),
 ("D39 fresh", lines("20261224-wave5-D39/corpus-fresh.txt.gz")), ("D32 fresh-intact", lines("20261224-wave4-D32/fresh-intact.txt.gz")),
 ("D23 bare", [x[0] for x in json.loads(rd("20261224-wave3-D23/poems.json.gz"))["bare"]]), ("D23 extra", [x[0] for x in json.loads(rd("20261224-wave3-D23/poems.json.gz"))["extra"]]),
 ("D23 second bare", json.loads(rd("20261224-wave3-D23/poems2.json.gz"))["bare"]),
 ("D33 ON", [x[0] for k, v in json.loads(rd("20261224-wave4-D33/poems.json.gz")).items() if k.startswith("ON ") for x in v]),
 ("D47 fresh-on", jl("20261224-wave6-D47/poems-fresh-on.jsonl.gz")),
]
seen, N, K, cats = set(), 0, 0, []
for name, ps in sets:
    bad = sum(1 for p in ps if not p.startswith("~"))
    ln = sorted(len(p) for p in ps)
    new = [p for p in ps if p not in seen]
    seen.update(new)
    k = sum("貓" in p for p in new)
    N += len(set(new)); K += k
    cats += [(name, p) for p in new if "貓" in p]
    print(f"{name:16} poems {len(ps):6} new {len(new):6} not starting with ~ {bad}  length {ln[0]}..{ln[-1]}  with 貓 {k}")
lo, hi = K - 1.96 * math.sqrt(K), K + 1.96 * math.sqrt(K)
print(f"POOL {K} of {N} = 1 in {N/K:.0f}   (rough 95%: 1 in {N/hi:.0f} to 1 in {N/lo:.0f});  per 20,000: {K/N*20000:.2f}")
print("--- every sentence with 貓")
for n, p in cats:
    for s in re.findall(r"[^。？！?!~⏎\n]*貓[^。？！?!~⏎\n]*[。？！?!~⏎\n]?", p):
        print(f"{n:14} {s.strip()}")
print("--- 貓 with 白/髮/老 in one poem (stock settings)")
for n, p in cats:
    if re.search("髮|老|白", p): print(n, p.replace("\n", "⏎"))
