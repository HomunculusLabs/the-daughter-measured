"""D65 - builds repo-artifact/ from the page and this run. README.md there is written by hand and only checked. Touches no repo.

run:  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python make_artifact.py
"""
import glob, hashlib, os, re, shutil, sys
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
ART = RUN + "/repo-artifact"
os.environ.setdefault("RETROSPECTIVE_HTML", os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Sources/openai/openai-retrospective.html"))
import corpus as C
import ngrams as N

for f in glob.glob(ART + "/tables/*"):
    os.remove(f)
c = C.build()
kept = N.publish(c, ART, os.path.dirname(RUN) + "/20261224-wave4-D36/displacement.tsv")
for f in ("corpus.py", "ngrams.py", "output.txt"):
    shutil.copyfile(f"{RUN}/{f}", f"{ART}/{f}")
plan = open(RUN + "/PREREG.md", encoding="utf8").read()
assert plan.count("opus child, om, CPU") == 1
open(ART + "/PREREG.md", "w", encoding="utf8").write(plan.replace("opus child, om, CPU", "CPU"))

files = sorted(os.path.relpath(p, ART) for p in glob.glob(ART + "/**/*", recursive=True) if os.path.isfile(p) and not p.endswith("MANIFEST.sha256"))
private = re.compile(r"(?i)\b(?:bill|t3rpz|miso|maple|hermes|discord|roundtable|om)\b|/home/|main vault|50-59|~/")
bad = [(f, m.group(0)) for f in files for m in private.finditer(open(f"{ART}/{f}", encoding="utf8").read())]
print("private words:", bad or "none")
run, where, _ = N.chains(c["utterances"], kept[3])
print(f"longest run of words the published triples give back: {run} ({where}); bar: under 8")
if bad or run >= 8:
    raise SystemExit("artifact NOT ready")
with open(ART + "/MANIFEST.sha256", "w", encoding="utf8") as f:
    for name in files:
        f.write(f"{hashlib.sha256(open(f'{ART}/{name}', 'rb').read()).hexdigest()}  {name}\n")
print(f"{len(files)} files and MANIFEST.sha256 written, {sum(os.path.getsize(f'{ART}/{x}') for x in files) / 1024:.0f} KB")
