"""D13 facts: print every outside number the brief quotes, read back from the saved pages in raw/.
Stdlib only, reads local files only. Its output is appended to output.txt."""
import datetime as dt
import glob
import json
import os
import re

RUN = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(RUN, "raw")


def rd(fn):
    return open(os.path.join(RAW, fn), encoding="utf-8", errors="replace").read()


def J(fn):
    return json.loads(rd(fn))


def xtime(i):
    ms = (int(i) >> 22) + 1288834974657
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


print("\n===== facts.py: outside numbers, read back from raw/ =====")
print("\nG. OpenAI report (raw/openai-report-fulltext.txt, full text)")
rep = rd("openai-report-fulltext.txt")
print("   words:", len(rep.split()))
for pat in (r"In total, the agents conducted more than 100 training runs[^\n]*?trainable parameters\.",
            r"In the wedding game, players could talk to one of these models at five different[^\n]*",
            r"We reconstructed the training set for this run[^\n]*",
            r"Time and memory24\.81%[^\n]*", r"To see which themes the model reproduced[^\n]*",
            r"Time and memory28\.63%[^\n]*", r"Although they could mimic[^\n]*",
            r"We found little evidence that they were attempting to create functional copies[^\n]*",
            r"The agents then wrote and ran their own benchmark[^\n]*",
            r"Among 47 research tasks[^\n]*?creative writing\."):
    m = re.search(pat, rep)
    print("   -", m.group(0) if m else "NOT FOUND: " + pat)
for w in ("descriptor", "frozen", "phonolog", "pinyin", "trainable", "license", "licence"):
    print("   mentions of %r in the report: %d" % (w, len(re.findall(w, rep, re.I))))
inc = rd("openai-incident-fulltext.txt")
m = re.search(r"Following a full review[^\n]*?restrictive conditions\.", inc)
print("   incident report:", m.group(0) if m else "NOT FOUND")

print("\nH. Hub repo Sauers/daughter-eim1")
for fn in ("hf-api-model.json", "hf-api-model-late.json"):
    d = J(fn)
    print("   %s: likes %s, downloads %s, created %s, head %s, spaces %s, licence tag: %s" % (
        fn, d.get("likes"), d.get("downloads"), d.get("createdAt"), d.get("sha"), d.get("spaces"),
        [t for t in d.get("tags", []) if t.startswith("license")] or "none"))
print("   commits:", len(J("hf-api-commits.json")))
for x in J("hf-api-discussions-late.json")["discussions"]:
    print("   discussion %d: %r, pull request: %s" % (x["num"], x["title"], x["isPullRequest"]))
print("   derived models (finetunes, quantizations):", rd("hf-derived-models.json").strip()[:80])

print("\nI. Copies and namesakes")
d = J("hf-api-baylikestempura.json")
print("   baylikestempura/daughter-step-400 created", d["createdAt"])
d = J("3r15py/repo.json")
r = rd("3r15py/README.md")
print("   3r15py/EIM-1-s-Daughter created", d["created_at"], "|", re.search(r"All transactions \| ([\d,]+)", r).group(1),
      "transactions |", re.search(r"compressed without loss from [^.]*\.\d+ MB to \d\.\d+ MB", r).group(0))
for fn in ("hf-api-sksq96.json", "hf-api-poeti.json"):
    d = J(fn)
    print("   %s created %s" % (d["id"], d["createdAt"]))
print("   sksq96 card:", re.search(r"We had no access[^\n]*", rd("hf-sksq96-README.md")).group(0))
print("   poeti card:", re.search(r"600,480-parameter", rd("hf-poeti-README.md")).group(0))

print("\nJ. stdlogits/neuron-lens")
for fn in ("gh-neuronlens-commit-888ea0a6.json", "gh-neuronlens-commit-9f02e2d3.json"):
    c = J(fn)
    print("   %s %s by %s, +%d -%d: %s" % (c["sha"][:7], c["commit"]["author"]["date"], c["commit"]["author"]["name"],
                                          c["stats"]["additions"], c["stats"]["deletions"], c["commit"]["message"].split("\n")[0]))
cj = J("neuron-lens/data_summary_reads_at_firings_daughter-eim1.json")
for line in cj["mlp_log"] + cj["heads_log"]:
    print("   " + line)
for layer in cj["heads"]["layers"]:
    print("   layer %d heads passing a pattern test: %s" % (layer["layer"], layer["pattern"]))
rel = rd("neuron-lens/scripts_12_release.py")
print("   release card:", re.search(r"beats penultimate `L1` on steering: r 1\.00 vs 0\.92", rel).group(0))
prov = [J("neuron-lens/data_corpus_act-daughter-%s.provenance.json" % s)["n"] for s in ("free", "prompted", "dialogue")]
print("   poems behind the activation tables:", prov, "=", sum(prov), "| poems behind the lens fit:",
      J("neuron-lens/data_corpus_daughter.provenance.json")["n"])
print("   labels dataset stdlogits/neuron-lens-daughter:", rd("hf-api-nl-daughter-ds.json").strip()[:80])

print("\nK. Posts on X (text from X's oEmbed; times computed from the post ids)")
for f in sorted(glob.glob(os.path.join(RAW, "x-oembed-*.json"))):
    i = re.search(r"(\d+)\.json", f).group(1)
    d = json.load(open(f, encoding="utf-8"))
    txt = " ".join(re.sub(r"<[^>]+>", " ", d.get("html", "")).split())
    print("   %s %s %s | %s" % (i, xtime(i), d.get("author_name"), txt[:110]))
print("   screenshot transcript:", " ".join(rd("neon-screenshot-transcript.txt").split()))

print("\nL. Discussion")
d = J("hn-51032133-item.json")


def walk(n):
    for c in n.get("children", []):
        yield c
        yield from walk(c)


cs = list(walk(d))
hit = [c for c in cs if re.search(r"daughter|weights|checkpoint", c.get("text") or "", re.I)]
print("   Hacker News 51032133: %s points, %d comments, %d mention daughter, weights or checkpoint" % (d["points"], len(cs), len(hit)))

print("\nM. Search controls")
log = open(os.path.join(RUN, "searches.txt"), encoding="utf-8").read()
print("   searches logged:", len(re.findall(r"^\[[^\]]+\] SEARCH ", log, re.M)), "| fetches logged:", len(re.findall(r"^\[[^\]]+\] (?:FETCH|EXTRACT) ", log, re.M)))
web = glob.glob(os.path.join(RAW, "search-web*.json"))
rep_hits = hub_hits = 0
for f in web:
    urls = [x["url"] for x in json.load(open(f, encoding="utf-8"))["results"]]
    rep_hits += any("openai.com/index/surprising-agent-behavior-in-eim1" in u for u in urls)
    hub_hits += any("huggingface.co/sauers/daughter-eim1" in u.lower() for u in urls)
print("   web queries saved: %d | returned the OpenAI report: %d | returned the Hub repo: %d" % (len(web), rep_hits, hub_hits))
hub = [m["id"] for m in J("hf-search-daughter-late.json")]
print("   Hub search 'daughter' returned the Hub repo:", "Sauers/daughter-eim1" in hub, "| models created since 2026-12-18:",
      [m["id"] for m in J("hf-search-daughter-late.json") if m["createdAt"] >= "2026-12-18"])
print("   GitHub search 'daughter' returned 3r15py:", "3r15py/EIM-1-s-Daughter" in rd("gh-repos2-daughter-.json"))
print("   arXiv: 'EIM-1' entries %d, 'EIM1' entries %d, control entries %d" % tuple(
    rd(f).count("<entry>") for f in ("arxiv-EIM-1.xml", "arxiv-EIM1.xml", "arxiv-control.xml")))
print("   Wayback captures of the sampler page:", rd("wayback-sampler.json").strip())

print("\nP. Odds and ends")
t0 = dt.datetime.fromisoformat(J("hf-api-model.json")["createdAt"].replace("Z", "+00:00"))
t1 = dt.datetime.fromisoformat(J("gh-neuronlens-commit-888ea0a6.json")["commit"]["author"]["date"].replace("Z", "+00:00"))
print("   neuron-lens commit came %.0f minutes after the Hub repo was created" % ((t1 - t0).total_seconds() / 60))
stamps = re.findall(r"^\[([^\]]+ UTC)\]", log, re.M)
print("   first and last line of searches.txt:", stamps[0], "|", stamps[-1])
sm = rd("smallwod-28662.md")
print("   smallwod:", re.search(r"929 个 Agent", sm).group(0), "|", re.search(r"本地训练了一个约 61 万参数的字符级小模型", sm).group(0),
      "(about 610,000) |", re.search(r"语料和权重不公开", sm).group(0))
print("   demo Space:", re.search(r"The upstream sampler page states no license[^\n—]*", rd("hf-space-poetry-README.md")).group(0).strip())
B = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/")
d2 = open(B + "D02 - neuron census.md", encoding="utf-8").read()
d6 = open(B + "D06 - attention and copy ablations.md", encoding="utf-8").read()
print("   D02 brief:", " ".join(re.search(r"A detector needs[^.]*\.90 of\s+its firings on one character", d2).group(0).split()), "|", re.search(r"detectors 0/256", d2).group(0))
print("   D06 brief:", " ".join(re.search(r"L1H0 looks 1 back most\s+\(40\.8%\)", d6).group(0).split()))
print("   OpenAI report:", re.search(r"Across 1,048,576 conversations[^\n]*?common theme \(29%\)", rep).group(0))
print("   neuron-lens activation tables: %s poems" % format(sum(prov), ","))
