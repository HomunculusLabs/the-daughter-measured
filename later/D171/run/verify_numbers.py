"""Local packaging and numeric-token checks, not a peer verdict. Run via dpy."""
import re,hashlib,json
from pathlib import Path
from collections import Counter
P=Path
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
text=P('output.txt').read_text()
assert 'D171 COMPLETE PASS' in text and 'END COMPACT PASS' in text
assert P('brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D171')
assert re.findall(r'^## (.+)$',P('brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
assert len(P('index_line.txt').read_text().splitlines())==1
follow=json.loads(P('followups.json').read_text());assert len(follow)<=2 and all(set(e)=={'title','goal'} for e in follow)
assert P('PREREG.md').stat().st_mtime<P('generation.txt').stat().st_mtime<P('output.txt').stat().st_mtime
for f in ['PREREG.md','generate.py','analyze.py','intervene.py','report.py','receipts.py','EXTENSIONS.md','effects.tsv.gz','poems.jsonl.gz','eligibility.tsv.gz','matches.tsv','poem.txt','generation.txt']:
    assert sha(f) in text,f
print('Files, chronology, output gates, artifact hashes and headers PASS')
for f in ['brief.md','index_line.txt','followups.json']:
    doc=P(f).read_text(); nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',doc)
    missing=[x for x in nums if not re.search(r'(?<![\d.])'+re.escape(x)+r'(?![\d.]\d|\d)',text)]
    print(f,len(nums),'numeric tokens',len(set(nums)),'unique, missing:',missing,'sha256',sha(f))
    assert not missing
print('Numbers PASS')
