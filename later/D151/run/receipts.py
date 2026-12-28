"""Formatting/receipt checks, not scientific review. Run via dpy from this directory."""
from pathlib import Path
import re,json,hashlib
log=Path('output.txt').read_text()
for path in ['brief.md','index_line.txt','followups.json']:
    body=Path(path).read_text()
    tokens=re.findall(r'[+\-]?\d+(?:\.\d+)?(?:[eE]-?\d+)?(?:/\d+)?%?',body)
    misses=sorted(set(v for v in tokens if v not in log))
    print(path,'numeric tokens',len(tokens),'missing exact strings (signed/percent allowed)',misses)
    assert not misses
    if path=='index_line.txt': assert len(body.splitlines())==1
    if path=='brief.md':
        assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D151')
        assert re.findall(r'^## (.*)$',body,re.M)==['Verified','What it means','Open questions']
    if path=='followups.json': assert len(json.loads(body))<=2
for name in ['PREREG.md','analyze.py','fresh.jsonl','matched.tsv','poem.txt','supplement.py','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
    d=hashlib.sha256(Path(name).read_bytes()).hexdigest()
    assert d in log,(name,d)
assert 'D151 VERDICT: REFUTED' in log and 'pins PASS' in log and 'PREMISE REPRODUCED' in log
assert 'Traceback' not in log
print('format, file pins, verdict/premise presence PASS')
