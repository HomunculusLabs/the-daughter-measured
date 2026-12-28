"""dpy receipts.py -- artifact and number coverage check, not an independent review."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,json,re
from collections import Counter
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
O=Path('output.txt').read_text()
for f in ('PREREG.md','EXPLORATORY.md','generate.py','analyze.py','supplement.py','calibration.json','evaluation.json','cal.jsonl','eval.jsonl','extra.jsonl','free.tsv','pooled.tsv','pages.tsv','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'):
    assert sha(f) in O, f
b=Path('brief.md').read_text(); assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D184')
assert re.findall('^## (.*)$',b,re.M)==['Verified','What it means','Open questions']
assert len(Path('index_line.txt').read_text().splitlines())==1
assert all(set(x)=={'title','goal'} for x in json.loads(Path('followups.json').read_text()))
for f in ('brief.md','index_line.txt','followups.json'):
    t=Path(f).read_text(); numbers=re.findall(r'(?:D|[-+])?\d+(?:\.\d+)?(?:%|/\d+)?',t)
    missing=Counter(x for x in numbers if not re.search(r'(?<![0-9])'+re.escape(x)+r'(?![0-9])',O))
    print(f,'checked',len(numbers),'missing',dict(missing)); assert not missing
print('Artifact and numerical coverage PASS',sha('output.txt'))
