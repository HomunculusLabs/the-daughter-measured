"""Mechanical artifact/number checks; does not supply a reviewer verdict."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, json, re

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines=[]
def note(*a): lines.append(' '.join(map(str,a)))
text=Path('output.txt').read_text()
assert 'PASS: stock oracle' in text and 'D104 registered verdict: SUPPORTED' in text
for f in ['analyze.py','PREREG.md','display.py','trials.tsv','screen.jsonl','poem.txt','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
    digest=sha(f)
    assert digest in text, f
    note('pinned',Path(f).name,digest)
for name in ['brief.md','index_line.txt','followups.json']:
    t=Path(name).read_text()
    if name=='brief.md':
        assert t.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D104')
        assert re.findall(r'^## (.*)$',t,re.M)==['Verified','What it means','Open questions']
    if name=='index_line.txt': assert len(t.splitlines())==1
    if name=='followups.json':
        j=json.loads(t); assert 0<len(j)<=2 and all(set(o)=={'title','goal'} for o in j)
    tokens=re.findall(r'D\d+|L\d+H\d+|[-+]?\d+(?:\.\d+)?(?:/\d+)?%?',t)
    missing=[v for v in tokens if v not in text]
    note(name,'literal number hits',len(tokens)-len(missing),'of',len(tokens),'missing',missing,'sha256',sha(name))
    assert not missing,missing
note('output.txt sha256',sha('output.txt'))
note('Mechanical receipt checks passed; independent campaign review not performed here.')
report='\n'.join(lines)+'\n'
Path('verify.txt').write_text(report)
print(report,end='')
