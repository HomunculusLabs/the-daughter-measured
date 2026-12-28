"""Local delivery contract. Check literal numeric receipts, structure and pins."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,json,hashlib

def text(p): return Path(p).read_text(encoding='utf8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
log=text('output.txt'); brief=text('brief.md'); index=text('index_line.txt')
assert log.rstrip().endswith('CHECKS PASS') and 'PRIMARY D109 REFUTED' in log
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D109')
assert re.findall(r'^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(index.splitlines())==1 and 'REFUTED' in index
q=json.loads(text('followups.json')); assert len(q)<=2 and all(set(r)=={'title','goal'} for r in q)
for name in ['PREREG.md','analyze.py','prepare.py','ADDENDUM.md','new.jsonl.gz','d26_draw.py','poem.txt']:
    assert sha(name) in log, name
weight=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert log.count(sha(weight))==4 and log.count(sha('PREREG.md'))==4
print('Stock and prereg on disk match all start/end pins. Structure, one index line, artifact pins and follow-up JSON OK.')
for f in ('brief.md','index_line.txt','followups.json'):
    vals=re.findall(r'[+-]?\d+(?:\.\d+)?',text(f))
    missing=[v for v in vals if not re.search(r'(?<![0-9.])'+re.escape(v)+r'(?![0-9]|\.\d)',log)]
    print(f,'numeric receipts:',len(vals),'unmatched:',missing)
    assert not missing
print('PASS')
