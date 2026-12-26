"""Receipt check after authoring brief.md and index_line.txt. Run via dpy verify.py."""
import sys
sys.dont_write_bytecode=True
import re, json, hashlib
from pathlib import Path

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

out=Path('output.txt').read_text()
brief=Path('brief.md').read_text(); ix=Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D81')
assert all(brief.count('\n## '+k+'\n')==1 for k in ['Verified','What it means','Open questions'])
assert len(ix.strip().splitlines())==1 and 'D81' in ix
parts=out.splitlines(); hits={}; missing=[]
for source,text in [('brief',brief),('index',ix)]:
    values=re.findall(r'(?:D\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)',text)
    for token in dict.fromkeys(values):
        where=next((j for j,row in enumerate(parts,1) if token in row),None)
        if where is None: missing.append((source,token))
        else: hits[token]=where
    print(source,len(values),'numbers/IDs;',len(set(values)),'unique')
print('output.txt line locations:',' '.join(f'{k}:L{v}' for k,v in hits.items()))
print('not found:',missing)
assert not missing
assert 'BLOCKED' not in out and 'PASS end SHA256 model.safetensors' in out
summary=json.loads(Path('summary.json').read_text())
assert summary['verdict'] in ix and summary['verdict'] in brief and summary['verdict'] in out
assert abs(summary['tilt']-summary['hits']/summary['E'])<1e-12
assert sum(h for h,e in summary['parts'])==summary['hits']
assert abs(sum(e for h,e in summary['parts'])-summary['E'])<1.e-10
weights=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert sha(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
for name in ['PREREG.md','prepare.py','analyze.py','recount.py','swap.py','power.py','poem.txt','stock.jsonl.gz']:
    digest=sha(name); assert digest in out,(name,digest)
print('PASS required files and format, all quoted numbers, summary arithmetic, script and corpus receipts, weight hash.')
