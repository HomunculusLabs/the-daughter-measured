"""Artifact/number checks only. No model, no adjudication."""
import csv, hashlib, json, re, sys
from pathlib import Path
sys.dont_write_bytecode=True

def digest(name): return hashlib.sha256(Path(name).read_bytes()).hexdigest()
out=Path('output.txt').read_text(); brief=Path('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D122')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(Path('index_line.txt').read_text().splitlines())==1
assert 0<len(json.loads(Path('followups.json').read_text()))<=2
for f in ['brief.md','index_line.txt','followups.json']:
    vals=re.findall(r'D\d+|L\dH\d|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+|%)?',Path(f).read_text())
    missing=[v for v in vals if v not in out]
    print(f,'literal number tokens',len(vals),'missing',missing)
    assert not missing
for f in ['PREREG.md','analyze.py','poem.txt','lexicon.tsv','cells.tsv','SUPPLEMENT.md','supplement.py']:
    assert digest(f) in out, f
assert 'GATES PASS hashes unchanged; D122 PARTIALLY SUPPORTED 1/5' in out
assert 'DIAGNOSTICS GATES PASS hashes unchanged.' in out
with open('cells.tsv') as src: rows=list(csv.DictReader(src,delimiter='\t'))
assert len(rows)==len(set((r['gap'],r['order'],r['repeat']) for r in rows))==200
assert sum(int(r['frames']) for r in rows)==51200
with open('lexicon.tsv') as src: assert len(list(csv.DictReader(src,delimiter='\t')))==256
for o,h,p in re.findall(r'^\| ([NT]+) \| (\d\.\d+) \| (\d\.\d+) \|$',brief,re.M):
    r,=[r for r in rows if (r['gap'],r['order'],r['repeat'])==('short',o,'0')]
    assert [h,p]==[format(float(r[k]),'.5f') for k in ('H','P')]
weights=digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert out.count(weights)==4 and weights=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('Artifact checks PASS; weights hash unchanged; output sha256',digest('output.txt'))
