"""Mechanical artifact checks only; no model load, no independent verdict."""
from pathlib import Path
from hashlib import sha256
import csv, json, re, math
text=lambda f: Path(f).read_text(encoding='utf-8')
out=text('output.txt')
assert 'D136 VERDICT SUPPORTED controls PASS' in out
assert 'all hashed sources unchanged True' in out
assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D136')
assert re.findall(r'^## (.*)$',text('brief.md'),re.M)==['Verified','What it means','Open questions']
assert len(text('index_line.txt').splitlines())==1
for f in ['brief.md','index_line.txt','followups.json']:
    nums=re.findall(r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',text(f))
    missing=[x for x in nums if x not in out]
    print(f,len(nums),'numeric tokens, missing from output.txt',missing)
    assert not missing
assert 0<len(json.loads(text('followups.json')))<=2
for f in ['analyze.py','isolate.py','archived.py','controller.js','access.js','browser.sh','PREREG.md','inputs.json','boundary.tsv','poem.txt']:
    assert sha256(Path(f).read_bytes()).hexdigest() in out,f
seq=json.loads(text('inputs.json'))
assert len(seq)==14 and sum(map(len,seq.values()))==2193
assert all(0<=i<384 for s in seq.values() for i in s)
assert seq['twin我'][64:]==seq['twin你'][64:]
streams={k for k,v in seq.items() if len(v)==194}
rows=list(csv.DictReader(text('boundary.tsv').splitlines(),delimiter='\t'))
assert len(rows)==128 and {(r['case'],int(r['prefix']),float(r['T'])) for r in rows}=={(k,t,c) for k in streams for t in (128,129,192,193) for c in (.1,.85,1.,1.6)}
for r in rows:
    assert int(r['visible'])==(128 if int(r['prefix']) in (128,192) else 65)
    assert r['drawTopJS']==r['drawTopStock'] and float(r['drawP1'])==0
    assert 0<float(r['rawP1'])<1 and float(r['rawTV_vs_stock'])<=2e-5
    if r['visible']=='65':assert float(r['staleTV'])>1e-3
for field in ('drawTV_vs_stock','drawMaxAbs_vs_stock','drawTV_vs_np64','drawTV_vs_np32','drawTV_sameLog','staleTV'):
    v=max(float(r[field]) for r in rows)
    print('boundary',field,'max',format(v,'.9g'))
    assert format(v,'.9g') in out
for v in ('128','65'):
    peak=max(float(r['drawTV_vs_stock']) for r in rows if r['visible']==v)
    assert format(peak,'.9g') in out
assert len(text('poem.txt'))==81
print('Receipt checks complete: schema, numbers, file digests, cases, boundary coverage and maxima.')
