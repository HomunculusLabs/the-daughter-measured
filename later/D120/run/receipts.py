"""Non-model file acceptance checks, after writing the brief."""
import re, json, hashlib
from pathlib import Path
for name in ('brief.md','PREREG.md','analyze.py','output.txt','index_line.txt','poem.txt'):
    assert Path(name).stat().st_size>0
out=Path('output.txt').read_text(); brief=Path('brief.md').read_text(); idx=Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D120')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(idx.splitlines())==1
qs=json.loads(Path('followups.json').read_text()); assert 0<len(qs)<=2 and all(set(q)=={'title','goal'} for q in qs)
assert 'D120 file checks PASS' in out and 'VERDICT D120 PARTIAL 2/3' in out
assert out.count(hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest())==2
for name,s in [('brief.md',brief),('index_line.txt',idx)]:
    vals=re.findall(r'(?<![A-Za-z0-9])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:[/ :]\d+)?%?',s.replace('..',' to '))
    vals=[v for w in vals for v in w.split()]
    missing=[v for v in vals if not re.search(r'(?<![0-9.])'+re.escape(v)+r'(?!\d|\.\d)',out.replace('..',' to '))]
    print(name,'numeric strings',len(vals),'missing',missing)
    assert not missing
    print(name,'sha256',hashlib.sha256(s.encode()).hexdigest())
print('Deliverables, headings, number receipts, index and followup format PASS')
