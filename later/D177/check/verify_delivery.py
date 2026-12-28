"""Check the filing bundle against both numerical receipts. dpy verify_delivery.py."""
from pathlib import Path
import re,json,hashlib
src=Path('../20261227-burn-D177'); old=(src/'output.txt').read_text(); new=Path('output.txt').read_text()
assert 'MODEL CHECK PASS' in new and 'STATS PASS' in new and 'D177-v receipts complete' in new
assert new.count('Verifier E/P ')==8
assert re.search(r'Verifier E/P before full diagonal gap: -[.\d]+ \[-[.\d]+, -[.\d]+\]',new)
assert re.search(r'Verifier E/P after full diagonal gap: -[.\d]+ \[-[.\d]+, -[.\d]+\]',new)
assert re.search(r'Verifier E/P before S: -[.\d]+ \[-[.\d]+, -[.\d]+\]',new)
assert re.search(r'Verifier E/P after S: [\d.]+ \[[\d.]+, [\d.]+\]',new)
assert new.count('sensitivity >=80% both ways True')==2
numeric=re.compile(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?')
for p in ('brief.md','corrected_index_line.txt','followups.json','VERDICT.json'):
    s=Path(p).read_text()
    if p=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D177')
        assert re.findall('^## (.*)$',s,re.M)==['Verified','What it means','Open questions','Verification']
    if p=='corrected_index_line.txt': assert len(s.splitlines())==1 and s.startswith('D177 — ')
    if p=='followups.json':
        a=json.loads(s); assert len(a)==1 and set(a[0])=={'title','goal'} and a[0]['title']==json.loads((src/p).read_text())[0]['title']
    if p=='VERDICT.json':
        v=json.loads(s); assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and isinstance(v['notes'],str) and v['notes']
    nums=numeric.findall(s)
    for label,text in [('own',new),('worker',old)]:
        if p=='VERDICT.json' and label=='worker': continue
        absent=[k for k in nums if k not in text]; assert not absent,(p,label,absent)
    print(p,'schema OK, all numeric tokens backed:',len(nums),'sha256',hashlib.sha256(s.encode()).hexdigest())
for f in src.iterdir():
    assert hashlib.sha256(f.read_bytes()).hexdigest() in new, f
print('All original artifacts unchanged. Filing bundle PASS.')
