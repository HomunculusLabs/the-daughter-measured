"""dpy verify.py: literal receipts in output.txt. Does not independently review the science."""
from pathlib import Path
import re,hashlib
out=Path('output.txt').read_text()
checks=[]
def check(name,v):
    checks.append(bool(v)); print('PASS' if v else 'FAIL',name)
for f in ['PREREG.md','analyze.py','output.txt','brief.md','index_line.txt','poem.txt']:
    check('nonempty '+f,Path(f).stat().st_size>0)
b=Path('brief.md').read_text(); line=Path('index_line.txt').read_text().splitlines()
check('single line',len(line)==1)
check('frontmatter and headings',b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all('\n## '+h+'\n' in b for h in ['Verified','What it means','Open questions']))
for f in ['brief.md','index_line.txt']:
    phrases=sorted(set(re.findall(r'(?:D\d+|\d+(?:\.\d+)?(?:e[-+]\d+)?(?:/\d+)?)',Path(f).read_text())))
    missing=[k for k in phrases if k not in out]
    check(f+' all numeric receipts '+str(len(phrases))+' missing='+str(missing),not missing)
for f in ['PREREG.md','analyze.py','crosscheck.py','readout.py']:
    if f=='readout.py' and 'EXPLORATORY OUTPUT ROW CUTS' not in out: continue
    check(f+' digest',hashlib.sha256(Path(f).read_bytes()).hexdigest() in out)
check('weights after and before',out.count('7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90')>=2)
check('stock poem',repr(Path('poem.txt').read_text()[:-1]) in out)
check('all programmable gates passed','PASS: all arithmetic checks' in out and 'CROSSCHECK PASS' in out)
if Path('followups.json').exists():
    import json
    fl=json.loads(Path('followups.json').read_text())
    check('followups schema',isinstance(fl,list) and len(fl)<=2 and all(set(f)=={'title','goal'} and all(isinstance(v,str) and v for v in f.values()) for f in fl))
assert all(checks)
print('ALL PASS',sum(checks),'/',len(checks))
