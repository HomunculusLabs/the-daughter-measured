"""Offline consistency checks on local reports only. No model load or inference."""
from pathlib import Path
import re, hashlib, json, math

def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
log=Path('output.txt').read_text()
assert log and 'GATES END PASS' in log and 'GATES START PASS' in log
assert 'NEGATIVE CONTROLS PASS PREFIX PASS' in log and 'guard checks True' in log
for p in ('PREREG.md','analyze.py','tables.py','blind.py','numpy_port.py','poem.txt','anchors.json'):
    assert sha(p) in log, p
    print('sha256 verified',p,sha(p))
assert len(Path('poem.txt').read_text())==81
fixtures=json.loads(Path('anchors.json').read_text())
assert log.count(fixtures['sha256'])>=2
for case in fixtures['cases']:
    assert 1<=len(case['input_ids'])<=128 and 0<=case['copy_mass']<=1
    assert len(case['check_ids'])==len(case['stock_logp']) and 1 in case['check_ids']
    assert all(0<=i<384 for i in case['check_ids']+case['input_ids'])
    assert all(math.isfinite(lp) and lp<=0 for lp in case['stock_logp'])
print('anchor schema',len(fixtures['cases']))
stats={}
for line in log.splitlines():
    if ' cases=' not in line:continue
    k,verdict,*fields=line.split();d=dict(f.split('=',1) for f in fields)
    stats[k]=d
    assert int(d['probs'])==384*int(d['rows'])
    assert int(d['clear'])<=int(d['flips'])<=int(d['rows'])
    passed=(int(d['nonfinite'])==int(d['neg'])==int(d['clear'])==0 and float(d['massErr'])<=1e-5 and float(d['maxPerr'])<=1e-5 and float(d['maxTV'])<=2e-5)
    assert passed==(verdict=='PASS'),k
for impl in ('A32','B32','B64'):
    d=stats[impl+'/ALL']; parts=[stats[impl+'/'+g] for g in ('single','alphabet','uniform','constant','motif','poem')]
    for key in ('rows','cases','probs','flips','clear','nonfinite','neg','unequalLog'):
        assert sum(int(x[key]) for x in parts)==int(d[key]),(impl,key)
    for key in ('maxPerr','maxTV','massErr','maxLogErr','maxFlipMargin'):
        assert max(float(x[key]) for x in parts)==float(d[key]),(impl,key)
    assert int(d['rows'])==384+384+sum(range(1,129))+9*128+24*81
    print('strata reconcile',impl,d['cases'],d['rows'],d['probs'])
for report in ('brief.md','index_line.txt'):
    text=Path(report).read_text()
    if report=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert all(h in text for h in ('## Verified','## What it means','## Open questions'))
    else:assert len(text.splitlines())==1
    numbers=re.findall(r'\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?',text)
    missing=[n for n in numbers if n not in log]
    print(report,'numeric literals',len(numbers),'missing',missing)
    assert not missing
print('Receipt checks PASS')
