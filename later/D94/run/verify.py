"""Mechanical checks of D94's receipts. Run with the task dpy, from this directory."""
from pathlib import Path
import csv, sys, re, hashlib, statistics
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
assert Path.cwd()==root
out=Path('output.txt').read_text(encoding='utf8')
head, _, appendix = out.partition('\nEXPLORATORY APPENDIX')
if appendix:
    assert hashlib.sha256(head.encode()).hexdigest() in appendix
    assert hashlib.sha256(Path('tails.py').read_bytes()).hexdigest() in appendix
lines=head.splitlines()
def line(start):
    got=[s for s in lines if s.startswith(start)]
    assert len(got)==1,(start,got)
    return got[0]
def field(s,key):
    return float(re.search(r'\b'+re.escape(key)+r'=([+-]?[0-9.]+)',s).group(1))
def near(a,b,tol=1.1e-5): assert abs(a-b)<tol,(a,b)
def readtab(path,mark):
    raw=Path(path).read_text(encoding='utf8').splitlines()
    assert [x[len(mark):] for x in lines if x.startswith(mark)]==raw[1:]
    return list(csv.DictReader(raw,delimiter='\t'))
assert 'STOP:' not in out and 'weights unchanged' in lines[-1]
for path in ['PREREG.md','analyze.py','tags.tsv','features.tsv']:
    h=hashlib.sha256(Path(path).read_bytes()).hexdigest();assert h in out,path
    print('hash match',path,h)
w=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
h=hashlib.sha256(w.read_bytes()).hexdigest()
assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and out.count(h)==2
print('stock weight hash match start/end/live',h)
assert Path('poem.txt').read_text(encoding='utf8') in out
f=readtab('features.tsv','FEATURE '); tags=readtab('tags.tsv','TAG ')
assert [int(x['atom']) for x in f]==list(range(256))
assert len({r['row'] for r in tags})==len(tags)==int(field(line('T: eligible='),'eligible'))
for row in f:
    n=int(row['testN']); near(n/51200,float(row['activeFraction']))
    assert 0<=n<=51200 and 0<=float(row['withinShare'])<=1.0
    for key in ['rN','rTag','rB']: assert -1<=float(row[key])<=1
assert sum(int(q['testN']) for q in f)<=6*51200
near(sum(int(q['testN']) for q in f)/51200,field(line('RECON learned-A '),'meanNonzero'),.00006)
for which,key in [('neuron','rN'),('tag','rTag'),('secondFit','rB')]:
    s=line('ATOM nearest-'+which+' '); values=[float(q[key]) for q in f]
    near(statistics.median(values),field(s,'median')); near(statistics.mean(values),field(s,'mean'))
for which,key,rm in [('learned-A','rAtom','rMinusModal-A'),('ReLU','rNeuron','rMinusModal-N'),('state-0','rFrozen','rMinusModal-F')]:
    s=line('T '+which+' ')
    near(statistics.mean(float(q[key]) for q in tags),field(s,'testMacroR'))
    near(statistics.mean(float(q[rm]) for q in tags if q[rm]!='-'),field(s,'modeRemoved'))
for q in tags:
    assert q['modal'] in q['members'] and 0<=int(q['atom'])<256
    assert 0<=int(q['frozen'])<256 and int(q['fitCount'])>=256
print('feature and tag tables copied exactly; rows, prevalence, means and medians pass')
recon={s.split()[1]:field(s,'FVE') for s in lines if s.startswith('RECON ')}
frozen={n:x for n,x in recon.items() if n.split('-')[0] in ['iso','state','cov'] and '/' not in n}
assert len(frozen)==16 and len([s for s in lines if s.startswith('CONTEXT ')])==10
best=max(frozen,key=frozen.get)
assert ('bestFrozen='+best) in line('R FVE ')
rgate=recon['learned-A']>=.75
for name in [best,'signed-PCA']:
    s=line('R A minus '+name+' ')
    near(recon['learned-A']-recon[name],field(s,'ΔFVE'))
    rgate=rgate and field(s,'ΔFVE')>=.05 and float(s.split('CI95=[')[1].split(',')[0])>0
tgate=field(line('T learned-A '),'testMacroR')>field(line('T frequency-bin '),'null95')
for name in ['ReLU','state-0']:
    s=line('T A minus '+name+' ')
    near(field(line('T learned-A '),'testMacroR')-field(line('T '+name+' '),'testMacroR'),field(s,'Δr'))
    tgate=tgate and field(s,'Δr')>=.05 and float(s.split('CI95=[')[1].split(',')[0])>0
context=next(s for s in lines if s.startswith(('C PASS','C FAIL')))
cgate=field(context,'distinct')>=2
for gate,passed in zip('RTC',[rgate,tgate,cgate]):
    assert gate+'='+str(passed) in lines[-1] and gate+(' PASS ' if passed else ' FAIL ') in out
n=sum((rgate,tgate,cgate));assert f'{n}/3' in lines[-1]
verdict='SUPPORTED' if n==3 else 'REFUTED' if n==0 else 'PARTIALLY SUPPORTED'
assert 'VERDICT D94 '+verdict+' ' in lines[-1]
print('registered verdict and non-overlapping comparators',lines[-1])
for path in ['brief.md','index_line.txt']:
    txt=Path(path).read_text(encoding='utf8')
    if path=='brief.md':
        assert txt.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        for key in ['## Verified','## What it means','## Open questions']: assert key in txt
    else: assert len(txt.splitlines())==1
    assert verdict in txt
    numbers=set(re.findall(r'[+\-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',txt))
    missing=[x for x in numbers if x not in out]
    assert not missing,(path,missing)
    print('All numeric strings in output.txt:',path,sorted(numbers))
print('PASS — mechanical receipts only; external review remains with dispatcher.')
