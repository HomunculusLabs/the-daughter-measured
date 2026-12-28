"""Post-run display and bookkeeping checks. No inference changes. Invoke via dpy after analyze.py."""
import sys
sys.dont_write_bytecode=True
import json, csv, gzip, math, hashlib, re
from collections import defaultdict, Counter
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path('output.txt').read_text().split('=== Display and row checks ===')[0]
assert 'PASS gates on numerics and provenance' in base
lines=[]
def echo(*args): lines.append(' '.join(map(str,args)))
def pct(n,d): return '%.3f%%'%(100*n/d)
ci={}; levels={}
for row in base.splitlines():
    if row.startswith('CI ') and '[' in row:
        _,bank,label,path,key,rest=row.split(' ',5)
        ci[bank,label,path,key]=list(map(float,re.findall(r'-?\d+\.\d+',rest.split('MDE')[0])))
    if row.startswith('LEV '):
        _,bank,label,n,arm,path,don,*vals=row.split()
        levels[bank,label,arm,path,don]=list(map(float,vals))
def reportci(bank,label,path,measure,ds):
    raw=ci[bank,label,path,measure]
    if ds:
        for e,v in zip(ds,raw[::3]): assert abs(e-v)<5.1e-8,(measure,e,v)
    if measure in ('loss','raw','kl'): return
    echo('pp',bank,label,path,measure,*['%.3f [%.3f, %.3f]'%tuple(100*x for x in raw[i:i+3]) for i in (0,3,6)])

echo('=== Display and row checks ===')
echo('Percent of queries or percentage points (pp ON, OFF, OFF-minus-ON); intervals are display conversions of the rounded 99% results above.')
echo('D173 with D104 motivation, D09-repl convention, L0H0+L1H0; H repeated Han, S signs, R >=2 covered Han followers in H. Recipient ~ plus 80, temperature 0.85, t=20..79; direct uses 64 of 128 coords; coverage not holdout truth.')
rows=[json.loads(l)[1] for l in open('recipient.jsonl')]
for bank in ('A','B'):
    for suffix in ['queries','matches','clusters']:
        fn=f'{bank}-{suffix}.tsv.gz'; assert sha(fn) in base
    counts=defaultdict(Counter); cohorts=defaultdict(set); total=0; first=None
    with gzip.open(bank+'-queries.tsv.gz','rt') as f:
        for z in csv.DictReader(f,delimiter='\t'):
            i=int(z['r']); t=int(z['t']); x=rows[i]; y=int(z['y']); cue=int(z['cue']); total+=1
            assert x[t+1]==y and x[t]==cue
            match=[j+1 for j in range(t) if x[j]==cue]; assert match and len(match)==int(z['match'])
            assert int(z['followers'])==len(set(x[j] for j in match if j<t))
            yes=int(z['covered'])>0; han=z['han']=='True'; race=z['R']=='True'
            assert race==(han and int(z['coveredHan'])>=2)
            labs=['all','Han' if han else 'sign']
            if yes: labs.append('H' if han else 'S')
            if race: labs.append('R')
            delta={'n':1,'hist':int(z['hist']),'pairs':int(z['covered']),'covered':int(yes)}
            for arm in ['on','off']:
                pref=arm+'.'; b=pref+'base.'; s=pref+'joint.same.'; d=pref+'joint.diff.'
                for k in (b,s,d):
                    assert int(z[k+'slot'])<=t and x[int(z[k+'slot'])]==int(z[k+'slotid'])
                    assert (int(z[k+'slot']) in match)==(z[k+'hit']=='True')
                    delta[k+'hit']=int(z[k+'hit']=='True')
                    for stat in ['gate','mass','next','raw','loss','kl']: delta[k+stat]=float(z[k+stat])
                for k in (s,d):
                    flip=z[k+'win']!=z[b+'win']; move=z[k+'slot']!=z[b+'slot']
                    delta[k+'flip']=int(flip)
                    delta[k+'finalFlip']=int(z[k+'final']!=z[b+'final'])
                    delta[k+'raceFlip']=int(flip and z[k+'winRace']==z[b+'winRace']=='True')
                    delta[k+'staticSlotFlip']=int(flip and not move)
                    delta[k+'moveOnly']=int(move and not flip)
                witness=delta[d+'raceFlip'] and not delta[s+'flip']
                delta[pref+'witness']=int(witness)
                delta[pref+'witnessStableSlot']=int(witness and z[d+'slot']==z[s+'slot']==z[b+'slot'])
                if race and first is None and arm=='on' and witness: first=(i,t)
            for key in labs:
                counts[key].update(delta); cohorts[key].add(i)
    assert total==sum(len([t for t in range(20,80) if row[t] in row[:t]]) for row in rows)
    echo(bank,'first R witness row, t',first,'total repeats',total)
    for label in ['all','Han','sign','H','S','R']:
        c=counts[label]; n=c['n']
        echo(bank,label,'queries',n,'pages',len(cohorts[label]),'coverage',f"{c['covered']}/{n}",pct(c['covered'],n),'match exposures',f"{c['pairs']}/{c['hist']}",pct(c['pairs'],c['hist']))
        if label in ('Han','sign'): continue
        for arm in ['on','off']:
            p=arm+'.'; b=p+'base.'; s=p+'joint.same.'; d=p+'joint.diff.'
            for fld in ['hit','gate','mass','next','flip','finalFlip','raceFlip']:
                echo('rate',bank,label,arm,fld,*[f'{c[k+fld]}/{n} '+pct(c[k+fld],n) if fld in ('hit','flip','finalFlip','raceFlip') else pct(c[k+fld],n) for k in ((s,d) if fld.endswith('lip') else (b,s,d))])
            echo('loss',bank,label,arm,'base/same/different',*[f"{c[k+'loss']/n:.6f}" for k in (b,s,d)])
            echo('exploratory decomposition',bank,label,arm,'same/diff vs own base: pooled changed with slot stationary',c[s+'staticSlotFlip'],c[d+'staticSlotFlip'],'slot moved without pooled change',c[s+'moveOnly'],c[d+'moveOnly'],'local Han race witnesses',c[p+'witness'],'of which slot stayed in all three',c[p+'witnessStableSlot'])
            for k,path,don in [(b,'base','-'),(s,'joint','same'),(d,'joint','diff')]:
                for fld,j in [('hit',0),('gate',2),('mass',3),('next',5),('raw',7),('loss',8),('kl',9)]:
                    assert abs(c[k+fld]/n-levels[bank,label,arm,path,don][j])<5.1e-8
        for fld in ['flip','hit','gate','mass','loss','raw','kl','next','finalFlip']+(['raceFlip'] if label in ('H','R') else []):
            est=[(c[arm+'.joint.diff.'+fld]-c[arm+'.joint.same.'+fld])/n*(-1 if fld in ('hit','gate','mass','next') else 1) for arm in ['on','off']]
            reportci(bank,label,'joint',fld,est+[est[1]-est[0]])
        if bank=='A' and label=='H':
            for fld in ['jmass','jnext','tv']:
                reportci(bank,label,'joint',fld,None)
            for path in ['L0','L1','all']:
                for fld in ['flip','hit']: reportci(bank,label,path,fld,None)
echo('All row counts, slot membership, saved primary aggregates and contrasts checked; columns for rate are Base/Same/Different or Same/Different for flips.')
echo('display.py sha256',sha('display.py'))
Path('output.txt').write_text(base+'\n'.join(lines)+'\n')
print(lines[-2]); print('Display lines',len(lines))
