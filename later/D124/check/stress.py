"""Optional post-replication stress checks, do not change the preregistered decision.
Run once with dpy after analyze.py. No additional model calls or sample selection for the main study.
"""
import sys
sys.dont_write_bytecode=True
from stock import src,Path,digest,weights,expected,torch as t
from rebuild import suffix
from collections import defaultdict
from statistics import mean
import csv,contextlib,json,datetime
assert Path.cwd()==Path(__file__).resolve().parent and Path.cwd().name=='20261227-burn-D124-v'
assert digest(src/'trace.tsv')=='156a066fecd222f173958f03d8984c9ee302db9e1741557bfba67deec2f30977'
assert Path('output.txt').read_text().endswith('All source artifacts unchanged; D124-v numerical and design audit passed.\n')
rows=defaultdict(lambda:defaultdict(list))
with open(src/'trace.tsv',newline='') as f:
    for r in csv.DictReader(f,delimiter='\t'):rows[int(r['seed'])][r['panel']].append(r)

def sham_clean(r):
    x=list(json.loads(r['prefix_json']));x[-1]=r['terminal']
    p,q,i,j=(int(r[k]) for k in ('p','q','i','j'))
    x[p+1]=x[q+1]=r['winner'];x[i]=x[j]=r['other']
    a=''.join(x);x[p+1],x[i]=x[i],x[p+1];v=''.join(x)
    return a.count(a[-1])==3 and suffix(a)==suffix(v)

study=[];strict=[];cues=[]
for seed,by_panel in rows.items():
    a=by_panel['main'];b=by_panel['sham'];cues.append(a[0]['terminal'])
    main=[mean(float(item[k]) for item in a) for k in ('dg','dH','HL')]
    sham=mean(float(item['dg']) for item in b)
    study.append(main+[main[0]-sham])
    strict.append(all(map(sham_clean,b)))
t.set_num_threads(1)
x=t.tensor(study,dtype=t.float64)*100
keys=['dg','dH','HL','net.dg']
assert x.shape==(512,4)

def boot(y,gen):
    # Draw straight from rows; local generator, mean after averaging orientations.
    return t.cat([y[t.randint(len(y),(1000,len(y)),generator=gen)].mean(1) for _ in range(20)])

def summarize(name,y):
    z=boot(y,gen)
    lo,hi=t.quantile(z,t.tensor([.025,.975],dtype=t.float64),dim=0)
    print(name,'templates',len(y),'mean [95% paired interval] pp')
    for j,k in enumerate(keys):print(f'{k} {y[:,j].mean():+.5f} [{lo[j]:+.5f}, {hi[j]:+.5f}]')
    return z

with open('output.txt','a',encoding='utf8') as f,contextlib.redirect_stdout(f):
    print('Post-replication verifier stress checks (not a new preregistered test).',datetime.datetime.now().astimezone().isoformat())
    gen=t.Generator().manual_seed(12488901)
    print('Independent bootstrap RNG seed 12488901, 20000 resamples per panel. Stress only; worker 4000-resample result governs.')
    z=summarize('All',x)
    print('Resamples at or above +0.5000 pp H and HL',int((z[:,1]>=.5).sum()),int((z[:,2]>=.5).sum()),'of',len(z))
    summarize('Both shams have exactly two old hits and unchanged suffix counts',x[strict])
    dropped=t.stack([x[[c!=leave for c in cues]].mean(0) for leave in sorted(set(cues))])
    print('Drop one cue type at a time: range of retained point estimates only, not CIs; cue types',len(dropped))
    for j,k in enumerate(keys):print(f'{k} {dropped[:,j].min():+.5f} to {dropped[:,j].max():+.5f} pp')
    print('Weights at stress end',digest(weights));assert digest(weights)==expected
print('Supplementary checks recorded.')
