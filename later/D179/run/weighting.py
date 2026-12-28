"""D179. Extra sensitivity only, after dpy analyze.py; no model calls."""
from pathlib import Path
from collections import Counter,defaultdict
from math import fsum,sqrt
from hashlib import sha256
import csv

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

tab='prefixes.tsv'
receipt=Path('output.txt')
assert digest(tab)=='6a096f606424ff12397fbbfbbff832acff512b16695133f9746bb1b7bd0a1b19'
assert Path.cwd()==Path(__file__).resolve().parent
assert receipt.read_text().rstrip().endswith('plans, code, text, weights and registration unchanged.')
with open(tab, newline='') as fp:
    rows=[r for r in csv.DictReader(fp,delimiter='\t') if int(r['k'])>=1]
count=Counter(r['seed'] for r in rows)
size=len(count)
assert (len(rows),size)==(4557,1669)
body=[]
def write(*a): body.append(' '.join(map(str,a)))
write('\nPOST HOC ONLY — D179 equal total weight per contributing poem, same rows. No new model call.')
write('Prior block sha256',digest(receipt),'weighting.py sha256',digest('weighting.py'),'POSTHOC.md sha256',digest('POSTHOC.md'))
write('Rows',len(rows),'poems',size,'nominal 95% poem cluster intervals. Shift is per-poem minus per-prefix.')

def estimate(vals,per_poem):
    w=[1/(size*count[r['seed']]) if per_poem else 1/len(rows) for r in rows]
    assert abs(fsum(w)-1)<1e-12
    mean=fsum(p*v for p,v in zip(w,vals,strict=True))
    inf=defaultdict(float)
    for r,p,v in zip(rows,w,vals,strict=True): inf[r['seed']]+=p*(v-mean)
    assert abs(fsum(inf.values()))<1e-12
    return mean,inf

def ci(m,f):
    # Same finite correction as the preregistered calculation, including noncontributors' zero influence.
    h=1.959963984540054*sqrt(fsum(v*v for v in f.values())*2560/2559)
    return f'{m:+.5f} [{m-h:+.5f}, {m+h:+.5f}]'

def summarise(label,values):
    a,fa=estimate(values,False); b,fb=estimate(values,True)
    write('posthoc',label,'per-prefix',ci(a,fa),'per-poem',ci(b,fb),'shift',ci(b-a,{s:fb[s]-fa[s] for s in count}))
    return a,b

for label in ('Dnew','Dold','raw_N','raw_B','sample_S','sample_N','sample_O','sample_B'):
    a,b=summarise(label,[float(r[label]) for r in rows])
    if label=='sample_N': anchor,alternative=a,b
for mode in ('raw','sample'):
    summarise(mode+'_N-B',[float(r[mode+'_N'])-float(r[mode+'_B']) for r in rows])

comp=within=0.
for k in (1,2,3,4):
    block=[r for r in rows if min(int(r['k']),4)==k]
    share=len(block)/len(rows)
    w=[1/(size*count[r['seed']]) for r in block]
    altshare=fsum(w)
    native=fsum(float(r['sample_N']) for r in block)/len(block)
    equal=fsum(float(r['sample_N'])*v for r,v in zip(block,w,strict=True))/altshare
    comp+=(altshare-share)*native
    within+=altshare*(equal-native)
    write('posthoc k',k if k!=4 else '4+', 'prefix share %.3f%% reweighted share %.3f%% sample N mean %+.5f -> %+.5f'%(share*100,altshare*100,native,equal))
assert abs(altshare)>0 and abs(comp+within-(alternative-anchor))<1e-12
write('posthoc sample N shift pp = composition %+.5f plus within-slice %+.5f total %+.5f'%(comp,within,comp+within))
write('End post hoc. Registered verdict unchanged.')
block='\n'.join(body)+'\n'
with receipt.open('a',encoding='utf8') as output: output.write(block)
print(block)
