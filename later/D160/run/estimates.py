"""D160: contrasts on matched 4-seed Latin squares. Standard library only."""
from collections import defaultdict,Counter
from math import sqrt
from statistics import mean,variance
import random
Q=2332/5702
B=20000
TARGET=-19/240

def intervals(samples,w=(1-Q,Q)):
    # Two disjoint samples of scalar quartet means; identical weights for the SE.
    v=sum(z*mean(s) for s,z in zip(samples,w) if z)
    se=sqrt(sum(z*z*variance(s)/len(s) for s,z in zip(samples,w) if z))
    return v,v-1.96*se,v+1.96*se,se

def fmt(t,scale=100):
    v,l,r,se=t
    return f'{v*scale:+.2f} [{l*scale:+.2f}, {r*scale:+.2f}] SE={se*scale:.3f}' if scale==100 else f'{v:+.4f} [{l:+.4f}, {r:+.4f}] SE={se:.5f}'

def boot(groups,w=(1-Q,Q),n=B,seed=16027):
    rnd=random.Random(seed);terms=[(s,z/len(s)) for s,z in zip(groups,w) if z]
    vals=sorted(sum(sum(rnd.choices(a,k=len(a)))*z for a,z in terms) for _ in range(n))
    def quant(p):
        j=p*(n-1);i=int(j);return vals[i]+(vals[i+1]-vals[i])*(j-i)
    return f'[{100*quant(.025):+.2f}, {100*quant(.975):+.2f}]'

def sharp(z):
    # H=0: each quartet's U/P swap is allowed by the symbol permutation and
    # changes no text. Sign inversion for the summed DID, dynamic programming.
    counters=Counter({0:1});values=[round(v*4) for v in z]
    assert all(abs(v*4-r)<1e-9 for v,r in zip(z,values))
    for v in values:
        temp=Counter()
        for score,n in counters.items():temp[score+v]+=n;temp[score-v]+=n
        counters=temp
    assert counters.total()==2**len(values)
    return sum(n for s,n in counters.items() if abs(s)>=abs(sum(values)))/counters.total()

def contrasts(y,flags):
    su,sp,fu,fp=y
    s=sp-su;f=fp-fu;st=s*flags[0];ft=f*flags[1]
    return dict(SU=su,SP=sp,FU=fu,FP=fp,Ug=fu-su,Pg=fp-sp,S=s,F=f,D=f-s,
                S0=st,F0=ft,D0=ft-st,Uacc=(su+fu)/2,Pacc=(sp+fp)/2,
                A=(s+f)/2,A0=(st+ft)/2)

def group(rows,metric,role,clean=False):
    cell=role+'q';by=defaultdict(list)
    for x in rows:
        by[x['h'],x[cell]].append(x)
    out=[]
    for h in [0,1]:
        stats=defaultdict(list);seen=set()
        for k,rr in sorted(by.items()):
            if k[0]!=h:continue
            if clean and not all(all(z[role+'ok']) for z in rr):continue
            if not all(all(v is not None for v in z[role]) for z in rr):continue
            assert len(rr)==4
            temp=[]
            for t in rr:
                assert t['seed'] not in seen;seen.add(t['seed'])
                temp.append(contrasts(t[metric],t['flags']))
            for z in temp[0]:stats[z].append(sum(x[z] for x in temp)/4)
        out.append(stats)
    return {k:[s[k] for s in out] for k in out[0]}

def mainstats(stats,leak=False,secondary=False,scale=100):
    if leak:keys=['SU','SP','FU','FP','Uacc','Pacc','A','A0']
    elif secondary:keys=['D','D0']
    else:keys=['SU','SP','FU','FP','Ug','Pg','S','F','D','S0','F0','D0']
    for label,w in [('H0',(1,0)),('H1',(0,1)),('frame',(1-Q,Q))]:
        for k in keys:
            if label=='H0' and k.endswith('0'):continue
            print(f'  {label:6s} {k:5s} {fmt(intervals(stats[k],w),scale)}')

def verdict(t):
    x,lo,hi,se=t
    direction='SUPPORTED' if hi<0 else ('REFUTED' if lo>0 else 'UNRESOLVED')
    size='excludes old magnitude in predicted direction' if lo>TARGET else 'larger negative' if hi<TARGET else 'old magnitude still compatible'
    return direction,size

def reader_contrast(rows,metric,role,readers):
    # For samples with one reader held out, take differences of cell means.
    # Weight restricted effects by fraction eligible for an actual sign change.
    out=defaultdict(float);ids=role+'reader'
    for h,w in enumerate((1-Q,Q)):
        rh=[x for x in rows if x['h']==h and all(v is not None for v in x[role])]
        def avg(c,affected=False):
            vals=[x[metric][c] for x in rh if x[ids][c] in readers and (not affected or x['flags'][c//2])]
            return mean(vals) if vals else float('nan')
        yy=[avg(c) for c in range(4)]
        for k,v in contrasts(yy,[1,1]).items():out[k]+=w*v
        if h:
            ap=[]
            for a in (0,1):
                n=sum(x['flags'][a] for x in rh)
                ap.append(n/len(rh)*(avg(2*a+1,True)-avg(2*a,True)) if n else 0.)
            out['restricted_did']=w*(ap[1]-ap[0]);out['restricted_acc']=w*(ap[0]+ap[1])/2
    return out

def sessions(rows,metric,role):
    for j in range(4):
        a=reader_contrast(rows,metric,role,{j});b=reader_contrast(rows,metric,role,set(range(4))-{j})
        keys=('Uacc','Pacc','A','restricted_acc') if role=='guess' else ('Ug','Pg','D','restricted_did')
        def line(d):return ' '.join(f'{k}:{100*d[k]:+.2f}' for k in keys)
        print(f'  {role} {j+1} only {line(a)} | drop {j+1} {line(b)}')

def placebo(rows):
    # Ratio and cluster delta-method interval on H1 identical arms.
    for a in (0,1):
        d=defaultdict(list)
        for x in rows:
            if x['h']==1:d[x['gradeq']].append(x)
        for want in (0,1):
            vals=[]
            for j,rr in sorted(d.items()):
                if not all(all(v is not None for v in z['grade']) for z in rr):continue
                sub=[t for t in rr if t['flags'][a]==want]
                vals.append([sum(x['top'][i] for x in sub) for i in [2*a,2*a+1]]+[len(sub)])
            u,p,n=map(sum,zip(*vals))
            if not n:print('empty arm/status',a,want);continue
            x=(p-u)/n;se=sqrt(variance([y-z-x*t for z,y,t in vals])*len(vals))/n
            print('  H1','stock' if a==0 else 'fork','changed' if want else 'identical',f'union {u}/{n} preserve {p}/{n} diff',fmt((x,x-1.96*se,x+1.96*se,se)))
