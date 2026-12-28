"""D182 statistics. Run dpy summarize.py after dpy analyze.py.
Uses saved double-precision endpoints and resample counts, no model calls.
"""
import sys
sys.dont_write_bytecode=True
import contextlib, math, hashlib, csv, gzip, statistics as st
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
K=199
FAM={'real':1,'A':K,'E':K}
BOOT=400
MARGINS=[0.,.10,.25]
MEAS=Path('measurement.log')
MODEL=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
mean=st.mean
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tsv(p):
    with (gzip.open if p.endswith('.gz') else open)(p,'rt',encoding='utf8') as f:yield from csv.DictReader(f,delimiter='\t')
def save(p,fields,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n');wr.writerow(fields);wr.writerows(rows)
    print('file',p,sha(p))
def logit(v):return math.log(v)-math.log1p(-v)
def ep(row,prefix=''):
    p=[float(row[prefix+k]) for k in ('H_P','H_L','N_P','N_L')];assert all(0<z<1 for z in p)
    return SimpleNamespace(p=p,h=logit(p[0])-logit(p[1]),n=logit(p[2])-logit(p[3]))
def eligible(e,d):return min(abs(e.h),abs(e.n))>=d and min(abs(e.h),abs(e.n))>1e-10
def event(e,d):
    if not eligible(e,d) or e.h*e.n>=0:return 0
    return 1 if e.h>0 else -1

def quantile(vals,x):
    v=sorted(vals);t=x*(len(v)-1);l=math.floor(t);return v[l]+(t-l)*(v[math.ceil(t)]-v[l])
def central(v):return quantile(v,.025),quantile(v,.975)
def ci(v):
    a,b=central(v);return f'[{a:.2f}, {b:.2f}]'
def binom_ci(k,n):
    # Clopper-Pearson limits on the generating exceedance probability, not on plus-one p.
    def invert(k,x):
        lo=0.;hi=1.
        for _ in range(60):
            p=(lo+hi)/2
            cdf=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
            if cdf>x:lo=p
            else:hi=p
        return (lo+hi)/2
    return (0. if k==0 else invert(k-1,.975),1. if k==n else invert(k,.025))
def ratio(x,y):return 'NA' if y==0 else f'{x/y:.2%}'

def read():
    log=MEAS.read_text();assert log.endswith('MEASUREMENT GATES PASS, weights and preregistration unchanged.\n')
    assert sha(MODEL)==PIN and sha('PREREG.md') in log and sha('analyze.py') in log
    for p in ('geometry.tsv','pool.tsv','sites.tsv','holdout.jsonl','splits.tsv.gz','resamples.tsv','poem.txt'):
        assert sha(p) in log,p
    print(log,end='');print('Statistics sha256',sha('summarize.py'),'measurement log',sha(MEAS))
    print('Reproduction in this folder: dispatcher/dpy analyze.py then dispatcher/dpy summarize.py')
    pool={r['pair']:r for r in tsv('pool.tsv')};allq=list(pool);q=allq[:-1]
    assert len(q)==48 and allq[-1]=='歲月'
    data={r:{f:[{} for _ in range(n)] for f,n in FAM.items()} for r in ('bare','full')}
    for row in tsv('splits.tsv.gz'):
        for readout in data:
            item=data[readout][row['family']][int(row['panel'])];s=row['pair'];assert s not in item
            item[s]=ep(row,readout+'_')
    for banks in data.values():
        for draws in banks.values():assert all(list(p)==allq for p in draws)
    return q,data,pool

def stats(panel,q,d):
    e=[panel[s] for s in q];v=[event(z,d) for z in e];f=v.count(1);r=v.count(-1)
    counts=Counter(s[0] for s in q);ns=[k for k,s in enumerate(q) if s[0]!=s[1]]
    cw=sum(abs(a)/counts[s[0]] for s,a in zip(q,v))/len(counts)
    return SimpleNamespace(t=f+r,f=f,r=r,ok=sum(eligible(z,d) for z in e),ns=sum(abs(v[k]) for k in ns),
          nw=len(ns),cw=cw,hh=sum(z.h>1e-10 for z in e),nn=sum(z.n>1e-10 for z in e),
          pl=[mean(t) for t in zip(*(z.p for z in e))],eq=[s for s,a in zip(q,v) if a==1],rev=[s for s,a in zip(q,v) if a==-1])

def real(label,panel,q,d):
    o=stats(panel,q,d)
    print('OBS',label,f'margin={d:.2f}',f'T={o.t}/{len(q)}',ratio(o.t,len(q)),f'F={o.f} R={o.r}',f'eligible={o.t}/{o.ok}',f'nonself={o.ns}/{o.nw}','cue-balanced',f'{o.cw:.2%}','F:', ' '.join(o.eq) or 'none','R:', ' '.join(o.rev) or 'none')
    if d==.10:
        print('  Actual P wins H N',o.hh,o.nn,'of',len(q),'mean pair P(target) H_P H_L N_P N_L',*[f'{z:.4%}' for z in o.pl])
    return o

def compare(label,fam,o,draws,d,n):
    t=[p.t for p in draws];F=sum(p.f for p in draws);R=sum(p.r for p in draws);A=sum(p.ok for p in draws);T=F+R
    k=sum(v>=o.t for v in t);p=(k+1)/(K+1);a,b=central(t);close=bool(a<=o.t<=b and abs(T-o.t*K)<=2*K)
    enriched=(1+k)*80<=(K+1) and o.t*K>T
    print('REF',label,fam,f'margin={d:.2f}',f'actual={o.t}/{n}','null mean',f'{mean(t):.3f}/{n}',ratio(T,n*K),'95% range',ci(t),'MCSE',f'{st.stdev(t)/math.sqrt(K):.3f}',f'diff={o.t-mean(t):+.3f} ({100*(o.t-mean(t))/n:+.2f}pp)',f'>=actual {k}/{K}',f'p+1={p:.3f}')
    print('  F R pooled',F,R,'mean',f'{F/K:.3f}',f'{R/K:.3f}',f'F/T={F}/{T}',ratio(F,T),'eligible pooled',f'{T}/{A}',ratio(T,A),'nonself',f'{sum(p.ns for p in draws)/K:.3f}/{o.nw}','cue-balanced',f'{mean(p.cw for p in draws):.2%}')
    if d!=.10:return
    cp=binom_ci(k,K);forward=T>=50 and 5*F>=4*T;nonzero=sum(v>0 for v in t);oneway=sum(v.f>0 and v.r==0 for v in draws);joint=sum(v.f>=o.f and v.r<=o.r for v in draws)
    critical=next((x for x in range(n+2) if (1+sum(v>=x for v in t))*80<=K+1),n+1)
    loo=sum(sum(v>=x for v in t)*80<=K for x in t)
    print('  marginal 95% Clopper-Pearson on exceedance chance',f'[{cp[0]:.5f}, {cp[1]:.5f}]','critical T',critical,'excess',enriched,'rate mimic',close)
    print('  direction >=80%:',forward if T>=50 else 'insufficient','F only | nonempty',f'{oneway}/{nonzero}',ratio(oneway,nonzero),'empty',K-nonzero,'>=actual F while <=actual R',f'{joint}/{K}',f'mean net={(F-R)/K:.3f}')
    print('  P wins H N',f'{mean(v.hh for v in draws):.3f}',f'{mean(v.nn for v in draws):.3f}','of',n,'mean pair P(target) H_P H_L N_P N_L',*[f'{mean(x):.4%}' for x in zip(*(v.pl for v in draws))])
    print('  sensitivity (not model power) >= critical if +4 / +8 capped',*[f'{sum(min(n,x+add)>=critical for x in t)}/{K}' for add in [4,8]],'leave-one-out null passes',f'{loo}/{K}')
    print('  histogram',sorted(Counter(t).items()))
    return enriched,close,forward if T>=50 else None

def bootstrap():
    res={f:[[] for i in range(BOOT)] for f in FAM}
    for r in tsv('resamples.tsv'):
        out=res[r['family']][int(r['replicate'])];assert len(out)==int(r['panel']);out.append(int(r['F'])+int(r['R']))
    for fam,panels in res.items():assert all(len(v)==FAM[fam] for v in panels)
    obs=[r[0] for r in res['real']]
    print('STABILITY sampled full T actual, 400 paired poem resamples: mean',f'{mean(obs):.3f}','central 95%',ci(obs),'histogram',sorted(Counter(obs).items()))
    for fam in ['A','E']:
        delta=[a-mean(r) for a,r in zip(obs,res[fam])]
        print('STABILITY sampled full real-minus-mean',fam,'mean',f'{mean(delta):+.3f}','central 95%',ci(delta),'positive',f'{sum(v>0 for v in delta)}/{BOOT}')

def run():
    q,data,rows=read();unsub={s:ep(r) for s,r in rows.items()}
    print('Conventions: P projected/longer; L individual/shorter. H held vs N native; F = P to L, R = L to P, T = F + R. Probabilities are untempered, unmasked, logit of site mean. Margins in nats.')
    print('A all, E empirical. 199 random panels per control with matched sites; 95% ranges use linear quantiles. Primary 0.10; 4 upper-tail comparisons cutoff 0.0125 (add-one minimum 0.005).')
    geom={r['cue']:r for r in tsv('geometry.tsv')};old=list(tsv('../20261227-burn-D113/trace.tsv'))[:len(q)];assert [r['pair'] for r in old]==q
    oldf={s:ep(r) for s,r in zip(q,old)};crit={};outrows=[]
    for m in MARGINS:
        real('full_all_opportunities',unsub,q,m)
    for mode,families in data.items():
        for m in MARGINS:
            actual=real(mode,families['real'][0],q,m)
            for family,panels in families.items():
                values=[stats(v,q,m) for v in panels]
                if m==.10:
                    for k,v in enumerate(values):outrows.append([mode,family,k,v.t,v.f,v.r,v.ok,v.ns,v.cw,v.hh,v.nn,*v.pl])
                if family=='real':continue
                result=compare(mode,family,actual,values,m,len(q))
                if m==.1:crit[mode,family]=result
    save('counts.tsv',['mode','family','panel','T','F','R','eligible','nonself','cue_balanced_rate','P_Hwin','P_Nwin','H_P','H_L','N_P','N_L'],outrows)
    print('Matched real clear vs archive and all opportunities, full:')
    def changes(base,next):
        print('  same direction flips', ' '.join(s for s in q if event(base[s],.1)!=0 and event(base[s],.1)==event(next[s],.1)) or 'none',
              'lost', ' '.join(s for s in q if event(base[s],.1) and not event(next[s],.1)) or 'none',
              'added',' '.join(s for s in q if event(next[s],.1) and not event(base[s],.1)) or 'none',
              'opposite', ' '.join(s for s in q if event(next[s],.1)*event(base[s],.1)<0) or 'none')
    full=data['full']['real'][0]
    print('archive -> all');changes(oldf,unsub);print('all -> paired');changes(unsub,full);print('archive -> paired');changes(oldf,full)
    for family in FAM:
        both=[];same=[]
        for b,f in zip(data['bare'][family],data['full'][family]):
            codes=[event(b[s],.10)*event(f[s],.10) for s in q];both.append(sum(abs(x) for x in codes));same.append(codes.count(1))
        print('Overlap clear',family,'mean both',f'{mean(both):.3f}','mean same direction',f'{mean(same):.3f}')
    bootstrap()
    print('ROW detail: signed gaps H,N in nats. A,E entries are F/R counts of 199 panels. 歲月 separate.')
    for s,r in rows.items():
        g=geom[s[0]];u=unsub[s]
        print('ROW',s,'sites matched/all',r['selected']+'/'+r['all'],'poems',r['selected_pages']+'/'+r['all_pages'],'intact bare/full_matched/full_all',*[f'{float(r[k]):.4%}' for k in ('bare_intact','full_selected_intact','full_pool_intact')],'gain P L',*[f'{float(g[k]):.4f}' for k in ('gainP','gainL')])
        for mode,banks in data.items():
            v=banks['real'][0][s]
            print(' ',mode,s,'H_P H_L N_P N_L',*[f'{x:.4%}' for x in v.p],f'H={v.h:+.4f} N={v.n:+.4f}','clear',event(v,.1),end='')
            for fam in ('A','E'):
                codes=[event(x[s],.1) for x in banks[fam]]
                print(' ',fam,f'{codes.count(1)}/{codes.count(-1)}','mean',*[f'{mean(x[s].p[j] for x in banks[fam]):.4%}' for j in range(4)],end='')
            print()
        print('  pool',s,'H_P H_L N_P N_L',*[f'{x:.4%}' for x in u.p],f'H={u.h:+.4f} N={u.n:+.4f}','clear',event(u,.1))
    votes=sum(all(crit[mode,fam][0] for fam in ('A','E')) for mode in data)
    print('PRIMARY rate prediction',('REFUTED','PARTIAL','SUPPORTED')[votes],f'{votes}/2 readouts beat both families. Close mean+range mimics',sum(r[1] for r in crit.values()),'of 4. Direction prediction',sum(r[2] is True for r in crit.values()),'of 4; insufficient',sum(r[2] is None for r in crit.values()))
    print('D182 checks',crit)
    assert sha(MODEL)==PIN and sha('PREREG.md') in MEAS.read_text()
    print('End weights sha256',sha(MODEL),'PREREG sha256',sha('PREREG.md'))
    print('GATES PASS. D182 done.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f,contextlib.redirect_stdout(f):run()
