"""dpy check_stats.py after check_model.py; independent refits and paired reductions.
Read the saved masses (checked against a separate stock scoring method by check_model.py).
Use the same resample indices, not the worker's code. Test each point and both endpoints.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip,contextlib,traceback,re,math,collections
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
D=Path('../20261227-burn-D177'); A=Path('../20261227-burn-D107'); REF=(D/'output.txt').read_text().splitlines(); EXPECT=set(REF)
N=2000; rng=t.Generator().manual_seed(17705); hits=[]
def same(line):
    if line not in EXPECT:
        cand=[v for v in REF if v.startswith(line.partition(':')[0]+':')]
        raise ValueError((line,cand))
    print('D177/output.txt:%d reproduced'% (REF.index(line)+1),line); hits.append(line)
def stats(name,z,percent=False):
    assert z.shape==(N+1,) and t.isfinite(z).all()
    v=z[0].item(); l,h=t.quantile(z[1:],t.tensor([.025,.975])).tolist()
    same(f'{name}: {v:.7f} [{l:.7f}, {h:.7f}]')
    if percent:
        w,x,y=[float(f'{i:.7f}') for i in (v,l,h)]; same(f'{name} (%): {w:.2%} [{x:.2%}, {y:.2%}]')
        assert (f'{v:.2%}',f'{l:.2%}',f'{h:.2%}')==(f'{w:.2%}',f'{x:.2%}',f'{y:.2%}')
    return (v,l,h)

def tsv(source,name):
    with gzip.open(source/(name+'.tsv.gz'),'rt') as f:
        h=next(f).strip().split('\t'); mat=t.tensor([list(map(float,line.split())) for line in f]); assert mat.size(1)==len(h)
    return dict(zip(h,mat.T))

def d107():
    # Dictionary implementation, independent of the batched tensor refits.
    texts=gzip.decompress((A/'prefixes.txt.gz').read_bytes()).decode().splitlines()
    def read(tag):
        with gzip.open(A/(tag+'.tsv.gz'),'rt') as f:
            next(f)
            for s in f:
                a=s.split('\t'); seed,c,j,k=map(int,a[1:5]); st=texts[seed-1071227001]; assert j-c==k
                yield min(10,k),st[j-1],st[c],float(a[9]),float(a[10])
    bins=collections.defaultdict(lambda:[0.,0.,0]);
    for d,prev,cue,m,x in read('fit'):
        for key in ((d,), (d,0,prev), (d,1,cue)):
            b=bins[key]; b[0]+=m; b[1]+=x; b[2]+=1
    sums=t.zeros(2,4,2)
    for i,(d,prev,cue,m,x) in enumerate(read('test')):
        u=sums[i%2]; u[0,0]+=m; u[0,1]+=x
        for k in range(2):
            avg=bins[d,][k]/bins[d,][2]; u[1,k]+=avg
            for y,id in enumerate((prev,cue)):
                a=bins[d,y,id]; u[y+2,k]+=(a[k]+20*avg)/(a[2]+20)
    pen,fin=(sums[:,:,0]/sums[:,:,1]).log(); z=fin-pen
    row=' '.join(f'{p:.7f}' for p in [z[0].exp(),z[1].exp(),z[2]/z[0],z[3]/z[0]])
    same('GATE old D107 rows only: actual ratio, lag-only, Pprev/D, Pcue/D '+row)
    old=(A/'output.txt').read_text()
    for nm,val in zip(('test sound ratio:','lag-only forecast ratio:','lag+previous token P/D','lag+cue P/D'),row.split()): assert f'{nm} {val}' in old

def multiplicity(draws,n):
    a=draws+t.arange(len(draws))[:,None]*n
    return t.bincount(a.flatten(),minlength=len(draws)*n).view(-1,n).double()
def counts(ids,weights,k):
    a=t.arange(len(weights))[:,None]*k+ids[None,:]
    return t.bincount(a.flatten(),weights=weights.flatten(),minlength=k*len(weights)).view(-1,k)

def forecasts():
    f=tsv(D,'fit'); ev=tsv(D,'test'); nfit=int(f['page'].max())+1; ntest=len(ev['page'])//2
    pages=f['page'].long(); mats=t.stack((ev['M'],ev['X']),dim=-1).reshape(ntest,4)
    masks={key:ev[key][::2].bool() for key in ['roleE','selectedE','unsupportedE','noStrictE']}
    cuts={'all':t.ones(ntest,dtype=t.bool),'unmatched-E':masks['roleE'] & ~masks['selectedE'],'matched-E':masks['selectedE'],'no-P-support':masks['unsupportedE'],'no-strict-interior':masks['noStrictE']}
    names=['lag','prev','cue','topbin']
    def fields(data):
        l=data['lag'].long().clamp_max(10)-2
        return [l,384*l+data['prev'].long(),384*l+data['cue_id'].long(),10*l+t.floor(data['peak']*10).long()]
    train,evals=fields(f),fields(ev); widths=[1,384,384,10]
    print('Fit',nfit,'poems',len(pages),'nonfinal Han. Test',ntest,'poems. Bins capped at 10; per-cell shrinkage 20 lag mean slots.')
    same('fit interior lag slot counts 2..9 10+ '+str(t.bincount(train[0]).tolist()))
    for nm,a,c,w in zip(names[1:],train[1:],evals[1:],widths[1:]):
        used=t.bincount(a,minlength=9*w)>0; same(f'fit {nm} nonempty {int(used.sum())} of {len(used)}')
        for g,mask in cuts.items():
            absent=~used[c].reshape(ntest,2)[mask]; fin,pen=absent.sum(0).tolist()
            same(f'{g} {nm} unseen final/pen {fin} {pen} of {len(absent)} each; fraction {float(absent.double().mean()):.6f}')
    chunks=[]; groupmask=t.stack(list(cuts.values())).double()
    for start in range(-20,N,20):
        if start==-20:
            fitw,tw=t.ones(1,nfit),t.ones(1,ntest)
        else:
            fitw=multiplicity(t.randint(nfit,(20,nfit),generator=rng),nfit)
            tw=multiplicity(t.randint(ntest,(20,ntest),generator=rng),ntest)
        w=fitw[:,pages]; tst=groupmask.unsqueeze(0)*tw.unsqueeze(1)
        totals=[tst @ mats]
        lagmean=None
        for a,c,width in zip(train,evals,widths):
            n=9*width; pop=counts(a,w,n); raw=t.stack([counts(a,w*f[arm],n) for arm in ('M','X')],-1)
            if lagmean is None:
                assert pop.min()>0
                pred=lagmean=raw/pop[...,None]
            else:
                # shrink toward the running refit for this distance via a residual update
                anchor=lagmean.repeat_interleave(width,dim=1)
                pred=anchor+(raw-anchor*pop[...,None])/(pop[...,None]+20.)
            predpage=pred[:,c].reshape(len(tw),ntest,4)
            totals.append(t.bmm(tst,predpage))
        chunks.append(t.stack(totals,2))
    scores=t.cat(chunks); logs=scores[...,::2].log()-scores[...,1::2].log()
    gap=logs[...,0]-logs[...,1]; assert gap.shape==(N+1,len(cuts),5)
    for i,(tag,mask) in enumerate(cuts.items()):
        n=int(mask.sum()); same(f'FORECAST {tag} n {n} within-poem end/penultimate, original donors')
        avg=ev['peak'].reshape(ntest,2)[mask].mean(0); same(f'{tag} mean peak E P {avg[0]:.7f} {avg[1]:.7f}'); same(f'{tag} mean peaks {avg[0]:.2%} {avg[1]:.2%}')
        d=gap[:,i,0]; p=gap[:,i,2]; adv=p-gap[:,i,3]
        stats(tag+' actual final lift',logs[:,i,0,0].exp()); stats(tag+' actual penultimate lift',logs[:,i,0,1].exp()); stats(tag+' actual ratio',d.exp())
        obs=stats(tag+' D observed log gap',d); assert obs[2]<0
        for j,field in enumerate(names,1):
            pred=gap[:,i,j]; nm=tag+' '+field; stats(nm+' predicted ratio',pred.exp()); vote=stats(nm+' P log gap',pred)
            stats(nm+' residual log D-P',d-pred); stats(nm+' residual ratio',(d-pred).exp()); stats(nm+' share P/D',pred/d,True)
            if field=='prev': prev=vote
        edge=stats(tag+' prev minus cue log forecast',adv); stats(tag+' prev minus cue share',adv/d,True)
        passed=all(x[2]<0 for x in (obs,prev,edge)) and prev[0]/obs[0]>=.30 and edge[0]/obs[0]>=.20
        same(f'forecast gate {tag} {passed} cutoffs 0.30 and 0.20')
        if tag in ('all','unmatched-E'): assert passed
    same('D177 composition verdict all True unmatched-E True')

def boot(arr,g=rng,n=N,bs=50):
    p=len(arr); agg=[arr.mean(0,keepdim=True)]
    for _ in range(0,n,bs):
        chosen=t.randint(p,(bs,p),generator=g)
        w=multiplicity(chosen,p)
        agg.append(w @ arr / p)
    return t.cat(agg)

def panel(tag,rows,main=False):
    v=boot(rows)
    X=v[:,:16:2].log()-v[:,1:16:2].log()
    # Binary axes in file order: sorted profile, label order, source of change.
    a,b,c,d=X[:,0],X[:,1],X[:,6],X[:,7]; gap=a-d; off=b-c
    B=.5*(gap+off); S=.5*(gap-off)
    # Swapping either rank assignment in each fixed score condition.
    rank=(X[:,[0,1,4,5]]-X[:,[2,3,6,7]]).mean(1)
    profile=B-rank
    assert (profile-(X[:,:4]-X[:,4:]).mean(1)).abs().max()<1e-12
    peak=stats(tag+' peak0-peak1',v[:,16]-v[:,17]); same(tag+' mean peaks 0 1 and TV 0 1 '+' '.join(f'{x:.7f}' for x in v[0,16:])); same(f'{tag} mean peaks {v[0,16]:.2%} {v[0,17]:.2%}')
    for k,y in enumerate((a,b,c,d)): stats(f'{tag} lift {k:02b}',y.exp())
    stats(tag+' observed ratio',gap.exp()); obs=stats(tag+' G',gap)
    tests={}
    for desc,val in [('simple baseline changes0',a-c),('simple baseline changes1',b-d),('simple score base0',a-b),('simple score base1',c-d),('interaction',gap-(b-d)-(c-d)),('B baseline',B),('S score change',S),('B-S = exchanged log gap',off),('exchanged ratio',off.exp()),('shape',profile),('labels',rank),('shape-labels',profile-rank)]:
        tests[desc]=stats(tag+' '+desc,val)
    if obs[1]*obs[2]>0:
        for nm,z in zip(('B','S','shape','labels'),(B,S,profile,rank)): stats(tag+' '+nm+'/G',z/gap,True)
    else: same(tag+' G unresolved; no shares')
    if main:
        assert len(rows)>=3000 and obs[2]<0
        side=tests['B-S = exchanged log gap']
        if side[2]<0 and min(float((c-a)[0]),float((d-b)[0]))>0:
            vote='baseline, specifically shape' if max(tests['shape'][2],tests['shape-labels'][2])<0 else 'baseline, not specifically shape by rule'
        elif side[1]>0 and a[0]<b[0] and c[0]<d[0]: vote='score change'
        else: vote='mixed/unresolved'
        same(f'{tag} mechanism verdict: {vote}')
        ctr=off[1:]-off[0]; lo,hi=t.quantile(ctr,t.tensor([.025,.975])).tolist(); pwr=[]
        for alt in (-.002,.002):
            p=1-float(((ctr+alt>=lo)&(ctr+alt<=hi)).sum())/N; pwr.append(p)
            same(f'{tag} B-S location shift {alt:+.3f} sensitivity {p:.2%}')
        same(f'{tag} sensitivity >=80% both ways {min(pwr)>=.80} centered 95% [{lo:.7f}, {hi:.7f}]')
        return vote,peak[1]>0

def transfer(tag,raw,ed):
    same(f'PREDECESSOR {tag} pairs {len(ed)} different Han immediately preceding, native baselines held fixed')
    agg=boot(t.cat((raw[:,:4],raw[:,12:16],ed),dim=1)); Y=agg[:,::2].log()-agg[:,1::2].log()
    contrib=(Y[:,::2]-Y[:,1::2]).view(-1,2,2).mean(-1)
    s,z=contrib.T; stats(tag+' pre-edit S',s); stats(tag+' swapped-prev S',z)
    interv=stats(tag+' previous contribution (S-Sswap)/2',(s-z)/2); stats(tag+' remainder (S+Sswap)/2',(s+z)/2)
    same(f'{tag} negative predecessor contribution {interv[2]<0}')
    if tag=='E/P':
        # Post-hoc scope check (WORDING.md). The same resampled pairs as the original S estimates.
        import csv
        totals=collections.defaultdict(float); n=0
        with gzip.open(D/'pairs.tsv.gz','rt') as f:
            for row in csv.DictReader(f,delimiter='\t'):
                if all(float(row['editM'+ij])==0 for ij in ('00','01','10','11')): continue
                n+=1
                for key in row:
                    if key.startswith(('M','X','editM','editX')): totals[key]+=float(row[key])
        assert n==len(ed)
        print('Verifier wording check on',n,'edited pairs: post hoc, fixed original page baselines, same 2000 whole-pair draws; 95% conditional intervals, not additional votes.')
        for k,keys in [(0,('000','001','110','111')),(4,('00','01','10','11'))]:
            prefix='edit' if k else ''; label='after' if k else 'before'
            def lr(s): return math.log(totals[prefix+'M'+s]/totals[prefix+'X'+s])
            a,b,c,d=map(lr,keys)
            for name,q,plain in [('S',contrib[:,k//4],(a-b+c-d)/2),('full diagonal gap',Y[:,k]-Y[:,k+3],a-d),('simple score on E',Y[:,k]-Y[:,k+1],a-b),('simple score on P',Y[:,k+2]-Y[:,k+3],c-d)]:
                assert abs(plain-float(q[0]))<1e-12
                l,u=t.quantile(q[1:],t.tensor([.025,.975])).tolist()
                print(f'Verifier E/P {label} {name}: {q[0]:.7f} [{l:.7f}, {u:.7f}] (plain named-column totals: {plain:.12f})')

def cross():
    data=tsv(D,'pairs'); p=t.stack([data[f'{v}{k:03b}'] for k in range(8) for v in 'MX']+[data[c] for c in ('peakE','peakP','tvE','tvP')],1)
    edits=t.stack([data[f'edit{v}{k:02b}'] for k in range(4) for v in 'MX'],1)
    sameprev=data['prevE']==data['prevP']; can=edits.sum(1)>0; assert not (can&sameprev).any()
    d=p[:,16]-p[:,17]; ht=d>1e-12; lt=d< -1e-12; nt=ht|lt
    same('GATE panel links, native peaks, lags, cues and disjoint pairs PASS %d pairs; non-ties %d E higher %d P higher %d ties %d E higher among non-ties %.2f%%'%(len(p),nt.sum(),ht.sum(),lt.sum(),(~nt).sum(),100*ht.sum()/nt.sum()))
    v0,a=panel('E/P',p,True); transfer('E/P',p[can],edits[can]); panel('E/P-same-prev',p[sameprev]); panel('E/P-diff-prev',p[~sameprev]);
    # Full relabel of all binary axes; preserve M and X order.
    perm=[j^14 for j in range(16)]+[17,16,19,18]
    orient=t.where(lt[:,None],p[:,perm],p); swapped=t.where(lt[:,None],edits[:,[j^6 for j in range(8)]],edits)
    v1,b=panel('H/L',orient[nt],True); transfer('H/L',orient[nt&can],swapped[nt&can]); panel('H/L-topgap>=0.20',orient[d.abs()>=.2])
    same(f'D177 matched mechanism: E/P {v0} ; H/L {v1} ; E-P peak positive {a} ; general peaked-end account supported {a and v0==v1=="baseline, specifically shape"}')
    # Borderline endpoint, check MORE draws with original post-hoc RNG.
    z=p[:,[2,3,12,13]]; sampled=boot(z,t.Generator().manual_seed(17706),40000,100)
    off=((sampled[:,0]*sampled[:,3])/(sampled[:,1]*sampled[:,2])).log(); pt=off[0].item(); l,u=t.quantile(off[1:],t.tensor([.025,.975])).tolist()
    err=(z/z.mean(0)); diff=(err[:,0]+err[:,3]-err[:,2]-err[:,1]); se=float(diff.std())/math.sqrt(len(z))
    same(f'paired influence SE {se:.9f} approximate 95% normal [{pt-1.96*se:.9f}, {pt+1.96*se:.9f}]')
    same(f'E/P B-S seed 17706 whole-pair 40000 resamples: {pt:.9f} [{l:.9f}, {u:.9f}]')

def run():
    print('D177-v, separate code, same RNG 17705 to check 2000 draws of 95% percentile intervals, whole page refits and disjoint pair resampling.')
    d107(); forecasts(); cross()
    # Require all interval lines and percentage rows of the primary and precision sections.
    want={line for line in REF if re.search(r': [-+]?\d+\.\d+%? \[[-+]?\d+\.\d+',line)}
    assert not want.difference(hits),want.difference(hits)
    print('Exact point/interval rows including percentage conversions',len(want),'all reproduced lines',len(hits)); print('STATS PASS')
if __name__=='__main__':
    with open('stats.log','w',buffering=1) as out,contextlib.redirect_stdout(out):
        try: run()
        except Exception: traceback.print_exc(file=out); raise
