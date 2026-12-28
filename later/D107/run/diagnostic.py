"""Post-hoc on saved D107 observations only: 20261227/dpy diagnostic.py after analyze.py.
Leaves the preregistered verdict untouched. See EXPLORATORY.md.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip, io, contextlib, math
from fresh import check, note, sha, START
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64)
G=t.Generator().manual_seed(107071)

def rows(name,poems):
    data=[]; prev=[]; cue=[]; seed=[]; donor=[]
    with gzip.open(name+'.tsv.gz','rt') as f:
        header=next(f)
        for line in f:
            z=line.rstrip().split('\t'); page,s,c,k,d,n,a,w,v=map(int,z[:9]); assert d==k-c
            text=poems[s-START]; prev.append(text[k-1]); cue.append(text[c]); seed.append(s); donor.append((w,v))
            data.append([page,d,float(z[9]),float(z[10]),c,k])
    def codes(values):
        ids={ch:i for i,ch in enumerate(sorted(set(''.join(poems))))}
        return t.tensor([ids[c] for c in values])
    a=t.tensor(data)
    return dict(page=a[:,0].long(),lag=a[:,1].long(),mx=a[:,2:4].contiguous(),pos=a[:,4:].long(),prev=codes(prev),cue=codes(cue),seed=t.tensor(seed),donor=t.tensor(donor))

def r(u): return u[...,0]/u[...,1]
def lratio(v): return (r(v)[:,0]/r(v)[:,1]).log()

def report(name,v):
    a,z=t.quantile(v[1:],t.tensor([.025,.975])).tolist(); assert t.isfinite(v).all()
    print(f'{name} {v[0]:.7f} [{a:.7f}, {z:.7f}]')

def resample(n,b):
    return t.zeros(b,n).scatter_add_(1,t.randint(n,(b,n),generator=G),t.ones(b,n))

def sums(u,draws):
    n=len(u); v=u.reshape(n,-1)
    parts=[v.sum(0,keepdim=True)]
    for j in range(0,draws,80):
        parts.append(resample(n,min(80,draws-j)) @ v)
    return t.cat(parts).view(draws+1,*u.shape[1:])

def validate(block,poems):
    used=block['seed'][::4]; n=len(used)//2; assert len(used)==len(set(used.tolist()))==2*n
    assert t.equal(block['seed'],used.repeat_interleave(4))
    d=block['donor'].view(n,2,4,2); assert t.equal(d[:,0],d[:,1])
    for name in ('lag','prev','cue'):
        z=block[name].view(n,8); assert (z==z[:,0,None]).all()
    pos=block['pos'][::4].tolist(); equal=0
    def key(j):
        c,k=pos[j]; text=poems[int(used[j])-START]; han=[i for i in range(c+1,len(text)) if '\u4e00'<=text[i]<='\u9fff']
        assert (k==han[-1])==(j%2==0) and k in han
        h=han.index(k)
        return (k-c,text[c+1:han[0]],text[c],text[k-1],text[han[h-1] if h else c]),len(han),text[:k]
    for j in range(0,2*n,2):
        ak,an,ap=key(j); bk,bn,bp=key(j+1); assert ak==bk and bn>an; equal+=int(ap==bp)
    print('saved matched panels + raw text agree for all',n,'blocks; distinct poem seeds',2*n,'identical scoring prefixes in',equal,'pairs')
    return used[::2]

def edge(fit,blk):
    u=blk['mx'].view(-1,2,4,2).mean(2); n=len(u); s=u.sum((0,1)); diff=u[:,0]-u[:,1]
    obs=lratio(u.sum(0,keepdim=True))[0]; num=39999; extreme=0
    for j in range(0,num,100):
        signs=t.randint(2,(min(100,num-j),n),generator=G,dtype=t.int8).double().mul_(2).sub_(1)
        z=signs @ diff; extreme+=int(((r(s+z)/r(s-z)).log().abs()>=abs(obs)).sum())
    print('Monte Carlo check only, label exchanges',extreme,'of',num,f'add-one p {(extreme+1)/(num+1):.6f}')
    report('40000 paired boot matched ratio',lratio(sums(u,40000)).exp())
    report('2000 unpaired boot matched ratio (covariance discarded)',(r(sums(u[:,0],2000))/r(sums(u[:,1],2000))))
    w=t.zeros(int(fit['page'].max())+1,2,2)
    for i,mask in enumerate((fit['lag']<=3,fit['lag']>=5)):
        w[:,i].index_add_(0,fit['page'][mask],fit['mx'][mask]);
    report('40000 boot fit short/far',lratio(sums(w,40000)).exp())

def compose(fit,ev,kept):
    n=int(fit['page'].max())+1; ne=len(ev['mx'])//2; assert (ev['page']==t.arange(ne).repeat_interleave(2)).all()
    raw=ev['mx'].view(ne,2,2).flip(1)
    ss=set(kept.tolist()); sub=t.tensor([s in ss for s in ev['seed'][::2].tolist()]); assert int(sub.sum())==len(ss)
    for desc,mask in [('selected as end',sub),('not selected as end',~sub)]:
        report(f'ordinary within ratio {desc} n={int(mask.sum())}',lratio(sums(raw[mask],2000)).exp())
    fl=fit['lag'].clamp(max=10)-2; el=ev['lag'].view(ne,2).flip(1).clamp(max=10)-2
    names=['lag only','lag+previous token','lag+cue']; store=[]
    nf=len(fl); table=t.cat([fit['mx'],t.ones(nf,1)],1)
    K=max(int(z[key].max()) for z in (fit,ev) for key in ('prev','cue'))+1
    x=[(fl*K+fit[key],el*K+ev[key].view(ne,2).flip(1)) for key in ('prev','cue')]
    for j in range(-20,2000,20):
        if j<0: a,b=t.ones(1,n),t.ones(1,ne)
        else: a,b=resample(n,20),resample(ne,20)
        num=len(a); wt=a[:,fit['page'],None]*table[None]
        pooled=t.zeros(num,9,3).index_add_(1,fl,wt); center=pooled[:,:,:2]/pooled[:,:,2:]
        obs=lratio((b @ raw.reshape(ne,-1)).view(num,2,2))
        def forecast(d,ix):
            counts=t.zeros(num,2,d.shape[1]).scatter_add_(2,ix.T.expand(num,-1,-1),b[:,None].expand(num,2,-1))
            return lratio(counts @ d)
        vals=[obs,forecast(center,el)]
        for fi,ei in x:
            cell=t.zeros(num,9*K,3).index_add_(1,fi,wt).view(num,9,K,3)
            smoothed=(cell[:,:,:,:2]+20*center[:,:,None,:])/(20+cell[:,:,:,2:])
            vals.append(forecast(smoothed.view(num,9*K,2),ei))
        store.append(t.stack(vals,dim=1))
    z=t.cat(store); assert f'{z[0,0].exp():.7f}'=='0.9966416' and f'{z[0,1].exp():.7f}'=='1.0000312'
    print('post hoc composition forecast: 20 pseudo-slots per cell, 2000 joint bootstraps; original point estimates recovered')
    for i,name in enumerate(names,1):
        report(name+' predicted ratio',z[:,i].exp()); report(name+' residual ratio',(z[:,0]-z[:,i]).exp()); report(name+' P/D',z[:,i]/z[:,0])
    report('previous token minus cue forecast log contrast',z[:,2]-z[:,3])

def main():
    print('\nEXPLORATORY ONLY — after primary results. No change to the verdict. EXPLORATORY.md sha256',sha(Path('EXPLORATORY.md')))
    print('generation trimmed to exact prefix; four-step buffers. No analytical deviations. 95% percentile intervals. RNG seed 107071.')
    check('diagnostic-pre'); poems=gzip.decompress(Path('prefixes.txt.gz').read_bytes()).decode().replace('⏎','\r').split('\n')[:-1]
    poems=[s.replace('\r','\n') for s in poems]
    fit,ev,blk=(rows(n,poems) for n in ('fit','test','matched'))
    kept=validate(blk,poems); edge(fit,blk); compose(fit,ev,kept)
    check('diagnostic-post'); note('D107 supplemental calculations complete')

if __name__=='__main__':
    out=Path('output.txt'); receipt=out.read_text(); assert 'END D107 PASS' in receipt and 'EXPLORATORY ONLY' not in receipt
    for s in ['prefixes.txt.gz','fit.tsv.gz','test.tsv.gz','matched.tsv.gz']: assert sha(Path(s)) in receipt
    b=io.StringIO()
    with contextlib.redirect_stdout(b): main()
    print(b.getvalue())
    with out.open('a') as f: f.write(b.getvalue())
