"""Diagnostic: does a single local link alter the readout when EVERY other query is stock?
Fast indexed intervention: precompute both writes, then use the stock reader with precomputed
post-attention input and zero layer-zero projections. One whole forward per occurrence/action.
"""
import sys
sys.dont_write_bytecode=True
from utils_v import *
receipt('spot.log');m,stub=launch()
# Make a reusable stock tail. The copied model receives the cached residual via an in-memory lookup.
for h in range(2):stub.W[f'layers.0.heads.{h}.o'].zero_()
class Override:
    def __init__(self,ids,values):self.idx=ids;self.values=values
    def __getitem__(self,i):
        assert self.idx is i
        return self.values

def read(x,ids):
    stub.embed=Override(ids,x)
    return stub.forward(ids).exp()

Y=tokenrows(m,'confirm-stock')[:,:-1]
S=Y==m.id['。']; hits=(S[:,2:] & (Y[:,1:-1]==m.id['你'])).nonzero()
pi=hits[:,0];ti=hits[:,1]+2;ai=Y[pi,ti-2]==m.id['愛']
first=t.zeros_like(ai);first[0]=True;first[1:]=pi[1:]!=pi[:-1]
I=hits[ai,0];firsta=t.ones(len(I),dtype=t.bool);firsta[1:]=I[1:]!=I[:-1]
scored=[]; maxerr=0.; firstgain=[]
for j in range(0,len(hits),24):
    k=slice(j,j+24);ids=Y[pi[k]];tgt=ti[k];ix=t.arange(len(ids)); obs={};p=m.forward(ids,obs).exp()
    x=m.embed[ids]; h=x/(x.square().mean(-1,keepdim=True)+1.e-6).sqrt()
    withheads=x.clone()
    for hn in ('layers.0.heads.0',H):
        withheads=withheads+obs[hn]@(h@ (m.W[hn+'.o']@m.W[hn+'.v']).T)
    before=read(withheads,ids)
    maxerr=max(maxerr,float((before-p).abs().max()))
    raw=m._scores(h,H,1)[ix,tgt]; a=raw.softmax(-1)
    q=h[ix,tgt]@m.W[H+'.q'][:64].T;ky=h[ix,tgt-2]@m.W[H+'.k'][:64].T
    raw[ix,tgt-1]-=(q*ky).sum(-1)/math.sqrt(128)
    cue=raw.softmax(-1)
    vals=h@(m.W[H+'.o']@m.W[H+'.v']).T
    out=[p[ix,tgt,0]]
    for delta in [t.einsum('bs,bsj->bj',cue-a,vals),-a[ix,tgt-1,None]*vals[ix,tgt-1],-a[ix,tgt-2,None]*vals[ix,tgt-2]]:
        rep=withheads.clone();rep[ix,tgt]+=delta
        mod=read(rep,ids)
        prior=t.arange(ids.shape[1])[None]<tgt[:,None]
        maxerr=max(maxerr,float((mod[prior]-p[prior]).abs().max()))
        out.append(mod[ix,tgt,0])
    scored.append(t.stack(out,1))
assert maxerr<1e-10
v=t.cat(scored);s=v[ai];others=v[~ai]
print('local-only check, all occurrences, not another heldout; stock tail and no earlier leakage max error',maxerr)
assert len(s)==1895 and len(others)==1207
local=ledger('local');per=ledger('poems');assert len(s[firsta])==len(local['stock'])
for i,n in enumerate(['stock','local']):assert t.allclose(s[firsta,i],local[n],rtol=0,atol=1e-10)
print('independent single-site replay matches all first-site stock and noCue rows',len(s[firsta]))
for name,frame in [('ai',s),('x',others)]:
    print('sites',name,len(frame),'single-query P(~), stock/noCue/cut1/cut2',*[f'{float(a):.7f}' for a in frame.mean(0)])
    for idx,what in enumerate(['noCue','cut1','cut2'],1):
        diff=frame[:,0]-frame[:,idx]; broad=per[name+'.gain.'+what].sum()/per[name+'.count'].sum()
        print(name,what,'single-query effect pp %+.6f broad pp %+.6f ; mean abs single-query effect pp %.6f ; fraction positive %.6f'%(100*diff.mean(),100*broad,100*diff.abs().mean(),(diff>0).double().mean()))
print('single-query cue gain difference ai minus x (percentage points)',100*float((s[:,0]-s[:,1]).mean()-(others[:,0]-others[:,1]).mean()))
gate('end');print('SPOT PASS')
