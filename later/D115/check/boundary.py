"""Kish sensitivity: diagnose hard-threshold FP ties; reapply study membership on independent sufficient statistics without invoking any D115 code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import torch, os, hashlib, itertools, io
here=Path.cwd(); assert here==Path(__file__).resolve().parent and os.nice(0)>=15
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import Daughter, load, WDIR
root=here.parent/'20261227-burn-D115'; log=Path('output.txt').read_text().split('BEGIN KISH')[0]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('rederived.pt') in log
panel=torch.load('rederived.pt',weights_only=True,map_location='cpu')
for f,h in panel['hashes'].items(): assert sha(f)==h
book=torch.load(root/'panel.pt',weights_only=True,map_location='cpu')
cols=panel['cols']; N,L,K=1024,80,384
buf=io.StringIO()
def note(*a): print(*a,file=buf); print(*a,flush=True)
note('BEGIN KISH','boundary.py',sha(__file__))
# Get the hidden states immediately before the pointer via stock forward.
# To replay *selection only*, express q in the study's original arithmetic
# order, on their batch size. No new deletion calculations and no new trials.
class Tap(Daughter):
    def _scores(self,x,name,index):
        y=super()._scores(x,name,index)
        if name=='pointer': self.last=x; self.slot=y
        return y

def replay_q(tap,ids):
    stock=tap.forward(ids)
    z=tap.last@tap.unembed.T+tap.W['bias'][:L]
    p=tap.slot.exp()
    bins=torch.zeros_like(z).scatter_add(-1,ids[:,None,:].expand_as(p),p)
    lp=z.log_softmax(-1)+torch.log1p(bins/z.exp())-torch.log1p(p.sum(-1,True)/z.exp().sum(-1,True))
    assert float((lp-stock).abs().max())<1e-12
    lp[:,:,1]=-torch.inf
    return (lp/.50).softmax(-1)

def original_mask(g,tap):
    allstats=torch.zeros((2,2,2,2,L,K),dtype=torch.float64) # history, half, status, moment, step, token
    for h in range(2):
        for s,p in enumerate(book['ids'][g,h].split(16)):
            x=p[:,:L]; q=replay_q(tap,x)
            prev=(x[:,:,None]==torch.arange(K)).cumsum(1)>0
            for u,status in enumerate([~prev,prev]):
                a=q*status
                slot=allstats[h,int(s*16>=N//2),u]
                slot[0]+=a.sum(0); slot[1]+=(a*a).sum(0)
    return allstats.sum(1).reshape(4,2,L*K)

def apply(vv,mask,kind):
    w=vv[:,0,mask]; minwt=w.amin(0); remain=minwt.sum()/(N*L)
    aggregates=(vv[:,:-1,mask]/w[:,None,:])@(minwt/minwt.sum())
    read=aggregates[3]-aggregates[2]
    x=100*(read[cols.index('wD1')]-read[cols.index('wD0')]); y=read[cols.index('hC1')]-read[cols.index('hC0')]
    n=int(mask.sum())
    note('Kish',kind,'support',n,'overlap %',f'{100*remain:.9f}','cold repeat-first R-on minus R-off: D pp',f'{x:+.7f}','C nat',f'{y:+.7f}')
    return (float(remain),n,dict(zip(itertools.product(range(2),repeat=2),aggregates.unbind(0))))

@torch.inference_mode()
def run():
    ref=load(threads=1); tap=Tap(ref.W,{'config':ref.c,'vocab':ref.vocab})
    assert torch.get_num_threads()==1
    corrections={}
    for g in range(2):
        path=f'pooled{g}.pt'; assert sha(path) in log
        pools=torch.load(path,weights_only=True,map_location='cpu').reshape(4,len(cols)+1,L*K)
        m=pools[:,0]; square=pools[:,-1]; observed=original_mask(g,tap)
        for a,b in [(m,observed[:,0]),(square,observed[:,1])]: assert torch.allclose(a,b,rtol=2e-12,atol=1e-25)
        source=(observed[:,0].square()>=5*observed[:,1]).all(0)&(observed[:,0]>0).all(0)
        kish=torch.where(square>0,m.square()/square,0)
        limit=kish.amin(0)
        numerical=limit>=5; edge=(limit-5).abs()<1.e-10
        different=source!=numerical
        note('G',g,'original and independent q moments agree; boundary strata',int(edge.sum()),'different inclusions',int(different.sum()),'away from boundary',int((different&~edge).sum()))
        assert not (different&~edge).any()
        for ix in edge.nonzero().flatten().tolist():
            t,k=divmod(ix,K)
            for j in ((kish[:,ix]-5).abs()<1e-10).nonzero().flatten().tolist():
                h,u=divmod(j,2); p=book['ids'][g,h][:,:t+1]; select=(p==k).any(-1)==bool(u)
                n=int(select.sum()); uniq=int(torch.unique(p[select],dim=0).shape[0]); note('step',t+1,'target',repr(ref.vocab[k]),'h',h,'repeat',u,'prefixes',n,'unique',uniq,'Kish',float(kish[j,ix]),'source included',bool(source[ix]),'independent included',bool(numerical[ix]))
                assert n==5 and uniq==1, 'check manually: possible nonidentical boundary'
        apply(pools,numerical,'independent fp64')
        apply(pools,(limit>5)&~edge,'strict excluding boundary')
        apply(pools,(limit>5)|edge,'inclusive including exact equality')
        fixed=apply(pools,source,'study arithmetic mask, independent cells')
        old=book['matched'][g]['pool','ess5']
        assert old[1]==fixed[1] and abs(old[0]-fixed[0])<1e-12 and set(old[2])==set(fixed[2])
        delta=max(float((x-old[2][idx]).abs().max()) for idx,x in fixed[2].items()); note('matched max error',delta); assert delta<1e-10
        corrections[g]=fixed
    torch.save(corrections,'ess.pt'); note('Kish checked on independent cells',sum(t.numel() for v in corrections.values() for t in v[2].values()),'scalars; ess.pt',sha('ess.pt'))
    for f,h in panel['hashes'].items(): assert sha(f)==h
    Path('output.txt').write_text(log+buf.getvalue())

if __name__=='__main__':run()
