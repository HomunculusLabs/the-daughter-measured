"""Scope checks only: meaningful negatives for the headline and an independent incidence sensitivity check."""
import sys
sys.dont_write_bytecode=True
from dispatch import *
show('D97-v supplemental diagnostics, not verdict bars',sha(Path('diagnostic-prereg.md')))
values=[];tops=[]
for ch in chars:
    z=fork(ch)
    v=prob(z,t.tensor([m.encode('~我貓'),m.encode('~我的')]))
    afterI=v[0,1,C]; afterIDe=v[1,2,C];you=v[0,2,idx['你']]; tops.append(int(v[0,2].argmax())==idx['你'])
    values.append(t.stack([you,afterI/afterIDe,afterI*you]))
vals=t.stack(values);love=chars.index('愛'); winners=vals>=vals[love]-1e-15
for j,name in enumerate(['continuation 你','~我 vs ~我的','joint 貓你']):
    show(name,'median over donor labels',float(t.quantile(vals[:,j],.5)),'愛',float(vals[love,j]),'at least 愛 incl itself',int(winners[:,j].sum()),'/',n)
show('cards making 你 top after ~我貓',sum(tops),'simultaneously reaching 愛 on both continuation and prefix ratio', ''.join(chars[j] for j in t.where(winners[:,:2].all(1))[0]))
hits=[]
for block in fresh[:,:80].split(32):
    p=prob(m,block)[:,:,donors];prev=(block[:,:,None]==donors).cumsum(1)
    hits.append(t.where(prev==0,p,0.).sum(1))
real=t.cat(hits).mean(0);counter=t.tensor([float(row['cat_prob']) for row in table])
show('stock donor same-bank stopped first-hit estimate: median',f'{100*t.quantile(real,.5):.6f}%','愛',f'{100*real[love]:.6f}%','smallest',chars[real.argmin()],f'{100*real.min():.6f}%')
show('real stopped > respective edited rate',int((real>counter).sum()),'of',n,'smallest ratio',float((real/counter).min()))
# For each path, multiply ratios of probabilities of actual observed draws up to but not including current draw. Mask after first cat.
def incidence(pop):
    catlove=fork('愛');rates=[]
    for block in pop.split(32):
        xs=block[:,:-1];obs=block[:,1:,None];risk=(xs==C).cumsum(1)==0
        p=prob(m,xs);q=prob(catlove,xs)
        rel=q.gather(2,obs)/p.gather(2,obs)
        wt=F.pad(rel[:, :-1,0].cumprod(1),(1,0),value=1.)
        rates.append(t.stack([(p[:,:,C]*risk).sum(1),(q[:,:,C]*risk*wt).sum(1)],1))
    v=t.cat(rates);before,after=v.mean(0);delta=v[:,1]-v[:,0]
    show(f'direct-path {len(pop)}: stock {before*100:.6f}% 愛 {after*100:.6f}% relative {float(after/before):.6f}x absolute difference {delta.mean():+.10f} paired SE {delta.std()/len(delta)**.5:.10f} realized stock cats {int((pop==C).any(1).sum())}')
incidence(fresh);incidence(older);finish()
