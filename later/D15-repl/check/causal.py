"""Independent audit of the first-pair swaps. Use stock forward with input rows rebuilt from components, not a delta hook."""
import sys,copy,math,datetime
sys.dont_write_bytecode=True
from auditlib import *
sys.stdout=open('causal.txt','w',buffering=1)
m=begin()
import torch as t
_,(_,_,_,cls)=read_labels(m)
V=len(m.vocab)
W=m.W
all_ids=t.arange(V)
ident=t.eye(V)
partners=((cls[:,None]==cls[None,:]) & (cls[:,None]>=0) & (ident==0)).double()

# For single-occurrence substitutions, supply a complete [batch, time, width]
# array assembled outside the model; leave every other embedding as loaded.
class Inputs:
    def __init__(self,batch,x): self.ids=batch; self.x=x
    def __getitem__(self,i):
        assert i is self.ids
        return self.x

def swap(prefix,positions,donors):
    n=len(prefix); i=t.arange(n)
    source=prefix[i,positions]
    features=W['descriptors'].T[source].clone()
    features[:,96:115]=W['descriptors'].T[donors,96:115]
    patch=features @ W['input.meaning'].T + W['input.word'].T[source]
    new=m.embed[prefix].clone(); new[i,positions]=patch
    c=copy.copy(m); c.embed=Inputs(prefix,new)
    assert c.unembed is m.unembed
    return c.forward(prefix).exp()

def all_probes(name,seed):
    poems=read_corpus(name)
    ends,_,_,pages=lines(m,poems)
    pool=[u for u in ends if ends[u]>=5]
    print('donor pool',len(pool),'members, seed',seed)
    g=rng(seed); tasks=[]; has2=0; consecutive=0
    cl=cls.tolist()
    for text,pos,pen in pages:
        orig=text[pos]; valid=[u for u in pool if u!=orig]
        donors=[valid[j] for j in t.randperm(len(valid),generator=g)[:8].tolist()]
        eligible=[]
        if pen is not None and name=='new':
            has2+=1
            for j,d in enumerate(donors):
                if cl[d]!=cl[orig] and all(cl[d]!=cl[donors[k]] for k in eligible): eligible.append(j)
                if len(eligible)==2: break
            if len(eligible)==2: consecutive+=int(len(text)-pen==1)
        tasks.append((text,pos,pen,donors,eligible))
    tasks.sort(key=lambda q:len(q[0]))
    allvals=[]; matchvals=[]; changes=[]; check=False
    for off in range(0,len(tasks),24):
        if off%1200==0: print('probes',name,off,'of',len(tasks),datetime.datetime.now().astimezone().isoformat())
        block=tasks[off:off+24]; n=len(block)
        prefix=t.nn.utils.rnn.pad_sequence([t.tensor(b[0]) for b in block],batch_first=True,padding_value=m.id[' '])
        N=prefix.shape[1]; loc=t.tensor([b[1] for b in block]); end=t.tensor([len(b[0])-1 for b in block]); chosen=t.tensor([b[3] for b in block]); rr=t.arange(n)
        flat=prefix.repeat_interleave(8,0)
        flat[t.arange(len(flat)),loc.repeat_interleave(8)]=chosen.flatten()
        scores=m.forward(flat).reshape(n,8,N,V)
        query=scores[rr,:,end,:].exp()
        stats=[]
        for matrix in (partners,ident):
            # Axis order: page, target, substituted cue. A foil must not be a partner or self.
            target=matrix[chosen]
            mass=t.bmm(target,query.transpose(1,2))
            hit=mass.diagonal(dim1=1,dim2=2)
            can=(cls[chosen][:,:,None]!=cls[chosen][:,None,:]) if matrix is partners else ~t.eye(8,dtype=t.bool)[None,:,:]
            count=can.sum(-1)
            stats.extend(((hit*(count>0)).sum(1),((mass*can).sum(-1)/count.clamp_min(1)).sum(1)))
        allvals.append(t.stack(stats,dim=1))
        sel=t.tensor([j for j,b in enumerate(block) if len(b[4])==2],dtype=t.long)
        if sel.numel():
            pick=t.tensor([block[j][4] for j in sel.tolist()]); pair=chosen[sel[:,None],pick]
            px=prefix[sel].repeat_interleave(2,0); idx=loc[sel].repeat_interleave(2)
            orig=px[t.arange(len(px)),idx]
            assert (cls[pair[:,0]]!=cls[pair[:,1]]).all() and (cls[pair.flatten()]!=cls[orig]).all()
            if not check:
                d=(swap(px,idx,orig)-m.forward(px).exp()).abs().max().item(); print('independent sham max error',d); assert d<1e-12
                check=True
            alt=swap(px,idx,pair.flatten())
            times=t.tensor([[len(block[j][0])-1,block[j][2]-1] for j in sel.tolist()]).repeat_interleave(2,0)
            assert (times[:,1]<times[:,0]).all() and (idx<times[:,1]).all()
            a=t.arange(len(px))[:,None]
            sound=alt[a,times].reshape(-1,2,2,V)
            across=scores[sel.repeat_interleave(2)[:,None],pick.flatten()[:,None],times].exp().reshape(-1,2,2,V)
            changes.append(.5*(sound[:,1]-sound[:,0]).abs().sum(-1))
            # explicit target masks omit donors and source for partner readout;
            # produce [page, metric, position, arm, match/mismatch]
            mask=(cls[None,None,:]==cls[pair][:,:,None]) & (all_ids!=orig[::2,None,None]) & (all_ids!=pair[:,0,None,None]) & (all_ids!=pair[:,1,None,None])
            result=[]
            for dist,group in ((sound,mask.double()),(across,mask.double()),(across,ident[pair])):
                agree=(dist*group[:,:,None]).sum(-1); disagree=(dist*group.flip(1)[:,:,None]).sum(-1)
                result.append(t.stack([agree,disagree],-1).transpose(1,2))
            matchvals.append(t.stack(result,1))
        del scores
    v=t.cat(allvals)
    totals=v.sum(0)
    a,b=(totals[::2]/totals[1::2]).tolist()
    comp(f'U2 rhyme={a:.3f} ({a:.7f}) same-character={b:.3f} ({b:.7f})')
    if matchvals:
        r=t.cat(matchvals); tv=t.cat(changes)
        print('matched',len(r),'two-Han',has2,'consecutive tokens',consecutive,'intervening separator despite adjacent Han',len(r)-consecutive)
        comp(f'input rows 96-114 intervention n={len(r)} skipped={len(v)-len(r)} TV(A,B) final mean={tv[:,0].mean():.8f} median={tv[:,0].median():.8f} penult mean={tv[:,1].mean():.8f} nonzero={int((tv[:,0]>0).sum())}')
        return v,r

def resample(measure,g):
    n=len(measure); data=[measure.sum(0,keepdim=True)]
    for _ in range(100):
        ix=t.randint(n,(20,n),generator=g)
        data.append(measure[ix].sum(1))
    return t.cat(data)

def bounds(name,x):
    l,h=t.quantile(x[1:],t.tensor([.025,.975])).tolist()
    comp(f'{name} = {x[0]:.6f} [{l:.6f}, {h:.6f}]')
    return l,h

def boot(v,r):
    g=rng(151207)
    u=resample(v,g)
    bounds('U2 all pages partner lift',u[:,0]/u[:,1]); low,_=bounds('U2 all pages same-character lift',u[:,2]/u[:,3]); assert low>1
    totals=resample(r.sum(-2),g); lift=totals[:,:,:,0]/totals[:,:,:,1]
    for j,desc in enumerate(['sound only','whole word, rhyme','whole word, exact donor']):
        end=lift[:,j,0]; pen=lift[:,j,1]
        f=bounds(desc+' final lift',end); p=bounds(desc+' penultimate lift',pen); q=bounds(desc+' final/penultimate lift',end/pen)
        if j==0: assert min(f+q)>1/1.10 and max(f+q)<1.10 and f[0]>1 and q[1]<1

def calibrate(x):
    # New implementation: page-wise swap last axis, convert all final mass by odds tilt.
    # SE via a jackknife influence linearization of log ratio of sums.
    n=len(x); g=rng(151208); z=[[],[]]
    assert x.min()>-1e-12 and x.sum(-1).max()<=1+1e-12
    for _ in range(500):
        flip=t.randint(2,(n,),generator=g).bool()
        y=x.clone(); y[flip]=x[flip].flip(-1)
        for i in [0,1]:
            if i:
                den=1+.10*y[:,0,:,0].clone()
                y[:,0,:,0]*=1.10; y[:,0]/=den[:,:,None]
            a,b,c,d=y.sum(2).flatten(1).T
            A,B,C,D=map(t.sum,(a,b,c,d))
            th=(A*D/(B*C)).log()
            influence=a/A+d/D-b/B-c/C
            se=t.linalg.vector_norm(influence)*(n/(n-1))**.5
            z[i].append((th.item(),se.item()))
    for label,samples in zip(('exchange null','planted x1.10 final odds'),z):
        theta,se=t.tensor(samples).T; count=int((theta/se>1.645).sum())
        comp(f'calibration {label}: {count}/500 = {count/500:.2%} positive, median ratio={theta.exp().median():.6f}, mean log SE={se.mean():.6g} cutoff=1.645 SE')
        assert (count<=50 if label.startswith('exchange') else count>=400)

all_probes('corpus.txt',20261232)
v,r=all_probes('new',151206)
boot(v,r)
calibrate(r[:,0])
print('causal receipt mismatches',mismatches)
gate('post')
