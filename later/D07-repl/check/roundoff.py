"""Supplement: reproduce the candidate's diagnostic *floating-point* discrepancies.
Here deliberately match arithmetic order from source, not the independent scientific
retest in analyze.py. No worker module loaded. Run with dpy after analyze.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from contextlib import redirect_stdout
import torch
import analyze as check
from torch.nn.functional import linear

def table(m,port):
    w=m.W
    return linear(w['descriptors'].T,w[port+'.meaning'])+w[port+'.word'].T

def rescale(x): return x*torch.rsqrt((x*x).mean(dim=2,keepdim=True)+1.e-6)

# Recompute each dot product as local contribution + delayed contribution,
# with replacement of the local part only in the diagonal self slot.
def attention(m,bank,idx,x,mem):
    n=x.shape[1]
    def w(name): return m.W[bank+'.'+name]
    a,b=linear(x,w('q')).chunk(2,dim=-1)
    c,d=linear(mem,w('k')).chunk(2,dim=-1)
    scores=torch.bmm(b,d.mT)
    scores[:,:,1:]+=torch.bmm(a,c[:,:-1].mT)
    past=x is not mem
    if past:
        residual=x-mem
        diagfix=b*linear(residual,w('k').narrow(0,64,64))
        scores.diagonal(dim1=-2,dim2=-1).add_(diagfix.sum(2))
    scores=scores/128**.5+m.W['position.'+str(idx)][:n,:n]
    scores.masked_fill_(torch.arange(n)[None,:]>torch.arange(n)[:,None],-torch.inf)
    if bank=='pointer': return scores
    p=torch.softmax(scores,2); pool=torch.bmm(p,mem)
    if past: pool=torch.addcmul(pool,p.diagonal(dim1=-2,dim2=-1)[:,:,None],residual)
    return linear(linear(pool,w('v')),w('o'))

def states(m,ids,emb,donor=None):
    x=emb.index_select(0,ids.flatten()).view(*ids.shape,128)
    trace=[x]
    for layer in range(2):
        q=rescale(x); kv=q if donor is None else rescale(donor[layer]); name='layers.%d.'%layer
        x=x+sum(attention(m,name+'heads.%d'%idx,idx,q,kv) for idx in range(2))
        x=x+linear(linear(rescale(x),m.W[name+'first']).relu(),m.W[name+'second'])
        trace.append(x)
    return trace+[rescale(x)]

def distribution(m,ids,out,x):
    logits=linear(x,out)+m.W['bias'][:ids.size(1)]
    ptr=attention(m,'pointer',2,x,x)
    norm=torch.logaddexp(logits.logsumexp(-1,True),ptr.logsumexp(-1,True))
    mass=torch.exp(logits-norm).scatter_add(-1,ids[:,None,:].expand_as(ptr),torch.exp(ptr-norm))
    return mass.log()

@torch.inference_mode()
def main():
    m=check.load(threads=1); h=check.digest(check.weights)
    print('Roundoff-only arithmetic reconstruction. Stock hash',h)
    assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    inp=table(m,'input'); out=table(m,'output'); ids=check.ids(m,'fresh')
    print('Table error',max(check.small(inp-m.embed),check.small(out-m.unembed)))
    probe=m.encode('~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？')
    fixed=[torch.tensor([probe]),torch.tensor([(probe*10)[:128]])]
    for label,batches in [('fixed, long',fixed),('fresh',ids.split(10))]:
        errors=[]
        for batch in batches:
            expected,lp=check.observe(m,batch); trace=states(m,batch,inp); pred=distribution(m,batch,out,trace[-1]);
            errors.append([check.small(b-a) for a,b in zip(expected,trace)]+[check.small(lp-pred)])
        peaks=list(map(max,zip(*errors)));print(label,'input L0 L1 final logP absolute max',' '.join(f'{v:.3e}' for v in peaks))
        if label=='fresh': logp_error=peaks[-1]
    x=ids[:10]; donor=states(m,x,inp); count=0; biggest=0.
    for i in range(1,10):
        rotated=x[(torch.arange(10)-i)%10]
        trace=states(m,rotated,inp,donor)
        for at in (0,1,8,40,80):
            seq=torch.cat((x[:,:at],rotated[:,at:at+1]),1)
            literal,_=check.observe(m,seq); count+=seq.shape[0]
            for l,r in zip(literal,trace): biggest=max(biggest,check.small(l[:,-1]-r[:,at]))
    print('literal prefixes',count,'max gap',f'{biggest:.3e}')
    assert count==450 and h==check.digest(check.weights)
    for ln,z in ((67,logp_error),(68,biggest)):
        print('Original diagnostic:',check.notes[ln-1]); print('Matches published rounding?',f'{z:.3e}' in check.notes[ln-1])
    print('Reconstructed diagnostic gates PASS',check.digest(check.weights))

if __name__=='__main__':
    with Path('roundoff.txt').open('w') as f, redirect_stdout(f): main()
    print('See roundoff.txt')
