"""Independent D105 readout. Pack every branch from a given (X,S) into a tree.
Each node can attend to itself and its ancestors; position = depth. No D105 import.
"""
import sys
sys.dont_write_bytecode=True
import math,itertools
from source import torch, load, json, orig, slots, subjects, markers, frames, log
from collections import defaultdict
T=torch.float64
tails=['',*frames,'想O','想唱']

def norm(x):return x*torch.rsqrt(torch.sum(x*x,-1,keepdim=True)/x.shape[-1]+1e-6)

def forest(m,items):
    # items (x string,subject id); all the same trunk length. Tail blocks ordered as above.
    W=m.W
    L=len(items[0][0]);n=len(items)
    parent=list(range(-1,L))+[L]*len(markers)
    stems=torch.arange(L,L+len(slots));offset=len(slots)
    for suffix in tails[1:]:
        parent.extend((stems+(offset if len(suffix)==2 else 0)).tolist())
    path=[];ds=[]
    for i,j in enumerate(parent):
        path.append((path[j] if i else [])+[i]);ds.append(len(path[-1])-1)
    d=torch.tensor(ds);prev=torch.tensor(parent)
    assert d.max()<m.c['period']
    mask=torch.ones(len(d),len(d),dtype=torch.bool)
    for i,h in enumerate(path):mask[i,h]=False
    def row(x,s):
        seq=x+subjects[s]+markers+''.join(t[-1].replace('O',subjects[1-s])*len(slots) for t in tails[1:])
        assert len(seq)==len(parent)
        for a,sfx in enumerate(tails):
            for b,j in enumerate(slots):
                actual=''.join(seq[k] for k in path[L+a*offset+b])
                assert actual==x+subjects[s]+j+sfx.replace('O',subjects[1-s])
        return m.encode(seq)
    ids=torch.tensor([row(x,s) for x,s in items]);assert not (ids==1).any()
    def score(z,layer,position):
        k=z@W[layer+'.k'].T
        width=k.shape[-1];half=width//2
        first=k[:,prev,:half];first[:,0]=0
        q=(z@W[layer+'.q'].T)/math.sqrt(width)
        r=q[:,:,:half]@first.mT+q[:,:,half:]@k[:,:,half:].mT
        r+=W['position.'+str(position)][d[:,None],d[None,:]]
        return r.masked_fill_(mask,-torch.inf)
    x=m.embed[ids]
    for layer in range(m.c['layers']):
        name='layers.'+str(layer);a=norm(x)
        for h in range(m.c['heads']):
            key=name+'.heads.'+str(h)
            att=score(a,key,h).softmax(-1)
            x=x+(att@a)@W[key+'.v'].T@W[key+'.o'].T
        x=x+torch.clamp(norm(x)@W[name+'.first'].T,min=0)@W[name+'.second'].T
    z=norm(x); lex=z[:,L:]@m.unembed.T+W['bias'][d[L:]]
    lex[:,:,1]=-torch.inf
    off=lex.softmax(-1)
    ptr=score(z,'pointer',m.c['heads'])[:,L:]
    probcopy=torch.sigmoid(torch.logsumexp(ptr,-1,keepdim=True)-torch.logsumexp(lex,-1,keepdim=True))
    mix=(1-probcopy)*off
    mix.scatter_add_(2,ids[:,None,:].expand_as(ptr),probcopy*ptr.softmax(-1))
    y=torch.stack((mix,off),2).reshape(n,len(tails),len(slots),2,-1)
    assert torch.isfinite(y).all() and (y>=0).all() and (y.sum(-1)-1).abs().max()<1e-12
    return y.permute(1,3,0,2,4)

def gate(m,seq,preds):
    # Independently reconstruct the original suppression-check sample, runs on stock.
    plan=list(itertools.product(range(len(seq)),range(2),range(len(slots))))
    def base(t):
        i,s,j=t;return seq[i]+subjects[s]+slots[j]
    plan.sort(key=lambda t:len(base(t)))
    before=m._scores
    def no_ptr(hidden,name,ix):
        if name=='pointer':
            return torch.full((len(hidden),hidden.shape[1],hidden.shape[1]),-torch.inf,dtype=hidden.dtype)
        return before(hidden,name,ix)
    count=0;err_raw=err_off=err_sub=0.
    for tail,first in itertools.product(['想要','想起','想O','想唱','要','起'],[0,len(plan)//2,len(plan)-64]):
        loc=plan[first:first+64]
        prompts=[base(row)+tail.replace('O',subjects[1-row[1]]) for row in loc]
        ids=torch.tensor([m.encode(p.ljust(max(map(len,prompts)),'~')) for p in prompts])
        b,t=zip(*[(u,len(base(r))-1+step) for u,r in enumerate(loc) for step in range(len(tail)+1)])
        ids_b=ids[list(b)]
        cache={}; stock=m.forward(ids,cache)[b,t].exp();ptr=cache['copy'][b,t]
        removed=stock.clone().scatter_add_(1,ids_b,-ptr)
        stock[:,1]=0; removed[:,1]=0;stock/=stock.sum(1,True);removed/=removed.sum(1,True)
        try:
            m._scores=no_ptr; off=m.forward(ids)[b,t];off[:,1]=-torch.inf; off=off.softmax(-1)
        finally: del m._scores
        v=torch.stack([preds[tails.index(tail[:j]),:,x,s,k] for x,s,k in loc for j in range(len(tail)+1)])
        count+=len(v)
        err_raw=max(err_raw,float((stock-v[:,0]).abs().max()))
        err_off=max(err_off,float((off-v[:,1]).abs().max()))
        err_sub=max(err_sub,float((removed-off).abs().max()))
    print('Stock samples per archived test, readouts including repeated prefixes',count,'; max absolute error tree stock',err_raw,'tree vocabulary only',err_off,'copy subtraction vs live suppression',err_sub)
    assert max(err_raw,err_off,err_sub)<1e-9 and count==3072 and f'live copy-logit-off readouts {count} ' in log

def predict():
    m=load(threads=1);assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    seq=[json.loads(r)['X'] for r in (orig/'panel.jsonl').read_text().splitlines()]
    buckets=defaultdict(list)
    for i,x in enumerate(seq):
        for s in (0,1):buckets[len(x)].append((i,s))
    preds=torch.empty((len(tails),2,len(seq),2,len(slots),len(m.vocab)),dtype=T)
    for n,group in buckets.items():
        for k in range(0,len(group),16):
            sample=group[k:k+16];i,s=zip(*sample)
            preds[:,:,list(i),list(s)]=forest(m,[(seq[t],u) for t,u in sample])
    gate(m,seq,preds)
    print('packed tree independent probabilities shape [frame,readout,X,S,slot,vocab]',list(preds.shape),'frames',tails,'max abs norm error',float((preds.sum(-1)-1).abs().max()))
    return m,preds
