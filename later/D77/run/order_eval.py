"""D77: efficient full-precision two-character perturbations.

Only states from the earlier swap index to the query change. Compute clean raw
keys/values once and recompute just that suffix with the new word order. Logits
needed only at the query. The caller tests all four arms vs the untrimmed
reference for each pair, including the farthest, before trusting the result.
"""
import sys
sys.dont_write_bytecode=True
from simulate import torch, Writer, rms_norm

def replace_region(original,new,b,t):
    if b is None:return new
    z=original[b]
    z[torch.arange(len(b))[:,None],t]=new
    return z

def shifted(k):
    # Shift keys after merging prefix and suffix so the interface is identical.
    z=k.clone(); z[:,0,...,:64]=0.; z[:,1:,...,:64]=k[:,:-1,...,:64]
    return z

def evaluate(w, ids, arm, tt, pair=None, context=None):
    m=w.m
    n,L=ids.shape
    tables=w.poses.clone()
    if arm!='stock':tables[int(arm[-1])].zero_()
    cache=[]
    if pair is None:
        b=None; pos=torch.arange(L).expand(n,-1); full=ids; old=[None]*5
    else:
        u,v=pair
        b=torch.arange(n).repeat_interleave(len(tt)); now=tt.repeat(n); old=context
        pos=now[:,None]-torch.arange(v,-1,-1)
        full=ids[b].clone(); j=torch.arange(len(now))
        full[j,now-u]=ids[b,now-v]; full[j,now-v]=ids[b,now-u]
        assert ((full!=ids[b]).sum(-1)==2*(ids[b,now-u]!=ids[b,now-v])).all()
    B,H=pos.shape
    x=m.embed[full.gather(1,pos)]
    causal=torch.arange(L)>pos[:,:,None]
    tiled=tables[:,pos,:L].permute(1,0,2,3)
    for l,(qkv,out,w1,w2) in enumerate(w.params):
        q,k,v=[y.reshape(B,H,2,128) for y in (rms_norm(x)@qkv).chunk(3,-1)]
        k=replace_region(old[2*l],k,b,pos); v=replace_region(old[2*l+1],v,b,pos)
        if b is None:cache.extend([k,v])
        raw=q.transpose(1,2)@shifted(k).permute(0,2,3,1)/w.root
        a=(raw+tiled).masked_fill(causal[:,None],-torch.inf).softmax(-1)
        x=x+(a@v.transpose(1,2)).transpose(1,2).reshape(B,H,256)@out
        x=x+(rms_norm(x)@w1).relu()@w2
    x=rms_norm(x); q,k=(x@w.packed).chunk(2,-1)
    k=replace_region(old[4],k,b,pos)
    if b is None: cache.append(k)
    # In the changed run, output only the last step of each different prefix.
    jj=tt if b is None else torch.tensor([H-1]); here=pos[:,jj]
    raw=q[:,jj]@shifted(k).transpose(1,2)/w.root
    val=x[:,jj]@m.unembed.T+w.bias[here]
    output={}; v=val.softmax(-1).reshape(n,len(tt),-1)
    for a in (['stock','zero2'] if arm=='stock' else [arm]):
        s=raw if a=='zero2' else raw+w.a2[here,:L]
        s=s.masked_fill(causal[:,jj],-torch.inf)
        both=torch.cat([val,s],-1).softmax(-1)
        p=both[:,:,:384].scatter_add(2,full[:,None,:].expand_as(s),both[:,:,384:])
        output[a]={'p':p.reshape(n,len(tt),384),'v':v}
    return output,cache

def full_test(refs,ids,tt,pair,got):
    # Reference: simple scalar swaps, daughter.py on the whole untrimmed batch.
    seq=[]
    for row in ids.tolist():
        for t in tt.tolist():
            x=row.copy()
            if pair is not None:
                i=t-pair[0]; j=t-pair[1]; x[i],x[j]=x[j],x[i]
            seq.append(x)
    inp=torch.tensor(seq); ix=torch.arange(len(inp)); times=tt.repeat(len(ids))
    err=0.
    for arm in got:
        f=refs[arm].read(inp)
        for key in ('v','p'):
            truth=f[key][ix,times].reshape(len(ids),len(tt),384)
            err=max(err,float((truth-got[arm][key][:len(ids)]).abs().max()))
    assert err<1e-9
    return err

def batches(refs,ids,tt,pairs,test=False):
    writer=Writer(refs['stock'].m)
    for arm in ('stock','zero0','zero1'):
        base,ctx=evaluate(writer,ids,arm,tt)
        err=full_test(refs,ids[:2],tt,None,base) if test else 0.
        for pair in pairs:
            other,_=evaluate(writer,ids,arm,tt,pair,ctx)
            if test:err=max(err,full_test(refs,ids[:2],tt,pair,other))
            for a in base:yield a,pair,base[a],other[a],err
