"""Counterfactual predecessor alignment at constant vocabulary and (optionally) copy budget.
Given raw normalized pointer weights c and raw vocabulary mass v from the engine,
c[j] * exp(new_delayed[j] - old_delayed[j]) and unchanged v are the counterfactual
unnormalized masses, expressed in units of the original softmax denominator.
"""
import sys
sys.dont_write_bytecode=True
from support import *

def disrupt(v,copy,ids,clock,match,cue):
    # Inputs are in the same order as torch.where(late periods).
    assert cue.shape==copy.shape==ids.shape==match.shape
    assert not match[:,0].any() and (cue[:,0]==0).all()
    labels=['stock','rotated','fixed','uniform']
    result={'rot_'+kind+k:torch.full((len(ids),),torch.nan,dtype=DT) for kind in ('','gate_','match_') for k in labels}
    identity,drift=0.,0.
    total_shifts=0
    # For an index t there are t predecessor keys (positions 1..t), t-1 nonzero shifts.
    # Each query contributes the MEAN over all its shifts before aggregation across queries.
    for t in clock.unique().tolist():
        assert t>=41
        order=(torch.arange(t)[None,:]-torch.arange(t)[:,None])%t
        order=torch.nn.functional.pad(order+1,(1,0))
        batch=torch.where(clock==t)[0]
        for which in batch.split(48):
            n=len(which);end=t+1
            b=v[which]; loc=ids[which,:end]; actual=copy[which,:end]; real=match[which,:end]
            g=actual.sum(1,keepdim=True); vocab_total=b.sum(1,keepdim=True)
            assert ((g+vocab_total)-1).abs().max()<1e-9
            delayed=cue[which,:end]
            rotate=actual[:,None,:]*(delayed[:,order]-delayed[:,None,:]).exp()
            locked=rotate*(g[:,None,:]/rotate.sum(2,keepdim=True))
            even=g.expand(-1,end)/end
            def read(w):
                k=w.shape[1]
                gate=w.sum(2)
                pref=(w*real[:,None,:]).sum(2)/gate
                gate=gate/(gate+vocab_total)
                mass=b[:,None,:].expand(n,k,-1).scatter_add(2,loc[:,None,:].expand(n,k,-1),w)
                # Mask id 1 and raise probabilities only after strings with repeated ids are pooled.
                return cool(mass)[...,0],gate,pref
            truth=read(actual[:,None,:]); generic=read(even[:,None,:]); free=read(rotate); fixed=read(locked)
            for check in (free,fixed):
                for j,x in enumerate(check):
                    identity=max(identity,float((x[:,:1]-truth[j]).abs().max()))
            drift=max(drift,float((fixed[1]-g).abs().max()),float((generic[1]-g).abs().max()))
            for label,vecs in zip(labels,(truth,free,fixed,generic)):
                for kind,vec in zip(('','gate_','match_'),vecs):
                    result['rot_'+kind+label][which]=(vec[:,1:] if label in ('rotated','fixed') else vec).mean(1)
            total_shifts+=n*(t-1)
    assert total_shifts==int((clock-1).sum())
    say('ROTATION',len(ids),'queries;',total_shifts,'nonzero shifts per condition; max shift-zero error P/gate/match',f'{identity:.3e}','max fixed and uniform gate drift',f'{drift:.3e}')
    assert identity<1e-9 and drift<1e-9
    assert all(v.isfinite().all() for v in result.values())
    return result
