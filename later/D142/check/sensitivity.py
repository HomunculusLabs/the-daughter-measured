"""Reconstruct all rematched TSV effects, since this secondary check has no archived paths.
Use the rematched doses (TV checked separately by replay.py) and resample from scratch.
"""
import sys
sys.dont_write_bytecode=True
from replay import model as m,D,HERE,read,sha,weights,PIN,table,t,pc,names,steer,Urep,Ufree,C,L,signID,Han,lex,layout,prob,mark
import math,time
assert sha(weights)==PIN
start=time.monotonic(); f=(HERE/'sensitivity.txt').open('w')
def note(*s):print(*s,file=f,flush=True); print(*s,flush=True)
# Fused q,k,v for each pair of heads. One delayed key per slot, outputs summed after attention.
W=m.W; width=m.embed.shape[1]; half=width//2
layers=[]
for level in range(m.c['layers']):
    ffn='layers.%d.'%level; heads=[ffn+'heads.%d.'%h for h in range(2)]
    fused=t.cat([W[h+k] for h in heads for k in 'qkv']).T.contiguous()
    proj=t.cat([W[h+'o'] for h in heads],1).T.contiguous()
    layers.append((fused,proj,W[ffn+'first'].T,W[ffn+'second'].T))
pos=t.stack([W['position.%d'%j] for j in range(3)])
ptr=t.cat([W['pointer.q'],W['pointer.k']]).T.contiguous()
hanids=t.where(Han)[0]; sid=t.tensor(signID+[-1]); inds=t.tensor([[float(j in l) for l in lex] for j in range(len(Han))])
def norm(x):return x*t.rsqrt(1e-6+x.square().mean(1,keepdim=True))
def generate(n,source=None):
    # Layer-independent projection cache. The first key half is written for the following step.
    keys=t.empty(5,C,width,L+1); keys[:,:,:half,0]=0.
    values=t.empty(2,C,2,L,width)
    history=t.zeros(C,L+1,dtype=t.long); total=t.zeros(C,3)
    prescribed=layout(source[:,1:]) if source is not None else None
    noise=Ufree[:C] if source is None else Urep[:C]
    for u in range(L):
        x=n.embed[history[:,u]]
        for level,(qkv,proj,fc1,fc2) in enumerate(layers):
            h=norm(x); q,k,v=(h@qkv).reshape(C,2,3,width).unbind(2)
            cache=keys[2*level:2*level+2].transpose(0,1)
            cache[:,:,:half,u+1]=k[:,:,:half]; cache[:,:,half:,u]=k[:,:,half:]
            values[level,:,:,u]=v
            dots=(q.unsqueeze(2)@cache[:,:,:,:u+1]).squeeze(2)
            att=(dots/math.sqrt(width)+pos[:2,u,:u+1]).softmax(-1)
            x=x+(att.unsqueeze(2)@values[level,:,:,:u+1]).reshape(C,2*width)@proj
            x=x+(norm(x)@fc1).clamp_min(0.)@fc2
        h=norm(x); q,k=(h@ptr).chunk(2,dim=1); keys[4,:,:half,u+1]=k[:,:half]; keys[4,:,half:,u]=k[:,half:]
        cp=(q.unsqueeze(1)@keys[4,:,:,:u+1]).squeeze(1)/math.sqrt(width)+pos[2,u,:u+1]
        raw=h@n.unembed.T+W['bias'][u]; scores=t.cat((raw,cp),1)
        # Softmax partition cancels under masking and temperature; add copy mass before taking powers.
        raw=(scores-scores.amax(1,keepdim=True)).exp(); vocab=raw[:,:len(Han)].scatter_add(1,history[:,:u+1],raw[:,len(Han):]); vocab[:,1]=0
        if prescribed is not None:vocab[:,~Han]=0
        p=vocab.pow(1/.85); p/=p.sum(1,keepdim=True)
        if prescribed is None:
            slot=sid[(p[:,signID].cumsum(1)<noise[:,u,0,None]).sum(1)]; total+=p@inds
        else:
            slot=prescribed[:,u]; total+=((slot<0)[:,None])*(p@inds)
        cdf=p[:,hanids].cumsum(1); hpos=(cdf<noise[:,u,1,None]*cdf[:,-1:]).sum(1)
        history[:,u+1]=t.where(slot<0,hanids[hpos],slot)
    # Spot-check resulting probabilities against the ordinary stock port, not the worker's generator.
    check=prob(n,history[:3]);
    if source is not None:
        assert t.equal(layout(history),layout(source)); check[:,:,~Han]=0;check/=check.sum(-1,keepdim=True); check[~Han[history[:3,1:]]]=0
    assert (mark(check)-total[:3]).abs().max()<1e-10
    return history,total

def contrasts(s):
    l={k:math.log(float(v[:,0].sum()/v[:,1].sum())) for k,v in s.items()}
    ans={}
    for group in 'AHS':
        for lab,suf in [('K',':K'),('F',''),('RB',':B')]+([('RO',':O'),('RM',':M')] if group=='A' else []):
            ans[group+'.'+lab]=l[group+'O'+suf]-l[group+'M'+suf]
    ans['A.R']=sum(ans['A.R'+d] for d in 'MBO')/3
    ans['A.Atn']=ans['A.F']-ans['A.R']; ans['A.E']=ans['A.F']-ans['A.K']
    ans['A.L']=sum(l[a+':O']-l[a+':M'] for a in ('AO','AM'))/2
    ans['A.F-Diag']=ans['A.F']-l['AO:O']+l['AM:M']
    return ans

stock=read(D/'main.pt')['seq']['B'][:C]
y,z=generate(m); assert t.equal(y,stock)
logits=table('rematched.tsv'); g=t.Generator().manual_seed(1422703); cells=doses=0; err=0; result=[]
for j,r in enumerate(logits[1:]):
    assert int(r['axis'])==j
    v=t.randn(width,generator=g);v/=v.norm()
    d=read(D/('control%02d.pt'%j)); ys={}; counts={}; ns={a:steer(a,v,float(r[a+'.absAmp'])) for a in names}
    modified={a for a in names if float(r[a+'.absAmp'])!=d['fits'][a][0]}; doses+=len(modified)
    assert modified=={a for a in names if abs(d['tv'][a]/float(logits[0][a+'.TV'])-1)>=.001}
    for a,n in ns.items():
        counts[a+':K']=mark(prob(n,stock)); ys[a],counts[a]=generate(n); _,counts[a+':B']=generate(n,stock)
        cells+=2*(a in modified)
    for a in ('AO','AM'):
        for donor in ('AO','AM'):
            _,counts[a+':'+donor[-1]]=generate(ns[a],ys[donor]); cells+=int(a in modified or donor in modified)
    summary=contrasts(counts)
    err=max(err,max(abs(float(r[k])-v) for k,v in summary.items()));assert err<1e-10,(j,summary)
    result.append(summary); print('axis',j,'ok %.1fs'%(time.monotonic()-start),flush=True)
ref=contrasts({a:v[:C] for a,v in read(HERE/'verified.pt')['stats'].items() if not a.startswith('B')})
assert max(abs(float(logits[0][k])-v) for k,v in ref.items())<1e-10
note('Post hoc TV rematch only. Original B identical on',C,'rows. Independently resampled',len(result)*16,'rematched cells (including reused); changes',doses,'of',len(result)*len(names),'doses affecting',cells,'cells. Max TSV log discrepancy %.3g'%err)
for k,r in ref.items():
    vals=[abs(o[k]) for o in result]; beaten=sum(y>=abs(r) for y in vals)
    note('Post hoc',k,'PC %+.4f max %.4f >=PC %d/%d'%(r,max(vals),beaten,len(result)))
assert sha(weights)==PIN; note('SHA256 after sensitivity',PIN,'elapsed %.1fs'%(time.monotonic()-start)); f.close()
