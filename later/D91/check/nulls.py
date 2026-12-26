"""Independent direction sampling + challenge, no imports from the audited run.
Run via dpy nulls.py after verify.py. Optional wall-stop as UNIX timestamp.
"""
import sys
sys.dont_write_bytecode=True
from verify import *
stop=int(sys.argv[1]) if len(sys.argv)>1 else math.inf
log('C sign sensitivity is post hoc only: see PREREG-ADDENDUM.md',sha('PREREG-ADDENDUM.md'))
ctrl=rows('controls.tsv')
family=['gauss','standin']; vecs=[]
# Reconstruct every rank draw from scratch. Compare eigenspace to SVD to retain torch's arbitrary sign in C.
noise=t.randn((39,128),generator=gen(910601)); rank_rng=gen(910602)
for a in noise: vecs.append(norm(a))
allowed=set(m.vocab)-set(core+'君~＊。，？！\n ')
opts=[sorted(m.id[h] for h in allowed if abs(m.id[h]-m.id[ch])<=20) for ch in core]
trials=0
for idx in range(39):
    while True:
        trials+=1
        selected=[pool[t.randint(0,len(pool),(1,),generator=rank_rng).item()] for pool in opts]
        if len(set(selected))==8: break
    chars=m.decode(selected); assert chars==ctrl[idx+39]['standins']
    _,axis,_,z=pcs(chars)
    right=t.linalg.svd(z,full_matrices=False)[2][1]
    assert abs(abs(axis@right)-1)<1e-10
    vecs.append(axis*t.sign(axis@right))
for j,(vec,o) in enumerate(zip(vecs,ctrl)):
    assert abs(vec.norm()-1)<1e-12 and float(abs(vec@v-float(o['cos_pc2'])))<1e-10
    assert o['bank']==family[j//39] and int(o['index'])==j%39
log('Directions independently drawn: 39 Gaussian seed 910601, 39 rank PC2 seed 910602, trials',trials,'all cosines and stand-ins match')
# A different incremental implementation from the worker: fused head projections,
# composition of O and V before attention, explicit store of previous raw left halves,
# pointer normalizer cancels after sampling-temperature exponentiation.
d=128; half=64; vocab=384; col=t.tensor([I,Y]); sqrt_d=math.sqrt(d)
loc=t.stack([W['position.0'],W['position.1']])
mat=[]; ff=[]
for k in range(2):
    heads=[f'layers.{k}.heads.{h}.' for h in range(2)]
    mat.append(t.cat([a for n in heads for a in [W[n+'q']/sqrt_d,W[n+'k'],W[n+'o']@W[n+'v']]]).T.contiguous())
    ff.append(tuple(W[f'layers.{k}.'+what].T.contiguous() for what in ['first','second']))
ptr=t.cat([W['pointer.q']/sqrt_d,W['pointer.k']]).T.contiguous()
readout=m.unembed.T.contiguous()
def rn(x): return x*t.rsqrt(1e-6+x.square().mean(1,keepdim=True))
class Stream:
    def __init__(self,n,T):
        self.n=n
        self.ks=[t.empty(n,h,T,d) for h in (2,2,1)]
        self.prev=[t.empty(n,h,T,half) for h in (2,2,1)]
        self.vs=[t.empty_like(x) for x in self.ks[:2]]
    def score(self,k,j,queries,raw):
        key=self.ks[k]; lag=self.prev[k]
        if j: key[:,:,j,:half]=lag[:,:,j-1]
        else: key[:,:,j,:half].zero_()
        lag[:,:,j]=raw[:,:,:half]; key[:,:,j,half:]=raw[:,:,half:]
        dot=(key[:,:,:j+1]@queries.unsqueeze(-1)).squeeze(-1)
        if k==2: return dot[:,0]+W['position.2'][j,:j+1]
        return dot+loc[:,j,:j+1]
    def push(self,h,j,ids=None):
        for k in (0,1):
            x=rn(h)@mat[k]
            q,raw,val=x.view(self.n,2,3,d).unbind(2)
            att=t.softmax(self.score(k,j,q,raw),-1)
            vs=self.vs[k]; vs[:,:,j]=val
            y=att.unsqueeze(-2)@vs[:,:,:j+1]
            h=h+y.squeeze(-2).sum(1)
            h=h+(rn(h)@ff[k][0]).clamp_min_(0)@ff[k][1]
        z=rn(h)
        a,b=(z@ptr).view(self.n,1,2,d).unbind(2)
        p=self.score(2,j,a,b)
        if ids is None: return
        logits=z@readout+W['bias'][j]
        wt=logits.exp().scatter_add_(1,ids[:,:j+1],p.exp()); wt[:,1]=0
        wt.pow_(1/.85)
        return wt/wt.sum(1,keepdim=True)

def test_stream():
    ids=fixed[:8]
    err=0
    for k in labels[:3]:
        state=Stream(8,80); table=tab(k)
        probs=t.stack([state.push(table[ids[:,i]],i,ids) for i in range(80)],1)
        err=max(err,float((probs-predict(ids,table)).abs().max()))
    log('Independent fused OV streaming gate stock, PC2± against stock forward, steps',ids.numel()*3,'max error',err)
    assert err<1e-10

def challenge_C():
    state=Stream(256,28); ids=t.cat((back,t.tensor(m.encode('~我愛')).repeat(256,1)),1)
    for j in range(26): state.push(E[ids[:,j]],j)
    def swap(shift):
        out=[]
        for ch,sign in [(I,-1),(Y,1)]:
            ids[:,26]=ch
            state.push((E[ch]+sign*shift).expand(256,-1),26)
            out.append(state.push(E[ids[:,27]],27,ids)[:,pair])
        return t.stack(out)
    base=swap(0); role_change=swap(role)
    err=max(float((base-local()).abs().max()),float((role_change-t.stack([cprops('我',-role),cprops('你',role)])).abs().max()))
    log('C independent cache vs stock per-background max error',err); assert err<1e-10
    target=float(effects(base,role_change)[:,3].mean()); results=[]
    for idx,vec in enumerate(vecs):
        vals=[float(effects(base,swap(s*g*vec))[:,3].mean()) for s in [1,-1]]
        results.append(vals); assert abs(float(ctrl[idx]['C'])-vals[0])<1e-9,(idx,vals)
    for group,arr in zip(family,t.tensor(results).chunk(2)):
        reg=arr[:,0].abs(); adv=arr.abs().amax(1)
        log(f'C {group} n={len(reg)} max={max(reg):.5f} ≥target={int((reg>=abs(target)).sum())}/39, post hoc better-sign max={max(adv):.5f} ≥target={int((adv>=abs(target)).sum())}/39 vs {target:+.5f}')
    stamp('C all signed controls exact to tolerance; post hoc both signs done')
    return results

def challenge_B():
    # torch.multinomial single-draw uses an exponential race. Same independent random tape for each arm.
    # Validate every draw across the archived first 96 seeds and all five study arms before trusting it.
    streams=[gen(first+j) for j in range(96)]
    tape=t.empty(80,96,384)
    for rank in range(80):
        for j,gg in enumerate(streams): tape[rank,j].exponential_(1,generator=gg)
    state=Stream(96,80)
    def write(table):
        ids=t.zeros(96,81,dtype=t.long)
        for j in range(80):
            p=state.push(table[ids[:,j]],j,ids)
            ids[:,j+1]=(p/tape[j]).argmax(1)
        return ids
    for key in labels:
        generated=write(tab(key)); ref=records[key][:96]
        assert t.equal(generated,ref),(key,t.count_nonzero(generated!=ref))
    stamp('B control decoder anchored, 5 × 96 × 80 =',len(labels)*96*80,'sampled tokens exact')
    def draw(vec):
        ab=[]
        for s in (1,-1):
            seq=write(E+s*vec*g/4)[:,1:]
            ab.append((seq.unsqueeze(2)==col).sum((0,1)).double())
        return t.stack(ab)
    return draw

def draw_A(vec): return t.stack([fixedpair(fixed[:96],E+s*g*vec/4).sum(0) for s in [1,-1]])

def challenge_AB(ctest):
    draw_B=challenge_B(); tested={'A':{},'B':{}}
    order={stage:sorted(range(78),key=lambda j:abs(float(ctrl[j][stage])),reverse=True) for stage in tested}
    def test(stage,j):
        if j in tested[stage]: return
        o=ctrl[j]; result=(draw_A if stage=='A' else draw_B)(vecs[j])
        target=t.tensor([[float(o[f'{stage}_{p}_{c}']) for c in '我你'] for p in ['plus','minus']])
        diff=float((result-target).abs().max()); val=float(ratio(result)[0]-ratio(result)[1]); err=abs(val-float(o[stage]))
        assert diff<1e-9 and err<1e-9 and (stage=='A' or diff==0),(stage,j,diff,err)
        tested[stage][j]=(val,diff)
        log(f'{stage} verified {o["bank"]} {o["index"]} effect={val:+.5f} totals_err={diff:.3g} C={ctest[j][0]:+.5f} C_sign_reversal={ctest[j][1]:+.5f}')
    def report():
        for s,checked in tested.items():
            for name in family:
                vals=[(abs(z),diff) for j,(z,diff) in checked.items() if ctrl[j]['bank']==name]
                if vals: log(f'{s} {name} checked={len(vals)}/39 largest magnitude={max(vals)[0]:.5f} totals max abs error={max(e for _,e in vals):.4g}')
        stamp('Control rerun totals',{s:len(z) for s,z in tested.items()})
    # B anchor and worst competitors first. Then A in full, then B by strength while time remains.
    for s in ['B','A']:
        for name in family:
            for j in [j for j in order[s] if ctrl[j]['bank']==name][:2]: test(s,j)
    stamp('A/B strongest two per family done')
    for s in ['A','B']:
        for j in order[s]:
            if time.time()>stop:
                log('Stopped at wall guard; remaining controls audited via receipts only.'); report(); return
            if j in tested[s]: continue
            test(s,j)
            if len(tested[s])%10==0: stamp('Rerun',s,len(tested[s]))
        stamp(s,'all effects verified')
    report()

if __name__=='__main__':
    test_stream(); cres=challenge_C(); challenge_AB(cres); gate('end'); stamp('Null verification concluded')
