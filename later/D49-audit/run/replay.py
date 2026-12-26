"""Independent direct-forward replay. No D49 code imports (including generator)."""
import sys
sys.dont_write_bytecode=True
from base import *
setup('replay.txt')
print('D49-audit native forward, torch',T.__version__,'T=0.85 len=80 ~; D15',len(CH),'Chinese; mapped',sum(x>=0 for x in sheet.values()),'no exact row',''.join(c for c in CH if sheet[c]<0),'rows 96-114; strongest row verified')
mods={k:new(k) for k in (1,2,4,8)}; off=new(off=True)
for k,mo in mods.items():
    changed=[n for n in m.W if not T.equal(m.W[n],mo.W[n])]
    assert changed==(['descriptors'] if k!=1 else [])
    assert T.equal(mo.W['descriptors'][96:115],k*m.W['descriptors'][96:115])
    assert T.equal(mo.W['descriptors'][:96],m.W['descriptors'][:96]) and T.equal(mo.W['descriptors'][115:],m.W['descriptors'][115:])
print('x1/2/4/8 tensor scope OK; pointer-off: pointer scores -inf')
def prob(lp):
    lp=lp.clone();lp[...,1]=-T.inf
    return T.softmax(lp/0.85,dim=-1)

def brute(mo,ids,subset):
    ids=T.as_tensor(ids,dtype=T.long); pre=prob(mo.forward(ids[None])[0,-1])
    end=[]
    for chunk in subset.split(24):
        ip=T.cat((ids.expand(len(chunk),-1),chunk[:,None]),1)
        end.append(prob(mo.forward(ip)[:,-1])[:,cl])
    return pre,T.cat(end)

def one(seed,mo,b):
    ids=[0]; previous=None; here=None; rng=T.Generator().manual_seed(seed); gg=T.Generator().manual_seed(seed+10**9)
    events=[]
    for t in range(80):
        q=prob(mo.forward(T.tensor([ids]))[0,-1]); choice=int(T.multinomial(q,1,generator=rng))
        if isword[ids[-1]]: here=ids[-1]
        if V[choice] in CLOSE:
            if previous is not None and isword[ids[-1]] and b is not None:
                score=qprev*isword*T.exp(mates[previous].double()*(b/.85))
                cand=T.topk(score,128).indices
                _,pu=brute(mo,ids[:-1],cand)
                ix=int(T.multinomial(score[cand]*pu.sum(1),1,generator=gg)); here=int(cand[ix]); events.append([t,previous,ids[-1],here])
                if here!=ids[-1]:
                    ids[-1]=here; choice=int(cl[T.multinomial(pu[ix],1,generator=gg)])
            if here is not None: previous=here
            if choice==0: previous=None
            here=None
        ids.append(choice); qprev=q
    return ids,events

def swap():
    cc=Counter();slots=[]
    for s in d15():
        L=lines(s)
        cc.update(l[0][-1] for st in L for l in st)
        st=next((z for z in L if len(z)>1),None)
        if st: slots.append((s,st[0][1],st[1][1]))
    print('swap: D15',len(d15()),'texts,',len(slots),'slots, seed 20261232; 8 subs; raw forward next-char on fixed prefixes')
    g=T.Generator().manual_seed(20261232); batches=[]; selves=[]; masks=[]; codes=[]
    for s,pa,pb in slots:
        pool=[c for c in cc if cc[c]>=5 and c!=s[pa]]
        sub=[pool[i] for i in T.randperm(len(pool),generator=g)[:8]]
        batches.append(T.tensor([m.encode(s[:pa]+c+s[pa+1:pb]) for c in sub]))
        selves.append([I[c] for c in sub]); masks.append([[not rh(a,b) and a!=b for b in sub] for a in sub]); codes.append(sub)
    sub=T.tensor(selves); ctrl=T.tensor(masks).double(); mask=ctrl.sum(-1)>0; ctrl/=ctrl.sum(-1,keepdim=True).clamp(min=1)
    sims={}; endindex={}
    for k,mo in mods.items():
        Q=T.stack([mo.forward(b)[:,-1].exp() for b in batches])
        for name,partner in [('row',mates[sub]),('r18',T.tensor([[[c in PY and cls(a,c) for c in V] for a in u] for u in codes]) if k==1 else None)]:
            if partner is None: continue
            ctrl0=ctrl
            if name=='r18':
                ctrl0=T.tensor([[[not cls(a,b) and a!=b for b in u] for a in u] for u in codes]).double(); ctrl0/=ctrl0.sum(2,keepdim=True).clamp(min=1)
            A=partner.double()@Q.transpose(1,2)
            num=(A.diagonal(dim1=1,dim2=2)*(ctrl0.sum(-1)>0)).sum(-1); den=(A*ctrl0).sum((1,2))
            rat=float(num.sum()/den.sum()); bt=T.cat([(w@num)/(w@den) for w in weights(len(slots),200+k)])
            if name=='row':
                sims[k]=bt; endindex[k]=rat
                print(f'x{k} swap {tri(rat,bt)}; upper <1.5? {ci(bt)[1]<1.5}')
            else:
                p=Q.gather(2,sub[:,None,:].expand(-1,8,-1)); same=p.diagonal(dim1=1,dim2=2).sum()
                print(f'D15 swap = {rat:.3f} itself={7*same/(p.sum()-same):.3f}')
        del Q
    # audit contrast on paired slots (same most recent selection/batches)
    for k in (2,4,8):
        a=[];d=[]
        for mo in [mods[k],mods[1]]:
            Q=T.stack([mo.forward(b)[:,-1].exp() for b in batches]); A=mates[sub].double()@Q.transpose(1,2)
            a.append((A.diagonal(dim1=1,dim2=2)*mask).sum(-1));d.append((A*ctrl).sum((1,2)))
        dif=T.cat([(w@a[0])/(w@d[0])-(w@a[1])/(w@d[1]) for w in weights(len(slots),976)])
        print('AUDIT paired swap difference x'+str(k)+' minus x1',tri(endindex[k]-endindex[1],dif,'+.3f'))

rit=m.generate('~',80,temperature=.85,seed=20261225)
assert rit==(X/'poem.txt').read_text().rstrip('\n') and NOTE.read_text().rstrip('\n').endswith(rit)
for d in ('D51','D52'): assert (R/f'20261225-wave7-{d}/poem.txt').read_text().rstrip('\n')==rit
(H/'poem.txt').write_text(rit+'\n');print('ritual D49 D51 D52 20261225: matched')
for k,mo in mods.items():
    A=poems('STOCK' if k==1 else f'turned-up-{k}')
    assert all(mo.generate('~',80,temperature=.85,seed=i)==s for i,s in A[:3]);print(f'generate() x{k} first 3 cached poems identical')
held=arm('STOCK')['ids'][:500]
for k,mo in mods.items():
    l=T.cat([-mo.forward(b[:,:-1]).gather(2,b[:,1:,None]).mean((1,2)) for b in held.split(24)])
    if k==1: base=l
    print('held stock first 500; x'+str(k),f'mean nats={l.mean():.3f} delta={l.mean()-base.mean():+.3f}')
swap()
seen=0; nreplay=0; nlp=0; maxerr=0
for path in sorted(CACHE.glob('arm-*.pt')):
    nm=path.stem[4:]; a=arm(nm); z=poems(nm);start,count=4900001,1000
    if nm.startswith('sheet-'): start=(4910001 if 'pushed' in nm else 4920001)+200*int(nm.split('-')[-1]); count=200
    assert len(z)==len(a['ids'])==count and [i for i,s in z]==a['seeds'].tolist()==list(range(start,start+count))
    assert all(m.decode(ids)==s and s.startswith('~') and len(s)==81 and '＊' not in s for ids,(i,s) in zip(a['ids'].tolist(),z))
    seen+=count; mo=off if nm.startswith('pointer-off') else mods[int(nm[-1])] if nm.startswith('turned-up') else m
    b=0 if nm=='REDRAW' else float(nm.split('-')[-2 if count==200 else -1]) if 'push' in nm or 'forced' in nm else None
    ids,events=one(start,mo,b)
    assert ids==a['ids'][0].tolist(),(nm,'first seed disagreement',m.decode(ids),z[0])
    if b is not None: assert events==[q[1:] for q in a['rec'].tolist() if q[0]==0]
    nreplay+=1
    # independently recompute the untempered log probabilities of every cached emitted token
    for r,lp in zip(a['ids'].split(24),a['lp'].split(24)):
        f=mo.forward(r[:,:-1]).gather(2,r[:,1:,None]).squeeze(-1)
        maxerr=max(maxerr,float((lp-f).abs().max())); nlp+=lp.numel()
    print(f'{nm}: TSV/tensor/ID/seed {len(z)} OK; direct replay {start} exact; {len(events)} redraws; lp max so far {maxerr:.3g}')
assert maxerr<1e-9
print(f'ALL {seen:,} cached poems, {nreplay} first seeds replayed, {nlp:,} log probabilities, max abs {maxerr:.3g}')
for nm in ('STOCK','push-4','push-8','pointer-off-push-4'):
    a=arm(nm); mo=off if nm.startswith('pointer') else m
    d=T.load(CACHE/('odds-'+nm+'.pt'),weights_only=True,map_location='cpu'); gap=0; tr=0; held=[]
    sample=40 if nm=='STOCK' else 8
    for i in T.linspace(0,len(d)-1,sample).long():
        p,t,prev,_,_=a['rec'][i].tolist(); pre,after=brute(mo,a['ids'][p,:t],words)
        q=T.zeros(len(V),dtype=F); q[words]=pre[words]*after.sum(1);q/=q.sum();gap=max(gap,float((q-d[i]).abs().max()))
        if 'cand' in a:
            u=q[a['cand'][i].long()]; held.append(float(u.sum()));tr=max(tr,float((u/u.sum()-a['own'][i]).abs().max()))
    print(f'{nm}: all-376 brute checks sample {sample} max |error|={gap:.3g}, top128 error={tr:.3g} min mass={min(held) if held else None}')
    assert gap<1e-5 and tr<1e-6
for first,ss in donors():
    assert m.generate('~',80,temperature=.85,seed=first)==ss[0]
print('D42/D47 stock donor first seeds match; D28 first stock seed:')
i,s=d28()[0]; assert m.generate('~',80,temperature=.85,seed=i)==s; print(i,'match')
assert all(T.equal(m.W[n],mods[1].W[n]) for n in m.W)
finish()
