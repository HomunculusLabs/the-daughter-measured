"""Fixed-budget minimax search only. No Monte Carlo observations used here."""
from analyze import t,log,witness,K,T,TEMP,Path,json,PRE,gold
from reader import mask,policy,rank,check,Fast
import random, math

def early(m,ids):
    # Stock full forward in chunks for short trees, inclusive of the trial 的 edge.
    out=[]; de=m.id['的']
    for x in ids.split(256):
        tail=t.full((len(x),1),de)
        out.append(mask(m.forward(t.cat([x,tail],1))[:,-2:]).clone())
    pair=t.cat(out)
    return pair[:,0],pair[:,1]

def full_children(ids,lp,before,prob,cat):
    p=policy(lp,K); p[:,cat]=0
    row,ch=t.where(p>0); new=t.cat((ids[row],ch[:,None]),1)
    r=(lp[row]>=lp[row,ch,None]).sum(1)
    return new,t.maximum(r,before[row]),prob[row]*p[row,ch]

def metrics(a,b,anc,cat,de):
    # Two branches: take cat now or try 的 first. Masked LP input.
    rd=rank(a,de); ra=rank(a,cat)
    ka=t.maximum(anc,ra)
    # Lexicographic k first; tiebreak toward lower final rank then likelihood.
    cost_a=ka.double()+0.001*ra.double()-0.005*a[:,cat]
    if b is None:
        return cost_a,ka,t.zeros_like(ka,dtype=t.bool)
    rb=rank(b,cat); kb=t.maximum(t.maximum(anc,rd),rb)
    cost_b=kb.double()+0.001*rb.double()-0.005*b[:,cat]
    via=cost_b<cost_a
    return t.minimum(cost_a,cost_b),t.minimum(ka,kb),via

def select(cost,ids,g,n=48):
    # Protect a high-scoring core, spread others across predecessor and history.
    x=cost.argsort()[:n].tolist(); picked=x[:n//3]
    u=t.rand(len(ids),generator=g,dtype=t.float64).clamp_min_(1e-15)
    noisy=cost+5*u.log().neg().log()
    used=set(picked); last={int(ids[i,-1]) for i in picked}
    order=noisy.argsort().tolist(); ch=ids[:,-1].tolist()
    for i in order:
        if ch[i] in last or i in used: continue
        last.add(ch[i]); picked.append(i); used.add(i)
        if len(picked)>=n*2//3: break
    for i in order:
        if i not in used: picked.append(i); used.add(i)
        if len(picked)>=n: break
    return t.tensor(picked)

def children(ids,lp,anc,bias,g,cat):
    sorted_lp,ordr=lp.sort(1,descending=True)
    # Early explore top choices, good preceding characters and random legal moves.
    legal=lp>sorted_lp[:,K:K+1]; legal[:,cat]=False
    rnd=t.rand(lp.shape,generator=g,dtype=t.float64).clamp_min_(1.e-15)
    score=-(-rnd.log()).log()+bias[None,:]+0.09*lp
    score.scatter_(1,ordr[:,:8],100.)
    score[~legal]=-t.inf
    ch=score.topk(32,1).indices
    assert legal.gather(1,ch).all()
    row=t.arange(len(ids)).repeat_interleave(ch.size(1)); tok=ch.flatten()
    r=(lp[row]>=lp[row,tok,None]).sum(1)
    return t.cat([ids[row],tok[:,None]],1),t.maximum(anc[row],r),row

def local(m,candidates,rng):
    cat=m.id['貓']; unk=1
    archive={}
    for cost,seq in candidates: archive[seq]=min(cost,archive.get(seq,1e6))
    seen=set(archive); n=spent=rounds=0
    for turn in range(24):
        pool=sorted(archive,key=archive.get)[:64]
        proposals=[]
        for attempt in range(512*6):
            donor=rng.choice(pool)
            parent=pool[int((rng.random()**3)*len(pool))]
            x=list(parent[1:-1]); other=donor[1:-1]
            if not x or not other: continue
            for _ in range(1+(rng.random()<.3)):
                if not x: break
                # Insert/delete/substitute, sometimes splice, sometimes copy neighbors.
                i=rng.randrange(len(x)); v=rng.random()
                y=rng.choice(other) if rng.random()<.42 else rng.randrange(384)
                if y in (unk,cat): continue
                if v<.16: del x[i]
                elif v<.38: x.insert(i,y)
                elif v<.52: x[i:]=other[rng.randrange(len(other)):]
                elif v<.62:
                    j=rng.randrange(len(x)); x[i],x[j]=x[j],x[i]
                else: x[i]=y
            seq=(0,*x,cat)
            if seq in seen or not 2<=len(seq)-1<=T: continue
            if spent+len(seq)-1>400000: break
            proposals.append(seq); seen.add(seq); n+=1; spent+=len(seq)-1
            if len(proposals)==512: break
        if not proposals: break
        rounds+=1
        # Padded (causal) full stock forward; score real draws only.
        proposals.sort(key=len)
        for i in range(0,len(proposals),64):
            paths=proposals[i:i+64]; width=len(paths[-1])-1
            x=t.tensor([s+(0,)*(width+1-len(s)) for s in paths]); length=t.tensor([len(s)-1 for s in paths])
            lp=mask(m.forward(x[:,:-1])); target=lp.gather(2,x[:,1:,None]); rr=(lp>=target).sum(-1)
            rr[t.arange(width)[None,:]>=length[:,None]]=0
            val=rr.amax(1).double()+.001*rr[t.arange(len(paths)),length-1]-.005*target[t.arange(len(paths)),length-1,0]
            for s,score in zip(paths,val.tolist()): archive[s]=score
    best=min(archive,key=archive.get)
    log('refinement rounds',rounds,'candidates',n,'token cost',spent,'(before causal batch padding)')
    assert n<=24*512 and spent<=400000
    return best

def search(m):
    f=Fast(m); check(m,f)
    g=t.Generator().manual_seed(1592701); rng=random.Random(1592701)
    cat=m.id['貓']; de=m.id['的']; ids=t.tensor([[0]]); prob=t.ones(1,dtype=t.float64); anc=t.zeros(1,dtype=t.long)
    seeds=[]; first=[]; exact=0.; bestseq=None; bestcost=1e9; tested=looks=0
    bias=t.zeros(384,dtype=t.float64)
    # Promote earlier leads but allow any top-200 edge in the random pool.
    bias[m.encode('上過來住衣兒穿先袖一金枝年')]=2.0
    beam=None; expanded=None
    for d in range(T):
        if d<=2:
            lp,blp=early(m,ids)
            q=policy(lp,K); qb=policy(blp,K)
            assert (q-gold(lp,K)).abs().max()<1e-12
            assert (qb-gold(blp,K)).abs().max()<1e-12
            c=prob*q[:,cat]; via=prob*q[:,de]*qb[:,cat]
            first.append(c.sum().item())
            log('tree depth',d,'parents',len(ids),'surviving mass',f'{prob.sum():.14g}','direct support',int((c>0).sum()),'mass',f'{c.sum():.12g}','via 的 support',int((via>0).sum()),'mass',f'{via.sum():.12g}')
            if d==2:
                exact=sum(first)+float(via.sum()); first.append(float(via.sum()))
                assert abs(prob.sum().item()-1+sum(first[:2]))<1e-11
                log('exact early top-200 貓: first 3 draws plus 的 part of draw 4',f'{exact:.12g}')
        else:
            ids,anc,which=children(par,old_lp,old_anc,bias,g,cat)
            expanded.inherit(beam,which,d)
            lp=expanded.read(ids[:,-1],d)
            blp=expanded.read(t.full((len(ids),),de),d+1) if d+2<=T else None
        tested+=len(ids); looks+=len(ids) if blp is not None else 0
        cost,k,via=metrics(lp,blp,anc,cat,de)
        valid=(k<=K)
        if valid.any():
            for j in cost.masked_fill(~valid,t.inf).argsort()[:min(8,int(valid.sum()))].tolist():
                s=tuple(ids[j].tolist())+((de,) if via[j] else ())+ (cat,)
                seeds.append((float(cost[j]),s))
                if float(cost[j])<bestcost:
                    bestcost=float(cost[j]); bestseq=s
        if d<2:
            ids,anc,prob=full_children(ids,lp,anc,prob,cat)
            continue
        if d==2:
            short=bestseq
            if short is not None: witness(m,m.decode(short),'short-tree')
            # Gather the best parents. Materialize the cache only after this reduction.
            beam=f.cache(48); expanded=f.cache(48*32)
        if d==T-1: break
        keep=select(cost,ids,g); par=ids[keep]; old_anc=anc[keep]; old_lp=lp[keep]
        if d==2:
            for j in range(d+1): ck=beam.read(par[:,j],j)
            assert (ck[:,2:]-old_lp[:,2:]).abs().max()<1e-9
        else:
            beam.inherit(expanded,keep,d+1)
        # Reward characters that have recently furnished strong predecessors.
        bias.mul_(.92); bias[par[:16,-1]]=3.2
        if d%20==0: log('beam depth',d,'states so far',tested)
    del expanded,beam
    assert tested<=1+200+40000+77*1536 and looks<=tested
    log('search seed 1592701 states',tested,'trial 的 states',looks,'beam parents <=48 children <=32')
    if bestseq is not None:
        kb,_,_=witness(m,m.decode(bestseq),'beam')
        assert kb==math.floor(bestcost)
    else: seeds=[(191.,tuple(m.encode('~一年。我衣上住的貓')))]
    seq=local(m,seeds,rng)
    k,probs,ranks=witness(m,m.decode(seq),'final-search')
    log('S',('SUPPORTED' if k<=160 else 'MISSED'),'bar <=160; <=40 found?',k<=40,'verified upper bound',k,'prior 191 improvement',191-k)
    Path('search.json').write_text(json.dumps(dict(pre=PRE,exact=exact,parts=first,k=k,text=m.decode(seq),ranks=ranks,prob=probs),ensure_ascii=False,indent=2)+'\n')
