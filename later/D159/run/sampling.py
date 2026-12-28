"""D159: independent no-target ancestral paths, independent direct controls.
All retained draw probabilities are BEFORE the no-hit change of measure.
"""
from analyze import t,T,K,TEMP,log,sha,Path,PRE,json,gold,witness
from reader import Fast,check,mask,rank,policy

ARMS=[('月',0,1536),('月',K,1536),('月',0,1536),('月',K,1536),
      ('幸',0,3072),('幸',K,6144),('貓',0,3072),('貓',K,16384)]
B=128

def audit_example(m,ids,uniform,q,cond,k,target,total):
    # Whole-prefix stock inference on fixed examples; recompute CDF by direct sums,
    # not searchsorted. Causality: row j always predicts token j+1.
    ids=ids[:6]; lp=m.forward(ids[:,:-1]); p=gold(lp,k)
    err=(p[...,target]-q[:6]).abs().max().item()
    if cond:
        est=1.-(1.-p[...,target]).prod(-1)
        err=max(err,(est-total[:6]).abs().max().item())
        p[...,target]=0
    cdf=(p/p.sum(-1,keepdim=True)).cumsum(-1)
    obs=(uniform[:6,:,None]>=cdf).sum(-1)
    assert t.equal(obs,ids[:,1:]) and err<1e-9
    return err

def positive_check(m,data,record):
    # Every nonzero candidate, including lookaheads, compared under stock forward.
    de=m.id['的']; cat=m.id['貓']; ids=data['ids'].long(); q=data['q']
    pd=data['pd']; qd=data['qd']; rc=data['rank']; rb=data['brank']
    assert t.equal(rc<=K,q>0) and t.equal(rb<=K,qd>0)
    atde=ids[:,1:-1].eq(de)
    overlap=(qd[atde]-q[:,1:][atde]).abs().max().item()
    assert overlap<1e-10
    assert t.equal(rb[atde],rc[:,1:][atde])
    log('same 的 branch as sampled next context:',int(atde.sum()),'overlap max |dq|',overlap)
    best=record['k']; smaller=None; bestcandidate=999; peakerr=0.; checked=0
    with open('support.tsv','w') as out:
        print('kind\trow0\tdraw1\tcat_rank\twhole_k\tqcat\tqde_if_branch\tstock_path',file=out)
        for branch,entries in [(False,(q>0).nonzero()),(True,((pd*qd)>0).nonzero())]:
            for row,j in entries.tolist():
                prefix=ids[row,:j+1].tolist()+([de] if branch else [])
                x=t.tensor(prefix); lp=mask(m.forward(x[None])[0]); p=gold(lp,K)
                scores=lp.gather(1,t.tensor(prefix[1:]+[cat])[:,None]); ranks=(lp>=scores).sum(1)
                kmax=int(ranks.max()); assert kmax<=K and cat not in prefix
                if branch:
                    peakerr=max(peakerr,abs(p[-1,cat].item()-qd[row,j].item()),abs(p[-2,de].item()-pd[row,j].item()))
                else: peakerr=max(peakerr,abs(p[-1,cat].item()-q[row,j].item()))
                assert int(ranks[-1])==int(rb[row,j] if branch else rc[row,j])
                text=m.decode(prefix)+'貓'; bestcandidate=min(bestcandidate,kmax)
                if kmax<best: best=kmax; smaller=text
                print('的-lookahead' if branch else 'plain',row,len(prefix),int(ranks[-1]),kmax,p[-1,cat].item(),p[-2,de].item() if branch else '-',repr(text),sep='\t',file=out)
                checked+=1
    log('stock PASS positive candidates, plain + legal lookahead (overlap counted twice)',checked,'best k in these',bestcandidate,'max |dq|',f'{peakerr:.4g}')
    assert peakerr<1.e-10
    if smaller is not None: witness(m,smaller,'incidental-new')

def arm(m,f,num,token,k,n,record):
    branch=num==8; target=m.id[token]; de=m.id['的']; cond=num not in (3,4)
    g=t.Generator().manual_seed(1592800+num)
    log('FRESH',num,'seed',g.initial_seed(),token,'policy',k or 'full','conditioned',cond,'B',B,'n',n)
    assert n%B==0
    ids=t.zeros((n,T+1),dtype=t.long); q=t.empty(n,T,dtype=t.float64); ranks=t.empty(n,T,dtype=t.int16)
    total=t.zeros(n,dtype=t.float64); survival=t.ones_like(total)
    if branch:
        pd=t.empty((n,T-1),dtype=t.float64); qd=t.zeros_like(pd); rb=t.empty(n,T-1,dtype=t.int16)
    example=0.; cache=f.cache(B); ext=t.full((B,),de); last=B
    for offset in range(0,n,B):
        r=slice(offset,offset+B); u=t.rand((B,T),generator=g,dtype=t.float64)
        for j in range(T):
            lp=cache.read(ids[r,j],j); p=policy(lp,k)
            q[r,j]=p[:,target]; ranks[r,j]=rank(lp,target)
            if branch and j+1<T:
                # Price a possible 的 then 貓 at the current prefix. A nonqualifying
                # branch's cat hazard is zero by rank; avoid unnecessary softmaxes.
                pd[r,j]=p[:,de]
                b=cache.read(ext,j+1); br=rank(b,target); rb[r,j]=br
                ix=(br<=K)
                if ix.any(): qd[r,j][ix]=policy(b[ix],K)[:,target]
            if cond:
                total[r].addcmul_(survival[r],q[r,j]); survival[r].mul_(1.-q[r,j])
                p[:,target]=0.  # no backfilling; support chosen before removal
            cdf=p.cumsum(1)
            # Scaling the uniform by remaining mass is the same as renormalizing.
            z=(u[:,j]*cdf[:,-1]).unsqueeze(1)
            pick=t.searchsorted(cdf,z.contiguous(),right=True)
            assert (p.gather(1,pick)>0.).all()
            ids[r,j+1]=pick[:,0]
        last=offset+B
        if offset in (0,n-B): example=max(example,audit_example(m,ids[r],u,q[r],cond,k,target,total[r]))
        if last%2048==0 or (offset==0 and branch): log('arm',num,'progress',last,'of',n)
    assert not (ids==1).any() and last==n
    if cond:
        assert not (ids==target).any()
        err=(total+survival-1).abs().max().item(); assert err<1e-10
        if k: assert t.equal(q>0,ranks<=k)
        else: assert (q>0).all()
    else:
        total=(ids==target).any(1).double(); err='direct'
    data=dict(ids=ids.short(),q=q,rank=ranks,total=total,token=token,k=k,n=n,cond=cond,arm=num,pre=PRE)
    if branch:
        data.update(pd=pd,qd=qd,brank=rb)
        positive_check(m,data,record)
    if num==7:
        # A final rank below the search k is necessary for a better witness.
        for i,j in (ranks<record['k']).nonzero().tolist():
            x=ids[i,:j+1]; lp=mask(m.forward(x[None])[0]); coords=t.cat([x[1:],t.tensor([target])])
            cost=(lp>=lp.gather(1,coords[:,None])).sum(1).max().item()
            if cost<record['k']: witness(m,m.decode(x.tolist())+'貓','incidental-full')
    out=f'arm{num}.pt'; t.save(data,out)
    log('arm',num,'stock replay 12 paths',12*T,'CDF draws match; target/survival max error',f'{example:.4g}','identity max',err,'estimate/plain',f'{total.mean():.12g}','min_target_rank',int(ranks.min()),'sha256',sha(out))

def simulate(m):
    f=Fast(m); check(m,f)
    record=json.loads(Path('search.json').read_text()); assert record['pre']==PRE
    log('policy and no-target trajectories; no stored prefixes used, inverse CDF, seed 1592800 + arm number')
    for num,(token,k,n) in enumerate(ARMS,1):
        arm(m,f,num,token,k,n,record)
    log('DONE trajectory count',sum(n for token,k,n in ARMS),'draws',sum(n*T for token,k,n in ARMS),'additional 的 evaluations',(T-1)*ARMS[-1][2])
