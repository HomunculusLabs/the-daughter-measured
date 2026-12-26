"""Explain the first R check failure by comparison with direct, freshly materialized forks."""
import sys
sys.dont_write_bytecode=True
import analyze as a
import torch as t
# Keep exact originals from the stopped attempt; never overwrite the original receipts.
for fn,dest,sha in [('output.txt','blocked-output.txt','e8eeaf16db9587de5e34e39d7c6bffa05645aa9ae30780204297967d98b3b4ef'),('PREREG.md','PREREG-as-registered.md','c8ae4d6e2cdfc756e02d9a490ad85471db00af3065261f83db589ab34cb2e6c2')]:
    src=a.HERE/fn
    target=a.HERE/dest
    if not target.exists() and a.digest(src)==sha: target.write_bytes(src.read_bytes())
    assert a.digest(target)==sha
    print(dest,sha)
a.setup()
M=a.M
em=t.cat([a.m.embed[a.I],a.catvec[None],*a.E.values()])
u=t.cat([a.outcat[None].expand(M+1,-1),*a.U.values()])
tokens=t.cat([a.I,t.full((1+3*M,),a.C)])
lengths=t.randint(1,a.L+1,(a.N,),generator=a.rng(97))
ids=a.gen_batch(range(a.FIRST,a.FIRST+12))
err_before=t.zeros(5)
err_after=t.zeros(5)
err_direct=t.zeros(5)
err_neighbor=t.zeros(2)
for b in range(12):
    p=ids[b,:int(lengths[b])]
    pr=a.fanout(p,em,tokens,u)
    loss=a.read_distance(pr)
    j=a.js('歲'); alt=a.js('聽')
    keep=t.ones(384,dtype=t.bool)
    keep[[a.C,a.STAR,int(a.I[j])]]=False
    def plain(vec):
        vec=vec[:,keep]
        vec=vec/vec.sum(1,keepdim=True)
        return (vec[0]*(vec[0]/vec[1:]).log()).sum(1)
    def direct(z,token):
        return a.direct(z,t.cat([p,t.tensor([token])])[None])[0,-1]
    old=[0,1+j,1+alt,M+2+j,2*M+2+j]
    new=[0,1+j,1+alt,M+1+j,2*M+1+j]
    go=pr[[j]+[M+k for k in old]]
    gn=pr[[j]+[M+k for k in new]]
    brute=t.stack([direct(a.m,int(a.I[j])),direct(a.m,a.C),direct(a.fork(j,'full'),a.C),direct(a.fork(alt,'full'),a.C),direct(a.fork(j,'tag'),a.C),direct(a.fork(j,'sound'),a.C)])
    neighbors=t.stack([direct(a.fork(j+1,k),a.C) for k in ['tag','sound']])
    target=loss[j,[0,j+1,alt+1,-2,-1]]
    err_before=t.maximum(err_before,(plain(go)-target).abs())
    err_after=t.maximum(err_after,(plain(gn)-target).abs())
    err_direct=t.maximum(err_direct,(plain(brute)-target).abs())
    err_neighbor=t.maximum(err_neighbor,(neighbors-go[-2:]).abs().amax(1))
print('target',a.V[a.I[j]], 'next in ID order',a.V[a.I[j+1]])
for label,v in [('original indices',err_before),('correct indices',err_after),('direct forks',err_direct),('original partial indices match next donor',err_neighbor)]: print(label, ' '.join(f'{k:.8e}' for k in v))
assert err_before.max()>5 and err_before[:3].max()<1e-9 and err_direct.max()<1e-9 and err_neighbor.max()<1e-9 and err_after.max()<1e-9
# Sanity check the remaining vectorized path without examining any cohort endpoints.
pre=ids[:4,:6]
js=t.tensor([next(j for j in range(M) if a.I[j] not in line) for line in pre])
follow=t.tensor([a.ID['字']]*4)
delta=a.h_batch(pre,js,follow)
for row in range(4):
    seq=t.cat([pre[row],t.tensor([a.C])])[None]
    def pair(z):
        pp=a.direct(z,seq)[0]; return t.stack([pp[-2,a.C],pp[-1,follow[row]]]).log()
    assert a.maximum(pair(a.fork(int(js[row]),'full'))-pair(a.m)-delta[row])<1e-9
print('H pair arithmetic PASS; sha256 after',a.digest(a.WEIGHT))
