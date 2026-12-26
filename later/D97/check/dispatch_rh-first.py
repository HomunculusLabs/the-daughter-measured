"""Follow-up phases of the new verification. Run via dpy, after dispatch.py."""
import sys
sys.dont_write_bytecode=True
from dispatch import *
show('dispatch.py SHA',sha(here/'dispatch.py'))
from daughter import rms_norm
line=[q.split() for q in Path('normalizers.tsv').read_text().splitlines()]
assert [tup[0] for tup in line]==chars
norm=t.tensor([float(tup[1]) for tup in line]); uniqw=t.tensor([bool(int(tup[2])) for tup in line])
# Ignore * and cat from the outset for R. Donor d is then masked in both distributions.
outcomes=t.tensor([i for i in range(len(V)) if i not in (C,U)])
lookup=t.searchsorted(outcomes,donors)
assert t.equal(outcomes[lookup],donors)
inputs=t.cat([m.embed[donors],m.embed[C:C+1],vectors('input')])

def probabilities(prefix):
    # Parallel reads over inserted suffixes. Observe the preprojection states of the prefix via stock.forward.
    saved={}; real=m._scores
    def snap(x,name,pos):
        saved[name]=x[0]
        return real(x,name,pos)
    m._scores=snap
    m.forward(prefix[None]);m._scores=real
    def linear(x,name): return F.linear(x,W[name])
    length=prefix.numel()
    def score(y,name,i):
        # Separate the predecessor and same-place half score before lagging the former.
        q=linear(y,name+'.q')/(m.c['width']**.5)
        prev=linear(saved[name],name+'.k')
        orig=q[:,64:]@prev[:,64:].T
        lag=q[:,:64]@prev[:,:64].T
        selfscore=(q[:,64:]*F.linear(y,W[name+'.k'][64:])).sum(1)
        return F.pad(lag,(1,0))+t.cat((orig,selfscore[:,None]),1)+W['position.'+str(i)][length,:length+1]
    x=inputs
    for layer in ['layers.0','layers.1']:
        y=rms_norm(x);x=x.clone()
        for j in range(2):
            head=layer+'.heads.'+str(j);p=score(y,head,j).softmax(1)
            # Linear projection of a weighted mixture, not a sum of projected values.
            h=p[:,:-1]@saved[head]+p[:,-1:]*y
            x+=linear(linear(h,head+'.v'),head+'.o')
        x+=linear(F.relu(linear(rms_norm(x),layer+'.first')),layer+'.second')
    y=rms_norm(x);ptr=score(y,'pointer',2).exp()
    # No copy of the inserted token can survive the two identity masks.
    mass=(y@m.unembed.T+W['bias'][length]).exp().index_add(1,prefix,ptr[:,:-1])
    return mass[:,outcomes]**(1/temp)

def compare(scores):
    ref=scores[:n].clone();ref[a,lookup]=0;ref/=ref.sum(1,keepdim=True)
    cand=scores[n:n+n+1];logs=cand.log()
    # Cross-entropy with target-specific log partition. Non-normalized probabilities suffice.
    z=cand.sum(1)-cand[:,lookup].T
    kl=t.xlogy(ref,ref).sum(1)[:,None]+z.log()-ref@logs.T
    def paired_kls(matrix):
        b=matrix.clone();b[a,lookup]=0;b/=b.sum(1,keepdim=True);return (t.xlogy(ref,ref)-t.xlogy(ref,b)).sum(1)
    tag=paired_kls(scores[2*n+1:3*n+1]);sound=paired_kls(scores[3*n+1:]);return t.cat((kl,tag[:,None],sound[:,None]),dim=1)

def direct_sub(prefix,donor):
    keep=t.tensor([i for i in range(len(V)) if i not in (C,U,idx[donor])])
    neighbor=chars[chars.index(donor)+1]
    results=[]
    for z,token in [(m,idx[donor]),(m,C),(fork(donor),C),(fork(donor,'tag'),C),(fork(donor,'sound'),C),(fork(neighbor,'tag'),C),(fork(neighbor,'sound'),C)]:
        b=prob(z,t.cat([prefix,t.tensor([token])])[None])[0,-1,keep];results.append(b/b.sum())
    v=t.stack(results);return (v[0]*(v[0]/v[1:]).log()).sum(1)

def read():
    lengths=t.randint(1,81,(len(fresh),),generator=rng(20261322))
    sums=t.zeros(2,n,n+3);counts=t.zeros(2,n);err=wrong=0.
    for i,k in enumerate(lengths.tolist()):
        prefix=fresh[i,:k];mask=~t.isin(donors,prefix);assert C not in prefix
        kl=compare(probabilities(prefix));assert t.isfinite(kl).all()
        if i<12 or i%43==0:
            donor='歲' if i<12 else chars[(i//43*19)%(n-1)];j=chars.index(donor)
            direct=direct_sub(prefix,donor);err=max(err,float((direct[:4]-kl[j,[0,1+j,-2,-1]]).abs().max()))
            if i<12:
                assert chars[j+1]=='記';wrong=max(wrong,float((direct[-2:]-kl[j,-2:]).abs().max()))
        h=int(i>=512);sums[h,mask]+=kl[mask];counts[h]+=mask
        if i==11:show('Direct on 12 prefixes, comparing 歲 KL to 記 partial cards yields',f'{wrong:.3e}','vs corrected direct',err)
        if (i+1)%256==0: elapsed('R prefixes '+str(i+1))
    assert err<1e-9 and abs(wrong-5.541)<.0005
    show('R all direct subset checks max absolute KL deviation',err,'eligible',int(counts.sum(0).min()),int(counts.sum(0).max()))
    for i in range(2):
        kl=sums[i]/counts[i,:,None];show('R half',i+1,f'mean gain={(kl[:,0]-kl[a,1+a]).mean():.6f}')
    kl=sums.sum(0)/counts.sum(0)[:,None];uniqr=summarize('R',kl[:,0],kl[:,1:n+1],kl[:,-2],kl[:,-1])
    show('unique first in both',int((uniqw&uniqr).sum()),'of',n)
    show(f'告 R={kl[chars.index("告"),chars.index("告")+1]:.5f}')
    elapsed('R')

def substitutions():
    # Handle each donor separately. Determine first hit by tensor argmax, truncate on cat and at last draw. No custom scorer.
    g=rng(20261327);nr=t.arange(len(older));mask=(older==C).long().argmax(1);mask[mask==0]=80
    stats=[];eligible=0;repeat=0
    # Fixed cyclic derangement by 19 vocabulary slots gives one unrelated control per donor on exactly the same next characters.
    for j,d in enumerate(donors):
        pos=(older==d).long().argmax(1);pool=nr[(pos>0)&(pos<mask)&(pos<80)];eligible+=len(pool)
        r=pool if len(pool)<=128 else pool[t.randperm(len(pool),generator=g)[:128]]
        r=r[pos[r].argsort()];vals=[]
        match=fork(chars[j]);wrong=fork(chars[(j+19)%n]);assert not t.equal(match.W['descriptors'][:,C],wrong.W['descriptors'][:,C])
        for rows in r.split(24):
            pp=pos[rows];batch=t.arange(len(pp));y=older[rows,pp+1].clone();repeat+=int((y==d).sum());y[y==d]=C
            ids=older[rows,:int(pp.max())+1].clone();ids[batch,pp]=C
            ids[t.arange(ids.shape[1])[None]>pp[:,None]]=0
            assert not t.isin(ids,d).any() and ((ids==C).sum(1)==1).all()
            def pair(model):
                p=prob(model,ids);return t.stack([p[batch,pp-1,C],p[batch,pp,y]],1).log()
            base=pair(m);gain=pair(match)-base;gain[:,0]-=norm[j]
            placebo=pair(wrong)[:,1]-base[:,1]
            vals.append(t.cat([gain,placebo[:,None]],1))
        stats.append(t.cat(vals))
        if (j+1)%80==0: elapsed('H donors '+str(j+1))
    sizes=t.tensor([len(r) for r in stats]);per=t.stack([r.mean(0) for r in stats]);micro=t.cat(stats).mean(0);macro=per.mean(0)
    both=(per[:,:2]>0).all(1).sum().item()
    for key,vec in [('H_n',sizes),('H_place',per[:,0]),('H_next',per[:,1])]: chk(key,vec)
    show('H D52',len(older),'poems',eligible,'eligible',int(sizes.sum()),'selected; min/max',int(sizes.min()),int(sizes.max()),'translated repeats',repeat)
    show(f'H improvement both {both}/{n} ({100*both/n:.2f}%); macro {macro[0]:+.6f} {macro[1]:+.6f} micro {micro[0]:+.6f} {micro[1]:+.6f}')
    show(f'H diagnostic rotated by 19: continuation macro {macro[2]:+.6f} micro {micro[2]:+.6f}; positive {int((per[:,2]>0).sum())}/{n}')
    j=chars.index('次');show('次',len(stats[j]),f'{per[j,0]:+.7f}',f'{per[j,1]:+.7f}');assert (macro[:2]>.1).all() and both>n/2
    elapsed('H PASS, including all donor values')
if __name__=='__main__':
    if 'H' not in sys.argv: read()
    if 'R' not in sys.argv: substitutions()
    finish()
