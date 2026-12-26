"""R: independent unnormalized continuation scoring and explicit fork checks."""
import sys
sys.dont_write_bytecode=True
from core import *

def reference(prefix):
    # Rows interleaved by donor: real, full, tag, sound. Stock is last.
    emb=t.cat((m.embed[D,None],E.transpose(0,1)),1).reshape(4*M,128)
    em=t.cat((emb,m.embed[C,None]))
    ids=t.full((4*M+1,),C,dtype=t.long);ids[:-1:4]=D
    return em,ids

def losses(raw):
    # The cat and blocked token are dropped BEFORE normalizing. Which d to
    # exclude is indexed by row. Projecting onto a new cat output cannot
    # change these conditional logits. d's own copy is already inside raw.
    mass=raw.clone();mass[:,C]=0
    s=mass[-1];real,full,tag,sound=mass[:-1].reshape(M,4,-1).unbind(1)
    # normalize target minus d; zero probabilities no longer contribute
    q=real.clone();q[J,D]=0;q=q/q.sum(1,keepdim=True)
    ent=t.special.xlogy(q,q).sum(1)
    def logw(a):return a.clamp_min(1e-250).log()
    def own(a):return ent-(q*logw(a)).sum(1)+(a.sum(1)-a[J,D]).log()
    # full row i vs candidate k, unnormalized after deleting d_i
    z=full.sum(1)[:,None]-full.index_select(1,D)
    all_kl=ent[:,None]+z.log().T-q@logw(full).T
    return all_kl,ent-q@logw(s)+(s.sum()-s[D]).log(),t.stack((own(tag),own(sound)),1)

def reading(seq,summary):
    from verify import fill
    clock('R start')
    lens=t.randint(1,L+1,(N,),generator=seed(20261225+97))
    em,tok=reference(None)
    counts=t.zeros(2,M);total=t.zeros(2,M,M+3)
    brute=0.;bad=0.;j0=j('歲');j1=j('記'); assert j1==j0+1
    def edited(ch,type_):return copy_model(ch,type_)
    check=[(m,idx['歲']),(m,C),(edited('歲',0),C),(edited('聽',0),C),(edited('歲',1),C),(edited('歲',2),C),(edited('記',1),C),(edited('記',2),C)]
    for start in range(0,N,32):
        seqs=seq[start:start+32,:L]; hist,_,_,_=fill(seqs)
        for row,poem in enumerate(seqs):
            b=start+row; half=int(b>=N//2); i=int(lens[b]);prefix=poem[:i]
            assert C not in prefix.tolist()
            # Single cached history shared across all simulated alternatives
            single=object.__new__(Cache);single.end=i
            single.past=hist.past[:,row:row+1]; single.values=hist.values[:,row:row+1]
            page=t.cat((prefix.expand(len(tok),-1),tok[:,None]),1)
            wt,_,_=single.step(page,em)
            mat,base,part=losses(wt)
            eligible=~t.isin(D,prefix)
            counts[half]+=eligible
            total[half].add_(t.cat((mat,base[:,None],part),1)*eligible[:,None])
            if b<12:
                gold=[]
                for f,token in check:
                    x=stock(f,t.tensor([prefix.tolist()+[token]]))[0,-1]
                    keep=t.ones_like(x,dtype=t.bool);keep[[idx['歲'],C,A]]=False
                    gold.append(x[keep].log_softmax(0))
                values=t.stack(gold)
                kl=(values[0].exp()*(values[0]-values[1:])).sum(1)
                computed=t.stack((base[j0],mat[j0,j0],mat[j0,j('聽')],*part[j0]))
                brute=max(brute,(computed-kl[:5]).abs().max().item())
                bad=max(bad,(computed[3:]-kl[5:]).abs().max().item())
                if b==11:
                    print('R materialized direct KL validation 12 prefixes, 歲/stock/match/聽/tag/sound max abs %.6g; using 記 instead gives %.3e'%(brute,bad));assert brute<1e-9 and '%.3e'%bad=='5.541e+00'
        if start in [0,32] or (start+32)%128==0:
            fitted=total.sum(0)/counts.sum(0)[:,None]
            clock('R through %d; matched mean so far %.7f'%(start+32,fitted[J,J].mean()))
    print('R eligibility',int(counts.sum(0).min()),int(counts.sum(0).max()))
    halves=[]
    for h in [0,1]:
        d=total[h]/counts[h,:,None]; halves.append((d[:,M],d[J,J]))
    zz=total.sum(0)/counts.sum(0)[:,None]
    result=summary('R',zz[:,:M],zz[:,M],zz[:,M+1:].T,halves)
    clock('R complete')
    return result
