"""Verify the D75 natural-page atlas claims independently of the analyst's code.
Re-use only D75-v's inference functions. Run via dpy atlas.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict
import csv, math
import analyze as r
from samples import say,gate,rn,H,D75
import torch as t

def main():
    gate('atlas start');r.install();m=r.model
    text=r.pages('bare'); X=r.encode([u[:-1] for u in text]); Y=r.encode([u[1:] for u in text]);n,L=X.shape
    assert n==2048 and L==80
    T,N,F=r.T,r.N,r.F
    is_word=t.tensor([c not in r.sep for c in m.vocab]); periods=X==F
    def lastlabel(s):
        last=0;typ=[]
        for j,c in enumerate(s[:-1]):
            if j and s[j-1]=='。' and c in '\n~':last=1 if c=='\n' else -1
            typ.append(last)
        return typ
    history=t.tensor([lastlabel(s) for s in text]);no_newline=t.tensor([['\n' not in s[:j+1] for j in range(80)] for s in text])
    image=Path('../20261224-wave6-D47/output.txt').read_text().splitlines()[2].split(': ')[1]; assert len(image)==51
    lag=t.arange(L)[:,None]-t.arange(L)[None,:]; pos=r.W['position.1'][:L,:L].masked_fill(lag<0,-t.inf).softmax(-1)
    grams=defaultdict(lambda:t.zeros(128,128));means=defaultdict(lambda:t.zeros(128))
    rows=[]; counts=t.bincount(X.flatten(),minlength=384); effects=t.zeros(384,384)
    stats={v:t.zeros(384,384) for v in ['dV','pastMass','posMass','pastPredecessorMass','contextOV']}
    # Construct independent sufficient statistics. Position-only prior at the same rows, strict past only.
    for i in range(0,n,32):
        ids=X[i:i+32]; target=Y[i:i+32]; d=r.Frame(ids)
        p=d.hybrid(*d.terms(d.full(),False));z=d.hybrid(*d.terms(d.full(0),False));diff=p.p-z.p
        attention=d.h.a; strict=t.tril(attention,-1); past=t.tril(pos,-1)
        post=t.zeros_like(ids,dtype=t.bool);post[:,1:]=ids[:,:-1].eq(F)
        def prmass(a,mask):return (a@mask.double().unsqueeze(-1)).squeeze(-1)
        def acc(M,A):M.index_add_(0,ids.flatten(),A.flatten(0,1))
        acc(effects,diff); acc(stats['dV'],p.v-z.v);acc(stats['contextOV'],d.h.val@m.unembed.T)
        for key,a in [('pastMass',strict),('posMass',past.expand_as(strict)),('pastPredecessorMass',strict[:,:,1:])]:
            idx=ids[:,None,:a.size(-1)].expand_as(a)
            acc(stats[key],t.zeros_like(diff).scatter_add_(2,idx,a))
        for key,arr in [('write',d.h.w),('input',d.u)]:
            mat=arr.flatten(0,1); grams[key]+=mat.T@mat; means[key]+=mat.sum(0)
        data=dict(self=attention.diagonal(dim1=1,dim2=2),back1=(attention*(lag==1)).sum(-1),long=(attention*(lag>=16)).sum(-1),
                  induct=prmass(strict,post),pos_induct=prmass(past,post),same=prmass(strict,ids==F),pos_same=prmass(past,ids==F),
                  TV=r.tv(p.p,z.p),dNLL=(p.p/z.p).log().gather(2,target[:,:,None]).squeeze(-1),dCopy=p.g-z.g,
                  dPNL=diff[...,N],dImage=diff[...,m.encode(image)].sum(-1))
        for mode,label in [('previous','noCurr'),('current','noPrev')]:
            write=r.score(d.h.q,d.h.k,1,mode).softmax(-1)@d.h.val
            alt=d.hybrid(*d.terms(d.full(write),False)); data[label]=r.tv(p.p,alt.p)
        if i+len(ids)==n//2:mu=means['write']/(L*n//2)
        if i>=n//2:data['meanTV']=r.tv(p.p,d.hybrid(*d.terms(d.full(mu),False)).p)
        else:data['meanTV']=t.full_like(data['TV'],t.nan)
        rows.append(data)
        if (i+32)%512==0:say('atlas read',i+32,'pages')
    res=r.stack(rows)
    for label,gram in grams.items():
        cov=gram-t.outer(means[label],means[label])/X.numel(); pr=cov.trace().square()/cov.square().sum()
        say(label,f'centered PR={pr:.4f}')
    def report(label,mask,cols):
        say('atlas',label,'n',int(mask.sum()),*(f'{c}={res[c][mask].mean():+.5f}' for c in cols.split()))
    report('all',X>=0,'self back1 long TV dNLL');report('。',periods,'induct pos_induct same pos_same TV noPrev noCurr')
    report('heldOut',t.arange(n)>=n//2,'TV meanTV');report('words',is_word[X],'TV')
    report('internal ~',(X==T)&(t.arange(L)>0),'TV dCopy dImage'); report('noNL',periods&no_newline,'dPNL')
    for label,code in [('⏎',1),('~',-1)]:
        mask=periods&(history==code);report('latest 。'+label,mask,'dPNL dCopy')
        r.both('dPNL by poem latest '+label,(res['dPNL']*mask).sum(-1),mask.sum(-1))
    den=counts.double().clamp_min(1); stat=m.unembed@(r.W[H+'.o']@r.W[H+'.v'])@rn(m.embed).T
    fields={key:a/den[:,None] for key,a in stats.items()};fields['dP']=effects/den[:,None];fields['staticOV']=stat.T
    for c,b in ['愛你','月兒','月。']:say('atlas mixed stock-off',c,b,f'{fields["dP"][m.id[c],m.id[b]]:+.5f}')
    tv=t.zeros(384).index_add_(0,X.flatten(),res['TV'].flatten())/den
    order=[a for a in tv.argsort(descending=True).tolist() if counts[a]>=100]
    say('atlas TV top n>=100:',*(f'{m.vocab[a]}:{tv[a]:.5f}' for a in order[:3]))
    # Inspect the actual tables, not analyst-provided checks. Compare all measured entries at export precision.
    names=[c.replace(' ','␣').replace('\n','⏎') for c in m.vocab]
    with (D75/'atlas.tsv').open() as f:
        atlas=list(csv.DictReader(f,delimiter='\t'));assert len(atlas)==384
    for i,entry in enumerate(atlas):
        assert names[i]==entry['char'] and int(entry['n'])==int(counts[i]) and int(entry['id'])==i
        assert (math.isclose(float(entry['TV']),float(tv[i]),rel_tol=1e-7) if counts[i] else entry['TV']=='NA')
    matrices={key:a.tolist() for key,a in fields.items()}; errs={key:0. for key in matrices}; countslist=counts.tolist()
    with (D75/'edges.tsv').open() as f:
        pairs=0
        for k,row in enumerate(csv.DictReader(f,delimiter='\t')):
            i,j=divmod(k,384);pairs+=1
            assert names[i]==row['query_or_source'] and names[j]==row['target'] and int(row['n'])==countslist[i]
            for field,a in matrices.items():
                if not countslist[i] and field!='staticOV':assert row[field]=='NA';continue
                printed=float(row[field]);v=a[i][j];errs[field]=max(errs[field],abs(printed-v))
                assert math.isclose(v,printed,abs_tol=1e-13,rel_tol=6e-8),(k,field,v,printed)
        assert pairs==384*384
    say('Tables',len(atlas),'rows',int((counts>0).sum()),'observed,',pairs,'ordered pairs all independently reconstructed; max abs errors vs exported precision',errs)
    gate('atlas end')

if __name__=='__main__':main()
