"""Secondary checks only. Recompute tag separations, shuffle intervals, distortion calibration and attribution sensitivity."""
import sys
sys.dont_write_bytecode=True
from data61 import *
import math
from statistics import correlation
from collections import defaultdict
rows=[s.split('\t') for s in (src/'concept-counts.tsv').read_text().splitlines()[1:]]
# These input rows already checked one by one in audit.py
X={m:T.tensor([int(row[i]) for row in rows],dtype=T.double) for i,m in enumerate('DSPA',2)}
def R(x):
    s,p=x.sort(dim=-1); t=T.arange(1,s.size(-1)+1,dtype=T.double).expand_as(s)
    boundary=T.ones_like(t,dtype=T.long); boundary[...,1:]=(s[...,1:]!=s[...,:-1]).long()
    grp=boundary.cumsum(-1)-1
    count=T.zeros_like(t).scatter_add_(-1,grp,T.ones_like(t))
    summed=T.zeros_like(t).scatter_add_(-1,grp,t)
    midpoint=(summed/count.clamp_min_(1)).gather(-1,grp)
    return T.zeros_like(t).scatter_(-1,p,midpoint)
def rho(x,y):
    nx=lambda a:T.nn.functional.normalize(a-a.mean(-1,keepdim=True),dim=-1)
    return (nx(R(x))*nx(R(y))).sum(-1)
ref=rho(X['S'],X['P']).item()
print('Auxiliary checks, original calibration, fixed b',ref)
g=T.Generator().manual_seed(20261226)
for m in 'SP':
    passers=[]
    for factor in (1.5,2,2.5,3,4,5,6,8,10,15,20,30):
        noise=T.randn((2000,len(C)),generator=g,dtype=T.double)
        shifted=X['D']*(noise*math.log(factor)).exp()
        samples=T.poisson(shifted/shifted.sum(1,keepdim=True)*X[m].sum(),generator=g)
        s=rho(samples,X['D']); frac=float((s>ref).double().mean())
        if frac>=.95:passers.append(factor)
        print(m,'factor',factor,'registered' if factor in (2,3,5) else 'grid expansion','mean rho',f'{s.mean():.3f}','above observed b',f'{frac:.4f}','reaching rho>=0.70 alone',f'{(s>=.70).double().mean():.4f}')
    assert max(passers)==4
    print(m,'largest trial factor above fixed b at least 95% of 2,000 times:',max(passers))
# Attribution sensitivity, NOT part of D61 or a new estimate for the quoted sample.
recovered=[json.loads(s) for s in (src.parent/'20261225-xmas-D65/recovered-corpus.jsonl').read_text().splitlines()]
selected=[r for r in recovered if any(re.fullmatch(r'[MW]\d+',id) for id in r['versions'])]
agg=words('\n'.join(text for r in selected for tag,text in r['sentences']))
filtervec=english(agg)
print('Verifier-only D65 M/W provenance subset, not equivalent to D61 lines; utterances',len(selected),'words (D61 tokenizer)',sum(agg.values()))
for m in 'DSP':print('D65 subset vs',m, 'rho',f'{rho(T.tensor(filtervec),X[m]):.6f}')
print('P love tie',[(row[0],row[4]) for row in rows if row[4]==rows[labels.index('love')][4]],'midrank',float(R(-X['P'])[labels.index('love')]))
# AUC as fraction of discordant/ordered pairs. In shuffles take cumulative counts of negatives below each positive score.
D=weights['D']; tags=D['descriptors'][:96]>.3
mask=T.tensor([k<=62 or k in {87,88,89,94,95} for k in range(96)])
for m in 'SP':
    lookup={k:i for i,k in enumerate(SV)} if m=='S' else {v[1:].decode():i for i,v in enumerate(PV) if v.startswith(b' ')}
    names=[]; en=[]; zh=[]; conceptids=[]
    for i,(label,han,forms) in enumerate(C):
        which=[lookup[w] for w in forms.split() if w in lookup]
        if which:
            names.append(label); en.append(emb[m][which].double().mean(0)); zh.append([V.index(x) for x in han]); conceptids.append(i)
    k=len(zh); a,b=T.triu_indices(k,k,1)
    labels_raw=T.stack([tags[:,ids].any(1) for ids in zh]).double()
    allpairs=labels_raw@labels_raw.T>0; reduced=labels_raw[:,mask]@labels_raw[:,mask].T>0
    def sim(y):
        z=T.nn.functional.normalize(y-y.mean(0),dim=1)
        return (z[a]*z[b]).sum(-1)
    def auc(y,score):
        neg=score[~y].sort().values;pos=score[y]
        return ((T.searchsorted(neg,pos)+T.searchsorted(neg,pos,right=True)).double().mean()/(2*len(neg))).item()
    s=sim(T.stack(en))
    print(m,k,'concepts,',format(len(a),','),'pairs, centered cosine: all tags AUC',f'{auc(allpairs[a,b],s):.3f}','meaning subset',f'{auc(reduced[a,b],s):.3f}')
    assert len(T.unique(s))==len(a)
    order=T.argsort(s); left=a[order];right=b[order]
    sortidx=T.argsort(X[m][conceptids],stable=True)
    groups=sortidx.split(8)
    random=T.Generator().manual_seed(20261225); out=[]
    for _ in range(1000):
        # Labels permuted as whole concepts within sorted frequency groups.
        perm=T.arange(k)
        for group in groups:perm[group]=group[T.randperm(len(group),generator=random)]
        y=reduced[perm[left],perm[right]]; n=int(y.sum())
        out.append((~y).cumsum(0)[y].sum().item()/(n*(len(a)-n)))
    out.sort(); print(m,'matched shuffles, middle 95%',format(out[25],'.3f'),'to',format(out[974],'.3f'))
    for t in ('input.word','output.word','descriptors'):
        raw=D[t].double().T
        if t=='descriptors':raw=raw[:,:96]
        sD=sim(T.stack([raw[g].mean(0) for g in zh]))
        print(m,'same pairs',t,'all tags',f'{auc(allpairs[a,b],sD):.3f}','meaning',f'{auc(reduced[a,b],sD):.3f}')
    row={'S':27,'P':39}[m]; included=labels_raw[:,row].bool()
    print(m,'selected example row',row,'AUC',f'{auc(included[a]&included[b],s):.3f}',' '.join(n for n,inc in zip(names,included) if inc))
print('Auxiliary checks complete. Stock sha256',hashf(paths['D']))
