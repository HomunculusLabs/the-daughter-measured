"""Independent reader implementation for D183-v. No worker imports. Coordinates in the
published frozen order, fitted by augmented least squares in original units, not normal equations."""
from collections import Counter
from itertools import pairwise
import math, torch, gzip

M='。，？！/'
L='~ \n'
CATS=('我你妳她他君吾汝們','月花風雲雪雨春夏秋冬夜星水舟山日霜葉桃梨光鳥燈影草樹天','我','你','愛')

def mask(s):
    # Only emit a slash on arriving at the next visible character.
    i0=None; ret=''
    for i,c in enumerate(s):
        if c in L:continue
        assert c in M[:-1] or '\u4e00'<=c<='\u9fff'
        if i0!=None and i>i0+1 and s[i0] not in M:ret+='/'
        ret+=c;i0=i
    return ret

def skeleton(t):return ''.join(ch if ch in M else 'x' for ch in t)
def diff(a,b):return next((i for i in range(min(len(a),len(b))) if a[i]!=b[i]),None)
def lens(t):
    last=-1
    for i,c in enumerate(t):
        if c in M:
            yield i-last-1
            last=i

def short(t):return sum(v in range(1,6) for v in lens(t))
def runs(t):
    return ''.join(' ' if c in M else c for c in t).split()

def dictionaries(raw):
    # tables: a paragraph start vs all Han; after a stop, preceding hidden ~ vs not, unigram & bigram
    pools=[[Counter(),Counter()] for _ in range(3)]
    for t in raw:
        prev=-1
        for i,c in enumerate(t):
            if c in L:continue
            tilde='~' in t[prev+1:i]
            if c not in M:
                pools[0][1][c]+=1
                if tilde:pools[0][0][c]+=1
                if prev>=0 and t[prev]=='。':
                    pools[1][int(not tilde)][c]+=1
                    if i+1<len(t) and t[i+1] not in L+M:pools[2][int(not tilde)][t[i:i+2]]+=1
            prev=i
    returns=[]
    for u,v in pools:
        tokens=set(u)|set(v); totals=[2*c.total()+len(tokens) for c in [u,v]]
        returns.append({k:math.log(((2*u[k]+1)/totals[0])/((2*v[k]+1)/totals[1])) for k in tokens})
    return returns

def lags(t,u,marks):
    for dx in (1,2):
        good={i for i in range(len(t)-dx) if t[i]==u[i+dx] and (t[i] in M)==marks}
        for span in (4,12,28,len(t)): yield sum(i<span for i in good)
        yield sum(i+1 in good for i in good)
        yield sum(i+1 in good and i+2 in good for i in good)

def sign(t,v):
    ll=list(lens(t)); totals=Counter(ll)
    yield sum(totals[i] for i in range(1,6)); yield totals[1]+totals[2]; yield totals[3]+totals[4]; yield totals[5]
    yield sum(n>6 for n in ll);yield sum(n*n for n in ll);yield max(ll,default=0);yield sum(x==y for x,y in pairwise(ll))
    offset=next(lens(v),len(v));yield min(10,offset);yield offset<3;yield offset<6;yield v[offset:offset+1]=='。'
    for span in (1,3,7,15,len(v)):
        ct=Counter(v[:span]);a=[ct[k] for k in M]; yield from a;yield sum(a)

def echo(t,p,v):
    for n in range(1,4):
        first={};old=[];seen=[]
        for k in range(len(v)-n+1):
            pat=v[k:k+n]
            if set(pat).intersection(M): continue
            if pat in p:old.append(k)
            if pat in first:seen.append(k)
            first.setdefault(pat,k)
        for limit in (1,4,12,len(v)):
            yield sum(k<limit for k in old);yield sum(k<limit for k in seen)
        yield len(first)
    clauses=runs(t); opens=[c[0] for c in clauses]
    yield len(clauses)-len(set(clauses));yield sum(l==r for l,r in pairwise(clauses));yield sum(l==r for l,r in pairwise(opens));yield len(opens)-len(set(opens))
    yield sum(c.startswith(v[0]) for c in runs(p));yield len(set(t).difference(M))
    for dist in range(1,7):yield sum(v[i]==v[i-dist] and v[i] not in M for i in range(dist,len(v)))
    yield t[0]==v[0];yield v[0] in p[-6:];yield p.count(v[0])

def full(t,j,tables):
    z=t[j:];op=[r for r in range(len(z)) if j+r>0 and t[j+r-1]=='。']
    for width,table in zip((1,1,2),tables):
        # frozen F uses substring lookup, including final one-char slice in the bigram table (absent)
        a=[table.get(z[i:i+width],0.) for i in range(len(z))]
        yield from (a[0],a[1],sum(a[:5]),sum(a),sum(a[r] for r in op),sum(a[r] for r in op if r<14),sum(a[r] for r in op if a[r]>0))
    for cat in CATS:
        a=[x in cat for x in z];yield from (a[0],sum(a[:6]),sum(a),sum(a[r] for r in op))
    yield z.count('愛你');yield z.count('愛你。');yield z[:2]=='愛你'

def vector(t,u,j,tables,fmt):
    v=t[j:]; other=u[j:]
    yield from sign(t,v)
    if fmt=='X':return
    yield from lags(v,other,True)
    if fmt=='S':return
    yield from echo(t,t[:j],v);yield from lags(v,other,False)
    if fmt=='F':yield from full(t,j,tables)

def delta(t,u,j,tables,fmt='F'):
    return [a-b for a,b in zip(vector(t,u,j,tables,fmt),vector(u,t,j,tables,fmt),strict=True)]

cols={k:list(range(n)) for k,n in zip('XSEF',(42,54,108,152))}
cols['S+within']=list(range(96));cols['S+across']=cols['S']+list(range(96,108));cols['X+within']=cols['X']+list(range(54,96));cols['X+within+words']=cols['X+within']+list(range(108,152))
def fit(folder,ref,show):
    def poems(side):
        with gzip.open(folder/f'corpus-{side}.txt.gz','rt') as h:raw=h.read().splitlines()
        assert len(raw)==3000 and all(t.startswith('~') and len(t)==81 for t in raw)
        return [t.replace('⏎','\n') for t in raw]
    orig,cut=map(poems,('ON','CUT'))
    tables=dictionaries(orig[:1000]+cut[:1000]);err=0
    for t,u in zip(tables,ref['lex'],strict=True):
        assert t.keys()==u.keys()
        err=max(err,max(abs(t[k]-u[k]) for k in t))
    assert err<1e-12
    show('D34 archived 3400001..3403000: 1000 pairs for dictionary. Log ratio table sizes',*[len(k) for k in tables],'max error',err)
    mat=[];lengths=[];pages=set()
    for x,y in zip(cut[1000:],orig[1000:]):
        a,b=mask(x),mask(y);n=min(73,len(a),len(b))
        assert n>=40
        if a[:40]==b[:40]:continue
        lengths.append(n);pages.update([a[:n],b[:n]])
        mat.append(delta(a[:n],b[:n],diff(a,b),tables))
    assert len(mat)==1171 and min(lengths)==60 and max(lengths)==73
    X=torch.tensor(mat,dtype=torch.float64)
    show('D34 fit',f'{len(mat)}/2000','lengths',min(lengths),max(lengths),'0.10 L2 via augmented least squares')
    weights={}
    for spec,idx in cols.items():
        x=X[:,idx]; n,p=x.shape
        scales=torch.linalg.vector_norm(x,dim=0);scales[scales==0]=math.sqrt(n)
        A=torch.cat([x,torch.diag(math.sqrt(.10)*scales)])
        y=A.new_zeros(n+p);y[:n]=1.
        w=torch.linalg.lstsq(A,y,driver='gels').solution
        weights[spec]=w.tolist()
        if spec in ref['coef']:
            error=max(abs(a-b) for a,b in zip(w.tolist(),ref['coef'][spec],strict=True));assert error<1e-10
            show('retrained',spec,p,'max coefficient error',error)
    return tables,weights,pages

def margin(v,k,weights):
    return math.fsum(c*v[j] for c,j in zip(weights[k],cols[k],strict=True))
