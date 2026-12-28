"""D183. Functions of two displayed strings ONLY, plus d and historical maps.
All internal indices j are zero-based (j=d-1). X is the skeleton less explicit lags.
"""
import math, re
from collections import Counter

SIG='。，？！/'
PERSON='我你妳她他君吾汝們'
IMAGE='月花風雲雪雨春夏秋冬夜星水舟山日霜葉桃梨光鳥燈影草樹天'

def short(t):
    return sum(1<=len(w)<=5 for w in re.split('[。，？！/]',t)[:-1])

def logs(a,b):
    keys=sorted(a.keys()|b.keys()); n=len(keys)
    p=sum(a.values())+n/2; q=sum(b.values())+n/2
    return {x:math.log((a[x]+.5)*q/(p*(b[x]+.5))) for x in keys}

def lexicon(raw):
    """Each ~-led start versus the pooled lexicon; after 。, ~ vs non-~."""
    yes,no=[Counter(),Counter()],[Counter(),Counter()]
    start,allwords=Counter(),Counter()
    for text in raw:
        allwords.update(c for c in text if c not in SIG+'~ \n')
        for grp,c in re.findall(r'([~ \n]+)([^~ \n。，？！])',text):
            if '~' in grp: start[c]+=1
        for m in re.finditer('。([~ \n]*)([^~ \n。，？！]{1,2})',text):
            dest=yes if '~' in m[1] else no
            for k in range(len(m[2])): dest[k][m[2][:k+1]]+=1
    return [logs(start,allwords),logs(yes[0],no[0]),logs(yes[1],no[1])]

def shifts(t,u,j,marks):
    out=[]
    for lag in [1,2]:
        track=[x==y and (x in SIG)==marks for x,y in zip(t[j:],u[j+lag:])]
        for k in [4,12,28,len(track)]: out.append(sum(track[:k]))
        out.append(sum(x and y for x,y in zip(track,track[1:])))
        out.append(sum(x and y and z for x,y,z in zip(track,track[1:],track[2:])))
    return out

def sign(t,j):
    chunks=re.split('[。，？！/]',t)[:-1]
    out=[short(t),sum(len(w)<=2 and w!='' for w in chunks),sum(3<=len(w)<=4 for w in chunks),
         sum(len(w)==5 for w in chunks),sum(len(w)>6 for w in chunks),sum(len(w)**2 for w in chunks),
         max(map(len,chunks),default=0),sum(len(x)==len(y) for x,y in zip(chunks,chunks[1:]))]
    z=t[j:]; dist=next((i for i,c in enumerate(z) if c in SIG),len(z))
    out += [min(dist,10),dist<=2,dist<=5,dist<len(z) and z[dist]=='。']
    for k in [1,3,7,15,len(z)]:
        part=z[:k]; out.extend([part.count(c) for c in SIG]); out.append(sum(c in SIG for c in part))
    return out

def echo(t,j):
    out=[]; old=t[:j]; z=t[j:]
    for n in (1,2,3):
        prev={old[i:i+n] for i in range(len(old)-n+1)}
        a=[]; b=[]; seen=set()
        for i in range(len(z)-n+1):
            w=z[i:i+n]
            if any(c in SIG for c in w): a.append(False);b.append(False);continue
            a.append(w in prev); b.append(w in seen); seen.add(w)
        for k in [1,4,12,len(z)]: out.extend([sum(a[:k]),sum(b[:k])])
        out.append(len(seen))
    words=re.findall('[^。，？！/]+',t)
    out.extend([len(words)-len(set(words)),sum(x==y for x,y in zip(words,words[1:])),
                sum(x[0]==y[0] for x,y in zip(words,words[1:])),len(words)-len({x[0] for x in words}),
                sum(z[0]==w[0] for w in re.findall('[^。，？！/]+',old)),len(set(c for c in t if c not in SIG))])
    for d in [1,2,3,4,5,6]: out.append(sum(x==y and x not in SIG for x,y in zip(z,z[d:])))
    out.extend([z[0]==t[0],z[0] in old[-6:],old.count(z[0])])
    return out

def lexical(t,j,lex):
    out=[]; z=t[j:]; stops=[i for i in range(j,len(t)) if i and t[i-1]=='。']
    for l,table in enumerate(lex):
        a=[table.get(t[i:i+1+(l==2)],0.) for i in range(len(t))]
        out.extend([a[j],a[j+1],sum(a[j:j+5]),sum(a[j:]),sum(a[i] for i in stops),
                    sum(a[i] for i in stops if i<j+14),sum(max(0,a[i]) for i in stops)])
    for chars in [PERSON,IMAGE,'我','你','愛']:
        out.extend([z[0] in chars,sum(c in chars for c in z[:6]),sum(c in chars for c in z),sum(t[i] in chars for i in stops)])
    out.extend([z.count('愛你'),z.count('愛你。'),z.startswith('愛你')])
    return out

def one(t,u,j,f,lex):
    out=sign(t,j)
    if f=='X': return out
    out.extend(shifts(t,u,j,True))
    if f in 'EF': out+=echo(t,j)+shifts(t,u,j,False)
    if f=='F': out+=lexical(t,j,lex)
    return out

def contrast(a,b,d,f,lex):
    assert len(a)==len(b) and 1<=d<=40 and f in 'XSEF'
    return [x-y for x,y in zip(one(a,b,d-1,f,lex),one(b,a,d-1,f,lex),strict=True)]

def score(a,b,d,f,model):
    return math.fsum(x*y for x,y in zip(contrast(a,b,d,f,model['lex']),model['coef'][f],strict=True))
