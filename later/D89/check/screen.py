"""Independent full D89 ledger audit; no imports from D89. Run with campaign dpy."""
import sys
sys.dont_write_bytecode=True
import math, re, json, csv, hashlib, gzip, time, random, itertools as it
from collections import Counter,defaultdict
from pathlib import Path
from array import array
from functools import lru_cache
from math import prod, fsum, log, perm
ref=Path('../20261225-burn-D89')
source=Path('../20261225-wave7-D53/poems.jsonl.gz')
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
start,split,width=53000001,145000,80
lens=(10,12,16,20,24,32)
probe=('字。我的名字。你來了。我','。你的年年。我的名字')
example='我的名字。我也愛你。'
plant='我聽見你的名字，還記得嗎'
orig=(ref/'output.txt').read_text()
clock=time.monotonic()

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def say(*s):
    line=' '.join(map(str,s)); print(line,flush=True)
    with open('screen.log','a') as f:print(line,file=f)

def tick():return 'seconds=%.2f'%(time.monotonic()-clock)

def loadraw(path):
    with gzip.open(path,'rt') as f: return [json.loads(x) for x in f]

def texts(path=source):
    seq=loadraw(path)
    assert all(len(x)==81 and x[0]=='~' and '＊' not in x for x in seq)
    return [x[1:] for x in seq]

def han(w):return ''.join(re.findall('[\u3400-\u9fff]',w))
def clean(w):
    h=han(w)
    return bool('~' not in w and len(h)>=8 and len(set(h))>=6 and len({h[j:j+2] for j in range(len(h)-1)})==len(h)-1)
def show(w):return w.replace(' ','␣').replace('\n','⏎')
def unshow(w):return w.replace('␣',' ').replace('⏎','\n')
def witness(i):return '-' if i<0 else f'{start+i//width}:{1+i%width}'

def discover(a):
    # Exact partition by first character. Count discovery rows by length, dropping only
    # starts whose shorter prefix did not reach the discovery threshold. No rolling hashes.
    buckets=defaultdict(lambda:array('I'))
    for r,x in enumerate(a):
        for j,c in enumerate(x[:width-lens[0]+1]):buckets[c].append(r*width+j)
    hits={}
    for loc in buckets.values():
        for l in lens:
            support={};keep=array('I')
            for p in loc:
                r,j=divmod(p,width)
                if j+l>width:continue
                w=a[r][j:j+l];v=support.get(w)
                if v is None:support[w]=[1,p,r]
                elif v[2]!=r:v[0]+=1;v[2]=r
            for w,(n,p,_) in support.items():
                if n>=3:hits[w]=[n,p,0,0,-1,-1]
            if l==lens[-1]:break
            for p in loc:
                r,j=divmod(p,width)
                if j+l<=width and a[r][j:j+l] in hits:keep.append(p)
            if not keep:break
            loc=keep
    return hits

def support(b,hits):
    # All testable strings have all shorter registered prefixes in hits.
    for r,x in enumerate(b,split):
        for j in range(width-9):
            for l in lens:
                if j+l>width:break
                v=hits.get(x[j:j+l])
                if v is None:break
                v[3]+=1
                if v[5]!=r:
                    v[2]+=1;v[5]=r
                    if v[4]==-1:v[4]=r*width+j

def hist(rows,words,sizes=(2,3,4,5)):
    # Count local words by scanning one full row at a time, not just candidate occurrences.
    tab={}
    for n in sizes:
        needed={w[i:i+n] for w in words for i in range(len(w)-n+1)}
        dct={g:[0]*(len(rows[0])+1-n) for g in needed}
        for x in rows:
            for i in range(len(x)-n+1):
                bucket=dct.get(x[i:i+n])
                if bucket is not None:bucket[i]+=1
        tab.update(dct)
    return tab

@lru_cache(maxsize=None)
def correction(n,r):
    b=min(n,r)
    return n / (perm(n,b)**(1/b)) if b>1 else 1.0

def parts(w,k,tab):
    # Integer product of all required edges divided by integer product of all internal degrees.
    # In a layer where a required edge is absent the contribution is exactly zero.
    names=[w[j:j+k+1] for j in range(len(w)-k)]
    e=[tab[t] for t in names];inter=[t[:-1] for t in names[1:]]
    deg=[tab[t] for t in inter]
    ambiguous={u for u,n in Counter(t[:-1] for t in set(names[1:])).items() if n>1}
    adjust=[i for i,u in enumerate(inter) if u in ambiguous]
    ret=[]
    for j in range(len(e[0])+1-len(e)):
        num=1
        for i,t in enumerate(e,j):
            num*=t[i]
            if not num:break
        if num:
            den=prod(g[i] for i,g in enumerate(deg,j+1))
            ret.append((num/den,tuple(deg[i][j+i+1] for i in adjust)))
    return ret

def evaluate(w,k,tab,D,family):
    p=parts(w,k,tab);mu=fsum(x for x,_ in p)
    assert not D or mu>0
    amb=p and p[0][1]
    bounds=[0.]
    for r in range(1,min(32,D)+1):
        m=mu if not amb or r==1 else fsum(x*prod(correction(n,r) for n in adj) for x,adj in p)
        bounds.append(r*log(m)-log(perm(D,r)))
    lp=min(bounds);la=min(0,lp+log(family))
    return (mu,D/mu if mu else 0,lp/log(10),math.exp(la),la/log(10),bounds.index(lp),len(p))

def strong(D,res):return D>=5 and res[1]>=10 and res[3]<=.05

def replay(a,b):
    fam=discover(a);n=len(fam)
    say('Independent discovery length counts',sorted(Counter(map(len,fam)).items()),'family',n,tick())
    support(b,fam)
    say('Distinct confirmation votes',sum(v[2] for v in fam.values()),'windows',sum(v[3] for v in fam.values()),tick())
    tab=hist(b,fam)
    say('Independent positional grams',len(tab),tick())
    checked=set();passed=set();poss=set();clean_hits=set();all_clean=set();lead_tilde=set();sens=Counter();maxerr=Counter();mismatch_r=Counter();bad=Counter();near=[10.,1.,3.]
    ks=('mu','lift','log10p','padj','log10adj','r','eligible_starts')
    with (ref/'spans.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            w=unshow(row['span']);assert w not in checked;checked.add(w)
            z,za,d,num,zd,_=fam[w];h=han(w);c=clean(w)
            assert [str(q) for q in (len(w),z,d,num,witness(za),witness(zd),len(h),len(set(h)),int(c))]==[row[q] for q in ['length','A','D','windows','firstA','firstD','Han','distinctHan','clean']],repr(w)
            if c:all_clean.add(w)
            stats={}
            for k in (3,4,2):
                R=stats[k]=evaluate(w,k,tab,d,n)
                if strong(d,R):sens[k]+=1
                for key,x in zip(ks,R):
                    old=float(row[key+str(k)])
                    if key=='r':
                        if x!=old:mismatch_r[k]+=1
                    elif key=='eligible_starts':assert x==old
                    else:
                        scale=max(abs(x),abs(old),1e-290 if key in ('mu','lift') else 1)
                        delta=abs(x-old)/scale
                        maxerr[key]=max(maxerr[key],delta)
                        if delta>1e-10:
                            if not bad[key]:say('mismatch',show(w),k,key,x,old)
                            bad[key]+=1
            s=strong(d,stats[3]);assert s==bool(int(row['strong']))
            if d>=5:
                near[0]=min(near[0],abs(stats[3][1]-10));near[1]=min(near[1],abs(stats[3][3]-.05))
            if s:
                passed.add(w)
                if w.startswith('~') and clean(w[1:]):lead_tilde.add(w)
                if c:
                    clean_hits.add(w);near[2]=min(near[2],abs(stats[4][1]-3))
                    if stats[4][1]>=3:poss.add(w)
            if w in probe or w==example:
                mu,lift,_,adj,_,r,_=stats[3]
                say(f'{w} A={z} D={d} windows={num} mu={mu:.8g} ({mu:.9g}) lift={lift:.6g} adj={adj:.6g} r={r} k4={stats[4][1]:.6g} adj4={stats[4][3]:.7g}')
            if len(checked)%30000==0:say('Rows recomputed',len(checked),tick())
    assert checked==fam.keys() and not bad
    say('All row identities, supports/locations, windows, clean and strong flags match:',n,'max scaled errors',dict(maxerr),'r tie differences',dict(mismatch_r))
    say('Independent strong per order',dict(sens),'minimum distances from cutoffs (lift3,adj3,lift4)',near)
    say('strong',len(passed),'all clean',len(all_clean),'strong clean',len(clean_hits),'also lift4>=3',len(poss),'leading-tilde alternative extra clean strong',len(lead_tilde))
    for l in lens:
        subset={w for w in passed if len(w)==l}
        repeated=sum(any(w.find(w[j:j+4],j+1)>=0 for j in range(l-3)) for w in subset)
        say(f'L={l} strong={len(subset)} repeated_raw_4gram={repeated} clean={len(subset & clean_hits)}')
        if l>=16:assert repeated==len(subset)
    with open('independent.json','w') as o:json.dump({'passed':sorted(passed),'clean':sorted(clean_hits),'possible':sorted(poss)},o,ensure_ascii=False)
    say('Primary screen replicated up to pointer decisions.',tick())
    return fam,tab,passed

if __name__=='__main__':
    Path('screen.log').write_text('')
    say('D89-v 20261225-burn-D89 audit PREREG.md',digest('PREREG.md'),'screen.py',digest('screen.py'))
    for file in [source,weight,ref/'PREREG.md',ref/'analyze.py',ref/'spans.tsv']:
        say(file,digest(file));assert digest(file) in orig
    x=texts();a,b=x[:split],x[split:];assert len(a)==len(b)==145000
    say('D53 poems',len(x),'stock draws',sum(map(len,x)),'split',len(a),len(b),'lengths',lens,'discovery >=3 distinct; strong D>=5 lift3>=10 P_adj<=0.05; >=8 Han >=6 distinct; lift4>=3')
    replay(a,b)
    say('SCREEN PASS',tick())
