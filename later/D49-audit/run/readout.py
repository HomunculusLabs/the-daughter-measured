"""D49-audit: reconstruct both sheets and all reported rating-derived statistics from source poems."""
import sys
sys.dont_write_bytecode=True
from base import *
from statistics import median
from math import comb
setup('reading.txt')

def collect(sets,kind,need):
    n=tot=rhy=0; pool=[]; changed=defaultdict(list); keys=[]; rhseed=0; allrh=[]
    for seed,ss,repl in sets:
        for j,s in enumerate(ss):
            n+=1; hits=[]; anyr=False
            for block in lines(s):
                for (a,t,z,ok),(b,u,y,good) in zip(block,block[1:]):
                    if not (ok and good and len(a)==len(b) and 4<=len(a)<=7 and len(set(a+b))==len(a+b)): continue
                    c=a+(z if z in '。？！' else '。')+b+(y if y in '。？！' else '。')
                    r=rh(a[-1],b[-1]);tot+=1; rhy+=int(r);anyr|=r
                    if r: allrh.append(c)
                    if r==kind or kind is None: hits.append((c,int((j,t) in repl)+int((j,u) in repl)))
            rhseed+=anyr
            if hits and len(pool)<need:
                text,ne=hits[0]
                if text not in pool:
                    pool.append(text); changed[ne].append(text); last=n;keys.append(seed+j)
    print(f'n={n:,} tested for sheet upto {last:,}; clean={tot} ({100*tot/n:.2f}/100) rhyme={rhy} ({100*rhy/n:.2f}/100); poems with rhyme={rhseed} unique texts={len(set(allrh))} sample={len(pool)} distinct sampled seeds={len(set(keys))}')
    assert len(set(keys))==need
    return pool,changed,rhy/n,keys

def batches(stem):
    for k in range(len(list(CACHE.glob('arm-'+stem+'-*.pt')))):
        name=stem+'-'+str(k); a=arm(name);repl={(p,t) for p,t,_,u,v in a['rec'].tolist() if u!=v}
        yield int(a['seeds'][0]),[s for i,s in poems(name)],repl

def donor(off=False):return [(i,ss,set()) for i,ss in donors(off)]
stock=donor();up=[(4900001,[s for i,s in poems('turned-up-4')],set())]
pools={};moves={};yields={};seeds={}
for name,ss,filt,need in [('LUCKY',stock,True,200),('PLAIN',stock,False,50),('PUSHED',batches('sheet-pushed-4'),True,200),('FORCED',batches('sheet-forced-8'),True,100),('TURNED UP',up,None,50)]:
    print(name,end=' ');pools[name],moves[name],yields[name],seeds[name]=collect(ss,filt,need)
print('pointer off UNRATED samples:');collect(donor(True),True,1);collect([(4900001,[s for i,s in poems('pointer-off-push-4')],set())],True,1)
texts=sorted(set().union(*map(set,pools.values())));assert len(texts)==600

def shuffle(arr,g):return [arr[i] for i in T.randperm(len(arr),generator=g).tolist()]
def decode(fn1,fn2,expect):
    sheet=[s.split() for s in (X/fn1).read_text().splitlines() if s]
    ratings=[s.split() for s in (X/fn2).read_text().splitlines() if s]
    assert len(ratings)==len(sheet)==len(expect);d={}
    for k,((j,text),(i,label,tag),e) in enumerate(zip(sheet,ratings,expect),1):
        assert int(i)==int(j)==k and e==text and tag==text[:2] and text not in d
        d[text]=label
    return d
rate=decode('sheet.txt','ratings.txt',shuffle(texts,T.Generator().manual_seed(490049)))
g=T.Generator().manual_seed(490050);chosen=[]
for nm in ['LUCKY','PUSHED']:chosen+=shuffle(sorted(pools[nm]),g)[:60]
guess=decode('guess-sheet.txt','guess.txt',shuffle(chosen,g))
assert set(rate.values())=={'0','1','2'} and set(guess.values())=={'p','l'}
def ready(x):return int(rate[x]=='2')
Z={};Q={}; note=NOTE.read_text().splitlines()
for nm,p in pools.items():
    counts=[sum(rate[x]==str(j) for x in p) for j in [2,1,0]];Z[nm]=T.tensor([ready(x) for x in p],dtype=F);Q[nm]=float(Z[nm].mean())
    a,b,c=counts;print(f'{nm} ready {a} of {len(p)} = {Q[nm]:.3f}; almost {b}; broken {c}')
    ln={'LUCKY':62,'PUSHED':63,'FORCED':64,'PLAIN':65,'TURNED UP':66}[nm]
    assert [x.strip() for x in note[ln-1].replace('**','').split('|')[2:-1]]==[f'{a} of {len(p)}',str(b),str(c)]
    if nm in ('PUSHED','FORCED'):
        print('  by #changed ends','; '.join(f'{k}: {sum(map(ready,v))} of {len(v)}' for k,v in sorted(moves[nm].items())))
    if nm in ('PUSHED','LUCKY','FORCED'):
        print(f'  e/uo among rated={sum(sheet[t[-2]]==97 for t in p)}/{len(p)} = {sum(sheet[t[-2]]==97 for t in p)/len(p):.1%} (different denominator from S4)')
print('note L62-66 all cells exact; 600 labels and 120 guesses rekeyed from both deterministic shuffles. Pushed/lucky shared seeds',len(set(seeds['LUCKY'])&set(seeds['PUSHED'])))
a,b=Z['PUSHED'],Z['LUCKY'];g=gen(9000)
rands=[x[T.randint(len(x),(10000,len(x)),generator=g)].mean(1) for x in (a,b)]
print('sense pushed - lucky',tri(float(a.mean()-b.mean()),rands[0]-rands[1],'+.3f'),'bar -0.15 passed?',ci(rands[0]-rands[1])[0]>-.15)
# Exact balanced randomization null using the frozen number of positive guesses.
right=sum((guess[x]=='p')==(x in pools['PUSHED']) for x in guess); k=sum(guess[x]=='p' for x in guess); n=len(guess);half=n//2
p=sum(comb(half,j)*comb(half,k-j) for j in range(max(0,k-half),min(k,half)+1) if j+half-(k-j)>=right)/comb(n,k)
print('blind',right,'of',n,f'={right/n:.3f}','guessed pushed',k,'balanced one-sided exact hypergeometric p',f'{p:.8f}')
for lab in ['p','l']:
    v=[x for x in guess if guess[x]==lab];print('  guessed',lab,sum(map(ready,v)),'of',len(v),'ready; truly pushed',sum(x in pools['PUSHED'] for x in v))
for nm in ('LUCKY','PUSHED'):
    print(nm,'read by part:',[(sum(map(ready,q)),len(q)) for start in range(0,600,100) for q in [[x for x in list(rate)[start:start+100] if x in pools[nm]]]])
# Non-inferiority design sensitivity. Exact binomial counts over hypothetical population rates;
# ideal independent percentile bootstrap lower tail on integer lattice. Boundary monotone in pushed count.
def pmf(q,n=200):return [comb(n,i)*q**i*(1-q)**(n-i) for i in range(n+1)]
def tail(row):return list(reversed(list(itertools.accumulate(reversed(row)))))+[0.]*31
B=[pmf(i/200) for i in range(201)]; tails=[tail(x) for x in B];cuts=[]
for y in range(201):
    lo,hi=0,201
    while lo<hi:
        x=(lo+hi)//2
        # P(X* - Y* <= -30) < 0.025
        if sum(pi*pj for pi,pj in zip(B[x],tails[y][30:]))<.025:hi=x
        else:lo=x+1
    cuts.append(hi)
print('Power audit: independent binomial model n=200/arm, no reader bias, ideal percentile 95% lower > -0.15; not measured rates; if lucky 81 ready then pushed needs >=',cuts[81])
for pp in (.405,.355,.305,.295,.255):
    prob=tail(pmf(pp));power=sum(prob[c]*u for c,u in zip(cuts,pmf(.405)))
    print(f'  assumed lucky=0.405 pushed={pp:.3f} diff={pp-.405:+.3f} P(pass)={power:.1%}')
# E2 and E6 conditional quality
odds={};bins={};good={};score={}
for nm in ['LUCKY','PUSHED','FORCED']:
    p=pools[nm]; bins[nm]=T.zeros((len(p),4),dtype=F)
    for i,text in enumerate(p):
        ids=T.tensor(m.encode('~'+text));lp=m.forward(ids[None,:-1])[0].gather(1,ids[1:,None]).flatten();score[text]=float(lp.mean())
        q=float(lp[[len(text)//2-2,-2]].min().exp());odds[text]=q
        bins[nm][i,sum(q<x for x in (.05,.01,.002))]=1
    good[nm]=bins[nm]*Z[nm][:,None]
    print('E2',nm,'; '.join(f'{v:.0f} of {u:.0f}' for v,u in zip(good[nm].sum(0),bins[nm].sum(0))),f'upper median {sorted(odds[t] for t in p)[len(p)//2]:.2%}; midpoint median {median(odds[t] for t in p):.2%}')
for nm in ['PUSHED','FORCED']:
    def adjust(w,u):
        n0=w@bins[nm];n1=u@bins['LUCKY'];both=n0+n1
        total=((w@good[nm]/n0.clamp_min(1)-u@good['LUCKY']/n1.clamp_min(1))*both).sum(1)/both.sum(1)
        return total,((n0*n1)==0).any(1)
    bs=[adjust(*ww) for ww in zip(weights(len(Z[nm]),9400),weights(200,9401))];est=adjust(T.ones((1,len(Z[nm])),dtype=F),T.ones((1,200),dtype=F))[0].item()
    print('E6',nm,'vs LUCKY',tri(est,T.cat([q for q,_ in bs]),'+.3f'),'empty cell resamples',sum(int(t.sum()) for _,t in bs))
# option B
for file in ['output-first-unblinding.txt','output.txt']:
    times=re.search('plain ([.0-9]+) ms, pushed ([.0-9]+) ms',(X/file).read_text());print(file)
    for nm,ms in zip(('LUCKY','PUSHED'),map(float,times.groups())):
        emit=yields[nm]*Q[nm]; print(f'{nm}: rate estimate {100*emit:.2f}/100; archived elapsed {ms:.1f} ms; {60000*emit/ms:.2f} -> {60000*emit/ms:.0f}/min; historical clock not replayable')
reference=[ln.split('\t') for ln in (X/'rhymed-couplets.txt').read_text().splitlines() if not ln.startswith('#')]
lab='a e/uo ie/üe i -i ü u ai ei an ian en in ang eng ing ong ao ou'.split(); names=defaultdict(set)
expected=sorted([(lab[sheet[x[-2]]-96],x,nm.lower()) for nm in ['LUCKY','PUSHED','FORCED'] for x in pools[nm] if ready(x)],key=lambda z:(sheet[z[1][-2]],-score[z[1]]))
assert [tuple(r) for r in reference]==expected
for k,x,nm in expected:names[k].add(nm)
print('ready file verified contents, order and labels',len(expected),'on',len(names),'rows; only pushed',sorted(k for k,n in names.items() if n=={'pushed'}))
finish()
