"""D49-audit-v. Independent readout from sampled text, frozen labels, native forward and exact finite sums."""
import sys
sys.dont_write_bytecode=True
from vbase import *
from statistics import median
receipt('labels.txt')
def donors(off=False):
    for fn,seed in [('wave6-D47/poems-fresh',4700001),('wave5-D42/poems',4200001),('wave5-D42/poems-fresh',4210001)]:
        with gzip.open(runs/('20261224-'+fn+('-off' if off else '-on')+'.jsonl.gz'),'rt') as f:
            for k,r in enumerate(itertools.islice(f,10000)):yield seed+k,json.loads(r),set()

def sampler(name):
    if name in ['stock','plain','stock-off']:yield from donors(name.endswith('off'));return
    tests=[name] if 'sheet-' not in name else sorted([p.stem[4:] for p in C.glob(f'arm-{name}-*.pt')],key=lambda z:int(z.split('-')[-1]))
    for nm in tests:
        a=cache(nm); changed=defaultdict(set)
        for k,i,_,was,now in a['rec'].tolist():
            if was!=now:changed[k].add(i)
        for k,(seed,s) in enumerate(raw(nm)):yield seed,s,changed[k]

def candidates(s):
    for stanza in stanzas(s):
        for (l,i,p,ok),(r,j,q,g) in itertools.pairwise(stanza):
            if not ok or not g or len(l)!=len(r) or len(l) not in range(4,8) or len(set(l+r))!=len(l+r):continue
            yield l+p+r+q, same(l[-1],r[-1]), {i,j}

sheet=[];scores={};guess={}
for fn,labels,result in [('sheet.txt','ratings.txt',scores),('guess-sheet.txt','guess.txt',guess)]:
    for j,(a,b) in enumerate(zip(filter(str.strip,(D/fn).read_text().splitlines()),filter(str.strip,(D/labels).read_text().splitlines()),strict=True),1):
        num,text=a.split();no,v,tag=b.split();assert int(num)==int(no)==j and text[:2]==tag and text not in result
        result[text]=v
assert len(scores)==600 and len(guess)==120
ready=lambda item:int(scores[item]=='2')
sets={};yields={};seeds={}
for name,n,condition,nm in [('lucky',200,True,'stock'),('plain',50,False,'plain'),('pushed',200,True,'sheet-pushed-4'),('forced',100,True,'sheet-forced-8'),('turned',50,None,'turned-up-4'),('lucky-off',0,True,'stock-off'),('pushed-off',0,True,'pointer-off-push-4')]:
    pool={};clean=rh=0
    for no,(seed,s,changes) in enumerate(sampler(nm),1):
        selected=False
        for text,is_rhy,sites in candidates(s):
            clean+=1;rh+=is_rhy
            if selected or len(pool)>=n or (condition!=None and is_rhy!=condition):continue
            selected=True;pool.setdefault(text,(seed,len(changes&sites)))
    assert len(pool)==n
    print(name,f'source size {no:,}',clean,'clean',rh,'rhymes',end='; ');yields[name]=rh/no
    if not n:print('not rated');continue
    sets[name]=list(pool);seeds[name]={z[0] for z in pool.values()}; assert len(seeds[name])==n
    k=sum(map(ready,pool));cnt=Counter(scores[x] for x in pool);euo=sum(R[x[-2]]==97 for x in pool)
    print(f'ready {k} of {n}, almost {cnt["1"]}, broken {cnt["0"]}; e/uo {euo}/{n}={euo/n:.1%}')
    if name in ['pushed','forced']:
        for label in range(3):
            part=[x for x,v in pool.items() if v[1]==label];print('   changed',label,'ready',sum(map(ready,part)),'of',len(part))
assert not seeds['lucky']&seeds['pushed']
allitems=sorted(itertools.chain.from_iterable(sets.values()));assert len(set(allitems))==600

def perm(seq,r):return [seq[i] for i in T.randperm(len(seq),generator=r).tolist()]
assert list(scores)==perm(allitems,rng(490049))
g=rng(490050);trial=perm(sorted(sets['lucky']),g)[:60]+perm(sorted(sets['pushed']),g)[:60];assert list(guess)==perm(trial,g)
print('600 sheet labels and 120 condition guesses match both reconstructions, disjoint lucky/pushed seeds')
for c in ('p','l'):
    group=[t for t in guess if guess[t]==c];print('guessed',c,'ready',sum(map(ready,group)),'of',len(group))
right=sum((t in sets['pushed'])==(guess[t]=='p') for t in guess);P=sum(x=='p' for x in guess.values());obs=sum(guess[t]=='p' for t in trial[60:]);
# Exact tail of correct predictions conditional on margins: choose which 60 subjects are in the pushed group.
p=sum(math.comb(P,j)*math.comb(120-P,60-j) for j in range(obs,min(P,60)+1))/math.comb(120,60)
print(f'blind {right} of 120, predicted pushed {P}, observed true positives {obs}, one-sided p={p:.8f}')
vec={k:T.tensor([ready(t) for t in arr],dtype=F) for k,arr in sets.items()}
g=rng(20261225+9000);b=[]
for k in ('pushed','lucky'):
    vv=vec[k];b.append(T.cat([vv.mean()[None],vv[T.randint(200,(10000,200),generator=g)].mean(1)]))
print('P1 sense pushed minus lucky',show(b[0]-b[1],'+.3f'),'lower > -0.15',bounds(b[0]-b[1])[1]>-.15);assert bounds(b[0]-b[1])[1]<-.15<bounds(b[0]-b[1])[2]<0
# All integer data outcomes crossed with all bootstrap outcomes; no monotonicity assumption.
def pmf(u):return T.tensor([math.comb(200,j)*u**j*(1-u)**(200-j) for j in range(201)],dtype=F)
B=T.stack([pmf(x/200) for x in range(201)]);Dlt=T.arange(201)[:,None]-T.arange(201)[None,:]
F0=B@(Dlt<=-30).double()@B.T;passed=(F0<.025).double()
print('ideal exact percentile lower bound > -0.15, n=200, lucky 81 needs pushed >=',int(T.where(passed[:,81]>0)[0].min()))
for decay in (0,-.05,-.10,-.11,-.15):
    print(f'lucky 0.405 difference {decay:+.3f}: {pmf(.405+decay)@passed@pmf(.405):.1%}')
# Compute ends on separate native calls using their prefixes, then resample bin counts. Also check ordering by complete-text confidence.
conf={};z={};totals={};keepers={}
for k in ('lucky','pushed','forced'):
    odds=[]
    for text in sets[k]:
        inp=T.tensor([M.encode('~'+text)]);logs=M.forward(inp[:,:-1]); lp=logs.gather(-1,inp[:,1:,None]).squeeze();conf[text]=float(lp.mean())
        ends=[i-1 for i,c in enumerate(text) if c in '。？！'];assert len(ends)==2
        odds.append(math.exp(min(float(lp[x]) for x in ends)))
    bins=T.tensor([sum(v<t for t in (.05,.01,.002)) for v in odds]); count=T.eye(4,dtype=F)[bins];readycnt=vec[k][:,None]*count
    print('E2',k,', '.join(f'{a:.0f} of {b:.0f}' for a,b in zip(readycnt.sum(0),count.sum(0))),f'upper median {sorted(odds)[len(odds)//2]:.2%}; midpoint {median(odds):.2%}')
    sample=resample(len(odds),9401 if k=='lucky' else 9400);totals[k]=sample@count;keepers[k]=sample@readycnt
for k in ('pushed','forced'):
    combined=totals[k]+totals['lucky']; gap=sum(sign*T.nan_to_num(keepers[nm]/totals[nm],0) for sign,nm in [(1,k),(-1,'lucky')]); diff=(combined*gap).sum(1)/combined.sum(1)
    empty=(totals[k]*totals['lucky']==0).any(1)
    print('E6',k,show(diff,'+.3f'),'empty draws',int(empty.sum()),'omitting them',show(diff[~empty],'+.3f'))
labels='a e/uo ie/üe i -i ü u ai ei an ian en in ang eng ing ong ao ou'.split();selected=sorted([(text,k) for k in ('lucky','pushed','forced') for text in sets[k] if ready(text)],key=lambda a:(R[a[0][-2]],-conf[a[0]]))
rows=defaultdict(set);lines=[]
for text,k in selected:
    row=labels[R[text[-2]]-96];rows[row].add(k);lines.append('\t'.join([row,text,k]))
assert lines==[s for s in (D/'rhymed-couplets.txt').read_text().splitlines() if not s.startswith('#')]
print('ready file',len(lines),'on',len(rows),'rows; only pushed',[k for k in rows if rows[k]=={'pushed'}])
for fn in ('output.txt','output-first-unblinding.txt'):
    txt=(D/fn).read_text();times=re.search('plain ([0-9.]+) ms, pushed ([0-9.]+) ms',txt)
    for k,t in zip(('lucky','pushed'),times.groups()):
        y=yields[k]*vec[k].mean().item();print(f'{fn} {k} historical {t} ms; estimate {100*y:.2f} per 100, {60000*y/float(t):.5f} -> {60000*y/float(t):.0f} per minute')
done()
