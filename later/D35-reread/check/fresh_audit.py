"""New verification pass: read only sibling data. No imports of the worker's
or any previous verifier's code. Run via dpy from D35-reread-v. Writes fresh.txt.
"""
import sys
sys.dont_write_bytecode = True
import re, csv, json, math, hashlib, random, gzip, datetime
from pathlib import Path as P
from collections import Counter as C, defaultdict
from itertools import chain, product
from statistics import mean
from math import comb
import torch as th
th.set_num_threads(1)
th.set_grad_enabled(False)
R=P('../20261225-burn-D35-reread')
S=P('../20261224-wave4-D35')
W=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
H='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
records=[]
def p(*a):
    row=' '.join(str(x) for x in a); print(row,flush=True); records.append(row)
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f): return f.read_text(encoding='utf-8')
def meta(f): return json.loads(read(R/f))
def rows(f): return [l.split() for l in read(f).splitlines() if l.strip()]
def require(s): assert s in out,s
out=read(R/'output.txt'); src=read(S/'output.txt'); pr=read(R/'PREREG.md')
assert sha(W)==H and th.get_num_threads()==1
p('D35-reread-v fresh audit',datetime.datetime.now().astimezone().isoformat(),'CPU single thread; no generation')
p('verifier PREREG',sha(P('PREREG.md')),'script',sha(P(__file__)),'weight before',sha(W))
for f in ['PREREG.md','commit.json','ratings.lock','all.lock','key.json','blind.py','analyze.py','output.txt','brief.md','index_line.txt','ADDENDUM.md','paired.tsv','delivery.tsv','consensus-scrolls.txt','poem.txt']:
    h=sha(R/f);p('reread',f,h)
    if f in ('PREREG.md','commit.json','ratings.lock','all.lock','key.json','paired.tsv','delivery.tsv','consensus-scrolls.txt','poem.txt'):require(h)
assert sha(R/'PREREG.md')=='edf5ea7dde7587fd85fde995eb9615e1b1d3af530468c9edb5ba4aeac6a6fc82'
assert sha(R/'output.txt') in read(R/'verify.txt')
judges=[f'judge{i:02d}.txt' for i in range(1,13)]
manifest,lock,final=(meta(f) for f in ['commit.json','ratings.lock','all.lock'])
assert set(manifest['files'])=={'PREREG.md','blind.py','blind.txt','guess.txt'} and manifest['weights']==H
assert set(lock['files'])==set(judges+['commit.json']) and set(final['files'])=={'guess-calls.txt','ratings.lock'}
for label,doc in [('commit.json',manifest),('ratings.lock',lock),('all.lock',final)]:
    for name,digest in doc['files'].items():
        assert sha(R/name)==digest and (R/name).stat().st_mtime_ns < (R/label).stat().st_mtime_ns
    require(doc['time']);p('lock chain',label,len(doc['files']),doc['time'])
assert sha(R/'key.json')==manifest['key_sha'] and manifest['time']<lock['time']<final['time']
sequence=['PREREG.md','blind.py','key.json','blind.txt','guess.txt','commit.json',*judges,'ratings.lock','guess-calls.txt','all.lock','paired.tsv']
nonmonotone=[(x,y) for x,y in zip(sequence,sequence[1:]) if (R/x).stat().st_mtime_ns>(R/y).stat().st_mtime_ns]
p('mtime inversions in planned order',nonmonotone,'(pre-lock correction disclosed; timestamps and local hashes cannot prove first access)')
assert nonmonotone==[('judge02.txt','judge03.txt')]
assert all((R/'commit.json').stat().st_mtime_ns<(R/j).stat().st_mtime_ns for j in judges)
assert 'pointer on : 8 of 8 poems OK' in src and 'pointer off: 24 of 24 poems OK' in src and src.rstrip().endswith('DONE') and src.count(H)>=2
key=meta('key.json'); names=['moon','water','garden','winter','lamp and wine','clothes','music','jade and gold','letters','home','road','any']
T='mwgclsujthr'; code=dict(zip(names,T+'-')); name={v:k for k,v in code.items()}
A={'OFF6':T[:6],'ON6':T[:6],'OFF5':T[6:],'ON5':T[6:],'HALF6':T[:6],'BOOK':'-','R1':T,'R2':T,'R3':T}
assert set(key['hashes'])=={'sheet.txt','sheet2.txt','ratings.txt','ratings2.txt','output.txt'}
for f,d in key['hashes'].items():
    assert d==sha(S/f);require(d);p('D35',f,d)
    if f!='output.txt':assert d in src and d in read(S/'PREREG.md')
# Construct row identities from both source sheets and both independent copies of Opus calls.
text={}; old={}; sheet={}; bytext={}; blockmarks=[]
for n,sfx in enumerate(['','2'],1):
    stim=rows(S/f'sheet{sfx}.txt'); marks=rows(S/f'ratings{sfx}.txt')
    assert marks==list(chain.from_iterable(rows(S/f'ratings{sfx}-{i}.txt') for i in range(1,6)))
    for k,((i,x),(ii,grade,pref,tags)) in enumerate(zip(stim,marks,strict=True),1):
        assert str(k)==i==ii and x[:2]==pref and (n,x) not in bytext
        rid=f'{n}.{k}';text[rid]=x; old[rid]=grade+tags; sheet[rid]=n; bytext[n,x]=rid
        assert len(set(tags))==len(tags) and (tags=='-' or set(tags)<=set(T))
    p('Opus 5.6 raw rows, matched headers/parts, sheet',n,len(stim));assert len(stim)==[527,580][n-1]
assert set(key['recs'])==text.keys()
slots={}; where=defaultdict(list); empty=[]; papers=[]
for title,body in re.findall(r'^ALL PICKS — ([^,]+),[^\n]+\n=+\n((?:  .+?\n)+)',src,re.M):
    papers.append(title)
    for row in body.splitlines():
        words,rank,rest=re.match(r'^  ([a-z ]+?) +(\d+) +(.+)$',row).groups();rank=int(rank);t=code[words];sl=(title,t,rank)
        if rest.endswith('empty'):
            end=int(rest.split()[1]);assert rest==f'to {end} empty'
            for j in range(rank,end+1):
                z=(title,t,j);assert z not in slots;slots[z]=None;empty.append(list(z))
            continue
        g,tags,score,x,*prior=rest.split(); rid=bytext[2 if title.startswith('R') else 1,x]
        assert old[rid][0]==g and set(old[rid][1:])==set(tags) and sl not in slots
        slots[sl]=rid;where[rid].append([*sl,float(score)])
assert papers==list(A) and set(slots)=={(a,t,j) for a in A for t in A[a] for j in range(1,61 if a=='BOOK' else 21)}
assert key['empties']==empty and set(where)==set(text)
for rid,x in text.items():
    assert key['recs'][rid]=={'sheet':sheet[rid],'text':x,'id':int(rid.split('.')[1]),'old':[int(old[rid][0]),old[rid][1:]],'picks':where[rid]}
p('ALL PICKS and hidden key reconciled; slots, filled, empties, sources',len(slots),len(slots)-len(empty),len(empty),C(a for a,t,k in empty))
# Replicate shuffling, but materialize the final vector by filling the unoccupied locations.
rng=random.Random(key['seed']); perm=list(text);rng.shuffle(perm)
dup=rng.sample(perm[:400],60); locs=sorted(rng.sample(range(len(perm)+60-400,len(perm)+60),60))
design=dict(zip(locs,dup)); it=iter(perm); serial=[[design[i],True] if i in design else [next(it),False] for i in range(len(perm)+len(dup))]
assert serial==key['rows'] and lock['count']==len(serial)
raw=rows(R/'blind.txt');assert raw==[[str(i),text[r]] for i,(r,extra) in enumerate(serial,1)]
assert all(re.fullmatch('[\u3400-\u9fff]{4,7}[，。？！][\u3400-\u9fff]{4,7}[。？！]',x) for i,x in raw)
marks=[]
for f in judges:
    batch=read(R/f).split();assert len(batch)==min(100,len(serial)-len(marks));marks.extend(batch)
new={}; ident={}; check=[]; main=[]
for i,((r,extra),z) in enumerate(zip(serial,marks,strict=True),1):
    assert text[r].startswith(z[:2]) and z[2] in '012' and z[3:] and (z[3:]=='-' or set(z[3:])<=set(T)) and len(set(z[3:]))==len(z[3:])
    if extra:
        assert ident[r]<=400 and i>len(serial)-400;check.append((r,z[2:]))
    else:
        assert r not in new;ident[r]=i;new[r]=z[2:];main.append(r)
assert main==perm and set(old)==set(new) and marks[112]=='你也0hg'
assert all(new[r][0]==z[0] and set(new[r][1:])==set(z[1:]) for r,z in check)
p('Shuffle exact. Sealed',len(serial),'original',len(main),'distinct',len(set(text.values())), 'rechecks grade+sets',f'{len(check)}/{len(dup)}','correction at 113:',raw[112],marks[112])
# Reconcile TSV independent of it as input.
paired=read(R/'paired.tsv').splitlines()[1:]; assert len(paired)==len(main)
for r,l in zip(main,paired):
    assert l.split('\t')==[str(ident[r]),*r.split('.'),text[r],old[r][0],old[r][1:],new[r][0],new[r][1:],';'.join(f'{a}:{t}:{j}' for a,t,j,w in where[r])]
p('paired.tsv complete and exact in order')
# Force-test: eligibility, shuffle, conditional exact tails and independent symmetric-accuracy powers.
def picks(arms): return {text[r] for (a,t,j),r in slots.items() if a in arms and r}
f=picks(['OFF6','OFF5','R2']);o=picks(['ON6','ON5','R1'])
G=[[x,'f'] for x in rng.sample(sorted(f-o),50)]+[[x,'o'] for x in rng.sample(sorted(o-f),50)];rng.shuffle(G)
assert G==key['guesses'] and rows(R/'guess.txt')==[[str(i),x] for i,(x,y) in enumerate(G,1)]
q=read(R/'guess-calls.txt').split(); assert len(q)==final['guesses']==100 and set(q)=={'o','f'}
C2=C((y,ans) for (x,y),ans in zip(G,q));hit=sum(C2[a,a] for a in 'fo')
# X = correct off, Y = correct on; F guesses X+50-Y. Fisher probability-order test.
def guess_p(x,y):
    k=x+50-y; weights=[comb(50,i)*comb(50,k-i) for i in range(max(0,k-50),min(k,50)+1)]
    actual=comb(50,x)*comb(50,y);return sum(v for v in weights if v<=actual)/sum(weights)
prob=guess_p(C2['f','f'],C2['o','o']);require(f'Guess correct={hit}/100 off={C2["f","f"]}/50 on={C2["o","o"]}/50 predicted-off={q.count("f")} exact p={prob:.6f}')
p('Guess eligibility exclusive off/on',len(f-o),len(o-f),'intersection',len(f&o),'drawn 50+50; hits',f'{hit}/100',C2,'conditional two-sided p',prob)
reject=[(x,y) for x,y in product(range(51),repeat=2) if guess_p(x,y)<0.05]
for b in [.50,.55,.60,.65,.70]:
    mass=[comb(50,i)*b**i*(1-b)**(50-i) for i in range(51)]
    p('Verifier-only power of exact diagnostic under independent, symmetric accuracy',f'{b:.2f}',f'{sum(mass[x]*mass[y] for x,y in reject):.6f}')
# Parse fixed conventions without pretending to adjudicate ambiguous poetry.
def lines(x):return re.findall(r'[^。，？！]+',x)
frag=[r for r in main if set(lines(text[r])) & {'你的時候','我的時候'}]; winter=[r for r in main if '冬月' in text[r]]
assert all(new[r][0]!='2' for r in frag) and all({'c','m'}<=set(new[r]) for r in winter)
p('Rubric literal stand-alone 你的時候/我的時候 cap respected',len(frag),'冬月 dual tag respected',len(winter),'玉兒 with j old/new/total',*[sum('j' in d[r] for r in main if '玉兒' in text[r]) for d in (old,new)],sum('玉兒' in text[r] for r in main))
assert '玉 as a thing or a name counts for jade' in ' '.join(read(S/'PREREG.md').split()) and 'obvious personal name' in pr
# Independent binary kappa, exact permutation under fixed sheet margins.
def e(d,r):return int(d[r].startswith('2')) if r else 0
def pooled(rs):
    n=len(rs); u=sum(e(old,r) for r in rs);v=sum(e(new,r) for r in rs);w=sum(e(old,r)*e(new,r) for r in rs)
    return n,u,v,w

def kcalc(n,u,v,w):return 1-(u+v-2*w)*n/(u*(n-v)+v*(n-u))
def agreement(rs,label):
    n,u,v,w=pooled(rs); k=kcalc(n,u,v,w); a=n-u-v+2*w; same=sum(set(old[r][1:])==set(new[r][1:]) for r in rs);M=C((old[r][0],new[r][0]) for r in rs)
    tab=' | '.join(' '.join(str(M[i,j]) for j in '012') for i in '012'); require(tab)
    rec=next(l for l in out.splitlines() if l.startswith(label+':'))
    for val in (f'first_ready={u}/{n}',f'second_ready={v}/{n}',f'binary agreement={a}/{n}',f'kappa={k:.4f}',f'theme-set exact={same}/{n}'):assert val in rec,val
    p(label,'Opus vs Astra ready',f'{u}/{n}',f'{v}/{n}','binary agreement',f'{a}/{n}','κ',f'{k:.4f}','theme-set exact',f'{same}/{n}',tab,'flips',u+v-2*w)
    return k
k=agreement(main,'POOLED');only={}
for r in main:only.setdefault(text[r],r)
agreement(list(only.values()),'First blind occurrence only')
subs=[[r for r in main if sheet[r]==s] for s in (1,2)]
pmfs=[]
for s,rs in enumerate(subs,1):
    agreement(rs,f'sheet {s}'); n,u,v,w=pooled(rs)
    pmfs.append({j:comb(u,j)*comb(n-u,v-j) for j in range(max(0,u+v-n),min(u,v)+1)})
n,u,v,w=pooled(main)
num=sum(p1*p2 for i,p1 in pmfs[0].items() for j,p2 in pmfs[1].items() if i+j>=w);den=math.prod(sum(d.values()) for d in pmfs)
p('Verifier-only exact sheet-conditional overlap null P(κ≥observed)',f'{num/den:.7g}')
# Independent CPU finite replay of all headline samples, including tie indices.
N=10000
def gen(s):return th.Generator(device='cpu').manual_seed(s)
def ci(h): return tuple(h.kthvalue(r).values.item() for r in (250,9750))
g=gen(35); bins=defaultdict(list)
for r in main:bins[text[r]].append(r)
features=th.tensor([pooled(rs) for rs in bins.values()],dtype=th.float64)
res=[]
for _ in range(100):
    ix=th.randint(len(bins),(100,len(bins)),generator=g)
    res.append(kcalc(*features[ix].sum(dim=1).unbind(dim=-1)))
kl,ku=ci(th.cat(res));st=f'Pooled kappa {k:.4f} 95% text bootstrap [{kl:.4f}, {ku:.4f}]';require(st);p(st,'bar 0.50')
g=gen(35); overlaps=th.zeros(N,dtype=th.double)
for rs in subs:
    x=th.tensor([e(old,r) for r in rs]); ys=th.tensor([e(new,r) for r in rs]).bool()
    for j in range(0,N,100):
        order=th.rand(100,len(rs),generator=g,dtype=th.double).sort(dim=1).indices
        overlaps[j:j+100]+=x[order[:,ys]].sum(1)
permk=kcalc(n,u,v,overlaps);num=int((overlaps>=w).sum());lo,hi=ci(permk)
st=f'Null within-sheet label permutations mean kappa={permk.mean():.4f} [{lo:.4f}, {hi:.4f}] >=observed {num}/{N}';require(st);p(st)
# Arm evaluation from the raw join; BOOK null theme '-' never matches. Missing slots=fail for good.
method={'old':old,'new':new}; combined={'OFF11':['OFF6','OFF5'],'ON11':['ON6','ON5'],'OFFpool':['OFF6','OFF5','R2'],'ONpool':['ON6','ON5','R1']}
def group(a,t):return [slots[a,t,j] for j in range(1,61 if a=='BOOK' else 21)]
def score(r,t,mode):
    if not r:return None if mode.endswith('ready') else 0
    if mode=='both':return score(r,t,'oldgood')*score(r,t,'newgood')
    if mode=='hybrid':return e(new,r)*int(t in old[r][1:])
    d=method[mode[:3]]
    return {'ready':e(d,r),'fit':int(t!='-' and t in d[r][1:]),'good':e(d,r)*int(t!='-' and t in d[r][1:])}[mode[3:]]
def series(arm,mode):return [[score(r,t,mode) for r in group(a,t)] for a in combined.get(arm,[arm]) for t in A[a]]
def ratio(arr):
    y=[z for row in arr for z in row if z!=None];return sum(y),len(y)
def frac(pair):return '%d/%d'%pair
ct={}
for a in A:
    line=next(s for s in out.splitlines() if s.startswith(a+' filled '));d={m:ratio(series(a,m)) for m in ('oldready','newready','oldfit','newfit','oldgood','newgood','both')}; ct[a]=d
    filled=d['oldready'][1];ns=d['both'][1];assert f'{a} filled {filled}/{ns}' in line
    for reader in method:
        assert f'{reader} ready={frac(d[reader+"ready"])}' in line
        if a!='BOOK':assert f'fit={d[reader+"fit"][0]}/{filled} good={frac(d[reader+"good"])}' in line
    if a!='BOOK':
        assert f'both good={frac(d["both"])}' in line
        p(a,'filled',f'{filled}/{ns}','Opus, Astra, intersection good:',*[frac(d[m]) for m in ['oldgood','newgood','both']])
    else:
        both=sum(e(old,r)*e(new,r) for r in group(a,'-'));assert f'both ready {both}' in line
        p('BOOK D11 ready only',frac(d['oldready']),frac(d['newready']),'shared',both)
for t in T:
    expected=[]
    for a in A:
        if t not in A[a]:expected.append('-');continue
        el=[sum(score(r,t,m) for r in group(a,t)) for m in ('oldgood','newgood','both')]; expected.append('/'.join(map(str,el))+('*' if el[1]<10 else ''))
    table=out.split('Per theme: D35/Astra/both')[1].split('CONTRASTS:')[0]
    assert any(s.startswith(name[t]) and s[len(name[t]):].split()==expected for s in table.splitlines())
weak=[name[t] for t,arr in zip(T,series('R3','newgood')) if sum(arr)<10]
st=f'Weak themes {len(weak)}/11: '+', '.join(weak);require(st);p('R3 <10/20',st)
# Independent bootstrap: one vector per complete stratum, random indexes generated in source order.
def slotdraw(arr,g):
    samples=th.zeros((N,2),dtype=th.int32)
    for cell in arr:
        pop=th.tensor([[v or 0,int(v!=None)] for v in cell],dtype=th.int32)
        ix=th.randint(len(cell),(N*len(cell),),generator=g)
        samples+=pop.index_select(0,ix).view(N,len(cell),2).sum(1,dtype=th.int32)
    return samples[:,0].double()/samples[:,1]
def report(arr,brr):
    a,b=ratio(arr),ratio(brr); base=a[0]/a[1]-b[0]/b[1];g=gen(0)
    sims=slotdraw(arr,g)-slotdraw(brr,g);low,up=ci(sims)
    return base,low,up,sims.kthvalue(251).values.item()
def fmt(v):return f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
tests={};p('95% slot intervals, seed 0 draws 10,000, ranks 250 and 9750')
for typ,comps in [('good','OFF6-ON6 OFF5-ON5 OFF11-ON11 HALF6-ON6 R2-R1 R3-R1 R3-R2 OFFpool-ONpool'),('ready','OFF6-BOOK R3-R2 R3-R1 R2-R1')]:
    for comp in comps.split():
        a,b=comp.split('-'); st=comp+' '+typ+': '
        for who in ('old','new'):
            x,y=series(a,who+typ),series(b,who+typ);v=report(x,y);tests[a,b,who+typ]=v
            st+=f'{who} {frac(ratio(x))} vs {frac(ratio(y))} {fmt(v)}; '
            if who=='old' and comp in ('OFF6-ON6','OFF6-BOOK','R3-R2','R3-R1','R2-R1','OFFpool-ONpool'):
                assert fmt([v[0],v[3],v[2]]) in src,(comp,fmt(v))
                if typ=='good' or comp=='OFF6-BOOK':assert v[1]==v[3]
        require(st.rstrip());p(st.strip())
# Exact conditional slot distributions via repeated Bernoulli updates; deterministic threshold power sensitivity.
def exactdiff(x,y):
    a,b=ratio(x),ratio(y);lcm=math.lcm(a[1],b[1]);hm={0:1}
    for sign,arm,nobs in ((1,x,a[1]),(-1,y,b[1])):
        step=sign*lcm//nobs
        for cell in arm:
            u,n=sum(cell),len(cell)
            for _ in range(n):
                acc=defaultdict(int)
                for z,m in hm.items():
                    acc[z]+=m*(n-u);acc[z+step]+=m*u
                hm=acc
    tot=sum(hm.values()); cum=0; quant=[None,None]
    for z,m in sorted(hm.items()):
        cum+=m
        for j,num in enumerate([1,39]):
            if quant[j]==None and cum*40>=num*tot:quant[j]=z/lcm
    return a[0]/a[1]-b[0]/b[1],*quant
for a,b,typ,bar in [('OFF6','ON6','good',-.15),('OFF6','BOOK','ready',-.15),('R3','R1','good',0),('R3','R2','good',0),('OFFpool','ONpool','good',0)]:
    for who in method:
        mode=who+typ;v=exactdiff(series(a,mode),series(b,mode));sv=tests[a,b,mode]
        p('Verifier exact',a,b,mode,fmt(v),'lower clears',bar,v[1]>bar,'vs MC',sv[1]>bar)
        if a!='OFFpool':assert (v[1]>bar)==(sv[1]>bar)
# Theme-paired bootstrap, dropped-theme and overlap stress.
for who in method:
    m=who+'good'; d=[sum(x)-sum(y) for x,y in zip(series('R3',m),series('R2',m))];deltas=th.tensor(d,dtype=th.double)
    q=ci(deltas[th.randint(11,(N,11),generator=gen(0))].mean(1)/20);loo=[(sum(d)-i)/200 for i in d]
    st=f'{who} theme CI {fmt((sum(d)/220,*q))} leave-one-theme-out min={min(loo):+.3f} max={max(loo):+.3f}'
    require(st);require(f'{who} delta counts {list(zip(T,d))}');p(st,d)
def ids(a):return {(t,text[r]):r for t in A[a] for r in group(a,t) if r}
U,V=ids('R3'),ids('R2');overlap=U.keys()&V.keys();st=f'R3 / R2 shared exact text {len(picks(["R3"])&picks(["R2"]))} same theme & text {len(overlap)}';require(st);p(st)
for mode in ('oldgood','newgood'):
    unm=[[ [score(r,t,mode) for (t,x),r in g.items() if t==k and (t,x) not in overlap] for k in T] for g in (U,V)]
    assert list(map(len,unm[0]))==list(map(len,unm[1]))
    v=exactdiff(*unm);scale=ratio(unm[0])[1]/220
    p('Verifier only, freeze shared picks, independent conditional resampling of unmatched picks per theme, scaled to all slots',mode,fmt([x*scale for x in v]))
# Order drift, hybrid and both-reader checks.
quarters=[main[i*len(main)//4:(i+1)*len(main)//4] for i in range(4)];delta=[sum(e(old,r)-e(new,r) for r in rs) for rs in quarters];require(str(delta));p('Order gap',delta)
weights={}
for a in ['OFF6','ON6','R1','R2','R3']:
    byq=[[score(r,t,'newgood') for r in rs for arm,t,j,conf in where[r] if arm==a] for rs in quarters]
    weights[a]=mean(mean(x) for x in byq)*sum(map(len,byq))/ct[a]['newgood'][1]
    require(f'{a} order hits={list(map(sum,byq))} filled={list(map(len,byq))}; equal-weight quarters x original fill fraction={weights[a]:.4f}')
for a,b in [('R3','R2'),('R3','R1'),('R2','R1'),('OFF6','ON6')]:
    st=f'{a}-{b} order-standardized (not theme-standardized) {weights[a]-weights[b]:+.4f}';require(st)
    for mode in ['hybrid','both']:
        x,y=series(a,mode),series(b,mode); v=report(x,y)
        if mode=='hybrid':
            st+=f'; separate sensitivity, Astra ready x Opus tags (unadjusted): {frac(ratio(x))} vs {frac(ratio(y))} {fmt(v)}'
        else:st=f'both-readers {a} {frac(ratio(x))} {b} {frac(ratio(y))} {fmt(v)}'
        require(st);p(st)
# Rebuild shortlist with the D35 priority and line exclusion, compare the subset and every annotated row.
def scrolls(f):
    data=[];freq={}
    for l in read(f).splitlines()[1:]:
        if not l:continue
        if l.startswith('#'):
            title,ct=re.fullmatch('# (.+) \\((\\d+)\\)',l).groups(); k=code[title];freq[k]=int(ct)
        else:data.append((k,l))
    assert C(t for t,x in data)==freq;return data
orig=scrolls(S/'good-scrolls.txt');subset=scrolls(R/'consensus-scrolls.txt');require(sha(S/'good-scrolls.txt'))
used=set();rebuilt=defaultdict(list)
for a in ('R3','R2','OFF6','OFF5'):
    for t in A[a]:
        for r in group(a,t):
            if not score(r,t,'oldgood'):continue
            x=text[r];ls=lines(x); other=bytext.get((2,x))
            if used.isdisjoint(ls) and (not other or e(old,other)):
                rebuilt[t].append(x);used.update(ls)
assert orig==[(t,x) for t in T for x in rebuilt[t]]
keep=[];status=C();fail_tags=set();tv=read(R/'delivery.tsv').splitlines()[1:]
for (t,x),line in zip(orig,tv,strict=True):
    rs=bins[x];ok=all(e(new,r) for r in rs);fit=all(t in new[r] for r in rs)
    why='keep' if ok and fit else 'both' if not(ok or fit) else 'theme' if ok else 'sense'
    assert line.split('\t')==[name[t],x,','.join(str(ident[r]) for r in rs),','.join(new[r] for r in rs),why]
    if why=='keep':keep.append((t,x))
    if not fit:fail_tags.add(name[t])
    status[why]+=1
assert keep==subset and len(set(z for t,x in keep for z in lines(x)))==len(keep)*2
p('Delivery consensus',f'{len(keep)}/{len(orig)}','omitted',len(orig)-len(keep),status,fail_tags)
assert status=={'keep':191,'sense':75,'theme':6,'both':1} and fail_tags=={'jade and gold'}
for x in ('我的玉兒，你還在嗎？','花開的酒。我記得你。'):
    require(x);assert x in read(R/'brief.md') and any(y==x for t,y in orig);p(x,[(ident[r],old[r],new[r]) for r in bins[x]])
# All digits on original brief/index lines. Cross-check numerical references by role above, not only grep hits.
for f in ['brief.md','index_line.txt']:
    num=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',read(R/f));miss=[v for v in num if v not in out]
    assert not miss,miss;p(f,'numeric occurrences literally in source output.txt',f'{len(num)}/{len(num)}',*num)
assert read(R/'brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and re.findall('^## .*$',read(R/'brief.md'),re.M)==['## Verified','## What it means','## Open questions']
assert len(read(R/'index_line.txt').splitlines())==1
bars=[k>=.50,tests['OFF6','ON6','newgood'][1]>-.15,min(tests['R3',b,'newgood'][1] for b in ['R1','R2'])>0]
assert bars==[True,True,False];result=f'VERDICT PARTIAL {sum(bars)}/3 {bars}';require(result);p('Registered',result,'BOOK not a gate')
assert sha(W)==H and read(R/'output.txt')==out;p('weights after',sha(W),'no changes; end of fresh verification')
P('fresh.txt').write_text('\n'.join(records)+'\n')
