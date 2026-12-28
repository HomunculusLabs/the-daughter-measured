"""Arithmetic invariants and explicitly exploratory paired counts, no model."""
import sys
sys.dont_write_bytecode=True
import hashlib, csv, json, math
from pathlib import Path
from statistics import mean,median
from itertools import product
from collections import defaultdict

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    with open(path,encoding='utf8') as fh: return list(csv.DictReader(fh,delimiter='\t'))

def eq(x,y): assert abs(float(x)-float(y))<1e-10,(x,y)
for f,pin in [('analyze.py','527a9c31841f845e8abb25c3eab04bdb1cf6993d59e0ce87bcf18fd3edcdae39'),
              ('scores.tsv','4ad2d49edefee24a3ed10e6be6b4fe99fe8539fb8fa6a753637459091021475f'),
              ('blocks.tsv','22db226ffb8d40719a8127897a52bb09c8d6c7271f8ee6b9f976f4a7083df386'),
              ('summary.tsv','a072c9af5250890df2ef9b6112267d6f5fc19bfc3fc84a1592c7d80fdde743e7')]: assert digest(f)==pin
registered=json.loads(Path('locked.json').read_text())['accepted']
times={'D':['哪天','今天','明天','那天'],'F':['哪天','今天','昨天','那天'],'Y':['哪年','今年','去年','那年']}
p={}; ln={}; subjects='你妳他她'; eps=1e-9
for r in rows('scores.tsv'):
    b,f,v,s,k=[r[t] for t in ['bank','frame','V','subject','cue']]
    time=times[f]['WBCN'.index(k)]
    target='~'+s+(time+v if f=='D' else '是'+time+v+'的')
    assert target==r['prefix'] and r['time']==time and s in subjects
    assert int(r['selected'])==int(v in registered[b])
    ne,ma=float(r['P_ne']),float(r['P_ma'])
    assert 0<ne<1-ma<1
    key=b,f,v,s,k
    assert key not in p
    p[key]=(ne,ma)
    ln[key]=math.log(ne/ma)
    eq(ln[key],r['L'])
    eq(math.log(ne),r['log_ne']); eq(math.log(ma),r['log_ma'])
by=defaultdict(list)
for r in rows('blocks.tsv'):
    b,f,v=[r[t] for t in ['bank','frame','V']]
    def val(g,k): return mean(ln[b,f,v,s,k] for s in g)
    d={}
    for group,letters in [('U','你妳'),('T','他她'),('',subjects)]+[(s,s) for s in subjects]:
        for col,k in [('Q','W'),('C','C'),('N','N')]: d[col+group]=val(letters,k)-val(letters,'B')
        d['X'+group]=mean(val(s,'W')-val(s,'B')-max(abs(val(s,k)-val(s,'B')) for k in 'CN') for s in letters)
    for k in 'WBCN': d['P'+k]=val('他她',k)-val('你妳',k)
    d['I']=d['QT']-d['QU']
    eq(d['I'],d['PW']-d['PB'])
    for name,x in d.items():
        eq(x,r[name]);
        if v in registered[b]: by[b,f,name].append(x)
    assert (v in registered[b])==bool(int(r['selected']))
summary=rows('summary.tsv'); g=defaultdict(dict)
for r in summary:
    b,f,c=[r[t] for t in ['bank','frame','contrast']]
    a=by[b,f,c]; n=len(a); ns=sum(x>eps for x in a); neg=sum(x<-eps for x in a)
    assert n==len(registered[b])==int(r['n']) and ns==int(r['pos']) and neg==int(r['neg'])
    eq(mean(a),r['mean']); eq(median(a),r['median'])
    loo=[mean(a[:i]+a[i+1:]) for i in range(n)]
    eq(min(loo),r['loo_min']); eq(max(loo),r['loo_max'])
    ref=[math.fsum(x*s for x,s in zip(a,sign)) for sign in product((-1,1),repeat=n)]
    observed=math.fsum(a)
    one=sum(x>=observed-eps for x in ref)/len(ref)
    two=sum(abs(x)>=abs(observed)-eps for x in ref)/len(ref)
    eq(one,r['flip']); eq(two,r['two'])
    assert ((ns/n>=.75 and median(a)>=.10 and one<=.025)==(r['bar']=='True'))
    assert (ns/n>.5 and mean(a)>eps)==(r['excess']=='True')
    assert int(r['inter'])==(1 if ns/n>=.75 and median(a)>=.10 and two<=.05 else -1 if neg/n>=.75 and median(a)<=-.10 and two<=.05 else 0)
    g[b,f][c]=r
print('=== ARITHMETIC REPLAY | machine checks, not independent review ===')
print('From raw probability pairs to contrasts and exhaustive flips: PASS;',len(p),'scores;',len(summary),'registered summary rows')
for (b,f),d in g.items():
    def succeeds(*metrics): return all(d[j]['bar']=='True' for j in metrics)
    assert not succeeds('QU','QT') and not succeeds('CU','CT') and succeeds('NU','NT')
    assert all(d['X'+p]['excess']=='False' for p in 'UT')
    assert succeeds('PB','PW')==(f=='D') and d['I']['inter']=='0'
print('Panel replay PASS; specific neither bank; person both cues in plan only; demonstrative all panels; no interaction over bar.')
print('=== POST HOC paired counts from scores.tsv, not independent trials, no gates ===')
for b0 in ['A','H','all']:
    for f0 in ['D','F','Y','all']:
        cond=[(b,f,v,s) for b,vs in registered.items() for v,f,s in product(vs,times,subjects) if b0 in (b,'all') and f0 in (f,'all')]
        rate=lambda x:f'{x}/{len(cond)}'
        def count(test): return rate(sum(test(q) for q in cond))
        def L(q,k): return ln[(*q,k)]
        def raises(q,i): return p[(*q,'W')][i]>p[(*q,'B')][i]
        print('PAIRS',b0,f0,'那>哪 in L',count(lambda q:L(q,'N')>L(q,'W')+eps),
              '哪 beats abs(near shift)',count(lambda q:L(q,'W')-L(q,'B')>abs(L(q,'C')-L(q,'B'))+eps),
              '哪 raises P(呢)',count(lambda q:raises(q,0)), 'P(嗎)',count(lambda q:raises(q,1)),
              'both',count(lambda q:raises(q,0) and raises(q,1)))
        dif=[L(q,'W')-L(q,'N') for q in cond]
        print('DIRECT',b0,f0,'mean 哪 minus 那',f'{mean(dif):+.4f}')
        for k in 'BW':
            diff=[p[b,f,v,t,k][1]-p[b,f,v,u,k][1] for b,f,v,u in cond if u in '你妳' for t in [{'你':'他','妳':'她'}[u]]]
            print('PERSON pairs',b0,f0,k,'third lowers P(嗎)',f'{sum(x<0 for x in diff)}/{len(diff)}')
wt=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert digest(wt)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('END paired check weights sha256 unchanged',digest(wt),'POSTHOC.md',digest('POSTHOC.md'),'paired_check.py',digest('paired_check.py'))
