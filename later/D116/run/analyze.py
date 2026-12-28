"""D116. From this run directory: dispatcher/dpy analyze.py

Exact conditional tests. No model edits. Only tensor_fit from the verified D66-repl
is imported, after the assignment and whole-vocabulary cross-tab have been saved.
All output tables and output.txt are written by this script.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import math
import random
import time
import warnings
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
from statistics import median
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
SRC = HERE.parent / '20261225-burn-D66-repl'
MODEL = Path('~/Projects/daughter-eim1/weights/daughter-eim1')
CONFIG = MODEL / 'config.json'
TABLE = SRC / 'rederived.tsv'
LOOKUP = HERE / 'kRSUnicode.txt'
URL = 'https://raw.githubusercontent.com/unicode-org/unicodetools/main/unicodetools/data/ucd/16.0.0/Unihan/kRSUnicode.txt'
PINS = {HERE/'PREREG.md': 'b39f35a25c462868751bb75fcfae8d922e2c85f86b59f2c10002f90ee8e8cdc5',
        MODEL/'model.safetensors': '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        CONFIG: '36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
        LOOKUP: 'b6f7fbcbbc0eb78b33d3dc6c2bcb7803c95d71a350f42f708890adebb871e6dd',
        HERE/'unicode-license.txt': 'e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96',
        SRC/'anchor.py': '5068be8edfcf20ecdb7374ba7dcb18b085a7f49b6c742d8dbc876334be752e32',
        TABLE: '00818da61742f2df55aab4f5f1d1a7b3be963e8af7ef192779cf1dd3e92849b1'}
NOM = Q(1,20)
A = NOM/2


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def pin(stage):
    print(stage, time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    for f, expected in PINS.items():
        digest = sha(f)
        print(stage, 'sha256', f.name, digest, 'ok=', digest == expected)
        assert digest == expected, f


def save(name, header, records):
    with open(name, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(header.split())
        n = 0
        for row in records:
            assert len(row)==len(header.split()), (name, row)
            w.writerow(row)
            n += 1
    print('saved', name, 'records', n, 'sha256', sha(Path(name)))


def show(c):
    return {'\n':'⏎',' ':'␣'}.get(c,c)


def s(ids):
    return ''.join(show(v[i]) for i in sorted(ids)) or '-'


def assignments(lex):
    # Only the bare vocabulary and Unicode data; no descriptor or census access.
    print('Source Unicode 16.0.0 Unihan kRSUnicode:', URL, 'licence https://www.unicode.org/license.txt')
    rs = {}
    for line in LOOKUP.read_text(encoding='utf-8').splitlines():
        codes, values = line.split('\t')
        limits = [int(a,16) for a in codes.split('..')]
        if limits[0] > 0x9fff or limits[-1] < 0x4e00:
            continue
        for h in range(limits[0],limits[-1]+1):
            assert h not in rs
            rs[h] = values
    raw = [rs.get(ord(c),'NA') for c in lex]
    radical = [int(a.split()[0].split('.')[0].rstrip("'")) if a!='NA' else 0 for a in raw]
    assert all(0 <= r <= 214 for r in radical)
    assert all((0x4e00<=ord(c)<=0x9fff)==bool(r) for c,r in zip(lex,radical))
    assert sum(bool(r) for r in radical)==376 and len(set(lex))==len(lex)==384
    assert all(radical[lex.index(c)]==38 for c in '女好如')
    save('assignment.tsv', 'place sign codepoint kRSUnicode radical',
         ([i+1, show(c), f'U+{ord(c):04X}', raw[i], radical[i] or 'NA'] for i,c in enumerate(lex)))
    print('radicals assigned from first entry; Han',sum(bool(r) for r in radical),'non-Han',radical.count(0),
          'multi-entry',[(c,a) for c,a in zip(lex,raw) if len(a.split())>1])
    return radical


def initial_table(model):
    assert list(model.vocab)==v
    tags = []
    for row in model.W['descriptors'][:96].tolist():
        off = min(row)
        assert all(x==off or x>off+.1 for x in row)
        tags.append(frozenset(i for i,x in enumerate(row) if x>off+.1))
    assert len(tags)==96
    # NA and ALL are explicit; include the zeroes for every represented radical.
    def rows():
        for k,ids in [*[(r or 'NA',radsets[r]) for r in sorted(radsets)], ('ALL',allids)]:
            yield [k,len(ids),s(ids),s(ids&tags[7]),s(ids-tags[7]),*[len(ids&g) for g in tags]]
    save('cross_all.tsv','radical N signs T7 rest '+' '.join(f'tag{j}' for j in range(96)), rows())
    print('pre-fit cross-tab: all',len(v),'symbols, distinct Han radical IDs',len(radsets)-1,'tags',len(tags),'NA',s(radsets[0]))
    for label,ids in [('T7 & R',tags[7]&R), ('T7 only',tags[7]-R),('R only',R-tags[7]),('neither',allids-tags[7]-R)]:
        print(label,len(ids),s(ids))
    assert not (set(v.index(c) for c in '好如') & tags[7])
    return tags


def partition(ids, n=8):
    ids = sorted(ids)
    cuts = [round(j*len(ids)/n) for j in range(n+1)]
    return tuple(frozenset(ids[a:b]) for a,b in zip(cuts,cuts[1:]))


def restrict(groups, pool):
    return tuple(g & pool for g in groups if g & pool)


def by(groups, classes):
    return tuple(g & h for g in groups for h in classes if g & h)


def cover(octiles):
    # Outcome-free partition conditional on the eligibility mask.
    blocks = []
    for j,g in enumerate(octiles,1):
        if g & T7:
            blocks.append((j,7,g&T7))
        rest = g-T7
        while rest:
            best = max(range(96),key=lambda r:len(rest&tags[r]))
            members = rest & tags[best]
            if len(members)<2:
                blocks.extend((j,None,frozenset({i})) for i in sorted(rest))
                break
            blocks.append((j,best,members))
            rest -= members
    assert sum(len(g) for j,k,g in blocks)==len(pool)==len(set().union(*(g for j,k,g in blocks)))
    assert all((len(g)==1 if r is None else g<=tags[r]) for j,r,g in blocks)
    return blocks


def convolve(a,b):
    out = defaultdict(int)
    for i,x in a.items():
        for j,y in b.items():
            out[i+j] += x*y
    return dict(out)


def hyper(n,k,m):
    # m deficit flags uniformly placed among n, of which k carry the target.
    return {i:comb(k,i)*comb(n-k,m-i) for i in range(max(0,m-(n-k)),min(k,m)+1)}


@dataclass(frozen=True)
class Result:
    hits: int
    expected: Q
    top: int
    tail: Q
    minimum: Q


def result(hist,x,best):
    den = sum(hist.values())
    assert x in hist
    z = Result(x,Q(sum(a*b for a,b in hist.items()),den),max(hist),
               Q(sum(b for a,b in hist.items() if a>=x),den),Q(hist[max(hist)],den))
    assert best<=z.minimum<=z.tail<=1
    return z


@lru_cache(None)
def exact(spec,x):
    hist = {0:1}
    for n,k,m in spec:
        hist = convolve(hist,hyper(n,k,m))
    assert sum(hist.values())==prod(comb(n,m) for n,k,m in spec)
    return result(hist,x,Q(1,prod(comb(n,k) for n,k,m in spec)))


class Test:
    def __init__(self,groups,target):
        self.groups = tuple(g for g in groups if g)
        self.universe = frozenset().union(*self.groups)
        assert sum(map(len,self.groups))==len(self.universe)
        self.t = target & self.universe
        self.other = self.universe-self.t
        self.touched = [(g,len(g&self.t)) for g in self.groups if g&self.t]
        self.mixed = [g for g,k in self.touched if k<len(g)]
        self.active = frozenset().union(*self.mixed)
        self.best = Q(1,prod(comb(len(g),k) for g,k in self.touched))
    def __call__(self,flags):
        spec = tuple((len(g),k,len(g&flags)) for g,k in self.touched)
        return exact(spec,len(self.t&flags))


@lru_cache(None)
def occupancy(counts):
    # histogram[m][p] = labelled assignments of m flags with p within-radical pairs.
    dp = {(0,0):1}
    for n in counts:
        new = defaultdict(int)
        for (t,u),w in dp.items():
            for j in range(n+1):
                new[t+j,u+comb(j,2)] += w*comb(n,j)
        dp = new
    out = [dict() for _ in range(sum(counts)+1)]
    for (t,u),w in dp.items():
        out[t][u] = w
    assert all(sum(h.values())==comb(sum(counts),m) for m,h in enumerate(out))
    return out


def pairscore(ids, mapping):
    return sum(comb(n,2) for n in Counter(mapping[i] for i in ids).values())


class PairTest:
    def __init__(self,groups,mapping):
        self.mapping = mapping
        self.blocks = []
        self.best = Q(1)
        self.slots = 0
        for g in groups:
            counts = tuple(sorted(Counter(mapping[i] for i in g).values()))
            if max(counts)<2:
                continue
            self.slots += pairscore(g,mapping)
            rows = occupancy(counts)
            self.best *= min(Q(h[max(h)],sum(h.values())) for h in rows)
            self.blocks.append((g,rows))
    def __call__(self,flags):
        hist = {0:1}
        observed = 0
        for g,rows in self.blocks:
            h = g&flags
            observed += pairscore(h,self.mapping)
            hist = convolve(hist,rows[len(h)])
        return result(hist,observed,self.best)


def sanity():
    g = (frozenset(range(5)),frozenset(range(5,9)))
    target = frozenset([0,1,5,6,8])
    mp = [1,1,1,2,3,2,2,3,3]
    test,pair = Test(g,target),PairTest(g,mp)
    min1=min2=Q(1)
    checked=0
    for m,n in product(range(6),range(5)):
        flags=[frozenset(a+b) for a,b in product(combinations(g[0],m),combinations(g[1],n))]
        for obj,score in ((test,lambda f:len(f&target)),(pair,lambda f:sum(pairscore(f&h,mp) for h in g))):
            obs = [score(f) for f in flags]
            for f,x in zip(flags,obs):
                r=obj(f)
                assert r.hits==x and r.minimum==Q(obs.count(max(obs)),len(obs))
                assert r.tail==Q(sum(y>=x for y in obs),len(obs))
                assert r.expected==Q(sum(obs),len(obs))
                if obj is test:
                    min1=min(min1,r.tail)
                else:
                    min2=min(min2,r.tail)
                checked+=1
    assert min1==test.best and min2==pair.best
    print('Tiny exhaustive sanity PASS: tails, expected values and both floors checked',checked,'hit/pair results')


def flags_of(labels, ids):
    return frozenset(i for i in ids if labels[i].startswith('DEFICIT'))


def local_flags(t):
    ids=sorted(han)
    hits=set()
    for j,i in enumerate(ids):
        a=max(0,min(len(ids)-11,j-5))
        z=[t[k]+.5 for k in ids[a:a+11] if k!=i]
        assert len(z)==10
        if t[i]+.5<=.75*median(z):
            hits.add(i)
    return frozenset(hits)


def recover(model,fit):
    bias = model.W['bias'].tolist()
    assert all(row==bias[0] for row in bias)
    y = [math.exp(x-min(bias[0])) for x in bias[0]]
    t = [round(x)-1 for x in y]
    assert max(abs(x-round(x)) for x in y)<.02 and sum(t)==57330 and t[0]==1689
    assert {v[i] for i,x in enumerate(t) if x==0}==set('貓幸')
    labels, levels, probs = fit(t)
    with TABLE.open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==len(v)
    errors=[]
    for i,row in enumerate(rows):
        assert (int(row['place']),row['sign'],int(row['T']),row['tag_rows'],row['class'])==(i+1,show(v[i]),t[i],taglist(i),labels[i])
        if i>=2:
            assert float(row['by_place'])==levels[i-2][3]
            errors.append(abs(float(row['low'])-probs[i-2][0]))
    assert max(errors)<1e-9
    ids=frozenset(i for i in han if labels[i]!='WIDE')
    hits=flags_of(labels,ids)
    assert len(ids)==371 and len(hits)==29 and s(T7&hits)=='妳她姊妹女姐' and set(s(T7-hits))==set('兒娘童')
    assert len(T7&ids)==9
    assert dec(Test(partition(ids),T7)(hits).tail)=='0.000036635676'
    print('D66-repl anchor PASS: matched vocabulary, T, tags, classes, by-place medians on',len(rows),'rows including specials; max score error',format(max(errors),'.3g'))
    print('bias sum',sum(t),'Han',len(han),'eligible',len(ids),'excluded Han',s(han-ids),'deficits',len(hits))
    return t,labels,[None,None]+[z[3] for z in levels],[None,None]+[z[0] for z in probs],ids,hits


def taglist(i):
    return ','.join(str(k) for k,h in enumerate(tags) if i in h)


def dec(x):
    return f'{float(x):.12f}' if x>=Q(1,10**10) or x==0 else f'{float(x):.12g}'


def focused(bins):
    return {'A1_T7_in_R':Test(restrict(bins,R),T7), 'A2_R_in_T7':Test(restrict(bins,T7),R)}


def all_tests(octiles):
    return {**focused(octiles),
            'T7_order':Test(octiles,T7), 'R_order':Test(octiles,R),
            'T7_allRad_order':Test(by(octiles,radsets.values()),T7),
            'R_T7status_order':Test(by(octiles,[T7,allids-T7]),R)}


def power_exact(tests,title):
    # Exhaust the focal alphabet of the corresponding conditional test. Integer
    # probability masses with one common denominator per arm, no Monte Carlo.
    print('Call-plant',title,'p(background)=0.08 p(target)=2/3, perfect=1 vs 0; exact nominal 0.05 / family 0.025')
    out={}
    for name,test in tests.items():
        ids=sorted(test.universe)
        assert len(ids)<21
        layouts=[frozenset(k) for i in range(len(ids)+1) for k in combinations(ids,i)]
        values=[test(h).tail for h in layouts]
        print(' ',name,'assignments',len(layouts),'actual minimum',min(values),'design floor',dec(test.best))
        assert min(values)==test.best
        for label,group,perfect in [('null',set(),False),('T7',T7,False),('R',R,False),('T7-perfect',T7,True),('R-perfect',R,True)]:
            total,nominal,adjusted=0,0,0
            rates=[((int(i in group),1) if perfect else ((2,3) if i in group else (2,25))) for i in ids]
            for h,p in zip(layouts,values):
                weight=prod(a if i in h else b-a for i,(a,b) in zip(ids,rates))
                total+=weight
                nominal+=weight*(p<=NOM)
                adjusted+=weight*(p<=A)
            assert total==prod(b for a,b in rates)
            out[name,label]=Q(adjusted,total)
            print(f'    {label:12} nominal={nominal/total:.8f} adjusted={adjusted/total:.8f}')
    return out


def count_power(fit,tests,pair,reverse,bcut):
    print('COUNT PLANTS: frozen order, reset union to rounded omitted-site medians; refit each; other T fixed. Wide is no call.')
    base=t.copy()
    union=(T7|R)&pool
    for i in union:
        base[i]=round(levels[i])
    print('reset',s(union),' '.join(f'{v[i]}={base[i]}' for i in sorted(union)))
    named={**tests,'B_R':reverse[38],'B_pairs':pair}
    cuts={k:(A if k.startswith('A') else bcut if k.startswith('B') else NOM) for k in named}
    print('cuts',','.join(k+':'+dec(x) for k,x in cuts.items()))
    records=[]
    summary={}
    rng=random.Random(11627)
    for label,target in [('reset',set()),('T7',T7&pool),('R',R&pool),('fullT7',T7&pool),('fullR',R&pool)]:
        if label in ('T7','R'):
            if comb(len(target),6)<=300:
                lesions=list(map(frozenset,combinations(sorted(target),6)))
            else:
                lesions=[frozenset(rng.sample(sorted(target),6)) for j in range(300)]
        else:
            lesions=[frozenset(target)]
        n=len(lesions)
        passed=Counter()
        flagged=planted=wide=other=changed=0
        for lesion in lesions:
            z=base.copy()
            for i in lesion:
                z[i]//=2
            labs,_,_=fit(z)
            h=flags_of(labs,pool)
            flags=len(h&lesion)
            lost=sum(labs[i]=='WIDE' for i in pool)
            drift=len((h^D)-union)
            wide+=lost
            changed+=drift
            planted+=len(lesion)
            flagged+=flags
            other+=len((h&union)-lesion)
            pvals={k:obj(h).tail for k,obj in named.items()}
            for k,p in pvals.items():
                passed[k]+=int(p<=cuts[k])
            records.append([label,s(lesion),s(union&h),flags,lost,drift,*[dec(p) for p in pvals.values()]])
        print(f'  arm={label} refits={n} planted_called={flagged}/{planted} nonplant_union_calls={other} new_wide={wide} outside_union_changed_calls={changed}')
        for k in named:
            summary[label,k]=Q(passed[k],n)
            print(f'    {k} {passed[k]}/{n} ({100*passed[k]/n:.3f}%)')
    save('plants.tsv','arm halved called_in_union caught new_wide outside_changed '+' '.join('p_'+k for k in named), records)
    # Extra descriptive read-back, added after the first run. No reweighting or new tests.
    same=s(D&union)
    matched=[row for row in records if row[0] in ('T7','R') and row[1]==same and row[2]==same]
    print('Post-run descriptive cross-check: observed focal call set',same,'also planted and recovered in arms',
          [row[0] for row in matched], 'same registered p columns as observed',
          [row[6:]==[dec(obj(D).tail) for obj in named.values()] for row in matched])
    return summary


def rates(test,d):
    return (f'{len(test.t&d)}/{len(test.t)}',f'{len(test.other&d)}/{len(test.other)}')


def report(name,test,d,blocks=False):
    z=test(d)
    part,rest=rates(test,d)
    print(f'{name} {part} vs {rest} mixed={len(test.mixed)} active={len(test.t&test.active)}+{len(test.other&test.active)} '
          f'E={float(z.expected):.6f} max={z.top} p={dec(z.tail)} ({z.tail}) fixed_min={dec(z.minimum)} ({z.minimum}) '
          f'design_min={dec(test.best)} ({test.best}) p_x96={dec(min(Q(1),96*z.tail))}')
    if blocks:
        for g in test.groups:
            a,b=g&test.t,g-test.t
            print('   eighth',rank[min(g)],'target',s(a),'non-target',s(b),'calls',s(g&d),'mixed',bool(a and b),'variable',bool(a and b and 0<len(g&d)<len(g)))
    return z


def detailed(tests,bins,blocks,rev,pair,bcut,cal):
    print('\nOBSERVED D116; D66 hard call on eligible Han; alpha A1,A2=0.025 per test, nominal 0.05; 96-row penalty diagnostic')
    print('eighth sizes',list(map(len,bins)),'by eighth calls',[len(D&g) for g in bins])
    print('T7=',s(T7),' R=',s(R),'T7/R union=',len(T7|R),'overlap=',len(T7&R))
    for st,g in [('T7_yes R_yes',T7&R),('T7_yes R_no',T7-R),('T7_no R_yes',R-T7),('T7_no R_no',allids-T7-R)]:
        h=g&pool
        print(st,'all',len(g),'Han',len(han&g),'eligible',len(h),'calls',f'{len(h&D)}/{len(h)}','call_signs',s(h&D),'rest',len(h-D))
    print('co-deficit pairs T7',comb(len(T7&D),2),'R',comb(len(R&D),2),'shared',comb(len(T7&R&D),2),'all',comb(len(D),2))
    print('place sign radical T7 eighth count by_place low_channel class')
    for i in sorted(T7|R):
        print(f'{i+1:3d} {v[i]} {rad[i]} {int(i in T7)} {rank.get(i,"WIDE")} {t[i]} {levels[i]:.4f} {scores[i]:.8f} {labels[i]}')
    print('A: focused, marginal and broader conditional diagnostics')
    for k,obj in tests.items():
        z=report(k,obj,D,k.startswith('A'))
        if k.startswith('A'):
            src,wrong=('T7','R') if k.startswith('A1') else ('R','T7')
            powered=cal[src,k]>=Q(4,5) and cal[wrong,k]<=NOM
            verdict='POSITIVE' if powered and z.tail<=A else ('NO DETECTION' if powered else 'NON-IDENTIFIABLE')
            print(k,'corrected pass=',z.tail<=A,'powered=',powered,'registered:',verdict)
    for n in [4,1]:
        for k,obj in focused(partition(pool,n)).items():
            report('sensitivity bins='+str(n)+' '+k,obj,D)
    for name,ids,flags in [('solid',pool,solid),('local',han,local)]:
        print(name,'pool',len(ids),'flags',len(flags),'T7',s(flags&T7),'R',s(flags&R))
        for k,obj in focused(partition(ids)).items():
            report(name+' '+k,obj,flags)
    save('vocabulary.tsv','place sign radical tags row7 count by_place low_channel D66 eligible eighth deficit solid local',
         ([i+1,show(c),rad[i] or 'NA',taglist(i),int(i in T7),t[i],levels[i],scores[i],labels[i],int(i in pool),rank.get(i),
           int(i in D) if i in pool else '',int(i in solid) if i in pool else '',int(i in local) if i in han else ''] for i,c in enumerate(v)))
    save('groups.tsv','eighth descriptor n signs radicals calls same_radical_pairs co_deficit_pairs',
         ([j,r,len(g),s(g),','.join(str(rad[i]) for i in sorted(g)),s(g&D),pairscore(g,rad),pairscore(g&D,rad)] for j,r,g in blocks))
    glob=pair(D)
    print('\nB: within shared descriptor groups and order; alpha',dec(bcut),'family size',len(rev)+1)
    print('pair score observed',glob.hits,'of',pair.slots,'possible; E',f'{float(glob.expected):.6f}','max',glob.top,'p',dec(glob.tail),glob.tail,
          'fixed_min',dec(glob.minimum),glob.minimum,'design_min',dec(pair.best),pair.best)
    print('co-deficit groups',[(j,r,s(g&D)) for j,r,g in blocks if pairscore(g&D,rad)])
    print('pair-bearing groups',[(j,r,s(g),s(g&D)) for j,r,g in blocks if pairscore(g,rad)])
    x=[]
    for r,obj in rev.items():
        z=obj(D)
        x.append((z.tail,r,obj,z))
    x.sort()
    print('radicals corrected pass',[r for p,r,_,z in x if p<=bcut],'pooled pass',glob.tail<=bcut,
          'radicals fixed_min reachable',sum(z.minimum<=bcut for _,_,_,z in x),'nominal',sum(z.minimum<=NOM for _,_,_,z in x))
    print('B summary: passed %d/%d, attainable at observed totals %d/%d; attainable radical IDs and p:' %
          (sum(p<=bcut for p,_,_,_ in x),len(x),sum(z.minimum<=bcut for _,_,_,z in x),len(x)),
          [(r,s(obj.t),dec(p)) for p,r,obj,z in x if z.minimum<=bcut])
    for idx,(p,r,obj,z) in enumerate(x):
        if idx<5 or r==38:
            print('radical',r,'signs',s(obj.t),'called',s(obj.t&D),'adjusted p',dec(min(1,(len(rev)+1)*z.tail)))
            report('B'+str(r),obj,D)
    save('radicals.tsv','radical signs N hits called mixed_groups target_active controls_active active_called E max p p_Bonf fixed_min design_min perfect_plant_p',
         ([r,s(obj.t),len(obj.t),z.hits,s(obj.t&D),len(obj.mixed),len(obj.t&obj.active),len(obj.other&obj.active),s(obj.active&D),
           dec(z.expected),z.top,dec(p),dec(min(1,(len(rev)+1)*p)),dec(z.minimum),dec(obj.best),dec(obj(obj.t).tail)] for p,r,obj,z in x))
    # All row-by-radical intersections recorded, even if there is not enough variation for a test.
    entries=[]
    for j,tag in enumerate(tags):
        domain=restrict(bins,tag)
        for r,ids in sorted(radsets.items()):
            if r and tag & ids & pool:
                obj=Test(domain,ids)
                z=obj(D)
                use=len(obj.t)>=2 and len(obj.other)>=1
                entries.append((z.tail,j,r,obj,z,use))
    scan=sorted(row for row in entries if row[-1])
    m=len(scan)
    print('secondary row-radical cells represented',len(entries),'tested',m,'cut',dec(NOM/m),
          'design reachable',sum(row[3].best<=NOM/m for row in scan),'fixed reachable',sum(row[4].minimum<=NOM/m for row in scan),
          'corrected passes',[(j,r) for p,j,r,*_ in scan if p<=NOM/m])
    print('secondary passed %d/%d' % (sum(p<=NOM/m for p,j,r,*_ in scan),m))
    for p,j,r,obj,z,use in scan[:3]:
        print('cell',j,r,s(obj.t),s(obj.t&D),'raw',dec(p),'adjusted',dec(min(1,p*m)))
    save('cells.tsv','tag radical members calls controls control_calls mixed_groups target_active controls_active tested hits max p p_Bonf fixed_min design_min',
         ([j,r,s(obj.t),s(obj.t&D),s(obj.other),s(obj.other&D),len(obj.mixed),len(obj.active&obj.t),len(obj.active&obj.other),int(use),z.hits,z.top,
           dec(p),dec(min(1,p*m)) if use else '',dec(z.minimum),dec(obj.best)] for p,j,r,obj,z,use in entries))
    print('B registered:', 'DETECTED' if min(x[0][0],glob.tail)<=bcut else 'NO DETECTION')


def main():
    global v,rad,allids,han,radsets,tags,T7,R,pool,rank,t,labels,levels,scores,D,local,solid
    start=time.monotonic()
    print('D116 | EIM-1 | follow-up to D66-repl | stock | runs/20261227-burn-D116 | call, not swap')
    pin('START')
    print('analyze.py sha256',sha(HERE/'analyze.py'))
    v=json.loads(CONFIG.read_text())['vocab']
    rad=assignments(v)
    allids=frozenset(range(len(v)))
    radsets={r:frozenset(i for i,x in enumerate(rad) if x==r) for r in sorted(set(rad))}
    han=allids-radsets[0]
    R=radsets[38]
    sys.path.insert(0,str(HERE.parents[1]))
    from tools.common import load,WDIR,poem
    import torch
    assert Path(WDIR)==MODEL
    model=load(threads=1)
    assert torch.get_num_threads()==1 and model.W['bias'].device.type=='cpu'
    print('torch',torch.__version__,'CPU threads',torch.get_num_threads())
    tags=initial_table(model)
    T7=tags[7]
    sys.path.insert(0,str(SRC))
    import anchor
    assert Path(anchor.__file__)==SRC/'anchor.py'
    sanity()
    t,labels,levels,scores,pool,D=recover(model,anchor.tensor_fit)
    solid=frozenset(i for i in pool if labels[i]=='DEFICIT solid')
    local=local_flags(t)
    assert len(solid)==19 and len(T7&local)==5
    bins=partition(pool)
    rank={i:j for j,g in enumerate(bins,1) for i in g}
    tests=all_tests(bins)
    blocks=cover(bins)
    groups=[g for j,r,g in blocks]
    rev={r:Test(groups,h) for r,h in radsets.items() if len(h&pool)>=2}
    pair=PairTest(groups,rad)
    bcut=NOM/(len(rev)+1)
    print('\nDESIGN & POWER (synthetic, not observations)')
    for k,test in tests.items():
        assert test(test.t).tail==test.best
        print(k,'mixed blocks',len(test.mixed),'active target',s(test.active&test.t),'active control',s(test.active&test.other),
              'perfect separation p_min',dec(test.best),test.best)
    print('B groups',len(groups),'sizes',dict(Counter(map(len,groups))),'singleton chars',sum(len(g)==1 for g in groups),
          'multi-group chars',sum(len(g) for g in groups if len(g)>1),'radicals eligible',len(rev),'alpha',dec(bcut))
    assert all(obj(obj.t).tail==obj.best for obj in rev.values())
    print('B radicals reachable with perfect call plants',sum(obj.best<=bcut for obj in rev.values()),'of',len(rev),
          'R best',dec(rev[38].best),rev[38].best,'paired design minimum',dec(pair.best),pair.best)
    power_exact(focused(bins),'order eighths')
    power_exact(focused(partition(pool,1)),'no bins')
    cal=count_power(anchor.tensor_fit,tests,pair,rev,bcut)
    detailed(tests,bins,blocks,rev,pair,bcut,cal)
    art=poem(model,20261227,n=80,temperature=.85,prompt='~')
    assert len(art)==81 and art.startswith('~') and set(art)<=set(v)
    Path('poem.txt').write_text(art+'\n',encoding='utf-8')
    print('Ritual only. Stock ~ seed=20261227 n=80 temperature=0.85 poem.txt sha256',sha(Path('poem.txt')))
    pin('END')
    print('elapsed seconds',round(time.monotonic()-start,2),'GATES PASS')


if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as log,redirect_stdout(log):
        main()
    print('D116 finished. See output.txt.')
