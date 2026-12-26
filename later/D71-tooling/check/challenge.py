"""Independent diagnostic fixtures (not writer data). Read-only on original code and artifacts."""
import sys
sys.dont_write_bytecode=True
import random, math, json, csv, itertools, hashlib, gzip
from pathlib import Path
from collections import Counter
from statistics import mean
src=Path.cwd().parent/'20261225-burn-D71-tooling';sys.path.insert(0,str(src))
import gates as g
assert g.ROOT==src
h=g.check_manifest()
assert h=='ec41de698c2df396fded309652565604f0f730dc96117e63eb19ebf44fd9e8c7'
def rejection(operation):
    try:operation()
    except ValueError as exc:return str(exc)
    raise AssertionError('unexpected accept')
def csvrows(f):return list(csv.DictReader((src/f).read_text().splitlines(),delimiter='\t'))
def totals(arm):return {chr(int(r['unicode'],16)):int(r['target']) for r in csvrows('census_targets.tsv' if arm=='S' else 'twin_targets.tsv')}
def show(c):return {' ':'␣','\n':'⏎'}.get(c,c)
# Boundary definitions from protocol + PREREG, *without* g.band and without the threshold columns in TSV.
def valid(c,t,n):
    if c=='~' or t==0:return n==t
    return abs(n-t)<=1 if t<20 else 100*abs(n-t)<=t*(10 if t>=100 else 20)
for arm in 'ST':
    z=totals(arm);assert not g.census(z,z); pos=neg=0
    for c,t in z.items():
        lo=hi=t
        while lo>0 and valid(c,t,lo-1):lo-=1
        while valid(c,t,hi+1):hi+=1
        for nn in set([lo,hi,lo-1,hi+1]):
            if nn<0:continue
            result=g.census({**z,c:nn},z)
            if valid(c,t,nn):assert not result;pos+=1
            else:assert set(result)=={show(c)};neg+=1
    print(arm,'independent census acceptance endpoints',pos,'rejected single faults',neg)
    delta=sum(z.values())*2//100
    for sign in (1,-1):
        for n in (delta,delta+1):
            v={**z,'。':z['。']+sign*800,'我':z['我']+sign*(n-800)}
            assert set(g.census(v,z))==({'N'} if n>delta else set())
            print(arm,'total',sum(v.values()),'accepted',not g.census(v,z))
    assert 'outside' in g.census({**z,'A':1},z)
# Independent production-size passage count with a nonlinguistic integer fixture: no serialization as text.
# Each theme receives a repeated EXACT contribution split; feasible witnesses known by construction.
# Three identical vectors and one poison per slot; deliberately easy. Check actual count, not solver status.
S=totals('S');N=sum(S.values());K=S['~']; quota={r['theme']:int(r['sister']) for r in csvrows('themes.tsv')}
slots=list(Counter(quota).elements()); assert len(slots)==K
buckets=[Counter({'~':1}) for _ in slots]; i=0
for c,n in S.items():
    if c!='~':
        for _ in range(n):buckets[i%K][c]+=1;i+=1
vectors=[];themes=[];engines=[]
for i,(q,r) in enumerate(zip(slots,buckets)):
    for copy in range(4):
        v=r.copy()
        if copy==3:v['貓']+=3;v['。']-=3
        assert min(v.values())>=0
        vectors.append(v);themes.append(q);engines.append(['astra','opus','neon'][i%3])
assert len(vectors)==4*K and all(Counter(sum((list(a.elements()) for a in vectors[j::4]),[]))==Counter(S) for j in range(3))
print('Counter-only full-scale positive witness: 3 disjoint exact subsets of',K,'from',len(vectors),'no language/identity feasibility implied')
# Test the packer on a fresh small fault that cannot be compensated within any other stratum.
q={th:1 for th in quota};k=len(q);vects=[];ths=[];es=[]
for j,th in enumerate(q):
    r={c:v//k+(j<v%k) for c,v in S.items()}
    for alt in range(4):
        t=r.copy()
        if alt==2:t['幸']+=2;t['。']-=2
        vects.append(t);ths.append(th);es.append(['neon','astra','opus'][j%3])
prev=[]
for ix in range(3):
    pick,count,fail=g.choose(vects,ths,es,q,S,817+ix,prev,steps=12000)
    independent={c:sum(vects[j][c] for j in pick) for c in S}
    assert independent==S and not fail and not any(x%4==2 for x in pick)
    assert Counter(ths[j] for j in pick)==q and len(pick)==len(set(pick))==k
    print('new tiny pack shift 幸 +2 per poison',ix,'exact',independent==S,'bad',fail,'shared',[len(set(pick)&p) for p in prev]);prev.append(set(pick))
allbad=[dict(v,幸=v['幸']+2) for v in vects]
_,counts,fail=g.choose(allbad,ths,es,q,S,817,steps=1200)
assert '幸' in fail;print('impossible control blocked: all choices poisoned',fail)
# Test an integer pool on the selected-count constraint independent of prose. Unknown is not infeasibility.
large,counts,fail=g.choose(vectors,themes,engines,quota,S,20771,steps=400000)
recount=Counter()
for i in large:recount.update(vectors[i])
assert recount==counts and len(large)==len(set(large))==K and Counter(themes[i] for i in large)==quota
violated={show(c) for c,t in S.items() if not valid(c,t,recount[c])}
roster=Counter(engines[i] for i in large)
if len(roster)<3 or 2*max(roster.values())>K:violated.add('engine')
assert violated==set(fail)
print('full-size counter-only selected',len(large),'counts total',sum(recount.values()),'engine roster',dict(roster),'violations independently confirmed',sorted(violated),'pack status',('UNKNOWN' if fail else 'FEASIBLE for this fixture only'))
# Exact trigram check against naive all-pairs approach; deliberately force equal/above-threshold and repeated trigrams.
r=random.Random(913)
fixtures=['abcdef','abcd','abcde','abcdef','aaaabaaa','baaaa','xyzxyzxyz']+[''.join(r.choices('abcdefg',k=r.randint(6,24))) for _ in range(250)]
gram=[set(zip(s,s[1:],s[2:])) for s in fixtures];want={(i,j) for i,j in itertools.combinations(range(len(gram)),2) if len(gram[i]&gram[j])>len(gram[i]|gram[j])/2}
have={(i,j) for i,j,_ in g.overlaps(fixtures)};assert want==have
print('trigram comparisons',math.comb(len(fixtures),2),'positive pairs',len(have),'wrong classifications',len(have^want))
for n in [K,4*K]:
    for a in (n//2,n//2+1):
        es=['astra']*a+['opus']*(n-a-1)+['neon'];ok=g.engine_mix(es);assert ok==(2*a<=n)
        print('engine cap',a,'of',n,ok)
    assert not g.engine_mix(['astra','opus']*(n//2))
sets={a:set(range(i*K,(i+1)*K)) for i,a in enumerate(('T','S1','S2','S3'))}
for z in [K//5,K//5+1]:
    two=set(sorted(sets['S2'])[z:])|set(sorted(sets['S1'])[:z]);trial=dict(sets,S2=two)
    if 5*z>K:print('dream overlap',z,rejection(lambda:g.controls(trial)))
    else:print('dream overlap',z,'allowed',g.controls(trial))
print('missing T',rejection(lambda:g.controls({a:s for a,s in sets.items() if a!='T'})))
# Blind tickets: arbitrary unique Han single-codepoint fixture labels, not passages or reader judgments.
reg={k:[chr(0x4e00+n) for n in sorted(s)] for k,s in sets.items()};shas={k:hashlib.sha256(k.encode()).hexdigest() for k in sets}
sheet,key=g.blind_rows(reg,shas);assert len(sheet)==len(key)==40 and all(set(row)=={'text','ticket'} for row in sheet)
_,key2=g.blind_rows(reg,dict(shas,T='changed'));assert len(set(key)&set(key2))==30
print('blind ticket quantities',dict(Counter(key.values())),'stale tickets on T file change',len(set(key)-set(key2)),'ratings absent',rejection(lambda:g.blind_check(key,[],set())))
# Knock out admissibility evidence. All inputs are reference-only; no writer draft or actual editorial review.
card=json.loads((src/'cards/batch-01.jsonl').read_text().splitlines()[0]);row=dict(id=card['id'],text=g.obj(src/'ref/anchors.json')['Z03']+'~',gloss='not a candidate; reference for schema checks only')
review=dict(id=row['id'],sha256=g.fingerprint(row),reader='neon',sense=2,theme=card['theme'],coherent=True,plain=True,original=True,standalone=True,natural=True,no_names=True,no_plot=True)
assert g.review_ok(review,row,card,'astra');assert all(not g.review_ok({k:v for k,v in review.items() if k!=drop},row,card,'astra') for drop in review)
print('review fields omitted one at a time: rejections',len(review))
# Check scope of individual-item and repair replay validation, separate from complete batch ingest.
file=src/'cards/batch-01.jsonl'; head=g.header('S',['astra'],h,'writer'); head.update(batch='SA01',card_sha256=g.sha(file),round=0,independent=True,stock_free=True,model='schema-only',settings='schema-only')
index={card['id']:(card,'astra',head['card_sha256'],0)}
assert 'rows_sha256' not in head
# This tests only the isolated re-check on a pooled item; never feed contrived reviews to a real pool.
g.verify_pool_item(g.entry(head,card,row,review),index,h,'S',set(S))
print('scope: admit.verify_pool_item accepts schema control without writer rows_sha256. ingest() separately checks original batch digest; keep stamped batches and independently replay before release. Not an end-to-end pass.')
print('missing reviewer',rejection(lambda:g.verify_pool_item(g.entry(head,card,row,{}),index,h,'S',set(S))))
# Power of the archive filter at exact minimum lengths vs just-short controls: archived fragments only.
with gzip.open(src/'ref/classical.txt.gz','rt') as f: classical=next(g.han(s)[:7] for s in f if len(g.han(s))>=7)
stock=next(g.han(s)[:11] for s in g.stock() if len(g.han(s))>=11)
frags=[classical,classical[:-1],stock,stock[:-1],g.han(row['text'])[:6],g.han(row['text'])[:5]]
# Independent inoculation against a candidate-free test: a random, nonempty reference-only segment below all applicable cutoffs.
# A clause may separately trigger 'anchor-clause'; judge only the tag under test.
ref=g.archive_hits(frags)
for i,flag in enumerate(['classical','classical','stock','stock','anchor','anchor']):
    assert (flag in ref.get(i,set()))==(i%2==0)
    print('reference-only archive boundary',flag,'Han',len(frags[i]),'flags',sorted(ref.get(i,set())))
assert g.check_manifest()==h
print('CHALLENGE COMPLETE; no corpus, approvals, writing or training; unchanged manifest',h,'stock',g.sha(g.W))
