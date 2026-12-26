"""Verification-only numerical check: bracket the registered permutation probabilities
without MC error. Only the rounded original D66 table is needed (independently
verified against raw weights in analyze.py). The original p-values remain the ones filed.
"""
from collections import Counter
from itertools import combinations, accumulate, product, pairwise
from pathlib import Path
from math import prod,comb
from bisect import bisect_left
import csv
from decimal import Decimal
assert Path.cwd().name=='20261225-burn-D66-brief-v'
f=Path('exact-rows.txt').open('w')
def report(*args):print(*args,flush=True);print(*args,file=f,flush=True)
data=list(csv.DictReader(Path('../20261225-xmas-D66/alphabet.tsv').open(),delimiter='\t'))
keep=[d for d in data if '\u3400'<=d['sign']<='\u9fff' and d['class']!='WIDE']
assert len(keep)==371
for d in keep:
    d['rows']=set(map(int,filter(bool,d['tag_rows'].split(','))))
    d['q']=int(Decimal(d['P_too_rare'])*10000)
cut=[round(len(keep)*i/8) for i in range(9)]
# Distribution over total scores for uniformly selected within-octile subsets.
def dist(arrays):
    hist={0:1}
    for block in sorted(arrays,key=len):
        res=Counter()
        for a,mass in hist.items():
            for b,ways in block.items():res[a+b]+=mass*ways
        hist=res
    return hist

def test(row,remove):
    groups=[[x for x in keep[u:w] if remove not in x['rows']] for u,w in pairwise(cut)]
    mem=[x for g in groups for x in g if row in x['rows']]
    k=len(mem); ref=sum(x['q'] for x in mem)
    choices=[sum(row in x['rows'] for x in g) for g in groups]
    parts=[];total=1
    report('row',row,'after removing',remove,'members',''.join(x['sign'] for x in mem),'octiles',choices,'observed rounded score sum',ref)
    for g,n in zip(groups,choices):
        if n:
            hist=Counter(sum(q) for q in combinations([x['q'] for x in g],n));parts.append(hist)
            total*=comb(len(g),n);assert sum(hist.values())==comb(len(g),n)
    # Partition the factors so that the largest intermediate Cartesian product is small.
    lhs,rhs=[],[]
    for hist in sorted(parts,key=len,reverse=True):
        side=min((lhs,rhs),key=lambda items:prod(map(len,items)));side.append(hist)
    left=dist(lhs);right=dist(rhs);assert sum(left.values())*sum(right.values())==total
    keys=sorted(right);prefix=[0]+list(accumulate(right[x] for x in keys))
    def at_least(level):return sum(n*(prefix[-1]-prefix[bisect_left(keys,level-a)]) for a,n in left.items())
    # P printed to 4 places. Both observed and assigned sums have error <= k half-units;
    # widening by a further unit also covers the float comparison tolerance in analyze.py.
    lower=at_least(ref+k+1);upper=at_least(ref-k-1)
    verdict='passes' if upper*96*20<total else 'misses' if lower*96*20>=total else 'rounding ambiguous'
    report('stratified subsets',total,'tail count bounds',lower,upper,'conditional permutation p bounds',lower/total,upper/total,'threshold',.05/96,verdict)
    return verdict
report('Diagnostic only: exact combinatorial bounds including TSV rounding, fixed original rank blocks and peel. Not a new p-value for filing.')
test(7,None);test(30,7)
