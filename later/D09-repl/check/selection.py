"""Adversarial check of the 'prefixes lacking the required pairs' claim.
Independently derive disjoint matches in prescribed random order, and true capacity.
No forward calculations here. Each edge is identified by the successor index.
"""
import sys
sys.dont_write_bytecode=True
import json,random,csv,collections
from pathlib import Path

def han(ch): return 0x4e00<=ord(ch)<=0x9fff

def selection(p,seed,ab):
    pre=p[:79]; eligible=[han(ab[i]) and pre.count(i)==1 for i in pre]
    edges=[j for j in range(1,79) if eligible[j-1] and eligible[j] and (79-j)>=11]
    # Maximum number of disjoint edges by path DP (skip newest or take plus optimum without either endpoint).
    best=[0]
    for j in range(1,79):
        best.append(max(best[-1],(best[j-2] if j>1 else 0)+int(j in edges)))
    shuffled=edges.copy(); random.Random(seed+9093001).shuffle(shuffled)
    seen=set(); out=[]
    for j in shuffled:
        if j in seen or j-1 in seen: continue
        out.append(j); seen.update((j-1,j))
        if len(out)==4: break
    assert best[-1]>=len(out)
    return out,best[-1],edges,shuffled

def run():
    source=Path('../20261225-burn-D09-repl'); ab=json.loads(Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())['vocab']
    with (source/'cue-trials.tsv').open() as f: reported={int(r['seed']):[int(r['j'+c]) for c in 'ABCD'] for r in csv.DictReader(f,delimiter='\t')}
    counts=collections.Counter(); selected={}; witness=[]; misses=[]
    for line in Path('ids.jsonl').read_text().splitlines():
        s,p=json.loads(line); chosen,maximal,edges,order=selection(p,s,ab)
        if len(chosen)==4: selected[s]=chosen; counts['used']+=1
        elif maximal>=4:
            counts['missed']+=1; misses.append(s)
            if not witness:
                possible=[]
                for j in edges:
                    if not possible or j>possible[-1]+1: possible.append(j)
                assert len(possible)==maximal
                witness=[s,edges,order,chosen,possible,[''.join(ab[w] for w in p[j-1:j+1]) for j in possible]]
        else: counts['impossible']+=1
    assert selected==reported
    with Path('output.txt').open('a') as f:
        def note(*a): print(*a); print(*a,file=f)
        note('Selection audit 2026-12-25: first 79 tokens; both U+4E00..U+9FFF and singletons; follower k>=11; randomized greedy vs exact maximum disjoint pairs (path DP).')
        note('selection agrees with all recorded seeds and ordered slots:',len(reported))
        note('prefixes',sum(counts.values()),'accepted by greedy',counts['used'],'rejected by greedy',counts['missed']+counts['impossible'],'with 4 pairs possible',counts['used']+counts['missed'],'true insufficient',counts['impossible'],'greedy misses despite sufficient',counts['missed'])
        if witness: note('witness seed; candidates (successor indices); shuffled; greedy; maximum; pairs:',*witness)
        note('greedy misses by seed:',*misses)
if __name__=='__main__': run()
