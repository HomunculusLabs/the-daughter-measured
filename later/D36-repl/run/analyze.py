"""D36-repl, Phase 2. From this run directory, run in order:
  dispatcher/dpy anchor.py
  dispatcher/dpy analyze.py
Only the signed phase-1 completion gate is used, not its results as data.
See simulate.py for the conditional power and size experiments.
"""
import sys
sys.dont_write_bytecode=True
import bisect
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import time
import traceback
from contextlib import redirect_stdout
import warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')

BASE=Path(__file__).resolve().parent
assert BASE==Path.cwd()
PROJ=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
MODEL=PROJ/'model.safetensors'
CONFIG=PROJ/'config.json'
PRE=BASE/'PREREG.md'
TARGET='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
CONF='36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'
PLAN='cd001e6346f6e308ee2b23f57ee39e7f9b5dd1c0227d7fb27fc47b4f6b04180d'
sys.path.insert(0,str(BASE.parents[1]))
from tools.common import load
import torch
import simulate


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate():
    assert (BASE/'anchor.ok').exists(), 'Run anchor.py and check for Phase 1 success first'
    seal=json.loads(Path('anchor.ok').read_text())
    assert set(seal)=={'anchor.txt','replay.txt','displacement.tsv','fake-pairs.json','PREREG.md','anchor.py'}
    assert all(sha(f)==s for f,s in seal.items())
    assert 'PHASE 1 ANCHOR PASS' in Path('anchor.txt').read_text()
    assert sha(MODEL)==TARGET and sha(CONFIG)==CONF and sha(PRE)==PLAN


def read_bias(m):
    v=m.vocab
    assert json.loads(CONFIG.read_text())['vocab']==v
    assert v[:2]==['~','＊'] and len(v)==len(set(v))==384
    b=m.W['bias']
    assert b.shape==(128,384) and torch.equal(b,b[0].expand_as(b))
    # No corpus length supplied to the decoder. Impose minimum pseudocount one.
    exact_proxy=(b[0]-b[0].min()).exp()
    plus=exact_proxy.round()
    ratio=plus/plus.mean()
    late=(b!=ratio.log().float().double()).sum().item()
    print('2026-12-25 22:39 EST: attempt1.txt late rounding failed; double ratio then float32 log output mismatches',late,'of',b.numel())
    # As in D17: division itself is rounded to storage precision before log.
    check=ratio.float().double().log().float().double()
    errors=(b!=check).sum().item()
    print('D17 convention: subtract 1 from pseudocounts; min scaled to 1; stored-bias roundtrip mismatches',errors,'of',b.numel())
    assert errors==0
    t=[int(x)-1 for x in plus.tolist()]
    marks='。，？！\n '
    han=[i for i,c in enumerate(v) if c not in marks and i>=2]
    display=lambda c:{'\n':'⏎',' ':'␣'}.get(c,c)
    print(f'read T={sum(t):,} ~={t[0]:,} ＊={t[1]:,} Han={sum(t[i] for i in han):,} signs={len(han)} zero={"".join(c for c,x in zip(v,t) if not x)}')
    tags=m.W['descriptors'][:96,:]>0
    row=''.join(c for c,k in zip(v,tags[7].tolist()) if k)
    print('descriptor positives',int(tags.sum()),'row 7:',row)
    assert sum(t)==57330 and t[0]==1689 and len(han)==376
    assert set(row)==set('姊妹姐妳她女兒娘童') and int(tags.sum())==1245
    # For each earlier rank all later counts are lower bounds on the value
    # of a nested S. The pointwise max of these bounds is itself feasible.
    extra=[max(t[i:])-x for i,x in enumerate(t) if i>=2]
    sup=[a+b for a,b in zip(t[2:],extra)]
    assert min(sup)>=1 and all(a>=b for a,b in zip(sup,sup[1:]))
    assert sum(extra)==2673
    with open('nested.tsv','w',encoding='utf8') as f:
        print('rank\tsign\tread\tsource\tadded',file=f)
        for j,u in enumerate(sup,2):
            print(j+1,display(v[j]),t[j],u,u-t[j],sep='\t',file=f)
    rises=sum(a<b for a,b in zip(t[2:],t[3:]))
    print(f'all ordered signs after ~ and ＊: rises {rises}/{len(sup)-1}; smallest nested addition {sum(extra):,}; length including unchanged specials {sum(t)+sum(extra):,} (+{100*sum(extra)/sum(t):.4f}% of T)')
    print('nested witness nonincreasing, conditional per-sign minima',', '.join(f'{c} {sup[v.index(c)-2]}' for c in '妹姊白髮貓幸酒'))
    return ''.join(v[i] for i in han),[t[i] for i in han],tags[:,han]


def relation(han,x):
    # negative count, bisect_right (ties can stay). Save witnesses, not just length.
    best=[]; ends=[]; prev=[]
    for k,v in enumerate(x):
        p=bisect.bisect_right(best,-v)
        prev.append(ends[p-1] if p else -1)
        if p==len(ends): ends.append(k); best.append(-v)
        else: ends[p]=k; best[p]=-v
    j=ends[-1]; keep=[]
    while j!=-1: keep.append(j); j=prev[j]
    keep.reverse()
    assert len(keep)==len(ends) and all(i<j and x[i]>=x[j] for i,j in zip(keep,keep[1:]))
    # Independent O(n^2) check of length.
    verify=[]
    for i,u in enumerate(x):
        verify.append(1+max((length for j,length in enumerate(verify) if x[j]>=u),default=0))
    assert len(keep)==max(verify)
    with open('order.tsv','w',encoding='utf8') as f:
        print('Han_rank\tsign\tcount\tretained_in_one_longest',file=f)
        for i,c in enumerate(han): print(i+1,c,x[i],int(i in keep),sep='\t',file=f)
    moves=len(han)-len(keep)
    good=sum(u>w for k,u in enumerate(x) for w in x[k+1:])
    bad=sum(u<w for k,u in enumerate(x) for w in x[k+1:])
    den=good+bad
    # null shuffles only the order; the denominator is invariant to ties.
    rng=torch.Generator().manual_seed(703601)
    allx=torch.tensor(x,dtype=torch.int32)
    null=[]
    for _ in range(27):
        ix=torch.rand(37,len(x),generator=rng,dtype=torch.float64).argsort(1)
        y=allx[ix]
        null+=(y[:,:,None]>y[:,None,:]).triu(1).sum((1,2)).tolist()
    assert len(null)==999
    p=(1+sum(d>=good for d in null))/(1+len(null))
    print(f'A Han: longest nonincreasing {len(keep)}/{len(x)} (ties allowed), minimum moves {moves}; increasing steps {sum(a<b for a,b in zip(x,x[1:]))}/{len(x)-1}')
    print(f'descending among unequal {good}/{den} = {good/den:.6f} ({100*good/den:.2f}%), reversals={bad}; seed=703601 N={len(null)} null max={max(null)/den:.6f} p={p:.4f}')
    return good/den>=.90 and p<=.005 and moves>=50


def level(x,i,span):
    segments=[x[max(0,i-span):i],x[i+1:i+1+span]]
    sides=[max(median(s),1) for s in segments if s]
    return math.sqrt(math.prod(sides)) if len(sides)==2 else sides[0]


def scan(han,scores,mask,peeled):
    seed=703603 if peeled else 703602
    rng=torch.Generator().manual_seed(seed)
    retain=torch.arange(len(han))>=8
    if peeled: retain &= ~mask[7]
    blocks=[q[retain[q]] for q in torch.arange(8,len(han)).chunk(8)]
    order=torch.cat(blocks)
    assert torch.equal(retain.nonzero().reshape(-1),order)
    n=mask[:,order].sum(1)
    obs=torch.tensor(scores,dtype=torch.float64)
    labels=mask[:,order].double().T
    totals=obs[order] @ labels
    exceed=torch.zeros(96,dtype=torch.long)
    todo=49999
    while todo:
        b=min(500,todo)
        mix=[]
        for g in blocks:
            ix=torch.rand(b,len(g),generator=rng,dtype=torch.float64).argsort(1)
            mix.append(obs[g[ix]])
        sums=torch.cat(mix,dim=1) @ labels
        # Within a given row, sum and mean have identical one-sided ordering.
        exceed+=(sums>=totals-1.e-12).sum(0)
        todo-=b
    tests=[]
    for r in range(96):
        if int(n[r])<3: continue
        p=(1+int(exceed[r]))/50000
        group=''.join(han[j] for j in order.tolist() if mask[r,j])
        tests.append((p,r,int(n[r]),float(totals[r]/n[r]),int(exceed[r]),group))
    tests.sort()
    title='peel' if peeled else 'all'
    bar=.05/96
    print(f'row scan {title}: eligible={len(order)}, rows={len(tests)}, shuffles=49,999 seed={seed} Bonferroni={bar:.8f} pass={[r for p,r,*rest in tests if p<bar]}')
    with open('rows-'+title+'.tsv','w',encoding='utf8') as f:
        print('p\trow\tn\tmean\tnull_ge\tmembers',file=f)
        for k,(p,r,l,mean,ex,group) in enumerate(tests):
            print(p,r,l,mean,ex,group,sep='\t',file=f)
            if k<4 or r in (7,88): print(f'{title} row {r} n={l} mean={mean:.6f} ge={ex} p={p:.5f} {group}')
    return any(r==7 and p<bar for p,r,*rest in tests)


def location(han,x,tags):
    print('B independent leave-one-out reference m: geometric mean of bracketing medians; span is per side, primary span=5')
    named='妹姊妳她姐女白髮老頭絲青貓幸酒滴個杯唱梨'
    for span in (3,5,9):
        ref=[level(x,j,span) for j in range(len(x))]
        print('T/m span',span,' '.join(f'{c} {x[han.index(c)]}/{ref[han.index(c)]:.2f}' for c in named))
        if span==5: m=ref
    ratio=[a/b for a,b in zip(x,m)]
    score=[max(0.,min(1.,1-v)) for v in ratio]
    for cutoff in (.5,1.,1.5):
        subset=[j for j in range(8,len(x)) if (m[j]-x[j])/math.sqrt(m[j])>=cutoff and x[j]<=.80*m[j]]
        shortfall=sum(m[j]-x[j] for j in subset)
        print(f'descriptive cutoff={cutoff:g} ratio<=0.80 n={len(subset)} total positive shortfall={shortfall:.2f} signs={"".join(han[i] for i in subset)}')
    with open('locations.tsv','w',encoding='utf8',newline='') as file:
        out=csv.writer(file,delimiter='\t',lineterminator='\n')
        out.writerow(['Han_rank','sign','T','m3','m5','m9','T/m5','shortfall_score','scored'])
        for j,c in enumerate(han): out.writerow([j+1,c,x[j],level(x,j,3),m[j],level(x,j,9),ratio[j],score[j],int(j>=8)])
    row=scan(han,score,tags,False)
    scan(han,score,tags,True)
    low=max(ratio[han.index(c)] for c in '妹姊白髮老貓幸')
    high=min(ratio[han.index(c)] for c in '酒滴個杯')
    print(f'B 7 low signs max T/m={low:.6f} bar<=0.70; 4 high signs min T/m={high:.6f} bar>=1.20; row 7 passes={row}')
    return row and low<=.70 and high>=1.20


def report():
    start=time.monotonic()
    print('\nD36-repl phase 2 / independent method, fresh seeds, no inherited parameter estimates')
    print('start',time.strftime('%FT%T%z'),'PREREG.md',sha(PRE))
    print('weights before',sha(MODEL),'config',sha(CONFIG))
    print('analysis sha256',sha('analyze.py'),'simulation sha256',sha('simulate.py'))
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.W['bias'].device.type=='cpu' and os.nice(0)>=15
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'device',m.W['bias'].device,'nice',os.nice(0))
    han,values,tags=read_bias(m)
    a=relation(han,values)
    b=location(han,values,tags)
    print('A',a,'B',b)
    c,general,d=simulate.run(m,han,values,BASE)
    poem=m.generate('~',80,temperature=.85,seed=20261225)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    print('ritual stock seed=20261225 temp=0.85 80 draws, poem.txt',sha('poem.txt'))
    gate()
    print('weights after',sha(MODEL),'config after',sha(CONFIG))
    print('PREREG.md after',sha(PRE),'unchanged')
    print('elapsed seconds',round(time.monotonic()-start,2),'end',time.strftime('%FT%T%z'))
    verdict='FAILED' if not a else 'REPLICATED' if b and c and d else 'PARTIALLY'
    print(f'D36-repl A={a} B={b} C={c} general_R_power={general} D={d} VERDICT {verdict}')


if __name__=='__main__':
    gate()
    with open('output.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f):
        print(Path('anchor.txt').read_text(),end='')
        try:
            report()
        except BaseException:
            traceback.print_exc(file=f)
            print('INCOMPLETE. model.safetensors sha256',sha(MODEL))
            raise
    print('Finished. Receipt:',BASE/'output.txt')
