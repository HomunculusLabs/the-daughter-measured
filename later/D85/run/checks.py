"""Independent arithmetic and stock-forward invariants for D85, invoked in analyze.py.
No import of stream or analyze. All tolerances are for probabilities or nats, not raw logits.
"""
import csv
import math
from pathlib import Path
import torch


def dist(p):
    w=p.pow(1/.85)
    w[1]=0
    return w/w.sum()


def H(p):
    return -sum(float(v)*math.log(float(v)) for v in dist(p).tolist() if v)


def confirm(m,n):
    print('\nSeparate arithmetic: direct stock forward over a deterministic subset, no incremental cache')
    assert m.id['~']==0
    maximum=0.
    trial=0
    for j in (2,n//3,n-1):
        q=torch.load(Path('blocks')/f'rows-{j//24*24:03d}.pt',weights_only=True)
        ids=q['ids'][:,j%24];metrics=q['meas'][:,j%24]; probe=q['probe'][j%24,:,0]
        for arm in (0,1):
            w=[]
            for t in range(1,641):
                w=m._push(w,int(ids[arm,t-1]))
                if t not in [32,64,65,100,128,129,130,191,192,193,256,257,321,385,449,513,576,577,592,640]:
                    continue
                context=torch.tensor([w]); cache={}
                p=m.forward(context,cache)[0,-1].exp()
                c=cache['copy'][0,-1]
                v=p.clone().scatter_add_(0,context[0],-c)
                if arm==1:
                    p=v/v.sum()
                checks=[(0. if arm else float(c.sum())),H(p),float(torch.special.entr(p).sum()),H(v),float(dist(p).max())]
                maximum=max(maximum,max(abs(a-b) for a,b in zip(checks,metrics[arm,t-1].tolist())))
                if arm==0 and t>=129 and (t-129)%64==0:
                    window=ids[arm,t-128:t].unsqueeze(0); full={}
                    r=m.forward(window,full)[0,-1].exp();k=full['copy'][0,-1]
                    # Subtract dropped candidates from already aggregated stock forward.
                    pr=r.clone()
                    for i in range(63):
                        pr[int(window[0,i])]-=k[i]
                    pr/=pr.sum()
                    a=r.clone().scatter_add_(0,window[0],-k)
                    mix=a.scatter_add(0,window[0,63:],k[63:]*k.sum()/k[63:].sum())
                    tests=[float(k.sum()),float(k[63:].sum()/(1-k[:63].sum())),float(c.sum()),H(r),H(pr),H(p),H(mix)]
                    target=probe[(t-129)//64,:7].tolist()
                    maximum=max(maximum,max(abs(a-b) for a,b in zip(tests,target)))
                    trial+=1
    assert maximum<1e-8
    print(f'PASS {trial} stock slide comparisons, both arms checked, max metric error {maximum:.3g}')
    rows=list(csv.DictReader(open('key.tsv',encoding='utf8'),delimiter='\t'))
    assert len({int(row['seed']) for row in rows})==len(rows)
    marks=''.join(''.join(line.split()[1:]) for line in Path('ratings.txt').read_text().splitlines())
    assert marks==''.join(row['mark'] for row in rows)
    for arm in ['early','first','old','cross','roll','disrupted']:
        codes=[row['mark'] for row in rows if row['condition']==arm]
        print('locked tally',arm,'ready',codes.count('2'),'of',len(codes),'mean',f"{(codes.count('1')+2*codes.count('2'))/len(codes):.5f}")
    print('PASS unique sheet seeds, marks exactly preserved')
