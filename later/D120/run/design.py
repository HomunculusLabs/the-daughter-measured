"""D120: outcome-blind coverage screen. No model, sound columns, or page data."""
from pathlib import Path
from itertools import combinations
from math import log
import hashlib
SHEET=Path('../20261224-wave2-D15/sheet.tsv')

def meta():
    chars={}; count={}; bits={}
    for i,line in enumerate(SHEET.read_text().splitlines()[1:]):
        ch,n,tags,_=line.split('\t',3)
        if ch in ('~','＊','。','⏎','，','？','！','␣'): continue
        chars[i]=ch; count[i]=int(n)-1; bits[i]=set(map(int,filter(bool,tags.split(','))))
    assert len(chars)==376
    return chars,count,bits

def choose(ratio,gram,sem,total):
    chars,count,bits=meta(); edges=[]; meaning=set(range(6,58))
    for i,j in combinations(chars,2):
        d=bits[i]^bits[j]; g=len(d-meaning); s=len(d&meaning)
        x,y=count[i]+1,count[j]+1
        if g>gram or s>sem or g+s>total or max(x,y)>ratio*min(x,y): continue
        edges.append((len(d),abs(log(x/y)),i,j,g,s))
    pairs=[]; seen=set()
    for _,gap,i,j,g,s in sorted(edges):
        if i in seen or j in seen: continue
        seen.update((i,j)); pairs.append((i,j,g,s,gap))
    return pairs

if __name__=='__main__':
    print('D120 phase A sha256 PREREG',hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest(),'sheet',hashlib.sha256(SHEET.read_bytes()).hexdigest())
    ch,n,b=meta(); print('eligible',len(ch),'mean on',sum(map(len,b.values()))/len(b))
    for r in [1.5,2,3]:
        for g,s,h in [(0,0,0),(0,1,1),(1,1,1),(0,2,2),(1,1,2),(1,2,2),(1,2,3),(2,2,3)]:
            p=choose(r,g,s,h)
            print('ratio',r,'max gram,sem,total',g,s,h,'pairs',len(p),'exact gram',sum(x[2]==0 for x in p),'exact sem',sum(x[3]==0 for x in p),'mean |log gap| %.4f'%(sum(x[4] for x in p)/max(len(p),1)))
