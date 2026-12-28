"""D192-v supplemental verification: does 'helped' hold in share as well as log odds by order?
Use stock forward only, identifying slots from text rather than absolute indices.
"""
import sys
sys.dont_write_bytecode=True
import csv, hashlib, itertools, math, statistics
from pathlib import Path
from collections import defaultdict
import torch
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR
w=Path(WDIR)/'model.safetensors'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
before=sha(w); assert before=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
net=load(threads=1)
a=Path('../20261227-burn-D192')
with (a/'frames.tsv').open() as fp:frames=list(csv.DictReader(fp,delimiter='\t'))
with (a/'frame_scores.tsv').open() as fp:ledger=list(csv.DictReader(fp,delimiter='\t'))
pages=[]; keys=[]
for i,r in enumerate(frames):
    for end,stem,slot,marks in itertools.product('AB','AB',(0,1),('\n~','~\n')):
        final=r[stem][:-1]+r[end][-1]
        other=r['A' if stem=='B' else 'B'][:-1]+r[end][-1]
        order=('older.' if slot==0 else 'newer.')+('NS' if marks[0]=='\n' else 'SN')
        for matched,test in [(1,final),(0,other)]:
            stems=[r['C'],r['C']];stems[slot]=test
            words=['~'+r['pad']+stems[0],marks[0]+stems[1],marks[1]+final,'']
            s='。'.join(words); at=[j for j,c in enumerate(s[:-1]) if c=='。']
            p,q=at[slot]+1,at[1-slot]+1
            assert s[p-6:p-1]==test and s[q-6:q-1]==r['C'] and s[p]==marks[slot]
            pages.append(net.encode(s));keys.append((i,order,matched,p,q))
raw=defaultdict(list)
with torch.inference_mode():
    for start in range(0,len(pages),64):
        cache={}; net.forward(torch.tensor(pages[start:start+64]),cache)
        for (i,order,match,p,q),val in zip(keys[start:start+64],cache['copy'][:,-1].tolist()):
            raw[i,order,match].append([math.log(val[p]/val[q]),val[p]/(val[p]+val[q]),math.log(val[p-1]/val[q-1])])
def diff(i,order,col):
    return statistics.mean(r[col] for r in raw[i,order,1])-statistics.mean(r[col] for r in raw[i,order,0])
orders=sorted(set(k[1] for k in raw))
rows=[]
for order in orders:
    d=[[diff(i,order,j) for i in range(len(frames))] for j in range(3)]
    assert max(abs(z-float(r['dot.stock.B_'+order])) for z,r in zip(d[0],ledger))<1e-10
    means=list(map(statistics.mean,d)); assert min(means[:2])>0
    rows.append((order,*means))
for i,r in enumerate(ledger):
    assert abs(statistics.mean(diff(i,o,1) for o in orders)-float(r['dot.stock.B_share']))<1e-10
assert sha(w)==before
with open('output.txt','a') as out:
    print('Additional D192-v check: stock API match vs last only, slots found by parsing',len(pages),'pages. orders.py',sha(__file__),file=out)
    for order,b,mist,wrg in rows:
        line=f'{order}: log odds {b:+.6f}, share {mist:+.6f}; deliberate wrong slots (stops, not followers) log odds {wrg:+.6f}'
        print(line);print(line,file=out)
    print('All order-specific mean gains positive on both scales. Order ledger and pooled conditional shares verified per frame. PASS; weights unchanged',before,file=out)
