"""No scores or weights. Inspect only length, collisions, alphabet and filler supply."""
import json,hashlib
from pathlib import Path
from collections import Counter
vocab=set(json.loads(Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())['vocab'])
f=Path('fillers.txt').read_text().splitlines()
rows=Path('frames.txt').read_text().splitlines()
print('frames',len(rows),'fillers',Counter(map(len,f)))
for i,s in enumerate(f,1):
    if len(s) not in [5,6] or set(s)-vocab: print('filler',i,s, len(s),set(s)-vocab)
b=[]
mins={5:100,6:100}
for i,s in enumerate(rows,1):
    x,y,a,c=s.split(); b.extend((x,y)); h=set(x+y)
    bad=set(s.replace(' ',''))-vocab
    l=list(map(len,s.split()))
    if bad or l!=[2,2,5,5] or h&set(a+c) or len(h)!=4: print(i,s,bad,l,h&set(a+c),len(h))
    for k in mins:
        eligible=[u for u in f if len(u)==k and not set(u)&h]
        mins[k]=min(mins[k],len(eligible))
print('reused',[x for x,n in Counter(b).items() if n>1], 'min fillers',mins)
for fn in ['frames.txt','fillers.txt']:
    print(fn,hashlib.sha256(Path(fn).read_bytes()).hexdigest())
