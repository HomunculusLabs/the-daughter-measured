"""After the registered verdict, re-generate the cut worker's five alleged
counterexamples directly. The only inputs from that worker are (seed, draw).
This cannot estimate a frequency nor check its entire separate run.
"""
import sys
sys.dont_write_bytecode=True
from machine import open_model, check_files, T, TEMP, pretty
import torch

m=open_model()
queries=[(852521681,6),(852521862,4),(852527980,9),(852528312,11),(852530214,5)]
c=m.id['貓']
print('POST-VERDICT CROSS-CHECK | .cut1 selected leads; not part of either preregistered panel here')
appearances=[]
for seed,step in queries:
    text=m.generate('~',n=T,seed=seed,temperature=TEMP)
    assert len(text)==T+1 and '貓' not in text[:step]
    prefix=text[:step]
    path=m.encode(prefix)+[c]
    ranks=[]
    for stop in range(1,step+1):
        lp=m.forward(torch.tensor([path[:stop]]))[0,-1]
        tok=path[stop]
        raw=1+int((lp>lp[tok]).sum())
        lp[1]=-torch.inf
        # Require that ties count against the path.
        worst=int((lp>=lp[tok]).sum())
        ranks.append(worst)
    q=float((lp/TEMP).softmax(0)[c])
    assert raw>=worst and worst==1+int((lp>lp[c]).sum())
    print(f'stock seed {seed} draw {step} prefix {pretty(prefix)} proposed 貓 raw {raw}/384 allowed {worst}/383 q {q:.9g} wrote {pretty(text[step])}; tie-conservative path {ranks} worst {max(ranks)}')
    appearances.append((max(ranks),raw,worst,text[step],prefix))
count=len(appearances)
print('regenerated selected paths qualifying at k=200',f'{sum(a<=200 for a,*_ in appearances)}/{count}',
      'raw top 200',sum(b<=200 for _,b,*_ in appearances),'all end 的',all(z[-1].endswith('的') for z in appearances),
      'best path worst',min(z[0] for z in appearances),'actual cats at selected draws',sum(z[3]=='貓' for z in appearances))
check_files('POST')
