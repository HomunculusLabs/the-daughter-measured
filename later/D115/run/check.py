"""Mechanical receipt checks only. Run via dpy check.py after report.py."""
import sys
sys.dont_write_bytecode=True
import hashlib,re,math,itertools,gzip,json,os
from pathlib import Path
import torch

torch.set_num_threads(1)
assert os.nice(0)>=15
P=Path('output.txt'); logs=P.read_text(); sha=lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
z=torch.load('panel.pt',weights_only=True,map_location='cpu'); cols=z['order']; data=z['data']; n=z['N']; T=z['T']
assert sha('panel.pt') in logs and sha('analyze.py')==z['code'] and sha('PREREG.md')==z['plan'] and sha('report.py') in logs
assert 'ACCOUNTING PASS' in logs
checks=[]; errors=[]
def test(ok,key):
    checks.append(key)
    if not ok: errors.append(key)
def near(a,b,label,eps=1e-9): test(abs(a-b)<eps,(label,a,b))
def field(row,key): return float(re.search(r'\b'+key+r'=([+\-.0-9]+)',row).group(1))
def row(p):
    a=[s for s in logs.splitlines() if s.startswith(p)]; assert len(a)==1,p
    return a[0]
for g,h in itertools.product((1,0),repeat=2):
    for r in (1,0):
        for kind in ('emit','warm','cold'):
            mat=data[g,h][kind]; prefix=f'G{g}R{r} h={h} q={kind} '
            line=row(prefix); test(mat.shape==(n,len(cols)),prefix)
            f=lambda key: mat[:,cols.index(key+str(r))]
            for k in ['wD','wC','wS','tie','none','hD','hC','hS','mD','mC','mS','close','wonH']:
                scale=1 if k[0] in 'hm' or k=='wonH' else 100
                near(field(line,k),float(f(k).mean()*scale),prefix+k,5.001e-5)
            if kind=='emit':
                for k in ['wD','wC','wS','tie','none']:
                    counts=f(k)*T; near(float((counts-counts.round()).abs().max()),0.,prefix+k)
                    near(float(counts.round().sum()*100/(n*T)),field(line,k),prefix+'integer '+k,5.001e-5)
                print(prefix,'DCS none tie counts',*[int((f(k)*T).round().sum()) for k in ['wD','wC','wS','none','tie']])
            for ij in ('DC','DS','CS'):
                for v in 'wh': near(field(line,v+ij),field(line,v+ij[0])-field(line,v+ij[1]),prefix+v+ij,1.51e-4)
            near(field(line,'wonH'),field(line,'winCost')*field(line,'wD')/100,prefix+'winMean',1.1e-4)
            near(field(line,'hD'),field(line,'wonH')+field(line,'lostH'),prefix+'winSum',1.51e-4)
            near(field(line,'wD')+field(line,'wC')+field(line,'wS')+field(line,'none')+field(line,'tie'),100,prefix+'partition',2.51e-4)
        for status in ('first','repeat'):
            a=data[g,h][status]; cond=row(f'G{g}R{r} h={h} {status} conditional '); contrib=row(f'G{g}R{r} h={h} {status} contribution ')
            for k in ('wD','wC','wS','hD','hC','hS','mD','mC','mS'):
                x=float(a[:,cols.index(k+str(r))].sum()); scale=100 if k[0]=='w' else 1
                near(field(cond,k),scale*x/float(a[:,0].sum()),('conditional',g,h,status,r,k),5.001e-5)
                near(field(contrib,k),scale*x/n,('unconditional',g,h,status,r,k),5.001e-5)
for g in (1,0):
    for h in (0,1):
        line=row(f'G{g} h={h} R1-R0 ')
        near(field(line,'dwD'),field(line,'phiD')+field(line,'phiC')+field(line,'phiS'),(g,h,'allocation'),2.1e-4)
        near(field(line,'dwD'),field(line,'CD')-field(line,'DC')+field(line,'SD')-field(line,'DS')+field(line,'other'),(g,h,'flips'),3.1e-4)
        near(field(line,'dhC'),field(line,'Cnum')+field(line,'Cnorm'),(g,h,'shield'),1.51e-4)
    for key,(mass,support,cells) in z['matched'][g].items():
        line=row('MATCH G%d %s %s minimum overlap '%(g,*key))
        near(mass*100,float(line.split('% ')[-1].split()[0]),('overlap',g,key),5.001e-5)
        for (h,s),v in cells.items():
            name='repeat' if s else 'first'
            dif=row(f'G{g} {key[0]} {key[1]} h={h} {name} R1-R0 ')
            for k in ['wD','wC','wS','hD','hC','hS']:
                sc=100 if k[0]=='w' else 1
                near(field(dif,'d'+k),sc*float(v[cols.index(k+'1')]-v[cols.index(k+'0')]),('match',g,key,h,s,k),5.001e-5)
print('mechanical arithmetic and panel projections',len(checks),'failed',len(errors))
for e in errors[:25]: print(e)
assert not errors
