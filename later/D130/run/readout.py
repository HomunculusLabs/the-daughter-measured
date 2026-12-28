"""Formatting pass for D130, run with dpy readout.py AFTER dpy analyze.py.
No model calls or new decisions. Recount the sites, check estimates against the saved
record, then append the same estimates in percent / percentage points for readers.
"""
from pathlib import Path
from decimal import Decimal
from statistics import fmean
from itertools import permutations
import csv, gzip, hashlib, re

marker='--- D130 readable units (readout.py after analyze.py) ---'
p=Path('output.txt'); log=p.read_text().split(marker)[0]
assert log.endswith('DONE: checks PASS, weights and prereg unchanged.\n')
for f in ('pages.txt','sites.tsv.gz','directions.tsv','analyze.py','PREREG.md'):
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in log
pages=Path('pages.txt').read_text().splitlines()
expected=[(1302712001+i,t,q[:t+1]) for i,q in enumerate(pages) for t in range(2,80) if q[t-1:t+1] in ('我的','你的')]
with gzip.open('sites.tsv.gz','rt',encoding='utf8') as f:
    reader=csv.DictReader(f,delimiter='\t'); rows=list(reader)
assert [(int(r['seed']),int(r['t']),r['prefix']) for r in rows]==expected
assert all(r['prefix'][-2]==r['native'] for r in rows)
assert all(abs(float(r['base:'+c+':N'])-float(r['base:'+c+':O'])*float(r['base:'+c+':G'])*float(r['base:'+c+':S']))<1e-10 for r in rows for c in '我你')
labels='NOGS'
items=[marker,'Formatting only: base levels in percent (%), differences in percentage points (pp), 99% limits in pp converted from printed probability limits.',f'Recount from pages.txt exact: {len(expected)} opportunities. N=名; O=open; G=panel given open; S=名 given panel.']

def get(prefix):
    matches=[s for s in log.splitlines() if s.startswith(prefix)]
    assert len(matches)==1,prefix
    return matches[0]

def fields(s,c):
    a=re.search(r'(?:^| )'+re.escape(c)+r'=([+-]?\d+\.\d+) \[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]',s)
    assert a,(s,c)
    return [Decimal(x)*100 for x in a.groups()]

def line(prefix,cols=labels,check=None):
    s=get(prefix); m=[]
    for j,c in enumerate(cols):
        v,lo,hi=fields(s,c)
        if check is not None: assert abs(float(v)-100*check[j])<=.000051,(prefix,c,v,check[j])
        m.append(f'{c} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    items.append(prefix.removesuffix(' N=')+' (pp): '+'; '.join(m))

def mu(site,recipient,k='base'):
    return [fmean(float(r[f'{k}:{recipient}:{c}']) for r in site) for c in labels]

def sub(a,b): return [x-y for x,y in zip(a,b)]
def avg(a,b): return [(x+y)/2 for x,y in zip(a,b)]

for src,group in [('我','my-source'),('你','your-source'),('','pooled')]:
    site=[r for r in rows if not src or r['native']==src]
    for c in '我你':
        values=mu(site,c)
        parsed=list(map(float,get(group+' | '+c+'的 |').split(' | ')[-1].split()[:4]))
        assert max(map(abs,sub(values,parsed)))<.00000051
        items.append(group+' '+c+'的: '+' '.join(f'{k} {100*u:.3f}%' for k,u in zip(labels,values)))
    line(group+' paired 我−你',check=sub(mu(site,'我'),mu(site,'你')))
for pre in ['unmatched native','equal-source within-page','context difference','first paired 我−你','no_prior_名 paired 我−你']:
    line(pre)
line('pooled alternatives',('wideS','N_T1','S_T1'))
line('pooled paired other probabilities','歌聲心月')
# Re-express the product decomposition directly from each recorded pair.
factors=[[] for _ in range(3)]
for r in rows:
    for order in permutations(range(3)):
        levels=[float(r['base:你:'+k]) for k in 'OGS']
        for i in order:
            old=levels[0]*levels[1]*levels[2]
            levels[i]=float(r['base:我:'+'OGS'[i]])
            factors[i].append(levels[0]*levels[1]*levels[2]-old)
parts=[fmean(f) for f in factors]
assert all(f'{v:+.6f}' in get('pooled N difference by factor') for v in parts)
assert abs(sum(parts)-sub(mu(rows,'我'),mu(rows,'你'))[0])<1e-10
items.append('N change by factor, pp: '+' '.join(f'{c} {v*100:+.3f}' for c,v in zip('OGS',parts))+f' total {sum(parts)*100:+.3f}')
my,yr=mu(rows,'我'),mu(rows,'你')
for h in ['L0H0','L0H1','L1H0','L1H1']:
    for op in ['V','K','U','VKU','V2','K2','cut']:
        arm=h+'.'+op
        im,iy=mu(rows,'我',arm),mu(rows,'你',arm)
        if op=='cut':
            line(h+' intact−cut',check=sub(avg(my,yr),avg(im,iy)))
            line(h+' remaining paired gap',check=sub(im,iy))
        else:
            add=sub(iy,yr); loss=sub(my,im)
            line(h+' '+op+' N=',check=avg(add,loss))
            if op in ('V','K'):
                items.append(f'{h} {op} S (pp), insert 我 gain {100*add[3]:+.3f}, insert 你 loss {100*loss[3]:+.3f}')
line('all intact−cut')
items.append('Formatting PASS. Source numeric decisions and protocols unchanged.')
text='\n'.join(items)+'\n'
if marker in p.read_text(): assert p.read_text()==log+text
else:
    with p.open('a',encoding='utf8') as f: f.write(text)
print(text,end='')
