"""Artifact integrity and numeric-literal checks. Not peer review."""
from pathlib import Path
import csv
import hashlib
import json
import re
import math
import gzip
from collections import defaultdict
from statistics import median

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return Path(p).read_text(encoding='utf8')
lines=[]
def check(label,ok):
    lines.append(('PASS ' if ok else 'FAIL ')+label)
    return ok

def rows(p):
    with open(p,encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))

out=read('output.txt')
for k,v in json.loads(read('anchor.ok')).items(): check('anchor digest '+k,digest(k)==v)
check('gate and complete output',out.startswith(read('anchor.txt')) and 'PHASE 1 ANCHOR PASS' in out and ' VERDICT ' in out and 'INCOMPLETE' not in out)
check('original script never modified',digest('../20261224-wave4-D36/analyze.py')=='dacdf143866dc50fd5161931359a42da96a5a45ea86f654b94e664d6b99f4500')
check('original data files matched',all(digest(k)==digest('../20261224-wave4-D36/'+k) for k in ('displacement.tsv','fake-pairs.json')))
for k in ('analyze.py','simulate.py','poem.txt','worlds.tsv','PREREG.md'):
    check(k+' matches output receipt',digest(k) in out)
model=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
check('model unchanged',digest(model)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and 'weights after '+digest(model) in out)
corpus=gzip.decompress(Path('fresh.txt.gz').read_bytes())
check('independent fresh corpus',hashlib.sha256(corpus).hexdigest() in out and len(corpus.decode().splitlines())==1536 and all(len(p)==81 for p in corpus.decode().splitlines()))
a=rows('nested.tsv'); t=[int(i['read']) for i in a]; s=[int(i['source']) for i in a]
check('nested witness: all lower bounds attained',len(a)==382 and s==[max(t[j:]) for j in range(len(t))] and sum(s)-sum(t)==2673)
v=rows('order.tsv'); y=[int(i['count']) for i in v if i['retained_in_one_longest']=='1']
check('nonincreasing witness',len(v)==376 and y==sorted(y,reverse=True) and f'{len(y)}/376' in out)
check('same Han census in both phases',[(z['character'],z['training_count']) for z in rows('displacement.tsv')]==[(z['sign'],z['T']) for z in rows('locations.tsv')])
for name in ('all','peel'):
    rr=rows('rows-'+name+'.tsv')
    check('permutation counts '+name,all(abs((int(r['null_ge'])+1)/50000-float(r['p']))<1e-12 and len(r['members'])==int(r['n']) for r in rr))

previous=read('attempt2.txt').split('Traceback')[0].splitlines()
prior=[line for line in previous if line.startswith(('fresh N ', 'fresh R ', 'reorder control', 'fresh uncompressed', 'cache vs stock', 'A Han:', 'T/m span', 'all row ', 'peel row ', 'Observed H='))]
check('before/after total-size assert repair: all overlapping summaries match',len(prior)>15 and all(line in out for line in prior))
records=rows('worlds.tsv')
cells=defaultdict(list)
for r in records: cells[r['bank'],r['condition'],float(r['target_percent'])].append(r)
check('worlds and cell sizes',len(records)==12000 and len(cells)==30 and all(len(g)==400 for g in cells.values()))
check('seed distinct per cell',len(set(r['seed'] for r in records))==len(cells) and all(len(set(r['seed'] for r in g))==1 for g in cells.values()))
check('nested and unrelated definitions',all((r['condition'] not in ('D','N') or r['shared']==r['training']) and (r['condition']!='U' or int(r['shared'])==0) for r in records))
check('volume identity',all(abs(100*(int(r['training'])+int(r['source'])-2*int(r['shared']))/57330-float(r['difference_percent']))<1.e-10 for r in records))
check('spikes by cell',all(([int(a.split('+')[-1]) for a in r['injected_sourcecount_plus_spike'].split(',')]==[16,10,6,5] if r['condition']=='F' else not r['injected_sourcecount_plus_spike']) for r in records))
for bank in ('fresh','D19'):
    h={c:[float(r['H']) for r in cells[bank,c,8.5]] for c in 'NRFD'}
    threshold=max(sorted(h['N'])[379],sorted(h['D'])[379])
    check(bank+' cutoff',f'{bank} control threshold H={threshold:.6f}' in out)
    summary=next(s for s in out.splitlines() if s.startswith(bank+' H over cut:'))
    for c in h:
        k=sum(x>threshold+1.e-12 for x in h[c])
        check(bank+' '+c+' rejection count',f'{c}={k}/400' in summary)
    target=float(re.search(r'Observed H=\S+ Q=(\S+);',out).group(1))
    winner=min([4,6.2,8.5,11.3,16,25],key=lambda d:abs(median(float(row['Q']) for row in cells[bank,'R',d])-target))
    check(bank+' nearest Q',f'{bank} Q R nearest={winner:g}%' in out)

for name in ('brief.md','index_line.txt'):
    st=read(name)
    literals=set(re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?',st))
    missing=sorted(w for w in literals if w not in out)
    check(f'{name}: {len(literals)} distinct numeric literals, missing={missing}',not missing)
    verdict=out.strip().split('VERDICT ')[-1].strip()
    check(name+' verdict',verdict in st)
check('one-line index',len(read('index_line.txt').splitlines())==1)
check('brief contract',read('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all(k in read('brief.md') for k in ('## Verified','## What it means','## Open questions','20261224-wave4-D36','deviations:')))
passed=all(x.startswith('PASS') for x in lines)
lines.append(('ALL PASS' if passed else 'ISSUES')+' mechanical checks only')
Path('verify.txt').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
if not passed: raise SystemExit(1)
