"""Local receipt, TSV consistency and format checks only. Run via dpy check.py."""
import csv, hashlib, re, itertools
from pathlib import Path
from fractions import Fraction as F
from math import comb
from collections import Counter
log=Path('output.txt').read_text()
assert log.rstrip().endswith('GATES PASS')
assert log.count('7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90 ok= True')==2
for f in ['PREREG.md','analyze.py','kRSUnicode.txt','unicode-license.txt','poem.txt']:
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in log

def rows(f):
    p=Path(f+'.tsv')
    with p.open(encoding='utf-8') as fd:
        dat=list(csv.DictReader(fd,delimiter='\t'))
    assert f'saved {p} records {len(dat)} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}' in log
    return dat
v=rows('vocabulary')
a=rows('assignment')
ct=rows('cross_all')
assert len(v)==len(a)==384 and len(ct)==122
assert [(d['sign'],d['radical']) for d in v]==[(d['sign'],d['radical']) for d in a]
for cell in ct:
    part=[d for d in v if cell['radical'] in (d['radical'],'ALL')]
    assert len(part)==int(cell['N']) and ''.join(d['sign'] for d in part)==cell['signs']
    tags=Counter(t for d in part for t in d['tags'].split(','))
    assert all(tags[str(j)]==int(cell[f'tag{j}']) for j in range(96))
print('Pre-fit cross-tab and ledger agree in all cells.')
T={d['sign'] for d in v if d['row7']=='1'}
R={d['sign'] for d in v if d['radical']=='38'}
D={d['sign'] for d in v if d['deficit']=='1'}
assert T-D==set('兒娘童') and R-D==set('如好娘') and T&D==R&D==set('妳她姊妹女姐')
for U,S,expected in [(R,T,F(1,4)),(T,R,F(1,2))]:
    opts=[]
    for b in range(1,9):
        c={r['sign'] for r in v if r['eighth']==str(b)}&U
        opts.append(list(itertools.combinations(c,len(c&D))))
    outcomes=[len(set().union(*item)&S) for item in itertools.product(*opts)]
    assert F(sum(x>=len(U&S&D) for x in outcomes),len(outcomes))==expected
    assert F(comb(len(U&S),len(U&D)),comb(len(U),len(U&D)))==F(1,12)
    print('Direct enumeration: focused exact',expected,'possible hit counts',outcomes)
plants=rows('plants')
for k,group in [('T7',T),('R',R)]:
    arm=[r for r in plants if r['arm']==k]
    assert len(arm)==84 and {frozenset(d['halved']) for d in arm}==set(map(frozenset,itertools.combinations(group,6)))
    assert all(p['halved']==p['called_in_union'] and p['caught']=='6' for p in arm)
    assert all(max(float(p['p_T7_order']),float(p['p_R_order']))<.05 and min(float(p['p_A1_T7_in_R']),float(p['p_A2_R_in_T7']))>.05 for p in arm)
    assert sum(float(p['p_R_T7status_order'])<=.05 for p in arm)==(65 if k=='R' else 0)
    print(k,'all six-member placements verified')
g=rows('groups'); r=rows('radicals'); cells=rows('cells')
assert Counter(''.join(b['signs'] for b in g))==Counter(d['sign'] for d in v if d['eligible']=='1')
assert sum(int(b['co_deficit_pairs']) for b in g)==3 and [b['signs'] for b in g if int(b['co_deficit_pairs'])]==['姊妹女']
assert len(r)==66 and sum(float(x['design_min'])<=.05/67 for x in r)==14 and [x['radical'] for x in r if float(x['fixed_min'])<=.05/67]==['86']
assert min(float(x['p_Bonf']) for x in r)>.05
assert sum(q['tested']=='1' for q in cells)==169 and all(float(q['p_Bonf'])>.05 for q in cells if q['tested']=='1')
print('Groups, reverse family and all row scan tallies agree.')
for f in ['brief.md','index_line.txt']:
    txt=Path(f).read_text()
    if f=='index_line.txt':
        assert len(txt.splitlines())==1
    else:
        assert txt.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D116')
        assert re.findall(r'^## (.*)$',txt,re.M)==['Verified','What it means','Open questions']
    tokens=re.findall(r'\d+(?:[./]\d+)*',txt)
    missing=[x for x in tokens if x not in log]
    print(f, 'numeric receipts',len(tokens),'missing',missing)
    assert not missing
print('PASS — local artifact checks only')
