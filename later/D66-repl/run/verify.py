"""Artifact checks. Run via dpy in this directory after analyze.py and the brief.
Uses no model code, no project imports and no output from other cards except
D66's read-only table/anchor log as comparison targets. Writes only verify.txt.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from pathlib import Path
from statistics import median
import csv, hashlib, json, re

base = Path(__file__).resolve().parent
assert Path.cwd()==base
source = base.parent/'20261225-xmas-D66'
logs = []

def test(ok,name):
    print('PASS' if ok else 'FAIL',name)
    logs.append(('PASS ' if ok else 'FAIL ')+name)
    if not ok:
        raise AssertionError(name)

def read(name):
    with open(name,encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

text = Path('output.txt').read_text()
old = (source/'output.txt').read_text().splitlines()
brief = Path('brief.md').read_text()
idx = Path('index_line.txt').read_text()
folder = Path('~/Projects/daughter-eim1/weights/daughter-eim1')
for p in [folder/'model.safetensors',folder/'config.json',Path('PREREG.md')]:
    test(all(f'{when} sha256 {p.name} {sha(p)} match=True' in text for when in ('START','END')),str(p.name)+' same SHA at start, end, and verification')
for file in ('analyze.py','anchor.py','independent.py','poem.txt'):
    test(sha(file) in text, file+' hash')
prefix = Path('PREREG.md').read_bytes().split(b'\n## Dated correction')[0]
test(text.count(hashlib.sha256(prefix).hexdigest())==2, 'initial prereg prefix SHA at both gates')
test('passes: [7, 88]' in old[437] and 'passes: none' in old[454] and 'passes: none' in old[465], 'D66 source lines 438,455,466')
for i in (439,440,456):
    r,mean,p = re.search(r'row +(\d+) .* mean P (\S+) +p (\S+)',old[i-1]).groups()
    test(re.search(fr'row {r} size=\d+ mean={re.escape(mean)} .*p={re.escape(p)}\n',text), f'D66 row {r} mean and tail on line {i}')
orig = read(source/'alphabet.tsv')
new = read('rederived.tsv')
scan = read('scan.tsv')
test(len(new)==len(orig)==384 and len(scan)==96,'complete dimensions')
for before,after in zip(orig,new):
    assert all(before[k]==after[k] for k in ['place','sign','class','tag_rows'])
    assert int(before['read'])==int(after['T'])
    if int(before['place'])>2:
        for a,b in zip(('expected','exp_low90','exp_high90','by_place','place_low90','place_high90'),('expected','low90','high90','by_place','place_low90','place_high90')):
            assert before[a]==format(float(after[b]),'.4g')
        for a,b in zip(('P_too_rare','P_too_common','P_too_rare_noise2','P_too_common_noise2'),('low','high','low2','high2')):
            assert before[a]==format(float(after[b]),'.4f')
test(True,'all rederived table fields agree at publication precision (excluding phrase, not studied)')
t = {r['sign']:int(r['T']) for r in new}
test(len(t)==384 and sum(t.values())==57330 and t['~']==1689 and t['貓']==t['幸']==0,'bias count totals')
test(Counter(r['class'] for r in new)=={'in line':332,'DEFICIT solid':19,'DEFICIT likely':10,'deficit?':11,'EXCESS solid':2,'EXCESS likely':2,'WIDE':6,'NONE':2},'eight label counts')
loss = {r['sign']:float(r['by_place'])-float(r['T']) for r in new if r['class'].startswith('DEFICIT')}
gain = {r['sign']:float(r['T'])-float(r['by_place']) for r in new if r['class'].startswith('EXCESS')}
g = {r['sign'] for r in new if '7' in r['tag_rows'].split(',')}
hit = g.intersection(loss)
num = sum(loss[i] for i in hit)
den = sum(loss.values())
test(hit==set('妳她姊妹女姐') and g-hit==set('兒娘童') and set(gain)==set('酒滴個杯'),'focal labels')
test(round(den)==877 and round(sum(gain.values()))==37 and f'{num:.1f}/{den:.1f} = {100*num/den:.2f}%' in text,'visible totals and reported percentage')
test(sum(t[i] for i in hit)==388 and round(sum(t[i] for i in hit)+num,1)==642,'place prediction for the focal calls')
alpha = F(1,20*96)
for key,wanted in [('raw_p',[7,88]),('excess_p',[]),('peeled_p',[]),('hard_p',[7,88]),('local_p',[]),('local_raw_id_p',[7])]:
    test([int(r['row']) for r in scan if r[key] and F(r[key])<alpha]==wanted,'passing rows '+key+' '+str(wanted))
for key,runs in (('raw_p',93),('excess_p',93),('peeled_p',91)):
    ps = [float(r[key]) for r in scan if r[key]]
    test(len(ps)==runs and all(abs(p*400001-round(p*400001))<1e-8 for p in ps),key+' plus-one grid and number tested')
# Re-form local gaps by distance rank with no shared implementation.
han = [i for i in t if 0x4E00<=ord(i)<=0x9FFF]
local = set()
for j,c in enumerate(han):
    adjacent = sorted((k for k in range(len(han)) if k!=j),key=lambda k:abs(k-j))[:10]
    if (t[c]+.5)/(median([t[han[k]] for k in adjacent])+.5)<=.75:
        local.add(c)
test(len(local)==34 and local.intersection(g)==hit-{'女'} and min((float(r['local_p']),r['row']) for r in scan if r['local_p'])[1]=='7','local rule: hits and ordering')
usable = [r['sign'] for r in new if r['sign'] in han and r['class']!='WIDE']
test(len(usable)==371 and len(han)==376 and len(set(usable)-g)==362, 'eligible universes')

def tail(universe,flags,raw=False,excluded=''):
    full = list(t) if raw else universe
    bounds = [round(F(len(full)*j,8)) for j in range(9)]
    choices = []
    denom = 1
    goal = len((g & set(flags))-set(excluded))
    for a,b in zip(bounds,bounds[1:]):
        pool = set(full[a:b]).intersection(universe)-set(excluded)
        pos = len(pool.intersection(flags))
        k = len(pool & g)
        denom *= comb(len(pool),k)
        choices.append([(h,comb(pos,h)*comb(len(pool)-pos,k-h)) for h in range(k+1)])
    numerator = sum(prod(w for _,w in z) for z in product(*choices) if sum(h for h,_ in z)>=goal)
    return F(numerator,denom)

for col,val in [('local_p',tail(han,local)),('local_raw_id_p',tail(han,local,True)),('hard_p',tail(usable,loss))]:
    test(float(scan[7][col])==float(val) and f'{float(val):.12f}' in text, f'by direct allocation {col} {val}')
for omitted in [*'妳她姊妹女姐','姊妹姐','妳她']:
    val = tail(usable,loss,excluded=omitted)
    test((val<alpha)==(len(omitted)==1) and f'p={float(val):.12f}' in text, 'hard p after omitting '+omitted)
# Integer quantization receipts: denominator from bin choices; printed bounds
# must round outwards, and prove the stated decision independently of MC.
certs = re.findall(r'exact bound peeled=(\w+) row (\d+) \[([\d.]+), ([\d.]+)\] \((\d+)\.\.(\d+) / (\d+)\)',text)
test(len(certs)==5, 'five quantization certificates')
for peel,r,lo,hi,x,y,n in certs:
    names = set(scan[int(r)]['peeled' if peel=='True' else 'eligible'])
    split = [round(F(len(usable)*j,8)) for j in range(9)]
    blocks = [set(usable[a:b])-(g if peel=='True' else set()) for a,b in zip(split,split[1:])]
    total = prod(comb(len(k),len(names & k)) for k in blocks)
    test(int(n)==total and F(lo)<=F(int(x),total)<=F(int(y),total)<=F(hi) and not F(lo)<=alpha<=F(hi), 'certified side & matched denominator: '+peel+' '+r)
for x in [0,216,3787]:
    test(f'{x}/4000 ({x/4000:.3%})' in text,'synthetic control percentage '+str(x))
test('VERDICT initial v1 (mistaken target): FAILED' in text and 'VERDICT corrected v2 (actual D66 headline): PARTIALLY' in text,'both verdicts in output')
test(brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all('\n## '+h+'\n' in brief for h in ['Verified','What it means','Open questions']),'brief frontmatter and sections')
test(len(idx.splitlines())==1 and 'PARTIALLY' in idx and 'FAILED' in idx,'one-line index including both verdicts')
follow = json.loads(Path('followups.json').read_text())
test(0<len(follow)<=2 and all(set(r)=={'title','goal'} and all(isinstance(v,str) and v.strip() for v in r.values()) for r in follow),'followups schema')
for file in ('brief.md','index_line.txt','followups.json'):
    values = re.findall(r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?', Path(file).read_text())
    missing = sorted({v for v in values if v not in text})
    test(not missing, f'{file}: {len(values)} numeric tokens, all literal in output.txt; missing={missing}')
for file in ('brief.md','index_line.txt','followups.json','rederived.tsv','scan.tsv','output.txt'):
    logs.append(file+' sha256 '+sha(file))
summary = f'ALL PASS: {sum(line.startswith("PASS") for line in logs)} checks'
print(summary)
Path('verify.txt').write_text('\n'.join(logs+[summary])+'\n')
