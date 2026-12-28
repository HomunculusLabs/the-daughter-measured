"""Mechanical receipt and schema checks for this directory; dpy checks.py. No model run or writes."""
import csv, gzip, re, json, hashlib, math
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
log=Path('output.txt').read_text()
for name in ('brief.md','index_line.txt','followups.json'):
    txt=Path(name).read_text()
    # Exact tokens (including any explicit signs), also check fractions/percentages literally.
    nums=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+|%)?',txt)
    missing=[t for t in nums if t not in log]
    print(name,'tokens checked',len(nums),'missing',missing)
    assert not missing
    if name=='brief.md':
        assert txt.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D141')
        assert re.findall(r'^## (.+)$',txt,re.M)==['Verified','What it means','Open questions']
    if name=='index_line.txt': assert len(txt.splitlines())==1
    if name=='followups.json': assert len(json.loads(txt))<=2 and all(set(row)=={'title','goal'} for row in json.loads(txt))
assert 'GATE FAIL' not in log and 'VERDICT D141 SUPPORTED' in log
for file in ['analyze.py','PREREG.md']:
    digest=hashlib.sha256(Path(file).read_bytes()).hexdigest()
    assert digest in log
print('Gate and source locks present')
# Cross-foot the stored page rows against displayed summaries, including the control denominators.
by=defaultdict(lambda:defaultdict(dict))
with gzip.open('cells.tsv.gz','rt') as fin:
    for row in csv.DictReader(fin,delimiter='\t'):
        series=(row['panel'],int(row['on']))
        page=by[series][row['seed']]
        assert row['TWR'] not in page
        val=page[row['TWR']]=float(row['L'])
        assert abs(math.log(float(row['P你'])/float(row['P我']))*.85-val)<1e-11
assert len(by)==24
null=defaultdict(dict)
with open('controls.tsv') as fin:
    for row in csv.DictReader(fin,delimiter='\t'):
        key=(row['panel'],int(row['on']))
        assert int(row['n'])==64 and int(row['rot']) not in null[key]
        null[key][int(row['rot'])]=float(row['A'])
for (tag,on),pages in by.items():
    assert len(pages)==(256 if tag.startswith('C') else 384)
    a=[]
    for z in pages.values():
        assert len(z)==8
        v=(z['100']+z['010']+z['011']+z['101'])/2-z['000']-z['111']
        a.append(v)
    bank=null[tag,on]
    assert set(bank)==set(range(-1,63)) and abs(mean(a[:64])-bank[-1])<1e-11
    mode='on' if on else 'off'
    summary=next(line for line in log.splitlines() if line.startswith('SUMMARY '+tag+' '+mode+' '))
    assert f'A={mean(a):+.5f} ' in summary
    assert f'tail={sum(abs(v)>=abs(bank[-1]) for v in bank.values())/64:.6f} ' in summary
print('All saved page log odds, panel sizes, direction-bank denominators and directional means match outputs')
