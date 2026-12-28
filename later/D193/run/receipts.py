"""Mechanical deliverable checks only. Run after writing brief and single-line index."""
import csv
import json
import re
import hashlib
from pathlib import Path

def text(path):
    return Path(path).read_text(encoding='utf-8')

out = text('output.txt')
brief = text('brief.md')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall(r'^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(text('index_line.txt').splitlines()) == 1
assert len(json.loads(text('followups.json'))) <= 2
for f in ('brief.md','index_line.txt'):
    tokens = re.findall(r'(?:D\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)',text(f))
    missing = [n for n in tokens if n not in out]
    assert not missing,(f,missing)
    print(f,len(tokens),'numeric references found, missing',missing)
for f in ['analyze.py','PREREG.md','trace.tsv','poem.txt']:
    h=hashlib.sha256(Path(f).read_bytes()).hexdigest()
    assert h in out
    print(f,'hash receipt',h)
with open('trace.tsv',encoding='utf-8',newline='') as f:
    rows = list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==len(set(int(r['seed']) for r in rows))==6144
assert sum(int(r['primary']) for r in rows)==3944
for r in rows:
    prefix = json.loads(r['prefix_json'])
    assert len(prefix)==int(r['q'])+1
    assert prefix.count(r['X'])==2 and prefix[-1]==r['X']
    assert prefix[int(r['p'])+1]==r['A']
    assert r['A']!=r['B'] and not set(prefix+r['B'])&set('清霜照舊橋寒燈隨舟遠')
assert 'PASS: stock checks' in out and 'Same-support arithmetic PASS.' in out
print('Shape, all prefix layouts, output and deliverable checks passed.')
