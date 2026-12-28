"""Mechanical hand-off gates. Run via dpy after diagnostics.py and brief.md."""
import sys
sys.dont_write_bytecode=True
import csv, hashlib, json, re
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
text=Path('output.txt').read_text()
assert text.endswith('SUPPLEMENT COMPLETE\n') and '\nCOMPLETE\n' in text
assert text.count('FAIL')==0
for path in list(Path('.').glob('*.tsv'))+[Path('analyze.py'),Path('diagnostics.py'),Path('PREREG.md')]:
    assert sha(path.read_bytes()) in text,path
pre=Path('PREREG.md').read_text()
assert sha((pre.split('\n## Dated execution')[0]).encode()) in pre
assert sha(pre.split('\n2026-12-27 12:17 EST')[0].encode()) in text
assert sha(text.split('\n=== Exploratory addendum')[0].encode()) in text
print('PASS source/ledger, prior preregistration and base output hashes')
for path in ['brief.md','index_line.txt','followups.json']:
    s=Path(path).read_text();nums=re.findall(r'(?<![a-zA-Z])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',s)
    missing=[x for x in nums if x not in text]
    print(path,'numeric receipts',len(nums),'missing',missing);assert not missing
    if path=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D132')
        assert re.findall(r'^## (.+)$',s,re.M)==['Verified','What it means','Open questions']
        for name in re.findall(r'L\d(?:H|n)\d+|D\d+',s):assert name in text,name
    if path=='index_line.txt':assert len(s.splitlines())==1
    if path=='followups.json':assert all(set(q)=={'title','goal'} for q in json.loads(s)) and len(json.loads(s))<=2
with open('primary.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==1536
for k in range(1,5):
    for row in rows:
        x=lambda key:float(row[str(k)+':'+key+'.Y'])
        assert abs(x('matched')-x('literal')-x('delayed')-x('directPtr'))<1e-8
        assert abs(x('matched')-x('copyBank')-x('vocabBank'))<1e-8
        assert abs(x('own')-x('matched')-x('first')-x('later'))<1e-8
for k in range(6):
    u=sum(float(row[str(k)+':matched.Y']) for row in rows)/len(rows)
    print('matched.Y',k,'%+.4f'%u);assert '%+.4f'%u in text
with open('paths.tsv') as f:
    next(f);lines=f.read().splitlines()
    assert len(lines)==len(rows)
    for row,line in zip(rows,lines):
        seed,*paths=line.split('\t');assert seed==row['seed'] and len(paths)==12
        assert all(len(h)==4 and not (set(h)&set('~＊。，？！\n ')) for h in paths)
print('PASS primary identities, matched means and path completeness; hand-off files present.')
