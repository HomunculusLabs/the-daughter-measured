"""Local deliverable checks only: numeric tokens, artifacts, schema, page and seed alignments."""
import re, hashlib, gzip, csv, json
from pathlib import Path
from collections import Counter
from math import fsum, isclose

def text(path): return Path(path).read_text(encoding='utf8')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
log=text('output.txt')
assert 'PASS D180 PARTIALLY SUPPORTED 2/4' in log
for name in ('PREREG.md','analyze.py','seeds.tsv.gz'):
    assert sha(name) in log
assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D180')
assert re.findall(r'^## .+$',text('brief.md'),re.M)==['## Verified','## What it means','## Open questions']
assert len(text('index_line.txt').splitlines())==1
assert len(json.loads(text('followups.json')))<=2
for name in ['brief.md','index_line.txt','followups.json']:
    numbers=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+)?',text(name))
    missing=[k for k in numbers if k not in log]
    print(name,'numeric mentions',len(numbers),'not found literally:',missing)
    assert not missing
    for interval in re.findall(r'[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]',text(name)):
        assert interval in log,interval
raw=gzip.decompress(Path('pages.jsonl.gz').read_bytes())
assert hashlib.sha256(raw).hexdigest() in log
rows=[json.loads(row) for row in raw.splitlines()]
assert all(len(poem)==81 and poem.startswith('~') and '＊' not in poem for _,_,_,poem in rows)
assert json.dumps(text('poem.txt').removesuffix('\n'),ensure_ascii=False) in log
with gzip.open('seeds.tsv.gz','rt') as f: data=list(csv.DictReader(f,delimiter='\t'))
assert [int(row['seed']) for row in data]==list(range(180115001,180115801))
support=Counter((s,w,h) for s,w,h,_ in rows)
assert support==Counter((int(row['seed']),w,h) for row in data for w in range(2) for h in range(2))
for w in range(2):
    for t in range(2):
        def d(row,q,k): return float(row[f'{w}:1:{t}:{q}:{k}'])-float(row[f'{w}:0:{t}:{q}:{k}'])
        def B(row,q): return d(row,q,'D1')-d(row,q,'D0')
        def pp(vals): return f'{100*fsum(vals)/len(data):+.4f}'
        for q in range(2):
            assert f'contrast W{w} t={0.50 if t else 0.85:.2f} Q{q} B '+pp(B(row,q) for row in data) in log
        for row in data:
            pieces=fsum(d(row,'split','scD.'+k) for k in ('mass','within','first'))
            assert isclose(B(row,1)-B(row,0),pieces,abs_tol=1e-12)
        assert f'history-split W{w} t={0.50 if t else 0.85:.2f} scD total '+pp(B(row,1)-B(row,0) for row in data) in log
print('PASS. Paired seed rows, page identities, receipt tokens, complete quoted intervals, scorer effects and prefix splits.')
