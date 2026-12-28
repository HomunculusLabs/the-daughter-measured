"""Mechanical deliverable checks only. Run via the campaign dpy after analyze.py."""
from pathlib import Path
import gzip,hashlib,json,re
p=Path.cwd(); assert p==Path(__file__).resolve().parent
out=(p/'output.txt').read_text()
assert out.splitlines()[-1].startswith('ALL GATES PASS')
for name in ('PREREG.md','analyze.py','panel.pt'):
    digest=hashlib.sha256((p/name).read_bytes()).hexdigest()
    assert digest in out
    print(name,digest)
for nm in ('warm','cold'):
    data=gzip.decompress((p/f'{nm}.jsonl.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest() in out
    rows=[json.loads(v) for v in data.decode().splitlines()]; assert len(rows)==1024
    assert all(seed==181115001+i and text.startswith('~') and len(text)==81 and '＊' not in text for i,(seed,text) in enumerate(rows))
    print(nm,len(rows),'pairs indexed and hashes checked')
assert json.dumps((p/'poem.txt').read_text().removesuffix('\n'),ensure_ascii=False) in out
assert len((p/'index_line.txt').read_text().splitlines())==1
s=(p/'brief.md').read_text(); assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D181')
assert re.findall(r'^## (.+)$',s,re.M)==['Verified','What it means','Open questions']
f=json.loads((p/'followups.json').read_text()); assert len(f)<=2 and all(set(x)=={'title','goal'} for x in f)
for name in ['brief.md','index_line.txt','followups.json']:
    text=(p/name).read_text()
    nums=re.findall(r'[+-]?[0-9]+(?:\.[0-9]+)?(?:e[-+]?\d+)?',text)
    missing={n for n in nums if not re.search(r'(?<![\d.])'+re.escape(n)+r'(?!\d|\.\d)',out)}
    print(name,'numeric mentions',len(nums),'distinct',len(set(nums)),'no exact occurrence:',sorted(missing))
    assert not missing
print('Deliverable structure and numeric lookup PASS')
