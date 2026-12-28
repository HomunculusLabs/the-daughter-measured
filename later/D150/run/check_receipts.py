"""Mechanical deliverable/number checks. No model calls or peer verdict."""
import csv
from pathlib import Path
import re,json,hashlib
from statistics import mean

def digest(data): return hashlib.sha256(data).hexdigest()
for name in ['PREREG.md','analyze.py','output.txt','brief.md','index_line.txt','poem.txt','paired_check.py','SUPPLEMENT.md','POSTHOC.md','scores.tsv','fluency.tsv','summary.tsv','blocks.tsv']:
    assert Path(name).is_file() and Path(name).stat().st_size
brief=Path('brief.md').read_text(); index=Path('index_line.txt').read_text(); receipt=Path('output.txt').read_text()
assert len(index.splitlines())==1 and index.startswith('D150')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D150')
assert re.findall(r'^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
followups=json.loads(Path('followups.json').read_text()); assert len(followups)<=2 and all(set(item)=={'title','goal'} for item in followups)
assert digest(receipt.split('=== ARITHMETIC REPLAY')[0].encode())=='a0aebad9f9556b6f80ad2c6d6c7669d403886cbf6429a717b0a4e97ad64485d0'
assert digest(Path('PREREG.md').read_text().split('\n## Implementation log')[0].encode())=='fc16907f642789ffdde2b57a0dd715ce9cf1726ee9ae861166c04fe84d6427e1'
for name,h in json.loads(Path('locked.json').read_text())['files'].items(): assert digest(Path(name).read_bytes())==h
for path in ['locked.json','analyze.py','paired_check.py','scores.tsv','blocks.tsv','summary.tsv','poem.txt','lexical.tsv','POSTHOC.md']:
    assert digest(Path(path).read_bytes()) in receipt
for name in ['brief.md','index_line.txt','followups.json']:
    tokens=re.findall(r'D\d+|\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',Path(name).read_text())
    missing=[t for t in tokens if re.search(r'(?<!\d)'+re.escape(t)+r'(?!\d)',receipt) is None]
    print(name,len(tokens),'numbers checked, missing:',missing)
    assert not missing
with open('blocks.tsv') as fp: blocks=[r for r in csv.DictReader(fp,delimiter='\t') if int(r['selected'])]
lines=[l for l in brief.splitlines() if l.startswith('| ') and 'Frame and set' not in l]
assert len(lines)==6
for line,(f,b) in zip(lines,[(f,b) for f in 'DFY' for b in 'AH']):
    group=[r for r in blocks if r['frame']==f and r['bank']==b]
    vals=[format(mean(float(r[k]) for r in group),'+.4f') for k in ('QU','QT','C','N','PB','PW','I')]
    assert vals==[s.strip() for s in line.split('|')[2:-1]]
    assert all(x in next(l for l in receipt.splitlines() if l.startswith(f'FRAME SUMMARY {b} {f} ')) for x in vals)
print('All table cells trace to the corresponding frame, bank and contrast. Required artifacts, structure and lock hashes PASS.')
print('output.txt',digest(receipt.encode()),'brief.md',digest(brief.encode()))
