"""Mechanical artifact / grep checks, no model invocation."""
from pathlib import Path
import re, json, hashlib
R=Path(__file__).resolve().parent
assert R==Path.cwd()
for name in ('brief.md','PREREG.md','output.txt','index_line.txt','analyze.py','calibration.py','report.py','supplement.py','poem.txt','poems.jsonl','breaks.tsv.gz'):
    assert Path(name).stat().st_size>0
brief=Path('brief.md').read_text(); entry=Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D126')
assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(entry.splitlines())==1 and 'REFUTED' in entry
fu=json.loads(Path('followups.json').read_text()); assert len(fu)<=2 and all(set(e)=={'title','goal'} and all(e.values()) for e in fu)
output=Path('output.txt').read_text(); assert 'GATES PASS' in output and 'weights, design and code hashes unchanged PASS' in output
assert output.splitlines()[-1].startswith('D126 verdict: REFUTED')
for filename in ('brief.md','index_line.txt','followups.json'):
    text=Path(filename).read_text()
    tokens=re.findall(r'(?:D\d+(?:-v)?|n\d+|L\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?)',text)
    missed=sorted({s for s in tokens if s not in output})
    print(f'{filename}: {len(tokens)} numeric occurrences; missing from output.txt: {missed}')
    assert not missed
for f in ('PREREG.md','analyze.py','report.py','supplement.py','calibration.py','poems.jsonl'):
    digest=hashlib.sha256(Path(f).read_bytes()).hexdigest(); assert digest in output,f
print('PASS file set, headings, tags, single index line, followup schema, grep and local hashes')
