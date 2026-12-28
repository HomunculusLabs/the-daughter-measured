"""Mechanical receipt check only. This is not the dispatcher's filing review."""
import re,json,hashlib
from pathlib import Path
text=Path('output.txt').read_text()
assert 'PASS gates on numerics and provenance' in text
for p in ['brief.md','index_line.txt']:
    s=Path(p).read_text(); tokens=re.findall(r'-?\d+(?:\.\d+)?%?',s)
    missing=sorted(set(tok for tok in tokens if tok not in text))
    print(p,'numeric tokens',len(tokens),'not in output',missing)
    assert not missing
    for section in (['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'] if p=='brief.md' else ['SUPPORTED']): assert section in s
assert len(Path('index_line.txt').read_text().splitlines())==1
leads=json.loads(Path('followups.json').read_text()); assert len(leads)<=2 and all(set(a)=={'goal','title'} for a in leads)
for p in ['PREREG.md','sample.py','analyze.py','summary.py','display.py','example.py','poem.txt','recipient.jsonl','A.jsonl','B.jsonl']:
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() in text,p
print('Checked frontmatter, sections, index line, followup schema and artifact digests OK.')
