"""Mechanical citation, ledger and local-file checks after drafting. Invoke with dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,re

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

out=Path('output.txt').read_text()
assert 'VERDICT:' in out and out.rstrip().endswith('ALL GATES PASS')
for p in ('analyze.py','PREREG.md','SUPPLEMENT.md','supplement.py','spans.tsv','RECHECK.md','recheck.py','candidate_contexts.tsv','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'):
    print('sha256',Path(p).name,sha(p));assert sha(p) in out
assert len(Path('index_line.txt').read_text().splitlines())==1
assert Path('poem.txt').read_text().removesuffix('\n').replace(' ','␣').replace('\n','⏎') in out
for fn in ('brief.md','index_line.txt'):
    s=Path(fn).read_text()
    if fn=='brief.md':
        for term in ('tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'):assert term in s
    vals=re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',s)
    missing=[v for v in vals if v not in out]
    print(fn,'numbers',len(vals),'missing literal',missing)
    missing_text=[w for w in re.findall(r'[\u3400-\u9fff。？！⏎␣，~]{2,}',s) if w not in out]
    print(fn,'missing Chinese strings',missing_text)
    assert not missing and not missing_text
print('Mechanical checks PASS')
