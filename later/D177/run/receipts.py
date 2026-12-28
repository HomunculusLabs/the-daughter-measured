"""Mechanical checks on the D177 artifacts; run via dpy receipts.py. No model loads."""
import re,hashlib,gzip,sys
from pathlib import Path
sys.dont_write_bytecode=True
out=Path('output.txt').read_text()
assert 'D177 END PASS' in out and 'Traceback' not in out
for p in ['PREREG.md','analyze.py','sample.py','stats.py','precision.py','PRECISION.md','generate.log','measure.log','fit.tsv.gz','test.tsv.gz','pairs.tsv.gz','prefixes.txt.gz','poem.txt']:
    digest=hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert digest in out,p
    print(p,digest,'in output')
for p in ('fit.tsv.gz','test.tsv.gz','pairs.tsv.gz'):
    with gzip.open(p,'rt') as f:
        header=next(f).rstrip().split('\t'); n=0
        for line in f:
            assert len(line.rstrip().split('\t'))==len(header)
            n+=1
    assert f'saved {p} sha256 ' in out and str(n) in out
    print('records',p,n,'columns',len(header))
for p in ['brief.md','index_line.txt','followups.json']:
    if p=='followups.json' and not Path(p).exists(): continue
    text=Path(p).read_text()
    if p=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert all(x in text for x in ('## Verified','## What it means','## Open questions'))
    if p=='index_line.txt': assert len(text.splitlines())==1
    if p=='followups.json':
        import json
        questions=json.loads(text); assert 1<=len(questions)<=2 and all(set(q)=={'title','goal'} for q in questions)
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?',text)
    absent=[n for n in nums if n not in out]
    print(p,'numeric occurrences',len(nums),'absent',absent)
    assert not absent
print('Mechanical checks PASS')
