"""Local greppability check only; file name must not shadow a stdlib module."""
import re,hashlib
from pathlib import Path
s=Path('output.txt').read_text()
index=Path('index_line.txt').read_text()
assert len(index.splitlines())==1 and index.strip()
brief=Path('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
for title in ['## Verified','## What it means','## Open questions']:
    assert brief.count(title)==1
for name,body in [('brief.md',brief),('index_line.txt',index)]:
    nums=re.findall(r'(?<![.\d])[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?',body)
    missing=sorted(set(n for n in nums if n not in s))
    print(name,len(nums),'numeric items; missing verbatim:',missing)
    assert not missing
    assert ('D27-repl verdict: '+next(v for v in ['REPLICATED','PARTIALLY','FAILED'] if v in body)) in s
for name in ['PREREG.md','SUPPLEMENT.md','output.txt','brief.md','index_line.txt','analyze.py','poem.txt']:
    data=Path(name).read_bytes()
    print(name,len(data),hashlib.sha256(data).hexdigest())
print('All local checks passed.')
