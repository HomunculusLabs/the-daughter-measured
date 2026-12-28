"""Local delivery guard. Not a separate scientific verification."""
from pathlib import Path
import re, hashlib, json
p=Path('output.txt').read_text()
assert 'GATES PASS | D128' in p
assert len(Path('index_line.txt').read_text().strip().splitlines())==1
assert Path('brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D128')
assert all(s in Path('brief.md').read_text() for s in ('## Verified', '## What it means','## Open questions'))
for fn in ['brief.md','index_line.txt','followups.json']:
    text=Path(fn).read_text()
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    missing=sorted(set(x for x in nums if x not in p))
    print(fn, 'numeric occurrences',len(nums),'not greppable',missing)
    assert not missing
for fn in ['analyze.py','PREREG.md','sites.npz','poem.txt','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
    digest=hashlib.sha256(Path(fn).read_bytes()).hexdigest()
    assert digest in p
    print('logged hash OK',Path(fn).name,digest)
follow=json.loads(Path('followups.json').read_text())
assert len(follow)<=2 and all(set(x)=={'title','goal'} for x in follow)
print('Delivery guard PASS')
