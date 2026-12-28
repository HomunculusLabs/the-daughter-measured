"""D127 local file and numeric-receipt checks. Run via campaign dpy."""
from pathlib import Path
import hashlib
import json
import re

here=Path(__file__).resolve().parent
assert Path.cwd()==here
output=Path('output.txt').read_text()
assert 'GATES PASS | D127 COMPLETE' in output and 'Event table checks PASS' in output
assert 'BLOCKED' not in output
for artifact in ['PREREG.md','analyze.py','ADDENDUM.md','locality.py','events.tsv.gz','poem.txt']:
    digest=hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
    assert digest in output,artifact
    print(artifact,'hash receipt OK')
for file in ['brief.md','index_line.txt','followups.json']:
    s=Path(file).read_text()
    if file=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D127')
        assert re.findall('^## (.+)$',s,flags=re.M)==['Verified','What it means','Open questions']
    elif file=='index_line.txt':
        assert len(s.splitlines())==1
    else:
        f=json.loads(s)
        assert len(f)<=2 and all(set(j)=={'title','goal'} for j in f)
    keys=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',s)
    absent=[k for k in keys if not re.search(r'(?<![0-9.])'+re.escape(k)+r'(?![0-9]|\.\d)',output)]
    print(file, 'numeric tokens',len(keys),'missing',absent)
    assert not absent
print('Local receipt checks PASS')
