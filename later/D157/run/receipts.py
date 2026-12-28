"""Local mechanical receipt and formatting checks only; no model or statistical review."""
import hashlib, re
from pathlib import Path
src = Path('output.txt').read_text()
brief = Path('brief.md').read_text()
line = Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D157')
assert [s for s in brief.splitlines() if s.startswith('## ')] == ['## Verified','## What it means','## Open questions']
assert len(line.splitlines()) == 1 and line.startswith('D157')
assert src.splitlines()[-1].startswith('VERDICT: REPLICATED') and 'Traceback' not in src
for p in ('analyze.py','PREREG.md','groups.tsv.gz','blocks.tsv','poem.txt'):
    h=hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert h in src,p
for name, body in [('brief.md',brief),('index_line.txt',line)]:
    tokens=re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?',body)
    missing=[x for x in tokens if x not in src]
    print(name, 'numeric occurrences', len(tokens), 'not in output.txt:',missing)
    assert not missing
print('PASS literal and format checks, local artifact hashes, execution footer')
