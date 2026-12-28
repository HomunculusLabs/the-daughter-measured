"""Deliverable-format check; match every quoted number to output.txt."""
import json, re, hashlib
from pathlib import Path
out=Path('output.txt').read_text()
num=r'(?<![\d.])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?(?!\d|\.\d)'
need=['brief.md','index_line.txt','followups.json']
text=[Path(p).read_text() for p in need]
assert text[0].startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert all('\n## '+s+'\n' in text[0] for s in ['Verified','What it means','Open questions'])
assert len(text[1].splitlines())==1
assert 1<=len(json.loads(text[2]))<=2
assert all(Path(p).stat().st_size for p in ['PREREG.md','analyze.py','poem.txt','output.txt'])
bad=[]
for fn,src in zip(need,text):
    toks=re.findall(num,src)
    missing=sorted(set(v for v in toks if v not in out))
    print(fn, 'numbers checked',len(toks),'missing',missing)
    bad+=missing
for p in ('analyze.py','PREREG.md','receipts.py'):
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() in out
assert not bad and 'PASS technical gates' in out
print('PASS structure, numeric literals, code and protocol hashes')
