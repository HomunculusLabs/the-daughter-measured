"""Run with dpy verify.py in the D98 run folder after the report is written."""
import re, hashlib, sys
sys.dont_write_bytecode=True
from pathlib import Path
import builtins
record=Path('verify.txt').open('w',encoding='utf8')
def print(*args):
    builtins.print(*args)
    builtins.print(*args,file=record,flush=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
out=Path('output.txt').read_text()
assert 'GATES PASS.' in out and 'VERDICT' in out and 'Traceback' not in out
for src in ['PREREG.md','analyze.py','circuit.py','natural.py']:
    assert f'{src} sha256 {sha(src)}' in out,src
assert 'ALL CROSSCHECKS PASS' in Path('crosscheck.txt').read_text()
import json
ff=json.loads(Path('followups.json').read_text()); assert len(ff)<=2 and all(set(i)=={'title','goal'} for i in ff)
assert hashlib.sha256(out.split('\nD98 EXPLORATORY sign-slot experiment')[0].encode()).hexdigest() in Path('EXPLORATORY.md').read_text()
assert sha('extra.py') in out and sha('EXPLORATORY.md') in out
assert 'GATES PASS; main verdict unchanged.' in out
print('Hashes match analysis-time PREREG and source files. Main output unchanged under supplement. Crosschecks PASS.')
s=sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert 'weights sha256 START '+s in out and 'weights sha256 END '+s in out
print('Live weight hash matches both checks',s)
assert repr(Path('poem.txt').read_text()) in out
for k in ['brief.md','index_line.txt']:
    text=Path(k).read_text(); assert text.strip()
    if k=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D98')
        assert all(('\n## '+h+'\n') in text for h in ['Verified','What it means','Open questions'])
    else: assert len(text.splitlines())==1
    numbers=re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',text)
    absent=sorted({x for x in numbers if x not in out})
    print(k,'numeric strings',len(numbers),'missing',absent)
    print(' '.join(dict.fromkeys(numbers)))
    assert not absent
print('Output receipts and required format PASS')
