"""Local deliverable checks, via campaign dpy after writing brief and index."""
from pathlib import Path
import json, re, hashlib
root=Path.cwd()
read=lambda f: (root/f).read_text(encoding='utf8')
log=read('output.txt')
required=['PREREG.md','analyze.py','report.py','output.txt','brief.md','index_line.txt','poem.txt','panel.pt']
assert all((root/k).stat().st_size for k in required)
assert len(read('index_line.txt').splitlines())==1
brief=read('brief.md')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D115')
assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert 'VERDICT D115 PARTIALLY SUPPORTED 3/4' in log
assert 'PARTIALLY SUPPORTED 3/4' in read('index_line.txt')
fs=json.loads(read('followups.json')); assert len(fs)<=2 and all(set(k)=={'title','goal'} for k in fs)
assert 'COMPUTE PASS' in log and 'ACCOUNTING PASS' in log
for name in ('PREREG.md','analyze.py','report.py','panel.pt'):
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() in log
for name in ('brief.md','index_line.txt','followups.json'):
    text=read(name)
    mentions=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',text)
    missing=[t for t in mentions if t not in log]
    print(name,'numeric mentions',len(mentions),'not greppable',missing)
    assert not missing
    for t in set(mentions):
        if '.' in t:
            assert re.search(r'(?<![\d.])'+re.escape(t)+r'(?![\d.])',log),t
print('receipt and structure checks PASS',root)
