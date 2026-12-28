"""Mechanical receipt and artifact checks. No model calls."""
import re,json,hashlib
from pathlib import Path

def text(name): return Path(name).read_text(encoding='utf8')
log=text('output.txt'); lines=log.splitlines()
assert 'All integrity gates passed.' in lines[-3]
for name in ['PREREG.md','analyze.py','leads.jsonl','poem.txt']:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() in log
brief=text('brief.md')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D175')
assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(text('index_line.txt').splitlines())==1
follow=json.loads(text('followups.json'));assert len(follow)<=2 and all(set(q)=={'title','goal'} for q in follow)
for f in ['brief.md','index_line.txt','followups.json']:
    tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e-?\d+)?(?:/\d+)?%?',text(f))
    missing=[t for t in tokens if not any(t in l for l in lines)]
    print(f,'numeric tokens',len(tokens),'missing literal matches',missing)
    assert not missing
leads=[json.loads(s) for s in text('leads.jsonl').splitlines()]
assert len(leads)==len({r['lead'] for r in leads})==160
assert [r['seed'] for r in leads]==list(range(175270001,175270161))
assert all(len(r['lead'])==1+(8,12,16,20)[j%4] for j,r in enumerate(leads))
assert sum(not set(r['lead']).intersection('月輪人') for r in leads)==125
assert len(text('poem.txt'))==81
print('Artifact format, file pins, lead panel and literal number receipts OK')
