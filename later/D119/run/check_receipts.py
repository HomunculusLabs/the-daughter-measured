"""Mechanical receipt and run-contract checks, not an independent review."""
from pathlib import Path
import hashlib,json,re
p=Path.cwd()
log=(p/'output.txt').read_text(encoding='utf8')
assert 'D72 ANCHOR PASS' in log and 'PASS gates, weights and preregistration unchanged; DONE' in log
assert 'D119 EXPLORATORY PASS gates, hashes unchanged; DONE' in log
section=log.split('\nmain-only log sha256 ')[0]
assert hashlib.sha256(section.encode()).hexdigest()==log.split('main-only log sha256 ')[1].split()[0]
for f in ['PREREG.md','SUPPLEMENT.md','analyze.py','relay.py']:
    digest=hashlib.sha256((p/f).read_bytes()).hexdigest()
    assert log.count(digest)>=2, f
for f in ['brief.md','index_line.txt','followups.json']:
    text=(p/f).read_text(encoding='utf8')
    if f=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D119')
        assert re.findall('^## (.*)$',text,re.M)==['Verified','What it means','Open questions']
    if f=='index_line.txt':assert len(text.splitlines())==1 and 'PARTIALLY SUPPORTED 2/4' in text
    if f=='followups.json':assert 0<len(json.loads(text))<=2 and all(set(x)=={'title','goal'} for x in json.loads(text))
    tokens=re.findall(r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e-?\d+)?',text)
    missing=[x for x in tokens if x not in log]
    print(f,'numeric / ID tokens',len(tokens),'missing literals',missing)
    assert not missing
assert repr((p/'poem.txt').read_text(encoding='utf8').rstrip('\n')) in log
print('Receipts found. Pre/post code+protocol digests match. Main-only output digest matches. Poem matches. No judgment of interpretation.')
