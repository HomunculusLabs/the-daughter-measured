"""Local deliverable checks; does not change results. Run with dpy receipts.py."""
from pathlib import Path
import json, re, hashlib

def read(name): return Path(name).read_text(encoding='utf8')
log=read('output.txt')
for f in ['PREREG.md','analyze.py','directions.tsv','sites.tsv.gz','pages.txt','poem.txt']:
    d=hashlib.sha256(Path(f).read_bytes()).hexdigest(); assert d in log,(f,d)
for f in ['brief.md','index_line.txt','followups.json']:
    terms=set(re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',read(f)))
    missing=sorted(x for x in terms if x not in log)
    print(f,'distinct numeric strings',len(terms),'missing',missing)
    assert not missing
b=read('brief.md'); assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D130')
assert re.findall(r'^## (.+)$',b,re.M)==['Verified','What it means','Open questions']
assert len(read('index_line.txt').splitlines())==1
q=json.loads(read('followups.json')); assert 0<len(q)<=2 and all(set(i)=={'title','goal'} for i in q)
assert 'D130 registered verdict PARTIALLY SUPPORTED 2/4' in log and 'PARTIALLY SUPPORTED 2/4' in read('index_line.txt')
assert 'DONE: checks PASS' in log and 'Formatting PASS' in log
assert read('PREREG.md').startswith(read('initial/PREREG.md'))
assert read('initial/PREREG.md') and hashlib.sha256(Path('initial/PREREG.md').read_bytes()).hexdigest() in read('initial/output.txt')
assert re.search('pages.txt sha256 (.*)',read('initial/output.txt')).group(1) in log
print('PASS: artifact hashes, numeric receipts, frontmatter, required sections, one-line index, follow-up schema, registration prefix and identical page digest.')
