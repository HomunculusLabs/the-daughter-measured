"""Mechanical delivery checks; not a verifier verdict."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,re,hashlib

def text(name): return Path(name).read_text(encoding='utf8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines=[]
def ok(msg): lines.append(msg)
log=text('output.txt')
brief=text('brief.md')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D110')
assert [k for k in brief.splitlines() if k.startswith('## ')]==['## Verified','## What it means','## Open questions']
assert len(text('index_line.txt').splitlines())==1
assert 0<len(json.loads(text('followups.json')))<=2
ok('frontmatter / headings / index / optional followup: OK')
for name in ['brief.md','index_line.txt','followups.json']:
    refs=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?',text(name))
    missing=[r for r in refs if r not in log]
    print(name,'missing',missing)
    assert not missing
    ok(f'{name}: all {len(refs)} numeric occurrences found verbatim in output.txt')
assert 'registered verdict for native routing: PARTIALLY SUPPORTED' in log
assert 'ALL NUMERICAL GATES PASS' in log
assert 'END ARITHMETIC' in log
reg=log.partition('\n===== POST HOC')[0]
assert hashlib.sha256(reg.encode()).hexdigest() in log[len(reg):]
for p in ['PREREG.md','analyze.py','POSTHOC.md','poem.txt']:
    assert sha(p) in log
w=sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert log.count(w)==2 and w=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
ok('primary output, code, preregistration, addendum plan, ritual poem and both weight hashes match; model file still pinned')
for p in ['brief.md','index_line.txt','output.txt','PREREG.md','analyze.py','contrasts.py','POSTHOC.md','matched-cells.tsv','strict-cells.tsv','poem.txt','followups.json']:
    ok(sha(p)+'  '+p)
print('\n'.join(lines))
Path('verify.txt').write_text('\n'.join(lines)+'\n')
