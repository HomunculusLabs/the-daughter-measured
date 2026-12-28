"""dpy verify.py. Check all numeric tokens against output, file structure and integrity seals."""
import sys
sys.dont_write_bytecode=True
import re,hashlib,json
from pathlib import Path

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
log=[]
def ok(*msg): log.append(' '.join(map(str,msg)))
required=['PREREG.md','brief.md','analyze.py','generate.py','deck.py','output.txt','index_line.txt','poem.txt','crosscheck.py','readings.tsv','key.json','structural.tsv']
assert all(Path(f).is_file() and Path(f).stat().st_size for f in required)
out=Path('output.txt').read_text(); brief=Path('brief.md').read_text(); index=Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D114')
assert [x for x in brief.splitlines() if x.startswith('## ')]==['## Verified','## What it means','## Open questions']
assert len(index.strip().splitlines())==1
assert 'Point match PASS' in out and 'End integrity PASS' in out and 'generation PASS' in out
assert sha('PREREG.md')=='524ac0235c4aab0ae1ceff6e164f2f5ad42e953555270f057c91929b68af5a09'
assert sha('deck.sha256')=='6c9c0a1665d2d88ffc19b1735dcdf7e17f8a0a7f0f51f3539f0cf47116427c1e'
for f in ['deck.sha256']+[f'sealed{i}.sha256' for i in range(1,9)]:
    for l in Path(f).read_text().splitlines():
        h,p=l.split('  '); assert sha(p)==h,p
    ok('lock verified',f)
for f in ['structural.tsv','readings.tsv','analyze.py','crosscheck.py','PREREG.md','poems.jsonl']:
    assert sha(f) in out,f
if Path('followups.json').exists():
    extra=json.loads(Path('followups.json').read_text()); assert 0<len(extra)<=2 and all(set(x)=={'title','goal'} for x in extra)
    ok('followups schema valid',len(extra))
for f in ['brief.md','index_line.txt']:
    txt=Path(f).read_text()
    tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?(?:e[+-]?\d+)?%?',txt)
    missing=[z for z in tokens if z not in out]
    ok(f,'numeric literal matches',len(tokens)-len(missing),'/',len(tokens),'missing',missing)
    print(log[-1]); assert not missing
weights=sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert weights=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and weights in out
ok('weights unchanged',weights)
for f in required: ok(sha(f),f)
ok('PASS'); Path('verify.txt').write_text('\n'.join(log)+'\n'); print('PASS',sha('verify.txt'))
