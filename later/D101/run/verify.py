"""Mechanical receipts check only. This is not the campaign's independent review."""
import hashlib
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


out = Path('output.txt').read_text(encoding='utf8')
lines = []
assert 'ALL INTEGRITY GATES PASS' in out and out.endswith('SUPPLEMENTARY INTEGRITY GATES PASS\n')
mark = '\n[Supplementary checks — exploratory; see AUDIT.md]'
block, extra = out.split(mark)
assert 'registered block sha256 '+hashlib.sha256(block.encode()).hexdigest() in extra
for key in ('analyze.py','PREREG.md','poem.txt','AUDIT.md','audit.py'):
    assert sha(key) in out
    lines.append(key+' sha256 matched in output.txt')
weight = sha(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert out.count(weight)==4 and weight=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
lines.append('live stock sha256 matches registered and supplemental before/after: '+weight)
assert 'D101 PARTIALLY SUPPORTED 2/5 B=FAIL C=FAIL D=PASS E=PASS F=FAIL' in block
assert 'QUARANTINE' not in block
brief = Path('brief.md').read_text(encoding='utf8')
idx = Path('index_line.txt').read_text(encoding='utf8')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D101')
assert all(brief.count('\n## '+s+'\n')==1 for s in ('Verified','What it means','Open questions'))
assert len(idx.splitlines())==1 and idx.startswith('D101')
assert len(Path('poem.txt').read_text(encoding='utf8'))==81
follow = json.loads(Path('followups.json').read_text(encoding='utf8'))
assert len(follow)<=2 and all(set(q)=={'title','goal'} for q in follow)
assert all(out.find(x)>=0 for x in re.findall('“([^”]+)”',brief))
for name, text in [('brief.md',brief),('index_line.txt',idx),('followups.json',' '.join(x['goal'] for x in follow))]:
    tokens = re.findall(r'[+−-]?\d+(?:\.\d+)?(?:e-\d+)?(?:/\d+)?%?',text)
    missing = set(k for k in tokens if k not in out)
    assert not missing, (name,missing)
    lines.append(f'{name}: all {len(tokens)} numeric strings greppable in output.txt: '+', '.join(tokens))
lines.append('PASS: files, hashes, numbers, quoted excerpts, structure and one-line index. No independent review implied.')
text = '\n'.join(lines)+'\n'
Path('verify.txt').write_text(text,encoding='utf8')
print(text)
