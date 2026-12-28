"""Run with campaign dpy after writing brief/index. Mechanical receipt and file checks only."""
import sys
sys.dont_write_bytecode=True
import hashlib,json,re
from pathlib import Path
s=Path('output.txt').read_text()
assert 'GATES PASS hashes unchanged | D191 SUPPORTED 3/3' in s and 'DIAGNOSTICS complete' in s
assert s.count('7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90')==2
for name in ['analyze.py','PREREG.md','short.tsv','long.tsv','matched.tsv','poem.txt','diagnostics.py']:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() in s, name
miss=[]
for n in ['brief.md','index_line.txt','followups.json']:
    txt=Path(n).read_text(); fields=re.findall(r'(?:D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?)',txt)
    bad=[a for a in fields if a not in s]; print(n,'numeric tokens',len(fields),'missing',bad); miss+=bad
assert not miss
b=Path('brief.md').read_text(); ix=Path('index_line.txt').read_text()
assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D191') and re.findall(r'^## (.*)$',b,re.M)==['Verified','What it means','Open questions']
assert len(ix.strip().splitlines())==1 and len(json.loads(Path('followups.json').read_text()))<=2
assert '~我亦歌。⏎心夢。⏎名未記得。' in s and '~我亦歌。⏎心夢。⏎名未記得。' in b
print('PASS receipts, recorded digests, illustration and format')
