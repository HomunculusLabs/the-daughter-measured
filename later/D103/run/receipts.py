"""Mechanical artifact checks. Run locally with dpy receipts.py; does not load the model."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, re, json, hashlib

def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def text(f): return Path(f).read_text(encoding='utf8')

out = text('output.txt')
files = ('PREREG.md','analyze.py','sample.py','fresh.jsonl','poem.txt','blocks.tsv','tokens.tsv','explain.py','POSTHOC.md','patch_terms.tsv')
for item in files:
    assert Path(item).stat().st_size and digest(item) in out,item
print('matching input/output digests:',len(files))
original = out.split('\nEXPLORATORY EXTENSION')[0]
parent = hashlib.sha256(original.encode('utf8')).hexdigest()
assert parent in out
print('primary receipt digest:',parent)
for part in ('brief.md','index_line.txt','followups.json'):
    tokens = re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text(part))
    missing = [v for v in tokens if v not in out]
    print(part,'numeric strings',len(tokens),'not greppable:',missing)
    assert not missing
assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall('^## (.+)$',text('brief.md'),re.M)==['Verified','What it means','Open questions']
assert len(text('index_line.txt').splitlines())==1
assert len(json.loads(text('followups.json')))<=2
for f in ('blocks.tsv','patch_terms.tsv'):
    with open(f,encoding='utf8') as inp: rows=list(csv.DictReader(inp,delimiter='\t'))
    assert [int(r['first_seed']) for r in rows]==list(range(1032719001,1032719481,10))
    print(f,len(rows),'ordered blocks')
assert len(text('fresh.jsonl').splitlines())==480
assert 'all gates PASS' in out and 'EXPLORATORY check PASS' in out
print('artifact checks PASS')
