"""D72 receipt and deliverable check. Run with dpy after analyze.py and crosscheck.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, hashlib, re, json
p=Path.cwd()
output=(p/'output.txt').read_text()
checks=[]
def require(key,test):
    assert test,key
    checks.append(key)
for filename in ['PREREG.md','analyze.py','atlas.tsv','anchor_pages.json','probe.py','POSTHOC.md']:
    require(filename+' recorded hash',hashlib.sha256((p/filename).read_bytes()).hexdigest() in output)
weights=hashlib.sha256(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors').read_bytes()).hexdigest()
require('stock hash',weights=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and output.count(weights)>=2)
require('completed and gated','ANCHORS PASS' in output and 'DONE' in output and 'D72 verdict' in output)
require('interventions checked','crosscheck PASS' in (p/'crosscheck.txt').read_text())
require('poem receipt',repr((p/'poem.txt').read_text()[:-1]) in output)
with (p/'atlas.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
require('atlas coverage',len(rows)==384 and len({r['char'] for r in rows})==384 and sum(int(r['n_A_t>0']) for r in rows)==2048*79)
require('mass bounds',all(0<=float(r['stock.self'])+float(r['stock.one'])<=1.000001 for r in rows if int(r['n_A_t>0'])))
require('zero-count handling',all(r['stock.self']=='NA' for r in rows if not int(r['n_A_t>0'])))
brief=(p/'brief.md').read_text();index=(p/'index_line.txt').read_text()
require('sections',brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all('\n## '+x+'\n' in brief for x in ['Verified','What it means','Open questions']))
require('single index line',len(index.splitlines())==1)
verdict=re.search(r'D72 verdict (.+?) H1,H2,H3,H4=',output)[1];require('same verdict',verdict in brief and verdict in index)
for key,text in [('brief',brief),('index',index)]:
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    missing=[v for v in nums if v not in output]
    print(key,len(nums),'numeric tokens, missing:',missing)
    require(key+' tokens',not missing)
if (p/'followups.json').exists():
    todo=json.loads((p/'followups.json').read_text());require('followup format',len(todo)<=2 and all(set(x)=={'title','goal'} for x in todo))
print('weight sha256',weights)
print('PASS',len(checks),'checks:',', '.join(checks))
