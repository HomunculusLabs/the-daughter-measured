"""Local receipt and format check, not independent review. dpy check_receipts.py"""
import json, re, hashlib, csv, math
from pathlib import Path
required='brief.md PREREG.md analyze.py index_line.txt output.txt poem.txt followups.json'.split()
assert all(Path(f).is_file() and Path(f).stat().st_size>0 for f in required)
raw=Path('output.txt').read_text();log=raw.splitlines();assert 'VERDICT D148 PARTIALLY SUPPORTED 2/3: case=PASS panel=MISS interaction=PASS' in log
assert 'BLOCKED' not in raw and not any(' FAIL' in l for l in log if l.startswith('GATE '))
for p in ['PREREG.md','analyze.py','sensitivity.py','presentation.py','selection.tsv','fresh.txt','blocks.tsv','edges.tsv','SENSITIVITY.md']:
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() in raw,p
assert repr(Path('poem.txt').read_text().rstrip('\n')) in raw
brief=Path('brief.md').read_text();assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n')
assert re.findall('^## (.+)$',brief,flags=re.M)==['Verified','What it means','Open questions']
assert len(Path('index_line.txt').read_text().splitlines())==1
follow=json.loads(Path('followups.json').read_text());assert len(follow)<=2 and all(set(f)=={'title','goal'} for f in follow)
with open('selection.tsv') as fp:sel=list(csv.DictReader(fp,delimiter='\t'))
w=[int(r['count']) for r in sel if r['kind']=='word']; c=[int(r['count']) for r in sel if r['kind']=='syntax'];assert len(w)==len(c)
print('maximum exact count factor',max(max(x/y,y/x) for x,y in zip(w,c)))
assert (len(w),math.ceil(len(w)/3))==(34,12)
missing=[]
for p in ['brief.md','index_line.txt','followups.json']:
    text=Path(p).read_text();numbers=re.findall(r'[+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|[+]?\d+(?:\.\d+)?(?:/\d+)?%?',text)
    absent=[v for v in numbers if v not in raw];missing+=absent
    print(p,'numeric tokens',len(numbers),'not literal',absent)
    for v in set(numbers):
        if v.rstrip('%') in raw:continue
        print('Check:',v)
print('artifacts, schema, hashes, gates and verdict line present');assert not missing
