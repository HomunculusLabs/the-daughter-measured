"""Local artifact/number checks, not an external review."""
import sys
sys.dont_write_bytecode=True
import re, hashlib, json, gzip
from pathlib import Path

def digest(data):return hashlib.sha256(data).hexdigest()
def sha(p):return digest(Path(p).read_bytes())
log=Path('output.txt').read_text()
primary,extra=log.split('\n[EXPLORATORY APPENDIX]')
addon,post=log.split('\n[RESIDUAL]')
assert digest(primary.encode()) in extra and digest(addon.encode()) in post
for file in ('PREREG.md','analyze.py','writer.py','SUPPLEMENT.md','explore.py','residual.py','pages.jsonl.gz','by_seed.tsv.gz'):
    assert sha(file) in log,file
assert sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors') in post
assert Path('generation.txt').read_text() in primary
assert json.dumps(Path('poem.txt').read_text()[:-1],ensure_ascii=False) in primary
assert 'D125 integrity gates PASS' in primary and 'D125 post hoc diagnostics complete.' in addon
print('Run files, run sections, weights, registered plan and generation checksums agree.')
brief=Path('brief.md').read_text();idx=Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D125')
assert re.findall(r'^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(idx.splitlines())==1
follow=json.loads(Path('followups.json').read_text());assert 0<len(follow)<=2 and all(set(d)=={'title','goal'} for d in follow)
for file in ['brief.md','index_line.txt','followups.json']:
    text=Path(file).read_text()
    nums=re.findall(r'[+-]?\d+\.\d+|\d+/\d+|\d+%|\d+',text)
    missing=[t for t in nums if t not in log]
    print(file,'numeric tokens',len(nums),'unique',len(set(nums)),'absent',missing)
    assert not missing
first=primary.split('arm total S E any starts length So qS Eo qE adj triple han\n')[1].splitlines()[:8]
free={row.split()[0]:row.split()[1:4] for row in first}
rows=[line for line in brief.splitlines() if line.startswith(('| Neither |','| L0H0 |','| L1H0 |','| Both |'))]
assert len(rows)==4
for line,h in zip(rows,('keep','L0','L1','both')):
    values=[a.strip() for a in line.split('|')[2:-1]]
    expected=[]
    for switch in ('on','off'):
        total,st,ex=free[h+'_'+switch];expected.extend([st,ex,total])
    assert values==expected
for label,kind in [('Start','S'),('Extend','E')]:
    line=next(line for line in brief.splitlines() if line.startswith('| '+label+' |'))
    data=primary.split('history=keep_on '+kind+' n=')[1].split('history=')[0]
    assert [a.strip() for a in line.split('|')[2:-1]]==[data.split()[0]]+[re.search('^'+f+' ([+-][0-9.]+) ',data,re.M).group(1) for f in ('V','C','on','off')]
for name in ('pages.jsonl.gz','by_seed.tsv.gz'):
    with gzip.open(name,'rt') as f:print(name,'lines',sum(1 for _ in f))
print('Format and tables match. Local receipt checks complete.')
