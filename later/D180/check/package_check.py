"""Verify replacement receipts and include the checked, unmodified companion artifacts."""
import sys
sys.dont_write_bytecode=True
import hashlib,re,json,collections
from pathlib import Path
here=Path.cwd();assert here.name=='20261227-burn-D180-v'
source=here.parent/'20261227-burn-D180'
output=Path('output.txt');verified=output.read_text().split('\nD180-v FILING CHECK')[0]
assert verified.rstrip().endswith('D180-v NUMERICAL AUDIT PASS')
lines=['D180-v FILING CHECK']
def log(*args):
    text=' '.join(map(str,args));print(text);lines.append(text)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert all('original '+f.name+' sha256 '+sha(f) in verified for f in source.iterdir())
orig=(source/'output.txt').read_text(); assert 'PASS D180 PARTIALLY SUPPORTED 2/4' in orig
assert re.findall('^## .+$',Path('brief.md').read_text(),re.M)==['## Verified','## What it means','## Open questions','## Verification']
assert len(Path('corrected_index_line.txt').read_text().splitlines())==1
for f in ('brief.md','corrected_index_line.txt'):
    txt=Path(f).read_text();nums=re.findall(r'D\d+|(?<![a-zA-Z])[+-]?\d+(?:\.\d+)?(?:/\d+)?',txt)
    missing=[s for s in nums if s not in orig or s not in verified]; assert not missing,missing
    cis=re.findall(r'[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]',txt);assert all(i in orig and i in verified for i in cis)
    log(f,'numeric mentions excluding metadata tag',len(nums),'intervals',len(cis),'found in both outputs; sha256',sha(Path(f)))
prev=(source/'brief.md').read_text();now=Path('brief.md').read_text();tokens=r'[+-]?\d+\.\d{4}'
current=collections.Counter(re.findall(tokens,now));before=collections.Counter(re.findall(tokens,prev));assert not before-current
assert current-before==collections.Counter(['+4.9299','+6.5661','12.3989','9.5497'])
for tag,num in [('prefix-split W0 t=0.50 scD h0 total','+4.9299'),('prefix-split W0 t=0.50 scD h1 total','+6.5661'),('cell W0 t=0.50 Q0 CD','12.3989'),('cell W0 t=0.85 Q0 CD','9.5497')]:
    assert tag+' '+num in orig and tag+' '+num in verified
    log('additional receipt',tag,num)
for name in ('pages.jsonl.gz','seeds.tsv.gz','poem.txt','followups.json'):
    f=source/name;dest=here/name
    if not dest.exists():
        with dest.open('xb') as fp:fp.write(f.read_bytes())
    assert sha(dest)==sha(f) and sha(f) in verified
    log('unchanged verified companion',name,sha(f))
assert all('original '+f.name+' sha256 '+sha(f) in verified for f in source.iterdir())
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert 'weights '+sha(weights) in verified
log('weights sha256',sha(weights),'original files unchanged')
log('D180-v filing verdict FIX: wording only; PARTIALLY SUPPORTED 2/4. FILING CHECK PASS')
output.write_text(verified+'\n'+'\n'.join(lines)+'\n')
