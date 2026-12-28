"""Final filing checks, no inference, no writes."""
from pathlib import Path
import csv,hashlib,json,re
here=Path('.')
orig=Path('../20261227-burn-D113')
log=Path('output.txt').read_text()
assert log.endswith('D113-v numerical and artifact checks completed.\n')
def hashfile(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for f in orig.iterdir():
    if f.name!='check.py':assert hashfile(f) in log,f
assert hashfile(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')) in log
assert hashfile(Path('PREREG.md')) in log
print('Source receipt hashes and verifier PREREG intact')
for f in ['brief.md','corrected_index_line.txt','corrected_power.tsv','VERDICT.json']:
    path=Path(f)
    if f=='VERDICT.json' and not path.exists():continue
    text=path.read_text();tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+|%)?',text)
    missed=[v for v in tokens if v not in log];assert not missed,(f,missed)
    print(f,'all numeric occurrences in verifier output.txt',len(tokens))
    if f=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D113')
        assert re.findall('^## (.*)$',text,re.M)==['Verified','What it means','Open questions','Verification']
    if f=='corrected_index_line.txt':assert len(text.splitlines())==1
    if f=='VERDICT.json':
        v=json.loads(text);assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and isinstance(v['notes'],str)
old=(orig/'output.txt').read_text().splitlines();new=Path('corrected_output.txt').read_text().split('\n\n',1)[1].splitlines()
assert len(old)==len(new)
changes=[(i,a,b) for i,(a,b) in enumerate(zip(old,new),1) if a!=b]
assert [i for i,a,b in changes]==[348,349]
with open('corrected_power.tsv') as h:table=list(csv.DictReader(h,delimiter='\t'))
assert len(table)==6
for z in table:
    prefix=f"  SIMULATED {z['readout']} absolute excess {z['excess']} rejections "
    assert prefix+z['original_reject']+'/'+z['trials']+' '+z['original_rate'] in old
    assert prefix+z['inclusive_reject']+'/'+z['trials']+' '+z['inclusive_rate'] in new
    assert int(z['inclusive_reject'])-int(z['original_reject'])==int(z['changed'])
    assert z['zero_based_recovered_panels']==','.join(re.findall('Boundary '+z['readout']+' '+re.escape(z['excess'])+' zero-based panel (\\d+)',log))
print('Corrected view, original and exact tails, and disputed panel IDs agree. Only changed study lines:',*[i for i,a,b in changes])
