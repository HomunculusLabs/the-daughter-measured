"""Check deliverable schema, evidence references and numeric coverage. Optional local cache cleanup."""
from pathlib import Path
import sys,json,hashlib,re
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261225-burn-D27-repl-v'
source=here.parent/'20261225-burn-D27-repl'
record=(here/'output.txt').read_text(); original=(source/'output.txt').read_text()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
log=[]
def report(*a): log.append(' '.join(map(str,a)))
v=json.loads(Path('VERDICT.json').read_text())
assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and v['notes']
report('VERDICT.json schema OK')
assert len(Path('corrected_index_line.txt').read_text().splitlines())==1
brief=Path('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D27-repl')
assert all(brief.count('## '+heading+'\n')==1 for heading in ('Verified','What it means','Open questions','Verification'))
assert 'REPLICATED' in brief and 'REPLICATED' in Path('corrected_index_line.txt').read_text()
for name in ['PREREG.md','stock.py','analyze.py','audit.py']:
    assert digest(here/name) in record
for q in ['PREREG.md','SUPPLEMENT.md','brief.md','output.txt','index_line.txt']:
    assert digest(source/q) in record
for name in ['brief.md','corrected_index_line.txt','VERDICT.json']:
    text=(here/name).read_text()
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    missing=[v for v in nums if v not in record]
    report(name,len(nums),'numeric items missing in output.txt:',missing,'sha256',digest(here/name))
    assert not missing
    if name!='VERDICT.json': assert all(v in original for v in nums)
for line in ['0.6777 [0.6602, 0.6962]','0.7502 [0.7169, 0.7866]','0.6165 [0.5945, 0.6370]','-0.0692 [-0.1265, -0.0250]','0.8506 [0.8044, 0.9021]']:
    assert line in original and line in brief and line in record
for arm,value in [('on','3.70'),('free','4.08'),('held','4.07'),('off','4.11')]:
    assert any('observed '+arm+' 愛你 per 1000' in l and 'new ~ per poem '+value+' ' in l for l in original.splitlines())
    assert any('愛你 '+arm+' per 1000' in l and 'new marks per poem '+value+' ' in l for l in record.splitlines())
    assert any(l.startswith('| '+arm.upper()+' |') and l.endswith('| '+value+' |') for l in brief.splitlines())
notes=[('D27 code: deletion vs heavy',source.parent/'20261224-wave4-D27'/'analyze.py','DEL = dele.v >= 0.5 and (dele - ctrl).above()'),('D27-repl code: deletion vs heavy',source/'analyze.py','delpass=restores[0][0]>=.5 and restores[0][0]>restores[1][0]'),('D27-repl edited prefix reader',source/'collect.py','raw=m.forward(batch,cache)'),('D27-repl hybrid normalization',source/'support.py','other / other.sum(-1,keepdim=True) * (1-boundary[...,:1])')]
for label,path,s in notes:
    i,l=next((i,l.strip()) for i,l in enumerate(path.read_text().splitlines(),1) if s in l)
    report(label,path.parent.name+'/'+path.name+':'+str(i),l)
weight=digest(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))
assert weight in original and weight in record
report('weights unchanged',weight)
report('output.txt sha256',digest(here/'output.txt'))
report('All checks passed. Numerical coverage and schema only, not a separate review of the correction.')
if sys.argv[1:]==['--clean-cache']:
    for pref in ('old','new'):
        for tail in ('paths.pt','on-stock.pt','off-stock.pt'):
            q=here/(pref+'-'+tail)
            if q.exists():
                assert not q.is_symlink() and q.parent==here
                q.unlink()
    report('Removed regenerable stock.py intermediates in the verifier directory only.')
Path('verify.txt').write_text('\n'.join(log)+'\n')
print('\n'.join(log))
