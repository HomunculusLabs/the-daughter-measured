"""Offline release checks; run after dpy audit.py | tee output.txt."""
from pathlib import Path
import re, json, hashlib
read=lambda p:Path(p).read_text()
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
peer=Path('../20261225-burn-D87')
proof=read('output.txt'); original=read(peer/'output.txt')
assert proof.splitlines()[-1].startswith('END PASS') and 'sibling unchanged True' in proof
assert 'printed peer summaries 45 fields checked 719 mismatches []' in proof
for p in ['audit.py','PREREG.md','poem.txt',peer/'output.txt',peer/'brief.md',peer/'index_line.txt',peer/'analyze.py']:
    assert digest(p) in proof,p
assert digest('poem.txt')==digest(peer/'poem.txt')
assert 'GATES START PASS' in original and 'GATES END PASS' in original
f=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert proof.count(digest(f))>=2 and original.count(digest(f))>=2
verdict=json.loads(read('VERDICT.json'));assert list(sorted(verdict))==['notes','verdict']
assert verdict['verdict']=='FIX' and isinstance(verdict['notes'],str) and len(verdict['notes'])>0
b=read('brief.md');assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D87')
assert re.findall(r'^## (.+)$',b,re.M)==['Verified','What it means','Open questions','Verification']
assert len(read('corrected_index_line.txt').splitlines())==1
for p in ('brief.md','corrected_index_line.txt','VERDICT.json'):
    nums=re.findall(r'\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?',read(p))
    missing=[x for x in nums if x not in proof]; assert not missing,(p,missing)
    if p!='VERDICT.json':
        missing=[x for x in nums if x not in original];assert not missing,(p,'peer',missing)
    print(p,'literal check',len(nums),'OK',digest(p))
for label,kind in [('Blind float32','A32'),('Reconciled float32','B32'),('Reconciled float64','B64')]:
    row=next(ln for ln in b.splitlines() if ln.startswith('| '+label+' |'))
    values=[x.strip() for x in row.split('|')[2:-1]]
    for out in [proof,original]:
        stats=next(ln for ln in out.splitlines() if ln.startswith(kind+'/ALL ') and ' cases=' in ln)
        d=dict(x.split('=',1) for x in stats.split()[2:]);assert values==[d[k] for k in ('meanTV','maxTV','maxPerr','flips')]
        assert d['rows']=='12120' and d['probs']=='4654080' and d['cases']=='548'
        assert d['clear']==('2630' if kind=='A32' else '0')
gaps=next(ln for ln in proof.splitlines() if ln.startswith('A32/ALL near tie flips'))
nums=re.findall(r'\d+\.\d+e-\d+',gaps);assert len(nums)==2 and 1e-5<float(nums[0])<2e-5 and float(nums[1])<1e-5
assert all(n in verdict['notes'] for n in nums)
print('PASS format, peer+verifier numeric coverage of both filing files, table, tie gaps, gates, hashes; filing decision',verdict['verdict'])
