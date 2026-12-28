"""Mechanical packaging check only. Not a scientific review or verifier verdict."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,hashlib,json

def sha(name):
    with open(name,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

out=Path('output.txt').read_text(encoding='utf8')
paths=['PREREG.md','brief.md','analyze.py','output.txt','index_line.txt','poem.txt','ADDENDUM.md','RUN.md','anchor.py','generate.py','lab.py','layout.py','draws.pt','per_seed.tsv','followups.json']
for path in paths:
    assert Path(path).stat().st_size>0
    if path.endswith(('.py','.pt','.tsv')) or path in ('poem.txt','PREREG.md','ADDENDUM.md'):
        assert sha(path) in out,path
assert all(stage+' COMPLETE' in out for stage in ('ANCHOR','GENERATION','ANALYSIS','LAYOUT'))
assert len(json.loads(Path('followups.json').read_text()))<=2
for path in ('brief.md','index_line.txt'):
    text=Path(path).read_text(encoding='utf8')
    if path=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert re.findall('^## (.*)$',text,re.M)==['Verified','What it means','Open questions']
    else: assert len(text.splitlines())==1
    nums=re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',text)
    missing=[num for num in nums if num not in out]
    print(path,'numeric tokens',len(nums),'unique',len(set(nums)),'not in output.txt',missing)
    assert not missing
    cis=re.findall(r'-?\d+\.\d+ \[-?\d+\.\d+, -?\d+\.\d+\]',text)
    assert all(u in out for u in cis)
    print('intact estimates with interval found:',len(cis))
print('All required files present; code, ledger, preregistration and poem digests found in output.txt.')
