"""Check the corrected filing against audit evidence. Preserve the unchanged, validated artifacts and retire the temporary derived arrays."""
from pathlib import Path
import json, re, hashlib, sys, shutil
here=Path.cwd();assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D154-v'
src=here.with_name('20261227-burn-D154')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
text=(here/'output.txt').read_text()
assert 'D154-v all numerical assertions passed' in text
assert 'registered pattern 2000/2000 exact first row including rank 13 1996/2000' in text
assert 'changes to ranks of all donors, not just 疼: 47/282' in text
receipts=[]
for name in ['brief.md','corrected_index_line.txt','followups.json','VERDICT.json']:
    if name=='VERDICT.json' and not (here/name).exists() and '--finish' not in sys.argv:continue
    content=(here/name).read_text()
    numbers=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?(?:e-\d+)?%?',content)
    assert all(x in text for x in numbers), (name,[x for x in numbers if x not in text])
    if name=='brief.md':
        assert content.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D154')
        assert re.findall(r'^## (.+)$',content,re.M)==['Verified','What it means','Open questions','Verification']
    if name=='corrected_index_line.txt':assert len(content.splitlines())==1
    if name=='followups.json':
        q=json.loads(content);assert len(q)==1 and set(q[0])=={'title','goal'}
    if name=='VERDICT.json':
        v=json.loads(content);assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and v['notes']
    receipts.append(f'{name}: format OK, numeric tokens {len(numbers)} missing 0')
for name in ['anchor-prefixes.jsonl','fresh-prefixes.jsonl','poem.txt','cross.tsv','content.tsv','sensitivity.tsv','paired-effects.tsv']:
    p=src/name; dest=here/name
    assert (name+' '+sha(p)) in text
    if not dest.exists():shutil.copyfile(p,dest)
    assert sha(p)==sha(dest)
    receipts.append('unchanged verified artifact '+name+' '+sha(dest))
for p in src.iterdir():
    assert p.is_file() and p.name+' '+sha(p) in text, p
print('\n'.join(receipts))
if sys.argv[1:]==['--finish']:
    for file in ['tmp-anchor.pt','tmp-fresh.pt']:
        p=here/file
        assert not p.is_symlink()
        p.unlink(missing_ok=True)
    with open('output.txt','a',encoding='utf8') as f:print('\n'.join(receipts),file=f)
    print('Packaging complete; source hashes rechecked; temporary derived arrays removed.')
