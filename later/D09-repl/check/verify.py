"""Filing validation only. Does not modify analysis or the subject run."""
import re,json,hashlib
from pathlib import Path

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

receipt=Path('output.txt').read_text()
report=Path('brief.md').read_text()
idx=Path('corrected_index_line.txt').read_text()
v=json.loads(Path('VERDICT.json').read_text())
assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and v['notes']
assert report.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D09-repl')
assert re.findall('^## (.+)$',report,re.M)==['Verified','What it means','Open questions','Verification']
assert len(idx.splitlines())==1
assert all(all(tag in r for tag in ['REPLICATED','PARTIALLY SUPPORTED','0.80258','0.79910','0.80608','0.09591','0.89716','0.19475','0.17390','0.74050']) for r in [idx,report])
checks=[]
for label,text in [('VERDICT.json notes',v['notes']),('brief.md',report),('corrected_index_line.txt',idx)]:
    nums=re.findall(r'\d+(?:\.\d+)?',text)
    missing={n for n in nums if not re.search(r'(?<!\d)'+re.escape(n)+r'(?!\d)',receipt)}
    assert not missing,(label,missing)
    checks.append(f'{label} numeric token check: {len(nums)} occurrences, {len(set(nums))} unique, all present in output.txt')
assert all(s in receipt for s in ['Independent anchor 18/18','Token-by-token stock draws match: 163840 across 2048 seeds','Fresh gates 7/7 positive lower bound True verdict REPLICATED','D09 offset rule PARTIALLY SUPPORTED','feasible 934 impossible 1114 feasible missed 20 registered 914 excluded 1134', '914 selected prefixes × 4 alternatives = 3656 final queries', '1709257241 [44, 52, 53, 54, 67] [53, 54, 67, 44, 52] [53, 67, 44] [44, 52, 54, 67]'])
other=Path('../20261225-burn-D09-repl')
for f in [Path('PREREG.md'),Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'),*[other/n for n in ['analyze.py','brief.md','output.txt','PREREG.md','index_line.txt','poem-sums.tsv','cue-trials.tsv','replay.tsv','poem.txt']]]:
    assert f'{f} sha256 {digest(f)}' in receipt
    checks.append(f'unchanged digest {f}')
checks.append('PASS: filing schema, sections, index, numeric coverage and evidence; editorial verdict FIX')
print('\n'.join(checks))
Path('verify.txt').write_text('\n'.join(checks)+'\n')
