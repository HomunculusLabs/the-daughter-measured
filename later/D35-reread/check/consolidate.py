"""D35 reread verification: retain prior evidence, crosscheck prior path in memory, add fresh evidence. Run via dpy after upstream.py and fresh_audit.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from contextlib import redirect_stdout
import hashlib,io,json,re
import analyze as prior

def digest(v): return hashlib.sha256(v).hexdigest()
def sha(f): return digest(Path(f).read_bytes())
oldhash='341a55a902079c48752db7b47d1553d0cb2155ace3373222c99bab96a7e7b3ce'
reg0='98902b1747d9bef76e468f9f55b1a5a36d7272ba676572b70e76022aafc87163'
reg=sha('PREREG.md'); first=Path('PREREG.md').read_bytes().split(b'### 2026-12-25 22:00 EST')[0].rstrip(b'\n')
assert reg0 in [digest(first+b'\n'*i) for i in range(3)]
original='cfc569808857d5d0909a3e920abf60cf5019037ca8d9b520aa0bec4dfeade38d'
prior_file=Path('prior-verdict.txt')
if not prior_file.exists():
    assert sha('VERDICT.json')==original
    prior_file.write_bytes(Path('VERDICT.json').read_bytes())
assert sha(prior_file)==original
assert sha('upstream.txt')=='29913430713dcf5855c217607f1edbe2b66b47dff1755cd4374b7b6303d8b5cc'
# Replay the earlier verifier as a cross-check, without letting it truncate output.txt.
prior.key_weight=sha(prior.F);prior.original=sha(prior.V/'output.txt')
log=io.StringIO()
with redirect_stdout(log):prior.main()
legacy=log.getvalue().replace(reg,reg0,1);assert digest(legacy.encode())==oldhash
stamp='\n=== FRESH VERIFICATION (same target; no rerating) ===\n'
p=Path('output.txt');base=p.read_text().split(stamp)[0]
assert base==legacy or base==log.getvalue(), 'refusing to overwrite unrecognized results'
assert Path('upstream.txt').read_text() in legacy
fresh=Path('fresh.txt').read_text(); assert reg in fresh and sha('fresh_audit.py') in fresh
for path in ['brief.md','output.txt','PREREG.md','index_line.txt','commit.json','all.lock','key.json','delivery.tsv','consensus-scrolls.txt']:
    assert sha(prior.V/path) in fresh and sha(prior.V/path) in legacy
assert 'end of fresh verification' in fresh
confirmed=['PARTIAL 2/3 [True, True, False]','906/1107','0.6390','191/273','+0.082 [-0.009, +0.168]','+0.082 [+0.005, +0.159]','97/97','11/11','51/100','60/60','0.46210','5.34187e-118']
for s in confirmed:assert s in legacy and s in fresh,s
extra=[f'Original verifier output SHA256 {oldhash}, original protocol prefix {reg0}',f'Prior verdict archived as prior-verdict.txt SHA256 {original}',f'Upstream verification replay exact {sha("upstream.txt")} (verifier upstream.py {sha("upstream.py")})','Earlier verifier numerical replay exact after restoring prior protocol hash in log only.',f'Independent raw-join execution fresh.txt {sha("fresh.txt")} (current protocol includes dated note).',fresh.rstrip(),
       'Power and interpretation: the six-theme margin tests relative rates only. Even a constant rejector gives OFF6 and ON6 good = 0 and difference 0, above -0.15; it would fail agreement and both superiority contrasts. Not evidence by itself for absolute quality or agreement.',
       'The conditional intervals are not population intervals. Matching on 42 shared theme/text choices changes the lower endpoint, not the registered rule. A different generation batch or a human panel remains untested.',
       'Verdict of this verification: PASS; file original unchanged. The registered result in the study itself is PARTIAL 2/3.']
p.write_text(legacy+stamp+'\n'.join(extra)+'\n')
print('Prior provenance and raw data crosscheck PASS. Preserved prefix bytes',len(legacy.encode()),'added fresh audit bytes',len(p.read_bytes())-len(legacy.encode()),'combined SHA256',sha(p))
print('PASS. Weights unchanged:',sha(prior.F))
