"""Collect only receipts produced by the fresh pass after saving the original verifier files unchanged."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
prior=Path('before_refresh')
prior.mkdir(exist_ok=True)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for name,pin in [('VERDICT.json','f7bb05bf0ec1a09f90caed4d4c7095389a0b8a47b64bbd251a3bc27608a2de9e'),('output.txt','f49743f1f77e6883973310aa6ca621f1ca165b5db5ae895990f62bd46b6449af'),('PREREG.md','fb6675381b0fd63dcc9f825a46caf375e35285adc5b15d472516bcddb51913ca')]:
    dst=prior/name
    if not dst.exists():
        b=Path(name).read_bytes()
        if name=='PREREG.md':b=b.split(b'\n## 2026-12-25 22:00 EST')[0]
        assert hashlib.sha256(b).hexdigest()==pin,(name,hashlib.sha256(b).hexdigest())
        with dst.open('xb') as out:out.write(b)
    assert digest(dst)==pin
# Preserve the original material in place at the top of output.txt as well.
sections=[(prior/'output.txt').read_text(),'--- Fresh independent verification 2026-12-25, registered 22:00 EST ---\n']
for part,check in [('data','all checks passed'),('statistics','all checks passed'),('citations','No reported numerical discrepancy.')]:
    src=Path(f'fresh_{part}.py');target=src.with_suffix('.txt');s=target.read_text();assert check in s
    sections.extend([f'{src} {digest(src)} -> {target} {digest(target)}\n',s])
for name in ['fresh_rows.json','PREREG.md']:
    sections.append(name+' '+digest(Path(name))+'\n')
src=Path('../20261225-burn-D38-reread'); weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
for f in [src/k for k in ['PREREG.md','marks-locked.sha256','key.json','analyze.py','output.txt','brief.md','index_line.txt']]+[weight]:
    sig=digest(f);assert sig in ''.join(sections[1:]),(f,sig);sections.append('rechecked '+str(f)+' '+sig+'\n')
sections.append('Fresh verification PASS: file the original brief and index unchanged.\n')
s='\n'.join(sections)
Path('output.txt').write_text(s)
assert Path('output.txt').read_text()==s
print('Preserved prior files. Current output.txt',digest(Path('output.txt')),'bytes',len(s.encode()))
