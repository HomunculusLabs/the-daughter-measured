"""Supplementary provenance check, NOT the independent analysis in analyze.py.
Byte-for-byte replay of the inspected source in an isolated subdirectory, to
check the printed numerical-error maxima, transcripts and raw artifact hashes.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, runpy, hashlib, shutil
D=Path(__file__).resolve().parent
assert Path.cwd()==D and D.name=='20261227-burn-D106-v'
S=D.with_name('20261227-burn-D106')
R=D/'replay'
R.mkdir(exist_ok=True)
assert R.resolve().parent==D and not R.is_symlink()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for name,pin in [('analyze.py','8eb95d95e35da81307f726aa54137ac37673cae61e5305ca5b82e37156db3daf'),('PREREG.md','0763ec39d81ba18b2de24f60a3fa5c3c9f0c79638633fd74366e3b6c4a1b548a')]:
    assert not (R/name).is_symlink()
    shutil.copyfile(S/name,R/name)
    assert pin==sha(S/name)==sha(R/name)
sys.path.insert(0,str(D.parents[1]))
os.chdir(R)
runpy.run_path(str(R/'analyze.py'),run_name='__main__')
os.chdir(D)
for name in ('output.txt','leads.jsonl','poem.txt'):
    print('source replay',name,sha(R/name),'matches',sha(R/name)==sha(S/name))
    assert (R/name).read_bytes()==(S/name).read_bytes()
