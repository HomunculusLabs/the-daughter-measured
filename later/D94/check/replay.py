"""Read-only source anchor for D94; monkeypatch only paths for current directory
and original-file hashes, no algorithmic changes. Uses inspected scripts with
pinned hashes. Writes only under D94-v. dpy replay.py.
"""
import sys, os, hashlib, re
from pathlib import Path
sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261225-burn-D94-v'
os.environ['TMPDIR']=str(here)
orig = here.with_name('20261225-burn-D94')
def h(b): return hashlib.sha256(b).hexdigest()
def original(name, expected):
    raw=(orig/name).read_bytes(); assert h(raw)==expected
    return raw.decode()
source=original('analyze.py','2da8ae1c9778c417517c3729d999c6bb1f6cae01e8d5d50205acbfd57c51a24a')
appendix=original('tails.py','158abcfa9e4b0a1688c66a9d74b53d4ef19c8fee15847787852007f8792e7f41')
raw=original('output.txt','cdc8cd9ecf956644cc5a583ca9dcd3dabf0f35daea0d3b7956643bbfcfa46a48')
primary,explore=raw.split('\nEXPLORATORY APPENDIX')
assert h(primary.encode())=='da10f9e08641eee4528750059755a5c81a64f319b53baecd15c27645832189fd'
assert h((orig/'PREREG.md').read_bytes()) in primary
assert h(Path('PREREG.md').read_bytes())=='66be66133d4a2d7dd694c13e28fcbbaf8ab642359cc9ee56504a5977a7563f2d'
assert not any(p.is_symlink() for p in here.iterdir())
with open('anchor.txt','w',buffering=1) as fout:
    def note(*x):
        print(*x,flush=True);print(*x,file=fout)
    note('D94-v',here.name,'protocol SHA256',h(Path('PREREG.md').read_bytes()))
    note('ORIGINAL FROZEN: output',h(raw.encode()),'primary',h(primary.encode()))
    note('Chaining inspected analysis and appendix in memory with diverted output and source hashes; original directory is read-only.')
    # __file__ resolves HERE and enforces the cwd guard; source hashes are for actual original files.
    rewritten=source.replace("open('output.txt'", "open('replay.txt'").replace("sha('PREREG.md')",f"sha({str(orig/'PREREG.md')!r})").replace("sha(__file__)",f"sha({str(orig/'analyze.py')!r})").replace("Path('PREREG.md').read_bytes()",f"Path({str(orig/'PREREG.md')!r}).read_bytes()")
    assert 'output.txt' not in rewritten
    exec(compile(rewritten,'<D94-analysis>','exec'),dict(__name__='__main__',__file__=__file__))
    ap=appendix.replace("Path('output.txt')", "Path('replay.txt')").replace("sha(Path(__file__).read_bytes())",f"sha(Path({str(orig/'tails.py')!r}).read_bytes())")
    assert 'output.txt' not in ap
    exec(compile(ap,'<D94-appendix>','exec'),dict(__name__='__main__',__file__=__file__))
    local=Path('replay.txt').read_text()
    def clean(lines):
        return re.sub('^primary output SHA256 [a-f0-9]+$', 'primary output SHA256 (time-dependent)',re.sub(r'^\[\d+\.\ds\] ','',lines,flags=re.M), flags=re.M)
    differences=[(i,a,b) for i,(a,b) in enumerate(zip(clean(local).splitlines(),clean(raw).splitlines()),1) if a!=b]
    note('replay local hash',h(local.encode()),'lines replay/original',len(local.splitlines()),len(raw.splitlines()),'differences ignoring wall times and related primary digest',len(differences))
    for x in differences[:15]: note('DIFF',*x)
    for name in ('features.tsv','tags.tsv','poem.txt'):
        b=Path(name).read_bytes(); note('equal bytes?',name,b==(orig/name).read_bytes(),h(b))
    assert h(local.split('\nEXPLORATORY APPENDIX')[0].encode()) in local
    assert clean(local)==clean(raw)
    assert all(Path(x).read_bytes()==(orig/x).read_bytes() for x in ('tags.tsv','features.tsv','poem.txt'))
    note('ANCHOR PASS: all non-time-dependent text and tables match exactly.')
