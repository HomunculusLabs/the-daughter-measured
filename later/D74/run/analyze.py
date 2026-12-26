"""D74. Run dispatcher/dpy analyze.py
from this directory. Writes output.txt. --start runs the staged H3-5 job; default
uses its file only if all corresponding scripts, prereg and data hashes match.
"""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from prepare import prepare
from paths import patching
from behavior import behavior
from est import *

PRE=['prepare.py','core.py','PREREG.md','stock.txt','cut.txt','calibration.txt']
FAST=PRE+['est.py','paths.py','behavior.py','preflight.txt']

def fits(files,note,end):
    if not Path(note).exists() or not all(Path(f).exists() for f in files): return False
    s=Path(note).read_text()
    return s.strip().endswith(end) and all(sha(f) in s for f in files)

def stage():
    if not fits(PRE,'preflight.txt','PREPARED'): prepare()
    assert fits(PRE,'preflight.txt','PREPARED')
    if '--start' in sys.argv or not fits(FAST,'stage.txt','STAGED') or not Path('endings.tsv').exists() or sha('endings.tsv') not in Path('stage.txt').read_text():
        with open('stage.txt','w',buffering=1) as out,redirect_stdout(out):
            print('H3–5 inputs',*(f+'='+sha(f) for f in FAST),sep='\n')
            print('bootstrap seed 74111, 2000 draws, paired by poem. 99% percentile intervals.')
            s,z,c=get('stock'),get('cut'),get('calibration')
            pass3,pass4=patching(s[:,:T],c[:,:T]); pass5=behavior(s,z)
            print('endings.tsv',sha('endings.tsv'))
            print('H345',int(pass3),int(pass4),int(pass5))
            assert sha(WEIGHT)==SHA
            print('STAGED')
    assert fits(FAST,'stage.txt','STAGED')

def main():
    stamp=sha('PREREG.md'); stage()
    if '--start' in sys.argv: return
    from atlas import atlas
    with open('output.txt','w',buffering=1) as out,redirect_stdout(out):
        print(Path('preflight.txt').read_text())
        print('analysis start sha256',sha(WEIGHT),'PREREG',stamp)
        receipt=Path('stage.txt').read_text(); print(receipt)
        h345=[int(v) for v in receipt.splitlines()[-2].split()[1:]]
        h12=atlas(get('stock'),get('cut'),get('calibration'))
        passed=[int(v) for v in h12]+h345
        assert len(passed)==5
        verdict=['REFUTED','PARTIALLY SUPPORTED','SUPPORTED'][0 if not sum(passed) else 2 if sum(passed)==5 else 1]
        print('\nPREREG VERDICT',verdict,f'{sum(passed)}/5','H1 H2 H3 H4 H5 =',*passed)
        print('D74 artifacts sha256:')
        for f in ['analyze.py','atlas.py','explore.py','EXPLORATION.md','poem.txt','atlas.tsv','writes.tsv','contexts.tsv']:
            print(f,sha(f))
        ref=load(threads=1); assert all(th.equal(ref.W[k],v) for k,v in w.items())
        assert sha(WEIGHT)==SHA and stamp==sha('PREREG.md')
        print('end sha256',sha(WEIGHT),'PREREG.md',stamp,'weights in memory match fresh read')
        print('D74 COMPLETE; implementation gates PASS')
if __name__=='__main__': main()
