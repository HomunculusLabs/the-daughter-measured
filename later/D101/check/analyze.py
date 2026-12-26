"""D101-v: run with campaign dpy in verifier directory. No upstream worker code imported."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from contextlib import redirect_stdout
import torch
from engine import Check,provenance,digest
from corpus import count
from counting import ask,continue_test
from measure import slot,association

@torch.inference_mode()
def run():
    src=provenance('start')
    for f in ('engine.py','corpus.py','counting.py','measure.py','analyze.py'):
        print('Verifier',f,digest(f))
    m=Check()
    count(m)
    verdict=[ask(m),continue_test(m),slot(m),*association(m)]
    n=sum(int(v) for v in verdict)
    m.integrity()
    print('D101', {0:'NO STRUCTURE',5:'SUPPORTED'}.get(n,'PARTIALLY SUPPORTED'),f'{n}/5', *[c+'='+('PASS' if v else 'FAIL') for c,v in zip('BCDEF',verdict)])
    assert src==provenance('end')
    print('D101 original artifacts & weight and registration hashes unchanged. Independent rerun complete.')

if __name__=='__main__':
    with Path('rerun.txt').open('w',encoding='utf8',buffering=1) as report,redirect_stdout(report):run()
    print('Independent computation finished; see rerun.txt. Run receipts.py to assemble output.txt and audit each claim.')
