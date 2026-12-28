"""Run in the verifier directory with the assigned dpy wrapper only."""
import sys,os
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from pathlib import Path
os.environ['TMPDIR']=str(Path.cwd())
from screen_audit import chain,screen,source,sha,weights,expected

def verify():
    files=chain()
    good, exact=screen()
    from rescore import run
    p=run(good)
    from decisions import audit
    audit(p,good,exact)
    assert sha(weights)==expected
    assert files=={p.name:sha(p) for p in source.iterdir()}
    print('END weight SHA256',sha(weights),'source files unchanged by digest',len(files))
    print('All verification assertions passed.')
if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as fp, redirect_stdout(fp): verify()
    print('Verified; receipts in output.txt.')
