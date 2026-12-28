"""Run once in verification directory using dpy support.py. No writes outside it."""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from pathlib import Path
import power_check, model_check
assert Path.cwd()==Path(__file__).resolve().parent
if __name__=='__main__':
    for f,func in [('power.log',power_check.main),('model.log',model_check.main)]:
        with open(f,'w') as stream,redirect_stdout(stream):func()
        print(Path(f).read_text(),flush=True)
