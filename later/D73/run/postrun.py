"""Run the secondary generation and verify sequentially in one dpy slot (postrun.py [verify-only])."""
import sys,runpy
sys.dont_write_bytecode=True
from pathlib import Path
if 'verify-only' not in sys.argv:
    sys.argv=['analyze.py','free']
    runpy.run_path('analyze.py',run_name='__main__')
    sys.stdout.flush(); sys.stdout=sys.__stdout__
runpy.run_path('verify.py',run_name='__main__')
sys.stdout.flush(); sys.stdout=sys.__stdout__
from core import hashgate
with open('output.txt','a') as log:
    log.write(Path('verify.txt').read_text()); sys.stdout=log
    hashgate('end'); sys.stdout=sys.__stdout__
