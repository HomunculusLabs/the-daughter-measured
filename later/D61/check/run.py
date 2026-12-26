import sys, runpy, contextlib, traceback
sys.dont_write_bytecode=True
from pathlib import Path
calls=sys.argv[1:] or ['receipt','audit']
assert Path.cwd()==Path(__file__).resolve().parent
status=0
for name in calls:
    assert name in ('receipt','audit','lines','aux','check')
    print('Begin',name,flush=True)
    try:
        with open(name+'.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):
            runpy.run_path(name+'.py',run_name='__main__')
        print('OK',name,flush=True)
    except Exception:
        traceback.print_exc()
        status=1
sys.exit(status)
