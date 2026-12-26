"""Queue once; run the separate analysis, bundle and deletion supplement sequentially."""
import sys,runpy,contextlib
sys.dont_write_bytecode=True

def execute(file,mode):
    sys.argv=[file,mode]
    runpy.run_path(file,run_name='__main__')

def analyze_to(file,mode,log):
    with open(log,'w') as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        execute(file,mode)
    print('completed',file,mode,flush=True)

analyze_to('analyze.py','fresh','results.log')
execute('bundle.py','primary')
analyze_to('supplement.py','delete','delete.log')
execute('bundle.py','delete')
