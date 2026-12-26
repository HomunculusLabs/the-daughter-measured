"""Execute the audits serially in one dpy slot after replay.py. Each writes its own evidence log."""
import sys,traceback,runpy,datetime
sys.dont_write_bytecode=True
from pathlib import Path
console=sys.stdout
bad=[]
if __name__=='__main__':
    for fn in sys.argv[1:] or ['provenance.py','readout.py','streak.py','curve.py','sensitivity.py']:
        print(datetime.datetime.now(),fn,flush=True)
        try:
            runpy.run_path(fn,run_name='__main__')
        except Exception:
            bad.append(fn);traceback.print_exc()
        finally:
            if sys.stdout is not console: sys.stdout.close()
            sys.stdout=console
    print(datetime.datetime.now(),'FAILED',bad,flush=True)
    sys.exit(int(bool(bad)))
