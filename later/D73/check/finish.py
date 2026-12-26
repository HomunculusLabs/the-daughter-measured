# Same dpy slot, serial scripts. Continue to diagnostic even if a comparison fails.
import sys,runpy,traceback,gc
sys.dont_write_bytecode=True
failed=[]
for script in ['replay.py','spot.py']:
    try: runpy.run_path(script,run_name='__main__')
    except Exception:
        traceback.print_exc();failed.append(script)
    finally:
        sys.stdout.flush();sys.stdout=sys.__stdout__;gc.collect()
if failed:raise RuntimeError(failed)
