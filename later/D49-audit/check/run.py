"""Run independent evidence checks serially in a single dpy slot. Each saves its own receipt."""
import sys,traceback,runpy,time,gc
sys.dont_write_bytecode=True
out=sys.stdout;fail=[]
for task in sys.argv[1:] or ['papertrail.py','labels.py','curves.py','streaks.py']:
    print('start',task,time.ctime(),flush=True)
    try:
        runpy.run_path(task,run_name='__main__')
    except Exception:
        traceback.print_exc();fail.append(task)
    finally:
        if sys.stdout!=out:sys.stdout.close();sys.stdout=out
    gc.collect()
print('end',time.ctime(),'failed:',fail,flush=True)
raise SystemExit(bool(fail))
