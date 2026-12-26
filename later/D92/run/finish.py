"""D92 stage two. dpy finish.py after dpy analyze.py exits; one slot for both reports."""
import sys, runpy
sys.dont_write_bytecode=True
for script in ['report.py','recount.py']:
    runpy.run_path(script,run_name='__main__')
