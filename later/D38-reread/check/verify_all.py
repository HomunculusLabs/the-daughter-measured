"""Campaign dpy verify_all.py runs both independent stages serially in one CPU slot."""
import sys
sys.dont_write_bytecode=True
import runpy
runpy.run_path('evidence.py',run_name='__main__')
runpy.run_path('analyze.py',run_name='__main__')
