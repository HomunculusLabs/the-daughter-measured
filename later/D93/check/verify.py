"""One-slot end-to-end run via dpy verify.py; audit may also be run on its own after replay."""
import sys
sys.dont_write_bytecode=True
import replay
replay.check()
import audit
audit.run()
