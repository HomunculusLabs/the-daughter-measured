"""Local files only. Run both stages in the same dpy slot."""
import sys
sys.dont_write_bytecode=True
from bind import build
from verify import run

if __name__=='__main__':
    build()
    run()
