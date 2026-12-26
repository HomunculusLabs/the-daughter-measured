import sys
sys.dont_write_bytecode=True
import runpy
from pathlib import Path
import traceback
from intake import record,now
for part in ['intake.py','recalc.py']:
    record(now(),'Begin',part)
    try:runpy.run_path(part,run_name='__main__')
    except Exception:
        record(now(),part,'interrupted:',traceback.format_exc());raise
