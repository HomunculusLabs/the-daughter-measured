"""After grades, re-display the fork plus tails from the blind page; no guesses or mapping."""
import sys, os
sys.dont_write_bytecode=True
from blind import grade_lock
from pathlib import Path

grade_lock(True)
rows=Path('book.txt').read_text().splitlines()
for x,y in zip(rows[::2],rows[1::2]):
    a,b=x[6:],y[6:]
    k=len(os.path.commonprefix([a,b]))
    def see(s):
        piece=s[k:k+21]
        tail='…'+s[-11:] if len(s)>k+21 else ''
        return (f'{s.count("~")}~ ' if '~' in s else '')+piece+tail
    print(f'{x[:3]} {a[max(0,k-6):k]} | A {see(a)} | B {see(b)}')
