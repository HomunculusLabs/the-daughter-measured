from pathlib import Path
for name in ('STATE.md', 'queue.md'):
    for i, row in enumerate((Path('../..') / name).read_text().splitlines(), 1):
        if len(row) > 1980: print(name,i,row[1900:])
