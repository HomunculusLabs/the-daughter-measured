from pathlib import Path
import re, collections
for name in ('../../STATE.md','../../queue.md'):
    for i,line in enumerate(Path(name).read_text().splitlines(),1):
        if len(line)>2000: print(name,i,line[1900:])
for name in ('sheet.txt','sheet2.txt','ratings.txt','ratings2.txt'):
    rows=(Path('../20261224-wave4-D35')/name).read_text().splitlines()
    masked = collections.Counter(re.sub(r'[\u3000-\u9fff]+','◻',re.sub(r'[0-9]+','#',re.sub(r'[a-zA-Z]+','x',r))) for r in rows)
    print(name, len(rows), masked.most_common(5))
