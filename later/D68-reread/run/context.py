from pathlib import Path
import re
p=Path('../20261225-xmas-D68/PREREG-as-registered.md')
s=p.read_text().splitlines()
# List candidate methods paragraphs, NOT their content.
print([(i+1, len(line),[w for w in ['mark','blind','rubric','0 =','2 =','judge','rating','guess','sense','read well','sheet','poem gets','scores','readable'] if w in line.lower()]) for i,line in enumerate(s) if any(w in line.lower() for w in ['mark','blind','rubric','0 =','2 =','judge','rating','guess','sense','read well','sheet','poem gets','scores','readable'])])
for k,start in [('state',54),('queue',58),('index',39)]:
    lines=Path(f'masked-{k}.txt').read_text().splitlines()
    for i,line in enumerate(lines):
        if i<start-1: continue
        if k=='state' and line.startswith('[prior'): continue
        elif k=='state': continue
        elif k=='queue' and (re.search(r'furnish|D6[5-9]|D7[0-2]|16[ -](?:edit|char|glyph|row)',line,re.I)):
            print(i+1,line[:20]+' [topic details held for blind]'); continue
        print(i+1,line[:285])
