"""D107-v: link each numeral (including repeats) to relevant source lines; collect verification output."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, json, re, datetime
src=Path('../20261227-burn-D107'); old=Path('../20261225-burn-D15-repl')
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name): return (src/name).read_text()
raw=read('output.txt'); log=raw.splitlines(); prior=(old/'output.txt').read_text()
reports=[]
def emit(*s): reports.append(' '.join(map(str,s)))
emit('D107-v: original artifact checks',datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
assert read('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall(r'^## (.+)$',read('brief.md'),re.M)==['Verified','What it means','Open questions']
assert len(read('index_line.txt').splitlines())==1
follow=json.loads(read('followups.json')); assert len(follow)==1 and set(follow[0])=={'title','goal'}
emit('PASS structure: frontmatter, title, sections, one-line index, JSON followups',len(follow))
assert raw.startswith(read('generate.log'))
part1=raw.split('\nEXPLORATORY ONLY')[0]; fingerprint=hashlib.sha256(part1.encode()).hexdigest()
assert fingerprint in read('EXPLORATORY.md')
emit('Primary portion frozen before exploratory supplement',fingerprint)
for p in [src/'PREREG.md',weights,old/'sampler.py',old/'measures.py',Path('../20261224-wave2-D15/pinyin.tsv')]:
    h=sha(p); assert raw.count(h)==6; emit(p,'six pre/post checks',h)
for p in ['fit.tsv.gz','test.tsv.gz','matched.tsv.gz','prefixes.txt.gz','poem.txt','EXPLORATORY.md']:
    h=sha(src/p); assert h in raw; emit('D107 saved artifact digest matched',p,h)
assert sha(old/'fresh.txt.gz') in read('analyze.py')
for p in sorted(src.iterdir()): emit('source',p.name,sha(p))
for p in ['PREREG.md','verify.py','stats.py','receipts.py','model.txt','stats.txt']: emit('verifier',p,sha(Path(p)))
for group in [['PREREG.md','fresh.py','generate.log','analyze.py','inference.py','fit.tsv.gz','test.tsv.gz','matched.tsv.gz','EXPLORATORY.md','diagnostic.py','output.txt','brief.md']]:
    mt=[(src/p).stat().st_mtime_ns for p in group]; assert mt==sorted(mt)
    emit('mtime order consistent with prereg then observations then supplemental checks, not an independent timestamp authority:',', '.join(group))
for val in ['1.002766','1.004915','0.997862','7.935681','6.188556','1.282315']:
    assert val in prior and val in raw and val in Path('model.txt').read_text()
emit('D15-repl: all sound and exact-word anchors match upstream output, D107 output and separate forward replay.')
# Hand-linked sets of relevant log lines only. Identifier D107, D15 and EIM-1 version are not measurements.
where={'brief.md':{2:[7],4:[214],10:[51],12:[51,56,58,8,34],16:[157,158,159,160],17:[60,148,149,150,139,142,147,154],18:[166,172,170],22:[188],24:[65,66,68,72,231],25:[189,190,191,195,212,233],26:[200,201,202],28:[137],32:[236,237],34:[244,247]},
       'index_line.txt':{1:[214,160,166,191,68,72,202]},
       'followups.json':{4:[214,244,247,238]}}
# A decimal may have a trailing prose period. Match complete numbers, not substrings of other measurements.
num=r'(?<![\d.])-?\d+(?:\.\d+)?%?'
total=0
for name,sections in where.items():
    count=0
    for i,line in enumerate(read(name).splitlines(),1):
        hits=re.findall(num,line)
        if not hits: continue
        assert i in sections,(name,i,hits)
        linked=[]
        for s in hits:
            rx=r'(?<![\d.])'+re.escape(s)+r'(?!\d|\.\d)'
            options=[k for k in sections[i] if re.search(rx,log[k-1])]; assert options,(name,i,s)
            k=options[0]; linked.append(f'{s}@{k}'); count+=1
        emit(f'{name}:{i}',', '.join(linked))
    total+=count; emit('numeric occurrences linked',name,count)
emit('Numeric occurrences linked in brief, index and followup including identifiers:',total,'missing 0')
emit('Frontmatter EIM-1 is a model identifier, checked against the task and the D107 load path, not inferred from the numeral in the CPU banner.')
emit('Textual quantities: two separate donors per draw, two Han minimum, first complete within-stanza pair, one previous Han; see verify.py:parse, split, jobs_and_table and whole-word replay.')
actual=Path('model.txt').read_text(); stats=Path('stats.txt').read_text()
assert 'PASS: independent replay' in actual and 'PASS: interval rows' in stats
cells=re.findall(r'all finite table measurements checked (\d+) max absolute discrepancy (\S+)',actual); assert len(cells)==3
emit('Total verified finite score cells',sum(int(c) for c,_ in cells),'worst absolute error',max(float(v) for _,v in cells))
emit('PASS: no missing numbers, edits or material issues found. D107 PARTIAL follows its registered tests. Post hoc results do not contribute to the verdict.')
out='D107-v independent verification\n\n'+actual+'\n'+stats+'\n'+'\n'.join(reports)+'\n'
Path('output.txt').write_text(out)
print('\n'.join(reports[-25:]))
