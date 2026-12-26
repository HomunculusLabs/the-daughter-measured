"""D92-v: verify source & numeric cross-references in context, separate from recomputation."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, re
from datetime import datetime
D=Path('../20261225-burn-D92')
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
A=(D/'output.txt').read_text(); L=['']+A.splitlines(); brief=(D/'brief.md').read_text(); index=(D/'index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D92')
assert all(('## '+h) in brief for h in ['Verified','What it means','Open questions']) and len(index.splitlines())==1
print('D92-v verification of ../20261225-burn-D92 | reviewer PREREG SHA256',sha(Path('PREREG.md')))
print('D92 source files and chronology (mtime); recorded checksums and locks validated where present')
for f in sorted(D.iterdir(),key=lambda f:f.stat().st_mtime_ns):
    print(datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),f.name,sha(f))
for row in (D/'lock.txt').read_text().splitlines():
    h,name=row.split(); assert sha(D/name)==h and h in A
for name in ('poem.txt','ratings.tsv','corpus.jsonl.gz','measurements.pt','EXTRA.md'):
    assert sha(D/name) in A
assert sha(D/'PREREG.md')=='4375c559df9f82b6ceb3c97d8b7a2cacde5998520c89622af01206419cb374fe'
assert all(x in A for x in ['GATES: PASS','D92 PARTIALLY SUPPORTED P1 True P2 True P3 False'])
order='PREREG.md analyze.py report.py sheet.txt sense.txt old.txt lock.txt EXTRA.md recount.py tally.cjs corpus.jsonl.gz measurements.pt ratings.tsv controls.tsv output.txt index_line.txt brief.md'.split()
assert sorted(order,key=lambda f:(D/f).stat().st_mtime_ns)==order
print('Hash / time checks agree, not proof of private masking. D92 output lines below (identifiers per header; units/arm semantics checked separately).')
# physical receipt line associations; allow punctuation, percentages and units but not substring matching digits.
trace={2:[1],4:[1],8:[1,14,212],10:[2,3,14,16,17,18,19,21,213],12:[21,209],16:[44,220],17:[45,221],18:[46,222],20:[22,24,28,35,47,223],22:[96,*range(99,107),115],24:[36,48,68,16,25,173,177,181,196,210],26:[172,173,177,181,185,189,192,198,211,141,143,145,147,148],30:[118,120,122],32:[225,226,227,228,230,233],36:[166,169],40:[128,130,132,134]}
def numerals(text):return re.findall(r'[+\-]?\d+(?:\.\d+)?',text)
for doc,lines in [('brief',brief.splitlines()),('index',index.splitlines())]:
    total=0
    for n,line in enumerate(lines,1):
        refs=trace.get(n,[]) if doc=='brief' else [1,14,35,47,99,100,101,102,173,177,181]
        lits=numerals(line)
        if not lits:continue
        for lit in lits:
            assert any(re.search(r'(?<!\d)'+re.escape(lit)+r'(?!\d)',L[i]) for i in refs),(doc,n,lit)
            assert lit in A
        total+=len(lits)
        print(f'{doc}:{n} -> D92/output.txt:{refs}',*lits)
    print(doc,'numeric occurrences matched',total)
assert [s[2:] for s in brief.splitlines() if s.startswith('> ')]==[L[233].split('\t')[-1]]
assert '何亦未之與此若猶而兮於者' in L[24] and '那呢啊就沒吧個很啦哪怎嘛' in L[24] and '與此若而於者' in L[25]
print('Verbatim illustration',L[233])
print('PAGE CHECK PASS')
