"""dpy retabulate.py: one-time repair of the redundant bootstrap ratio lines.
Uses the frozen initial receipts, not needed for a new run with corrected analyze.py.
"""
import sys,re
from pathlib import Path
sys.dont_write_bytecode=True
import analyze as a
src=Path('initial/output.txt')
assert a.sha(src)=='eed91189f79e8499a83c70228088aed67f60c4828fe92c17c9fb673664ba67c9'
old=src.read_text().split('\nADDITIONAL CHECKS')[0]
assert a.sha('initial/analyze.py') in old and a.sha('initial/PREREG.md') in old
assert Path('PREREG.md').read_bytes().startswith(Path('initial/PREREG.md').read_bytes())
flags=[v=='True' for v in re.search(r' A=(True|False) B=(True|False) Cfixed=(True|False)',old).groups()]
a.initboot()
s={}
for key in ('stock','entry','finish','off','warm','warmD','warmM'):
    fn='corpus-'+key+'.txt.gz'; assert a.sha(fn) in old
    s[key]=a.stats(a.readids(fn))
a.out.seek(0); a.out.truncate(0)
a.verdict(s,*flags)
first=old.index('FREE WRITING, paired'); end=old.index('poem.txt stock seed')
orig=old[first:end].strip().splitlines(); new=a.out.getvalue().strip().splitlines()
assert len(orig)==len(new)
changes=0
for x,y in zip(orig,new):
    if x==y: continue
    assert ' census ratio ' in x and ' census ratio ' in y
    key=y.split()[0]; assert key==x.split()[0]
    baseline=next(l for l in old.splitlines() if l.startswith(key+' ratios '))
    for ch,val in re.findall(r'([的名字]) ([.0-9]+) \[',y): assert ch+'='+val in baseline
    assert len(re.findall(r'([的名字]) ([.0-9]+) \[',y))==3
    print(y); changes+=1
assert changes==7
notes=['RECEIPT 2026-12-25 ET: initial run hashes above. Corrected bootstrap ratio labels by recomputing on the original archived samples (see PREREG appendix).',
       'retabulate PASS: 7 changed census ratio lines match the original arm reports, all other free summary lines and verdict identical.',
       'initial/output.txt '+a.sha(src), 'retabulate.py '+a.sha(__file__), 'current analyze.py '+a.sha('analyze.py'), 'current PREREG.md '+a.sha('PREREG.md'), 'weights after retabulation '+a.sha(a.WEIGHT)]
assert a.sha(a.WEIGHT)==a.SHA
corrected=old[:first]+'\n'.join(new)+'\n'+old[end:]+'\n'.join(notes)+'\n'
assert Path('output.txt').read_text().startswith(old) or Path('output.txt').read_text().startswith(corrected)
Path('output.txt').write_text(corrected,encoding='utf8')
print(*notes,sep='\n')
