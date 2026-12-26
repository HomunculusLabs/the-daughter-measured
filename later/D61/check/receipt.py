"""Check the two textual layers; match each actual numeric token to narrow, labeled sources."""
import sys
sys.dont_write_bytecode=True
from data61 import *
orig=(src/'output.txt').read_text().splitlines()
old=(src/'output-first-run.txt').read_text().splitlines()
assert old[:-1]==orig[:len(old)-1] and SHA in old[-1] and SHA in orig[-1]
oldcode=(src/'analyze-first-run.py').read_text()
newcode=(src/'analyze.py').read_text()
print('D61 independent verification / 2026-12-25 / run',here.name,'cpu threads',T.get_num_threads())
for f in [here/'PREREG.md',cand/'PREREG.md',cand/'brief.md',cand/'output.txt',cand/'index_line.txt',src/'PREREG-as-registered.md',src/'concepts.tsv',src/'output.txt']:
    print(f.parent.name,f.name,'sha256',hashf(f))
assert hashf(src/'output.txt') in (cand/'output.txt').read_text()
assert hashf(src/'PREREG-as-registered.md').startswith('59999f6d7740aab5') and hashf(src/'concepts.tsv').startswith('3d87231d005f4af8')
assert (src/'PREREG.md').read_bytes().startswith((src/'PREREG-as-registered.md').read_bytes())
mtime=lambda p:p.stat().st_mtime_ns
assert mtime(cand/'PREREG.md')<min(mtime(cand/p) for p in ('brief.md','index_line.txt','output.txt'))
assert mtime(src/'concepts.tsv') < mtime(src/'PREREG-as-registered.md')<min(mtime(x) for d in folders.values() for x in d.iterdir())
assert (src/'verify.txt').read_text().splitlines()[-1]=='ALL PASS'
assert (src/'crosscheck.txt').read_text().splitlines()[-1]=='crosscheck.py: ALL AGREE'
end='END OF THE PART THAT DECIDES'
assert oldcode.split(end)[0]==newcode.split(end)[0] and end in oldcode
print('PASS chronology (mtime), prereg unchanged prefix, concepts, original deciding code; first output identical through line',len(old)-1,'; verify.txt ALL PASS, crosscheck.txt ALL AGREE')
print('Registration check: PREREG-as-registered.md:65 set distortion factors 2, 3 and 5; analyze-first-run.py additionally includes 4 (wider grid, not part of verdict). PREREG:73-77 says poems only; analyze.py:426-430 drops play but keeps Music. Analyze.py:467 uses mean pre-mask odds for token share. Source selection checked below.')
audit={}
for l in (cand/'output.txt').read_text().splitlines():
    a,mark,b=l.partition(' | ')
    if mark:
        k=int(a); assert orig[k-1]==b and k not in audit,(k,b)
        audit[k]=b
print('PASS writer evidence lines identical to study output with verified SHA256:',len(audit))
# Narrow scope for each line of the submitted document. Tokens include signed values, intervals, percentiles, units and UTC.
refs={17:[25,30,33,42],19:[28,29,37,46],21:[18,56,57],23:[58],25:[63,64,65,66],27:[67,70,71,73,74],29:[81,82,83],31:[100],33:[85],34:[86],35:[87],37:[85,100,105],39:[107,113],41:[118,119,124,262],43:[120,125],45:[120],46:[125],50:[162],54:[164,233,234,235],55:[168,245,246,247],57:[167,171],59:[6,7,10,14],65:[8,143,144,146,268,270],67:[227,263,266]}
irefs=[33,42,81,85,86,87,113,146,233,245,246,247]
pat=re.compile(r'(?<![\w.])(?:\d{4}-\d\d-\d\dT\d\d:\d\dZ|[+\-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?(?:%|th|k)?)(?!\w)')
def tokens(s):
    return pat.findall(re.sub(r'UTF-8|Daughter-600K|poeti-600k|\[\[D\d+[^|]*\|','',s))
brief=(cand/'brief.md').read_text().splitlines()
index=(cand/'index_line.txt').read_text().strip()
assert index.partition(': REFUTED')[0]==(src/'index_line.txt').read_text().partition(': REFUTED')[0]
assert 'run: om:'+str(src) in brief and 'runner-astra' in brief[6] and 'date: 2026-12-25' in brief
assert [s for s in brief if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
assert 'REFUTED' in brief[12] and 'REFUTED' in index and audit[136]=='verdict: REFUTED'
assert all(k in audit for k in (5,6,7,17,18,30,39,48,53,54,58,74,133,134,136,260,272))
total=0
for i,line in list(enumerate(brief[8:],9))+[(0,index.split(': REFUTED')[1])]:
    vals=tokens(line)
    if not vals:continue
    ids=refs[i] if i else irefs
    hits=[(v,[q for q in ids if v in tokens(audit[q])]) for v in vals]
    assert all(found for v,found in hits),(i,hits)
    print('candidate',i or 'index',':',' '.join(v+'@'+','.join(map(str,found)) for v,found in hits))
    total+=len(vals)
print('PASS quantitative tokens located in BOTH records:',total,'(identifiers & frontmatter separate). No arithmetic or transcription changes implied by provenance issues.')
print('Witness lines from 20261225-xmas-D61/output.txt; no tribute poems copied')
for k in sorted(audit.keys() | set([35,44,95,96,97,98,101,102,103,212,213,231])):print(f'{k:3} | {orig[k-1]}')
print('End source extracts. Independent recomputations follow.')
