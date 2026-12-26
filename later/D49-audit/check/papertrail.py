"""Read-only verification of claim provenance; no audited code imported. Writes only local evidence."""
from pathlib import Path
import re,hashlib,datetime,collections,sys
sys.dont_write_bytecode=True
here=Path.cwd();assert here.name=='20261225-burn-D49-audit-v'
R=here.parent; A=R/'20261225-burn-D49-audit';D=R/'20261225-wave7-D49'
N=Path('Briefs/D49 - steering her into rhyme.md')
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=(A/'output.txt').read_text(); article=(A/'brief.md').read_text();index=(A/'index_line.txt').read_text()
pr=(D/'PREREG.md').read_text();current=(D/'output.txt').read_text();first=(D/'output-first-unblinding.txt').read_text();orig=(D/'PREREG-as-registered.md').read_text();old=(D/'output-cut-by-blackout.txt').read_bytes()
log=(here/'papertrail.txt').open('w',buffering=1);sys.stdout=log
print('Verification run',here.name,datetime.datetime.now().astimezone().isoformat());print('Verifier PREREG',sha(here/'PREREG.md'))
for p in [A/'brief.md',A/'index_line.txt',A/'output.txt',A/'PREREG.md',W,N,D/'PREREG.md',D/'output.txt']:
    print(p.parent.name,p.name,sha(p));
    if p not in [A/'brief.md',A/'index_line.txt',A/'output.txt']:assert sha(p) in audit
print('D49-audit PREREG describes inspection, reconstruction, stresses and checkoff. Final file dated after replay, with dated additions; initial version not independently timestamped.')
assert '2026-12-25 — clarification' in (A/'PREREG.md').read_text()
for p in sorted(A.glob('*.py')):
    print('source',p.name,sha(p),'digest in log',sha(p) in audit)
    if p.name!='filecheck.py':assert sha(p) in audit
assert current.encode().startswith(old) and pr.startswith(orig.rstrip())
print('D49 prereg initial prefix preserved; interrupted prefix bytes',len(old))
# Confirm ordered equality including formatting in the body except additions, historical timings and derived rates.
a=first.splitlines();b=current.splitlines();b=[z for z in b if not z.startswith('share / chance: ')]
cut=b.index('END');ix=next(j for j,s in enumerate(b) if s.startswith('EXPLORATORY E3'))
b=b[:ix]+b[cut:]
# Elide blank and divider lines and separate footer from main analysis.
def normalize(x):
    clean=[]
    for t in x:
        if t=='END':break
        if not t.strip() or not t.strip('=') or t.startswith('writing one poem here and now:'):continue
        if re.match(r'^(plain, choose|pushed, b = 4 \(PUSHED|forced, b = 8 \(FORCED)',t):t=t.rsplit(None,1)[0].rstrip()
        clean.append(t)
    return clean
assert normalize(a)==normalize(b)
print('ordered core through E2, after excluding non-content, timings and new rows:',len(normalize(a)))
print('first-pass lines not found literally in second:',(collections.Counter(first.splitlines())-collections.Counter(current.splitlines())))
assert b''.join((D/f'ratings-{j}.txt').read_bytes() for j in range(1,7))==(D/'ratings.txt').read_bytes()
for nm in ('sheet.txt','guess-sheet.txt','ratings.txt','guess.txt'):
    p=D/nm;digest=sha(p);assert digest in first and digest in current and digest[:16] in pr.split('00:56 EST, after unblinding')[0]
    print('matched prior declaration, first and recovered output',nm,digest)
for nm in ('analyze.py','report.py','steer.py','extra.py'):
    h=sha(D/nm);frozen=re.search(re.escape(nm)+r' `([\da-f]+)',pr.split('Frozen for the read:')[1])[1]
    print(nm,'current',h,'declared at read',frozen,'matches?',h.startswith(frozen));assert not h.startswith(frozen)
for nm in ('PREREG-as-registered.md','cache/arm-STOCK.pt','sheet.txt','ratings-1.txt','ratings.txt','guess.txt','output-first-unblinding.txt','output-cut-by-blackout.txt','output.txt','PREREG.md'):
    print(nm,datetime.datetime.fromtimestamp((D/nm).stat().st_mtime).astimezone().isoformat())
print('Minute label 00:44 EST (P:167) is close to, but not independently established earlier than, ratings-1 mtime. Recorded order is not access evidence.')
for k,path in [('D24','20261224-wave3-D24'),('D35','20261224-wave4-D35')]:
    rub=' '.join((R/path/'PREREG.md').read_text().split()).replace(' - ',' ')
    core=' '.join(pr.split('**Scale, word for word:**')[1].split('- Conventions')[0].split());assert core in rub
    print(k,'core 2/1/0 rating rubric verbatim, not a claim of identical selection or all local conventions')
# The audit claimed a particular count of note numbers; reproduce according to its declared stripping scheme, not a claim about number of hypotheses.
def data_nums(txt):
    z=re.sub(r'20261225-wave7-D49|\b[DPE]\d+\b|crosscheck2\.py|00:58|2026-12-25|seed 20261225',' ',txt)
    z=re.sub(r'(?<=\d)(?:\.\.|-)(?=\d)',' ',z)
    return re.findall(r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?',z)
q=data_nums(N.read_text().split('---\n',2)[-1]); source=set(data_nums(current));source.update(x.lstrip('+-') for x in list(source))
print('N numbers',len(q),'distinct',len(set(q)),'absent',sorted(set(q)-source));assert not set(q)-source
# Exact audit log correspondence and source quotations, including original line numbers.
paths={'N':N,'O':D/'output.txt','P':D/'PREREG.md','queue.md':R.parent/'queue.md'}
for nm in ('reading','replay','curve','streak','sensitivity','provenance'):
    p=paths[nm]=A/(nm+'.txt');assert sha(p) in audit
    for j,z in enumerate(p.read_text().splitlines(),1):assert f'{p.name}:{j} {z}' in audit
for nm in ('analyze.py','extra.py','report.py','steer.py','crosscheck2.py','crosscheck.txt','crosscheck2.txt','output-first-unblinding.txt'):paths[nm]=D/nm
lines={k:p.read_text().splitlines() for k,p in paths.items()}
excerpts=0
for z in lines['provenance']:
    m=re.fullmatch(r'(PREREG.md|output.txt|output-first-unblinding.txt):(\d+) (.*)',z)
    if m:
        assert (D/m[1]).read_text().splitlines()[int(m[2])-1]==m[3];excerpts+=1
print('embedded component files/digests exact; original numbered excerpts match',excerpts)
assert 'D49 — Steering her into rhyme' in lines['queue.md'][54]
refs=re.compile(r'(?<!\w)('+'|'.join(re.escape(k) for k in paths)+r'):(\d+(?:[–,]\d+)*)')
refcount=0
for name,entries in refs.findall(article):
    refcount+=1
    for span in entries.split(','):
        a=span.split('–');i,j=int(a[0]),int(a[-1]);assert 1<=i<=j<=len(lines[name]),(name,span)
print('anchored source ranges resolve:',refcount)
assert 'PARTIALLY SUPPORTED' in index and len(index.splitlines())==1 and N.stem in index and A.name+'/brief.md' in index
# Claim-area checking, not just whole-log substring coverage. Separately check dates and path components.
assert all(z in audit for z in ('2026-12-25',D.name,A.name));assert '2026-12-25' in index
section={1:'',3:'O207:211',5:'O49:51 O60:80',7:'queue.md55 P65',11:'P74:75 P87:93 O77',13:'curve6:12 curve35:38 curve47 replay17:21 O131',14:'curve24 curve35:48 O132',15:'sensitivity5:14',17:'streak2:4 P76:79',19:'streak2:5 streak16:19',20:'streak6:9 streak21:23 streak34:36',21:'streak15 streak42 O172',23:'reading10:32 P68:73',25:'reading14:24 reading33:37 O412:425 O444:445',27:'curve6:30 curve43:55 P68:69 O60:80',29:'O20:28 O60:80 P52 curve51:59 streak37:39',31:'curve6:7 curve20:21 curve60:69 P72:73',33:'P122:124 sensitivity2:4',35:'curve7 curve21 curve29 reading2:19 reading33:44 O236:243',39:'replay1:65',40:'provenance5:55',41:'crosscheck.txt43:45 crosscheck2.txt22:26 streak5:10 streak19:24 P167:172',43:'',0:'O49:51 O60:80 O129:132 O183:188 O207:211 streak5:9 streak19:24'}
num=re.compile(r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]\d+)?%?')
def numbers(z):return num.findall(re.sub(r'(?<=\d)(?:-|\.\.)(?=\d)',' ',z))
def clean(z):return re.sub(r'\[\[.*?\]\]|20261225-(?:burn-D49-audit|wave7-D49)|2026-12-25|\b(?:D|P|E|S)\d+\b|crosscheck2\.py','',refs.sub('',z))
def scan(z):
    nums=numbers(z);return set(nums+[m.strip('+-').rstrip('%') for m in nums]+[m.lstrip('+-') for m in nums]+[m.rstrip('%') for m in nums])
alltokens=scan(audit);seen=0
for i,z in [(i,z) for i,z in enumerate(article.splitlines(),1) if z and not z.startswith('##')]+[(0,index)]:
    tokens=numbers(clean(z));area=[]
    for item in section[i].split():
        src,lo,hi=re.fullmatch(r'(.+?)(\d+)(?::(\d+))?',item).groups();area+=lines[src][int(lo)-1:int(hi or lo)]
    nearby=scan('\n'.join(area)+'\n'+audit.splitlines()[1]+'\n'+audit.splitlines()[3]);miss=set(tokens)-nearby
    print('brief:'+str(i) if i else 'index',section[i],'::',' '.join(tokens),'unmatched-in-area',sorted(miss))
    seen+=len(tokens);assert not set(tokens)-alltokens and all(x in audit for x in tokens)
print('worker claims checked against output incl index',seen,'tokens; matching literals and tokens. See areas for denotation.')
print('DONE',sha(W))
