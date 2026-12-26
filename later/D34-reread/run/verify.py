"""Mechanical evidence checks only. Run via dpy verify.py. No model job."""
from pathlib import Path
import hashlib, json, re, csv, math
from collections import Counter

results=[]
def check(name,x):
    assert x,name
    results.append('PASS '+name)

def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x): return Path(x).read_text()

old=read('output-first.txt'); out=read('output.txt')
check('first read preserved',sha('output-first.txt')=='9575dfd4fdd0a05c214823b33ad940de5feb0cbced49f68158c64d4e07a5d9f7')
check('unchanged data table',sha('comparison.tsv')=='1d65eb67c760d2ebdb4a11ed0c5ec59558b337ef2edf3a475a59197491190d08')
check('preregistered and original results identical before and after extra diagnostic',old[old.index('SOURCE '):old.index('Deviations:')].strip()==out[out.index('SOURCE '):out.index('EXPLORATORY ONLY:')].strip())
check('no change to prereg',sha('PREREG.md')=='c1469aa0c82a625762c0acc1f0dc916e33fd1ecebd17b8147662ca1dcfb3da86')
check('no change to final lock',sha('guesses.lock')=='e0328d61c38772096ecac527904f3388ebc3a89f0b2eb115c99bb8f0d994d566')
maker,gr,gu=[json.loads(read(f+'.lock')) for f in ('make','grades','guesses')]
check('sealed files and order',maker['time']<gr['time']<gu['time'] and all(sha(f)==x for f,x in gr['files'].items()) and gu['guesses_sha256']==sha('guesses.txt') and gr['previous']==sha('make.lock') and gu['previous']==sha('grades.lock') and maker['key_sha256']==sha('key.json') and maker['book_sha256']==sha('book.txt'))
check('weight receipt and poem',out.count(maker['weights'])==2 and out.endswith(read('poem.txt')) and sha('poem.txt') in out)
ref=Path('../20261224-wave4-D34'); page=read('book.txt').splitlines()
rows=list(csv.DictReader(open('comparison.tsv'),delimiter='\t'))
check('complete pairs',len(rows)==len({r['seed'] for r in rows})==180 and len(page)==360)
# Match old tags/text without reading the new key. Derive sides from the original printout directly.
raw={(int(i),int(j)): (a,b,w,why,comment) for f in Path('.').glob('read[0-9][0-9][0-9].txt') for i in [f.stem[4:]] for j,a,b,w,why,comment in [z.split(maxsplit=5) for z in read(f).splitlines()]}
raw={j:s for (i,j),s in raw.items()}
guesses=''.join(''.join(z.split()[1:]) for z in read('guesses.txt').splitlines()); assert len(raw)==len(guesses)==180
for k in [1,2]:
    entries=[r for r in rows if r['sheet']==str(k)]
    orig=(ref/'output.txt').read_text().split(f'SHEET {k} UNBLINDED')[1].split('SHEET 2 UNBLINDED')[0]
    for r in entries:
        i=int(r['id']); j=r['number']
        entry=orig.split('#'+j+' seed ')[1].splitlines()
        lines=[x.strip('\n').lstrip().split(maxsplit=2) for x in entry[1:3]]
        assert lines[0][0]==r['Opus_first'] and r['seed']==entry[0].split()[0]
        assert 'preferred: '+r['Opus_choice']+'  reason: '+r['Opus_reason'] in entry[0]
        assert ('guess: right' in entry[0])==(r['Opus_guess']=='CUT')
        marks=raw[i]; lookup={}
        for arm,mark,text in lines:
            assert r['Opus_'+arm]==mark
            pos=[x[6:] for x in page[2*i-2:2*i]].index(text)
            lookup['AB'[pos]]=arm
            assert r['Astra_'+arm]==marks[pos]
        assert lookup['A']==r['Astra_first'] and lookup[marks[2]]==r['Astra_choice'] and marks[3]==r['Astra_reason'] and marks[4]==r['note'] and lookup[guesses[i-1]]==r['Astra_guess']
    check(f'sheet {k} every choice, guess and mark independently joined by text',len(entries)==(120 if k==1 else 60))
    part=out.split(f'SHEET {k} ')[1].split('SHEET 2 ')[0]
    for who in ['Opus','Astra']:
        sub=part.split('\n'+who+'\n')[1].split('\n\n')[0]
        for arm in ['ON','CUT']:
            good=sum(r[who+'_'+arm]=='2' for r in entries)
            check(f'sheet {k} {who} {arm} good={good}',f'reads well {good}/{len(entries)}' in sub.split(arm+': marks ')[1].splitlines()[0])
        for label,field in [('Correct CUT guesses','guess'),('CUT win','choice')]:
            count=sum(r[who+'_'+field]=='CUT' for r in entries)
            check(f'sheet {k} {who} {label}={count}',f'{label} {count}/{len(entries)}' in sub)
    equal=sum(r['Astra_choice']==r['Opus_choice'] for r in entries)
    check(f'sheet {k} preferred same={equal}',f'Preference agreement {equal}/{len(entries)}' in part)
    totals=Counter((r['Opus_'+a]=='2',r['Astra_'+a]=='2') for r in entries for a in ['ON','CUT'])
    A,B,C,D=[totals[i,j] for i in [False,True] for j in [False,True]]
    coef=2*(A*D-B*C)/((A+B)*(B+D)+(A+C)*(C+D))
    check(f'sheet {k} binary kappa={coef:.3f}',f'binary kappa {coef:.3f}' in part)
    if k==1:
        da=[len(page[2*int(r['id'])-2][6:])-len(page[2*int(r['id'])-1][6:]) for r in entries]
        right=sum(v<0 if r['Astra_first']=='CUT' else v>0 for v,r in zip(da,entries)); m=sum(bool(v) for v in da)
        check('length rule',f'Call the shorter display CUT (including /): {right}/{m}' in out)
for name in ['brief.md','index_line.txt']:
    doc=read(name)
    if name=='brief.md':
        check('frontmatter and headings',doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and re.findall('^## (.*)$',doc,re.M)==['Verified','What it means','Open questions'])
        for q in re.findall('“([^”]+)”',doc): check('verbatim '+q,q in out)
    else: check('single line',len(doc.strip().splitlines())==1)
    tokens=re.findall(r'\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',doc)
    missing=[t for t in tokens if t not in out]
    if missing: raise ValueError(name,missing)
    check(f'all {len(tokens)} numbers in {name} are literal substrings of output.txt',True)
    check('verdict and assigned files in '+name,'REPLICATED' in doc and 'VERDICT REPLICATED' in out)
check('checks complete','JOIN PASS' in out and out.count('ANCHOR PASS')==2 and 'PRIMARY P3=True; blind flag=False; choice gate=True; good gate=True.' in out)
results.append(f'ALL PASS ({len(results)} checks); sha256 output.txt {sha("output.txt")}')
Path('verify.txt').write_text('\n'.join(results)+'\n')
print('\n'.join(results))
