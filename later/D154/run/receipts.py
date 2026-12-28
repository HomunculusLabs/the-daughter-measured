"""D154 table checks and descriptive readback. Run via dpy after analyze.py.
No model imports, no new inferential tests. --brief just checks numeral receipts.
"""
import csv, hashlib, io, json, re, sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
log = Path('output.txt')
text = log.read_text(encoding='utf8')
mark = 'D154 | TABLE READBACK'
core = text.split(mark)[0]
assert 'D154 PASS integrity' in core
for row in core.splitlines():
    if re.match(r'^[a-z.-]+(?:\.py|\.tsv|\.txt|\.jsonl) sha256 ',row):
        filename,_,pinned,*_=row.split()
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==pinned
for filename in ('PREREG.md','analyze.py'):
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() in core


def load(name):
    with open(name,encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def close(x,y):
    assert abs(x-y)<1.e-11, (x,y)


out=io.StringIO()
def show(*args):
    print(*args,file=out)

show(mark,'| dpy receipts.py follows dpy analyze.py | descriptive, no additional tests')
entries=load('cross.tsv')
lookup={(row['card'],row['donor'],row['target']):row for row in entries}
verbs='給喚叫教讓'
targets='愛'+verbs
cards='疼'+targets
orig=['intact']+list(cards)
donors={d for c,d,t in lookup if c=='疼'}-{'0'}
assert len(donors)==47 and set(verbs+'疼')<=donors and '愛' not in donors
assert len(entries)==len(lookup)==len(orig)*48*len(targets)
for row in entries:
    close(float(row['N']),sum(float(row[key]) for key in ('mass','inClose','inContent')))
    if row['card']!='intact':
        assert row['scale']==lookup['疼',row['donor'],'愛']['scale']
checked=0
for c in orig:
    for t in targets:
        for key in ['full','N','K']:
            order=sorted(float(lookup[c,d,t][key]) for d in donors)
            for cand in donors:
                r=lookup[c,cand,t]
                assert int(r['rank_'+key])==order.index(float(r[key]))+1
                checked+=1
            close(float(lookup['intact','疼',t][key]),float(lookup['疼','疼',t][key]))
            close(float(lookup['intact',t,t][key]),0.)
show('cross.tsv verified: JS partitions',len(entries),'ranks',checked,'and scale constancy across cards.')

pages=load('paired-effects.tsv')
ids=[]
for name in ['fresh','anchor']:
    pp=[json.loads(r) for r in Path(name+'-prefixes.jsonl').read_text(encoding='utf8').splitlines()]
    si=[p['seed'] for p in pp]
    assert len(pp)==len(set(si))==len(pages)==512 and sorted(si)==si
    assert not set(ids).intersection(si)
    ids.extend(si)
    for i,rec in enumerate(pp):
        s=rec['prefix']
        assert len(s)==16 and s.startswith('~') and not set(s).intersection('疼愛＊')
        assert rec['strict']==set(s).isdisjoint(verbs)
        if name=='fresh':
            assert int(pages[i]['strict'])==int(rec['strict']) and int(pages[i]['fresh_index'])==i
show('Seed sets disjoint, prefix filters and strict subset membership verified.')
checks=0
for key in ['full','N','mass','inClose','inContent','K']:
    def a(c,t):
        return mean(float(lookup[c,d,t][key]) for d in donors if d!='疼')-float(lookup[c,'疼',t][key])
    al=a('疼','愛')
    on=mean(a('疼',t) for t in verbs)
    off=mean(a(c,t) for c in targets for t in verbs if c!=t)
    d=on-al
    do=mean(a(c,t)-a(c,'愛') for c in verbs for t in verbs if c!=t)
    for field,val in [('A_love',al),('A_on',on),('A_off',off),('A_interaction',on-off),('2off-on',off*2-on),
                      ('D_on',d),('D_other',do),('D_interaction',d-do)]:
        close(val,mean(float(r[field+'_'+key]) for r in pages))
        assert f'{val:+.6f}' in core
        checks+=1
show('Paired effects reproduced from aggregated crossed cells',checks,'of',checks)

cont=load('content.tsv')
assert len(cont)==350*len(targets)
for t in targets:
    rows=[r for r in cont if r['target']==t]
    assert len({r['symbol'] for r in rows})==350
    for col in ['target','native','zero','others','等']:
        close(sum(float(r['P_'+col]) for r in rows),1.)
    for col,ds in [('native','疼'),('zero','0'),('others',donors-{'疼'}),('等','等')]:
        close(sum(float(r['JS_'+col]) for r in rows),mean(float(lookup['疼',d,t]['K']) for d in ds))
show('Conditional token contributions sum to K: native, zero, field, 等 vs every target.')
show('Illustration: same donor name, different competition. Target = 愛.')
for c in ('intact','疼'):
    for d in '疼等':
        r=lookup[c,d,'愛']
        show('card',c,'donor',d,*[f"{key} {float(r[key]):.6f} rank {r['rank_'+key]}/47" for key in ['full','N','K']])
show('Tops for K distance to 愛 with 疼 vs 等 on 疼 card: mean conditional probability, average JS term and difference.')
love=[r for r in cont if r['target']=='愛']
for r in sorted(love,key=lambda x:abs(float(x['JS_等'])-float(x['JS_native'])),reverse=True)[:6]:
    show(r['symbol'],'愛',f"{float(r['P_target']):.2%}",'疼',f"{float(r['P_native']):.2%}",'等',f"{float(r['P_等']):.2%}",
         'JS 疼',f"{float(r['JS_native']):.6f}",'JS 等',f"{float(r['JS_等']):.6f}",'等 minus 疼',f"{float(r['JS_等'])-float(r['JS_native']):+.6f}")
for key in ('N','K'):
    wins=[(c,t) for c in targets for t in verbs if c!=t and int(lookup[c,'疼',t]['rank_'+key])==1]
    show(key,'ordinary non-home target wins outside 疼 (card:target)',*[c+':'+t for c,t in wins])
show('D154 TABLE CHECKS PASS')
appendix=out.getvalue()
if mark not in text and sys.argv[1:]==[]:
    with log.open('a',encoding='utf8') as f:
        f.write(appendix)
else:
    assert core+appendix==text
print(appendix,end='')
if sys.argv[1:]==['--brief']:
    for name in ['brief.md','index_line.txt','followups.json']:
        s=Path(name).read_text(encoding='utf8')
        if name=='brief.md':
            assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert all('\n## '+h+'\n' in s for h in ['Verified','What it means','Open questions'])
        if name=='index_line.txt':
            assert len(s.splitlines())==1
        if name=='followups.json':
            q=json.loads(s)
            assert len(q)<=2 and all(set(a)=={'title','goal'} for a in q)
        tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?(?:e-\d+)?%?',s)
        missing=[tok for tok in tokens if tok not in text]
        print(name,'numeric receipts',len(tokens),'missing',missing)
        assert not missing
