"""Validate the input chain, reconstruct original picks and pair marks by replay, not the reread TSV/key labels."""
from pathlib import Path
import re, json, datetime, hashlib, csv, random
from collections import defaultdict,Counter
from dataclasses import dataclass,field
from math import comb
V=Path('../20261225-burn-D35-reread')
D=Path('../20261224-wave4-D35')
F=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
LET='mwgclsujthr'
LAB=dict(zip(LET+'-','moon|water|garden|winter|lamp and wine|clothes|music|jade and gold|letters|home|road|any'.split('|'),strict=True))
REV={y:x for x,y in LAB.items()}
SETS={'OFF6':LET[:6], 'ON6':LET[:6], 'OFF5':LET[6:], 'ON5':LET[6:], 'HALF6':LET[:6], 'BOOK':'-', 'R1':LET,'R2':LET,'R3':LET}
get=lambda p: p.read_text(encoding='utf8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
js=lambda p:json.loads(get(V/p))
number=lambda v:str(v[0])+v[1]
ORIG=get(D/'output.txt'); OUT=get(V/'output.txt'); BRIEF=get(V/'brief.md'); INDEX=get(V/'index_line.txt')
def row(s,prefix):
    hits=[line for line in s.splitlines() if line.startswith(prefix)]
    assert len(hits)==1,(prefix,hits)
    return hits[0]
def tabs(src): return list(csv.reader(get(V/src).splitlines(),delimiter='\t'))[1:]
def commitment():
    print('Independent D35-reread check | 20261225-burn-D35-reread-v | old 20261224-wave4-D35 (Opus 5.6) vs Astra')
    print('Own preregistered protocol SHA256 with dated addendum',sha(Path('PREREG.md')))
    assert sha(V/'PREREG.md')=='edf5ea7dde7587fd85fde995eb9615e1b1d3af530468c9edb5ba4aeac6a6fc82'
    times=[]
    for name in ('commit.json','ratings.lock','all.lock'):
        data=js(name); ts=datetime.datetime.fromisoformat(data['time']).timestamp();times.append(ts)
        assert ts<=(V/name).stat().st_mtime<ts+2
        for f,h in data['files'].items():
            assert sha(V/f)==h and (V/f).stat().st_mtime<=(V/name).stat().st_mtime
        assert sha(V/name) in OUT and data['time'] in OUT
        print(name,'hashes OK',len(data['files']),data['time'],sha(V/name))
    assert times==sorted(times)
    mt=lambda f:(V/f).stat().st_mtime
    assert mt('PREREG.md') < mt('blind.py') < mt('key.json') <= mt('commit.json')
    assert mt('ratings.lock') < mt('guess-calls.txt') < mt('all.lock') < mt('analyze.py') < mt('brief.md')
    jj=sorted(V.glob('judge??.txt'));assert len(jj)==12 and all(mt('commit.json')<f.stat().st_mtime<mt('ratings.lock') for f in jj)
    assert set(js('ratings.lock')['files'])=={'commit.json',*(p.name for p in jj)}
    print('Judge files by mtime:',*[p.stem for p in sorted(jj,key=lambda p:p.stat().st_mtime)])
    print('judge02.txt mtime after judge04.txt consistent with documented blind ID 113 prefix edit; no pre-edit contents certified. Commitments support chronology, not a proof of nonaccess.')
    manifest=js('commit.json'); assert sha(V/'key.json')==manifest['key_sha'] and manifest['key_sha'] in OUT
    assert sha(F)==manifest['weights']=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    for txt in [OUT,ORIG]:assert txt.count(sha(F))>=2
    assert ORIG.rstrip().endswith('DONE') and 'pointer on : 8 of 8 poems OK' in ORIG and 'pointer off: 24 of 24 poems OK' in ORIG
    print('Verified live and archived hashes: model',sha(F),'key',manifest['key_sha'])
    for fn in ['PREREG.md','blind.py','blind.txt','guess.txt','brief.md','index_line.txt','analyze.py','output.txt','verify.py','ADDENDUM.md','paired.tsv','delivery.tsv','consensus-scrolls.txt','poem.txt']:
        if fn in ['paired.tsv','delivery.tsv','consensus-scrolls.txt','poem.txt']:assert sha(V/fn) in OUT
        print('Reread SHA256',fn,sha(V/fn))
    assert sha(V/'output.txt') in get(V/'verify.txt')
    key=js('key.json')
    files={'ratings.txt','ratings2.txt','sheet.txt','sheet2.txt','output.txt'}
    assert set(key['hashes'])==files
    for n in sorted(files):
        digest=sha(D/n);assert digest==key['hashes'][n] and digest in OUT
        if n!='output.txt':assert digest in ORIG and digest in get(D/'PREREG.md')
        print('D35 SHA256',n,digest)
    assert 'Opus 5.6' in get(D/'PREREG.md') and '玉 as a thing or a name counts for jade' in ' '.join(get(D/'PREREG.md').split())
    return key

@dataclass
class Reading:
    rid:str
    text:str
    old:tuple
    slots:dict=field(default_factory=dict)
    new:tuple=None
    serial:int=None
    @property
    def sheet(self):return int(self.rid[0])

def primary():
    db={}; lookup={}
    for sheet,suffix in enumerate(['','2'],1):
        texts=[s.split() for s in get(D/f'sheet{suffix}.txt').splitlines() if s]
        scores=get(D/f'ratings{suffix}.txt').split()
        assert scores==sum((get(D/f'ratings{suffix}-{k}.txt').split() for k in range(1,6)),[])
        assert len(scores)==4*len(texts)
        for k,(idx,text) in enumerate(texts):
            i,grade,prefix,tags=scores[k*4:k*4+4]
            assert str(k+1)==i==idx and text.startswith(prefix) and len(prefix)==2 and (sheet,text) not in lookup
            assert grade in {'0','1','2'} and (tags=='-' or set(tags)<=set(LET))
            rid=f'{sheet}.{idx}'
            db[rid]=lookup[sheet,text]=Reading(rid,text,(int(grade),tags))
        print('D35 sheet',sheet,'matched original ratings parts and IDs',len(texts))
    arms={}
    for title,block in re.findall(r'^ALL PICKS — (\w+),[^\n]+\n=+\n([^\n]+(?:\n +[^\n]+)*)',ORIG,re.M):
        assert title not in arms
        arms[title]=a={t:[] for t in SETS[title]}
        sh=2 if title[0]=='R' else 1
        for line in block.splitlines():
            words=line.split(); j=next(k for k,w in enumerate(words) if w.isdigit())
            t=REV[' '.join(words[:j])];r=int(words[j]);assert r==len(a[t])+1
            if words[-1]=='empty':
                assert words[j+1]=='to';a[t] += [None]*(int(words[-2])+1-r);continue
            n,letters,score,x = words[j+1:j+5];obj=lookup[sh,x]
            assert int(n)==obj.old[0] and sorted(letters)==sorted(obj.old[1]);slot=(title,t,r)
            assert slot not in obj.slots
            obj.slots[slot]=float(score);a[t].append(obj)
        assert all(len(v)==(60 if title=='BOOK' else 20) for v in a.values())
    assert list(arms)==list(SETS) and len(db)==1107 and all(x.slots for x in db.values())
    n=sum(len(z.slots) for z in db.values());assert n==1270
    gaps=[(a,t,j) for a,ts in arms.items() for t,vs in ts.items() for j,r in enumerate(vs,1) if r is None]
    assert gaps==[(a,'h',i) for a in ['ON5','R1'] for i in range(16,21)]
    print('All D35 ALL PICKS marks, texts and ranks agree with original sources. Filled',n,'of',n+len(gaps),'gaps',gaps)
    return db,arms,gaps

def replay(key,db,gaps):
    assert set(key['recs'])==set(db) and key['empties']==[list(x) for x in gaps]
    for rid,r in db.items():
        assert key['recs'][rid]==dict(sheet=r.sheet,id=int(rid[2:]),text=r.text,old=list(r.old),picks=[[*s,y] for s,y in r.slots.items()])
    rand=random.Random(key['seed']); seq=list(db);rand.shuffle(seq)
    ids=rand.sample(seq[:400],60); L=len(seq)+len(ids)
    controls=dict(zip(sorted(rand.sample(range(L-400,L),len(ids))),ids))
    rows=[db[rid] for rid in seq];norep=iter(seq)
    allids=[(controls[i],True) if i in controls else (next(norep),False) for i in range(L)]
    assert [list(x) for x in allids]==key['rows']
    blind=get(V/'blind.txt').splitlines();tokens=[]
    for q,f in enumerate(sorted(V.glob('judge??.txt'))):
        items=get(f).split();assert len(items)==min(100,L-q*100);tokens+=items
    assert len(tokens)==js('ratings.lock')['count']==L
    rechecks=[]
    for i,((rid,again),stim,tok) in enumerate(zip(allids,blind,tokens,strict=True),1):
        rec=db[rid];assert stim==f'{i} {rec.text}' and tok[:2]==rec.text[:2]
        assert re.fullmatch(r'[\u3400-\u9fff]{4,7}[。？！ ，][\u3400-\u9fff]{4,7}[。？！]',rec.text)
        grade,tags=int(tok[2]),tok[3:];assert grade in (0,1,2) and tags and (tags=='-' or set(tags)<=set(LET)) and len(tags)==len(set(tags))
        if again:
            assert rec.serial<=400 and i>L-400
            rechecks.append((rec.new,(grade,tags)))
        else:
            assert rec.new is None
            rec.new=(grade,tags);rec.serial=i
        if i==113:assert tok=='你也0hg'
    assert len(rows)==len(db) and len(rechecks)==60
    print('Shuffle and all label-stripped IDs/texts replay exactly, seed',key['seed'],'| sealed',L,'main',len(rows),'rechecks',len(rechecks),'distinct',len(set(x.text for x in rows)))
    for r,s in zip(rows,tabs('paired.tsv'),strict=True):
        assert s==[str(r.serial),*r.rid.split('.'),r.text,str(r.old[0]),r.old[1],str(r.new[0]),r.new[1],';'.join(':'.join(map(str,k)) for k in r.slots)]
    print('paired.tsv exact incl every grade, tag and slot')
    def side(arms):return {r.text for r in rows if {x[0] for x in r.slots}.intersection(arms)}
    f=side({'OFF6','OFF5','R2'});o=side({'ON6','ON5','R1'})
    test=[(x,'f') for x in rand.sample(sorted(f-o),50)]+[(x,'o') for x in rand.sample(sorted(o-f),50)]
    rand.shuffle(test)
    assert [list(z) for z in test]==key['guesses'] and len(set(x for x,k in test))==100
    assert get(V/'guess.txt').splitlines()==[f'{i} {x}' for i,(x,k) in enumerate(test,1)]
    answers=''.join(get(V/'guess-calls.txt').split());assert len(answers)==js('all.lock')['guesses']==100 and set(answers)==set('fo')
    print('Guess pool exclusive OFF',len(f-o),'ON',len(o-f),'shared excluded',len(f&o),'sample 50+50 unique by exact text')
    return rows,rechecks,Counter((t,y) for (_,t),y in zip(test,answers,strict=True))

def read_shortlist(p):
    out=[];counts={}
    for s in get(p).splitlines()[1:]:
        if s.startswith('#'):
            label,n=re.fullmatch('# (.+) \\((\\d+)\\)',s).groups();t=REV[label];counts[t]=int(n)
        elif s:out.append((t,s))
    assert Counter(k for k,x in out)==counts and list(counts)==list(LET)
    return out

def delivery(rows,arms):
    byx=defaultdict(list)
    for r in rows:byx[r.text].append(r)
    oldcut=read_shortlist(D/'good-scrolls.txt');newcut=read_shortlist(V/'consensus-scrolls.txt')
    # Redo D35 editorial line-dedup pass starting with highest-priority arms.
    assert all(len({r.old for r in v})==1 for v in byx.values())
    used=set();picked=[]
    for a in ['R3','R2','OFF6','OFF5']:
        for t,seq in arms[a].items():
            for r in seq:
                if not r or r.old[0]!=2 or t not in r.old[1]:continue
                lines=set(re.findall('[^，。？！]+',r.text));assert len(lines)==2
                if not lines & used:used |= lines;picked.append((t,r.text))
    assert sorted(picked,key=lambda z:LET.index(z[0]))==oldcut and len(oldcut)==273
    keep=[]; miss=Counter();bytheme=Counter();theme_losses=[]
    for (t,x),data in zip(oldcut,tabs('delivery.tsv'),strict=True):
        rr=byx[x]; assert all(r.old[0]==2 and t in r.old[1] for r in rr)
        ok=all(y.new[0]==2 for y in rr); hit=all(t in y.new[1] for y in rr)
        k='keep' if ok and hit else 'both' if not ok and not hit else 'sense' if not ok else 'theme'
        assert data==[LAB[t],x,','.join(str(y.serial) for y in rr),','.join(number(y.new) for y in rr),k]
        if k=='keep':keep.append((t,x))
        else:miss[k]+=1
        if not hit:bytheme[t]+=1;theme_losses.append(x)
    assert keep==newcut and len(keep)==191 and miss=={'sense':75,'theme':6,'both':1} and bytheme=={'j':7}
    assert sha(D/'good-scrolls.txt') in OUT
    print('Shortlist D35 -> consensus exact (order, wording, grades, targets, every TSV field):',f'{len(keep)}/{len(oldcut)}','omitted',sum(miss.values()),dict(miss),'theme losses',dict(bytheme),theme_losses)
    print('Source convention: 玉 as a thing or a name counts for jade; new PREREG excludes obvious personal names.')
    for text,original,new in [('我的玉兒，你還在嗎？',(2,'j'),(2,'-')),('花開的酒。我記得你。',(2,'gl'),(1,'gl'))]:
        rec,=byx[text];assert rec.old==original and rec.new==new and text in BRIEF and text in OUT
        print('Example',rec.serial,text,rec.rid,rec.old,rec.new)
    # Check explicit mechanical facets; do not infer an objective judgement of sense.
    fragments=[r for r in rows if set(re.findall('[^，。？！]+',r.text))&{'你的時候','我的時候'}]
    winter=[r for r in rows if '冬月' in r.text];assert all(r.new[0]<2 for r in fragments) and all(set('cm')<=set(r.new[1]) for r in winter)
    print('Rubric spot checks: standalone fragment cap',len(fragments),'冬月 dual tag',len(winter),'all hold. Not a third reader.')
    print('First three readiness reversals per direction (by original blind serial):')
    for src in [2,1]:
        z=[r for r in rows if r.old[0]==src and ((r.new[0]==2)!=(src==2))][:3]
        for r in z:
            s=f'blind {r.serial} {r.text} old {list(r.old)} new {list(r.new)}';assert s in OUT;print(s)
