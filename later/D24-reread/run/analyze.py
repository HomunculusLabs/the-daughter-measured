"""D24 reread. Run via dpy, from the run dir. No model generation for study items.
Order: prepare; write singletons s01..s12; seal-s; write p01,g01,...,p12,g12;
seal-p; unblind. 'unblind' can be replayed against the saved commitments.
Hand score formats: id grade cue; id side reason strength cue; 15 guesses/block.
The sheets are immutable; current shuffling is recorded rather than predictable.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, random, json, re, datetime, io
from contextlib import redirect_stdout

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE and __debug__
OLD = HERE.parent / '20261224-wave3-D24'
W = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
ARCHIVE = '47df1a8f55db524f22aabfa16186b8e5b18010a50bfdecff414488de7018ea8d'
PR = '64aa88bbfebcc288b7ec3a17cef5829546f159ce0b17005365501cb4d9fea758'
WEIGHTS = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
KEY = 'key.json'
SID = range(1,361)
PID = range(1,181)
BLOCKS = range(1,13)

def strhash(s): return hashlib.sha256(s.encode()).hexdigest()
def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def now(): return datetime.datetime.now().astimezone().isoformat()
def js(d): return json.dumps(d,ensure_ascii=False,sort_keys=True,indent=1)+'\n'
def read(f): return Path(f).read_text(encoding='utf8')
def create(f,s):
    with Path(f).open('x',encoding='utf8') as h: h.write(s)

def original():
    # D24 sheet1 encoding from make_sheet1, not the ratings. No execution of old scripts.
    import torch
    torch.set_num_threads(1)
    assert digest(OLD/'sheet1.txt')==ARCHIVE
    blocks=read(OLD/'sheet1.txt').split('\n\n')
    assert len(blocks)==181 and blocks.pop()==''
    g=torch.Generator().manual_seed(240024)
    indices=torch.randperm(180,generator=g).tolist()
    first=torch.randint(0,2,(180,),generator=g).tolist()
    letters='abcdefghjkmnpqrstuvwxyz'
    tags=[x+y for x in letters for y in letters]
    tags=[tags[j] for j in torch.randperm(len(tags),generator=g).tolist()]
    rows={}
    for n,(block,i,f) in enumerate(zip(blocks,indices,first,strict=True),1):
        name,*poems=block.split('\n')
        assert name==f'#{n}' and len(poems)==2
        pairtags,txt=map(list,zip(*(p.split('  ',1) for p in poems)))
        assert pairtags==tags[2*n-2:2*n] and txt[0]!=txt[1]
        assert all(t.startswith('~') and len(t)==81 for t in txt)
        alt='ON' if i<120 else 'HOT'
        rows[n]=dict(old=n,seed=240001+i,alt=alt,arms=['OFF',alt] if f else [alt,'OFF'],tags=pairtags,text=txt)
    return rows

def prepare():
    assert not Path(KEY).exists() and digest('PREREG.md')==PR and digest(W)==WEIGHTS
    old=original()
    g=random.SystemRandom()
    # Singles: conceal sibling, original pair id, arm and order. One from each seed per half.
    first={n:g.randrange(2) for n in PID}
    idx={}; singles=[]
    for half in [0,1]:
        ids=list(PID); g.shuffle(ids)
        for n in ids:
            i=first[n]^half
            k=len(singles)+1
            idx[n,i]=k
            singles.append(f'{k:03d} {old[n]["text"][i]}\n')
    # Independent order and sides for the paired task.
    ids=list(PID); g.shuffle(ids)
    pairs=[]; mapping=[]
    for j,n in enumerate(ids,1):
        o=old[n]; side=g.randrange(2); order=[side,1-side]
        a,b=[o['text'][i] for i in order]
        pairs.append(f'{j:03d} A {a}\n{j:03d} B {b}\n')
        mapping.append(dict(pair=j,old=n,seed=o['seed'],alt=o['alt'],src_sides=order,
                            arms=[o['arms'][i] for i in order],sids=[idx[n,i] for i in order]))
    blob=js(mapping)
    receipt=dict(time=now(),archive=ARCHIVE,prereg=PR,weight_start=digest(W),script=digest('analyze.py'),
                 key_commit=strhash(blob),singles=strhash(''.join(singles)),pairs=strhash(''.join(pairs)))
    create(KEY,blob)  # never reopen, not even for hashing, until all grading files are sealed
    create('singles.txt',''.join(singles)); create('pairs.txt',''.join(pairs))
    create('prepared.json',js(receipt)); print('Masked material prepared, original tags verified.',js(receipt))

def blind_material(paired=False):
    c=json.loads(read('prepared.json'))
    assert c['prereg']==digest('PREREG.md')==PR and c['singles']==digest('singles.txt')
    S={}; P={}
    for i,r in zip(SID,read('singles.txt').splitlines(),strict=True):
        n,t=r.split(' ',1); assert int(n)==i; S[i]=t
    if paired:
        assert c['pairs']==digest('pairs.txt')
        ll=read('pairs.txt').splitlines(); assert len(ll)==360
        for j in PID:
            P[j]=[]
            for a,r in zip('AB',ll[2*j-2:2*j],strict=True):
                n,b,t=r.split(' ',2); assert int(n)==j and b==a; P[j].append(t)
    return S,P

def scores(paired=False):
    S,P=blind_material(paired)
    sr={}; pr={}; gr={}; sh={}; ph={}
    for b in BLOCKS:
        sf=f's{b:02}.txt'; sh[sf]=digest(sf)
        for j,r in enumerate(read(sf).splitlines(),30*(b-1)+1):
            n,m,c=r.split(); assert int(n)==j and j not in sr and m in ('0','1','2') and len(c)>=2, (sf,j)
            assert c in S[j], ('singleton cue',j)
            sr[j]=(int(m),c)
        assert len(sr)==30*b
        if paired:
            pf=f'p{b:02}.txt'; gf=f'g{b:02}.txt'; ph[pf]=digest(pf); ph[gf]=digest(gf)
            assert Path(pf).stat().st_mtime_ns<=Path(gf).stat().st_mtime_ns
            for j,r in enumerate(read(pf).splitlines(),15*(b-1)+1):
                n,a,w,z,c=r.split(); assert int(n)==j and j not in pr and a in ('A','B') and w in ('s','r','h') and z in ('c','l'), (pf,j)
                assert len(c)>=2 and any(c in t for t in P[j]), ('pair cue',j)
                pr[j]=('AB'.index(a),w,z,c)
            assert len(pr)==15*b
            guesses=''.join(read(gf).split()); assert len(guesses)==15 and set(guesses)<=set('AB'), gf
            gr.update({j:'AB'.index(v) for j,v in enumerate(guesses,15*(b-1)+1)})
    return sr,pr,gr,sh,ph

def seal(paired):
    sr,pr,gr,sh,ph=scores(paired)
    if paired:
        assert json.loads(read('seal-s.json'))['files']==sh
        assert len(pr)==len(gr)==180
    else:
        assert not any(Path(f'p{b:02}.txt').exists() for b in BLOCKS)
    receipt=dict(time=now(),files=ph if paired else sh,prepared=digest('prepared.json'))
    if paired: receipt['previous']=digest('seal-s.json')
    out='seal-p.json' if paired else 'seal-s.json'; create(out,js(receipt))
    print(now(),'complete, all cues valid',len(sr),len(pr),len(gr),out,digest(out))

def oldratings(old):
    def table(f):
        rows=[r.split() for r in read(OLD/f).splitlines() if r.strip()]; assert len(rows)==180
        d={int(n):v for n,*v in rows}; assert sorted(d)==list(PID); return d
    ratings=table('ratings1.txt'); guesses=table('guess1.txt')
    for n,o in old.items():
        win,ma,mb,reason=ratings[n]; guess,=guesses[n]
        o['pref']=None if win=='=' else o['arms'][o['tags'].index(win)]=='OFF'
        o['guess']=o['arms'][o['tags'].index(guess)]=='OFF'
        o['marks']=dict(zip(o['arms'],[int(ma),int(mb)])); o['reason']=reason
        assert all(v in range(3) for v in o['marks'].values())
    m=[r for r in old.values() if r['alt']=='ON']
    assert len(m)==120 and sum(t['pref'] is True for t in m)==75 and sum(t['guess'] for t in m)==112
    assert [sum(t['marks'][a]==2 for t in m) for a in ['OFF','ON']]==[59,40]

def unblind():
    # NO key read or original ratings read above this gate.
    s=json.loads(read('seal-s.json')); p=json.loads(read('seal-p.json'))
    sr,pr,gr,sh,ph=scores(True)
    assert s['files']==sh and p['files']==ph and p['previous']==digest('seal-s.json')
    assert s['prepared']==p['prepared']==digest('prepared.json')
    c=json.loads(read('prepared.json')); S,P=blind_material(True)
    assert c['key_commit']==digest(KEY)
    key=json.loads(read(KEY)); old=original()
    assert sorted(k['old'] for k in key)==list(PID) and sorted(i for k in key for i in k['sids'])==list(SID)
    for j,k in zip(PID,key,strict=True):
        o=old[k['old']]
        assert k['pair']==j and k['seed']==o['seed'] and k['alt']==o['alt'] and sorted(k['src_sides'])==[0,1]
        assert sorted((i-1)//180 for i in k['sids'])==[0,1]
        for d,i in enumerate(k['src_sides']):
            assert k['arms'][d]==o['arms'][i] and P[j][d]==S[k['sids'][d]]==o['text'][i]
    oldratings(old)
    print('D24-reread | Astra / D24 original Opus | 20261225-burn-D24-reread | source runs/20261224-wave3-D24')
    print('All original shuffle tags checked; anchor 75/120 OFF, 59 vs 40 grade 2; guesses 112/120 PASS.')
    print('Mapping PASS: 360/360 text matches in each presentation; 180/180 pairs; 360 individual grades, 180 choices and 180 guesses committed before unblind.')
    print('Bare ~ + 80 chars; matched 240001–240120 OFF vs ON at 0.85; heat 240121–240180 OFF 0.85 vs HOT 1.0.')
    print(read('prepared.json'),end='')
    for f in ('PREREG.md','analyze.py','readout.py','prepared.json','seal-s.json','seal-p.json',KEY,OLD/'sheet1.txt',OLD/'ratings1.txt',OLD/'guess1.txt'):
        print(str(Path(f).name),digest(f))
    print('Seals',s['time'],p['time'],'unchanged. 12 preference blocks of 15, each on disk before its guesses.')
    from readout import report
    report(key,old,sr,pr,gr,P)
    # Separate ritual, never included in analysis. Disable pyc writes outside the run.
    sys.path.insert(0,str(HERE.parents[1]/'tools'))
    from common import load,poem
    import torch
    with torch.no_grad(): text=poem(load(threads=1),20261225)
    if Path('poem.txt').exists(): assert read('poem.txt')==text+'\n'
    else: create('poem.txt',text+'\n')
    assert digest(W)==c['weight_start']==WEIGHTS and digest('PREREG.md')==PR
    print('weights end sha256',digest(W),'PASS | PREREG unchanged PASS')
    print('Ritual ONLY: stock, ~, 80, temp 0.85, seed 20261225, threads=1 | poem.txt',digest('poem.txt'))
    print(text)

if __name__=='__main__':
    arg,=sys.argv[1:]
    if arg=='prepare': prepare()
    elif arg=='seal-s': seal(False)
    elif arg=='seal-p': seal(True)
    elif arg=='unblind':
        buffer=io.StringIO()
        with redirect_stdout(buffer): unblind()
        content=buffer.getvalue()
        if Path('output.txt').exists(): assert read('output.txt')==content, 'replay differs'
        else: create('output.txt',content)
        print(content,end='')
    else: raise ValueError(arg)
