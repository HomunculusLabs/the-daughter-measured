"""D35-reread. dpy blind.py prepare | check | seal | lock. No reads of key here."""
import sys
sys.dont_write_bytecode=True
import re, json, random, secrets, hashlib, datetime as dt
from pathlib import Path as P
from collections import defaultdict
SRC=P('../20261224-wave4-D35')
W=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
WSHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
LETTERS='mwgclsujthr'
THEMES=dict(zip('moon|water|garden|winter|lamp and wine|clothes|music|jade and gold|letters|home|road'.split('|'),LETTERS,strict=True))
ARMS={'OFF6':LETTERS[:6],'ON6':LETTERS[:6],'OFF5':LETTERS[6:],'ON5':LETTERS[6:],'HALF6':LETTERS[:6],'BOOK':'-','R1':LETTERS,'R2':LETTERS,'R3':LETTERS}
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def put(p,body):
    with P(p).open('x',encoding='utf8') as f: f.write(body)
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,indent=1)+'\n'
def now():return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def get(p):return P(p).read_text(encoding='utf8')
def read_sources():
    rec={}; by={}; paths=[]
    for s,z in enumerate(('','2'),1):
        sp,rp=[SRC/f'{n}{z}.txt' for n in ('sheet','ratings')];paths.extend([sp,rp])
        items=[r.split() for r in get(sp).splitlines() if r.strip()]
        grades={int(i):(int(n),h,t) for i,n,h,t in [r.split() for r in get(rp).splitlines() if r.strip()]}
        assert len(grades)==len(items)==[527,580][s-1]
        for j,(i,x) in enumerate(items,1):
            assert int(i)==j and (s,x) not in by
            n,h,t=grades[j];assert h==x[:2] and n in (0,1,2) and (t=='-' or set(t)<=set(LETTERS))
            rid=f'{s}.{j}'; by[s,x]=rid
            rec[rid]=dict(sheet=s,id=j,text=x,old=[n,t],picks=[])
    paths.append(SRC/'output.txt'); a=None; slots={}; empties=[]; headers=[]
    for row in get(paths[-1]).splitlines():
        if row.startswith('ALL PICKS — '):
            a=row.split(' — ')[1].split(',')[0]; assert a in ARMS;headers.append(a);continue
        if not a:continue
        if row.startswith('='): continue
        if not row.startswith('  '):a=None;continue
        m=re.fullmatch(r'  (.{14}) +(\d+) +([012]) +([a-z-]+) +([.\d]+) +(\S+)(?: +[012])?',row)
        e=re.fullmatch(r'  (.{14}) +(\d+) to (\d+) empty',row)
        if not m and not e:a=None;continue
        th=(m or e)[1].strip();t=THEMES[th] if th!='any' else '-'; assert t in ARMS[a]
        if e:
            for j in range(int(e[2]),int(e[3])+1):
                assert (a,t,j) not in slots;slots[a,t,j]=None;empties.append([a,t,j])
            continue
        j=int(m[2]);s=1+int(a.startswith('R'));rid=by[s,m[6]];r=rec[rid];n,k=r['old']
        assert n==int(m[3]) and set(k)==set(m[4]) and (a,t,j) not in slots
        r['picks'].append([a,t,j,float(m[5])]);slots[a,t,j]=rid
    assert headers==list(ARMS)
    assert all(r['picks'] for r in rec.values())
    assert set(slots)=={(a,t,i) for a,ts in ARMS.items() for t in ts for i in range(1,61 if a=='BOOK' else 21)}
    return rec,empties,{p.name:sha(p) for p in paths}
def draw(seed):
    rec,empties,hashes=read_sources()
    g=random.Random(seed); ids=list(rec);g.shuffle(ids)
    rows=[[k,False] for k in ids];extra=g.sample(ids[:400],60)
    for i,k in zip(sorted(g.sample(range(len(rows)+60-400,len(rows)+60),60)),extra,strict=True): rows.insert(i,[k,True])
    pools=[{r['text'] for r in rec.values() if any(p[0] in aa for p in r['picks'])} for aa in [('OFF6','OFF5','R2'),('ON6','ON5','R1')]]
    guesses=[(x,c) for j,c in enumerate('fo') for x in g.sample(sorted(pools[j]-pools[1-j]),50)]
    g.shuffle(guesses)
    key=dict(seed=seed,hashes=hashes,recs=rec,empties=empties,rows=rows,guesses=guesses)
    sheet=''.join(f"{j} {rec[k]['text']}\n" for j,(k,_) in enumerate(rows,1))
    guess=''.join(f'{j} {x}\n' for j,(x,_) in enumerate(guesses,1))
    return key,sheet,guess
def prepare():
    assert not P('key.json').exists();assert sha(W)==WSHA
    key,s,g=draw(secrets.randbits(128));blob=pack(key)
    put('key.json',blob);put('blind.txt',s);put('guess.txt',g)
    manifest=dict(time=now(),key_sha=hashlib.sha256(blob.encode()).hexdigest(),weights=sha(W),files={p:sha(p) for p in ('PREREG.md','blind.py','blind.txt','guess.txt')})
    put('commit.json',pack(manifest)); print('Blind material committed. Source row/slot validation passed.',len(s.splitlines()),'rows including 60 checks.'); print(pack(manifest))
def verify(obj):
    for k,h in obj['files'].items():assert sha(k)==h,k
def check(partial=False):
    verify(json.loads(get('commit.json')))
    items=[r.split()[1] for r in get('blind.txt').splitlines()];calls=[];files={}
    for i in range(0,len(items),100):
        name=f'judge{i//100+1:02d}.txt'
        if not P(name).exists() and partial:break
        block=items[i:i+100];tokens=get(name).split()
        if len(tokens)!=len(block):print('Length mismatch',name,len(tokens),len(block))
        for j,(tok,x) in enumerate(zip(tokens,block),i+1):
            if tok[:2]!=x[:2]:raise ValueError(f'row {j} head mismatch; token {tok} expected {x[:2]}')
            if not (len(tok)>=4 and tok[2] in '012' and (tok[3:]=='-' or set(tok[3:])<=set(LETTERS)) and len(set(tok[3:]))==len(tok[3:])):raise ValueError(f'format row {j} {tok}')
            calls.append([int(tok[2]),tok[3:]])
        assert len(tokens)==len(block);files[name]=sha(name)
    if not partial:assert len(calls)==len(items)
    return calls,files
def seal():
    calls,files=check(); files['commit.json']=sha('commit.json')
    put('ratings.lock',pack(dict(time=now(),files=files,count=len(calls))))
    print('All',len(calls),'ratings sealed. Now read guess.txt only, f=off, o=on.',sha('ratings.lock'))
def guesses():
    s=''.join(get('guess-calls.txt').split());assert len(s)==100 and set(s)<={'f','o'};return s
def lock():
    verify(json.loads(get('ratings.lock')));check();g=guesses()
    put('all.lock',pack(dict(time=now(),files={p:sha(p) for p in ('ratings.lock','guess-calls.txt')},guesses=len(g))))
    print('Sealed ratings and guesses. Unblinding permitted.',sha('all.lock'))
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':prepare()
    elif cmd=='check':print('Head and format checks passed through',len(check(True)[0]))
    elif cmd=='seal':seal()
    elif cmd=='lock':lock()
    else:raise ValueError(cmd)
