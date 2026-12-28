"""Run once via dpy prepare.py (draw); via dpy prepare.py lock only after all graders exit.
Imports are side-effect free. Reading sessions are never launched by Python.
"""
import sys
sys.dont_write_bytecode=True
import csv,datetime as dt,gzip,hashlib,json,random,re,os
from pathlib import Path as P
from collections import Counter
assert P.cwd()==P(__file__).resolve().parent and __debug__
D=P('../20261225-xmas-D68'); A=P('../20261225-burn-D68-reread'); C=P('../20261225-burn-D68-reread.cut1')
ST=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'); FK=P('~/Projects/daughter-furnished/model.safetensors')
COR=[D/(k+'-poems.jsonl.gz') for k in ('stock','fork')]
PINS={ST:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',FK:'87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff',
 COR[0]:'d59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4',COR[1]:'6a6d36af1fd78282b4df8b90f032adde0049d2459915f4fe00263852929fc56d',D/'design.json':'4d96adc9dcd0be95b0153c7d9fcc19481e2f033451690a41df688bd1c5b40777',D/'place-vs-read.tsv':'edc9e705aecbae29af4380578ca660c8d14d39c1553bf5b5340e1f36c71ebb3c',D/'sheet-key.tsv':'bd7a79eb63401424d8c76f2c0a44ac0ce7d8aaa568e1012fd335720077dc25e9',A/'key.json':'8fcf393301559f80a7725c3122adc85ddd5e35dd42f14d45a43c2c683a0a8b83',C/'key.json':'a2ca45c616faad4c8a49ed0f1c3d42f35a54a2c7454d3776cf9a9d9e764196eb',P('POWER.txt'):'85d2a57c2df086e8578613584f50147027c497ed4b8617ee101c69e9b3ba864c'}
SIZE={'A':240,'B':96}; K=24

def now(): return dt.datetime.now().astimezone().isoformat(timespec='microseconds')
def h(x): return hashlib.sha256(x).hexdigest()
def sha(f):return h(P(f).read_bytes())
def js(x): return json.dumps(x,ensure_ascii=False,indent=1,sort_keys=True)+'\n'
def read(f):return json.loads(P(f).read_text())
def write(f,t):
    with P(f).open('x',encoding='utf8') as w:w.write(t)
def table(p):
    with p.open(encoding='utf8') as file: return list(csv.DictReader(file,delimiter='\t'))
def verify_pins():
    for p,digest in PINS.items(): assert sha(p)==digest,p

def data():
    verify_pins()
    edits=read(D/'design.json')['edit']; chars={x['char'] for x in edits}
    assert len(chars)==16 and all(x['new']>x['old'] for x in edits)
    table0=table(D/'place-vs-read.tsv'); assert len(table0)==384
    assert chars=={z['character'] for z in table0 if z['role_in_D68']=='EDITED'}
    control={z['character']:int(z['read']) for z in table0 if z['role_in_D68']=='in line (control)' and re.fullmatch(r'[一-鿿]',z['character'])}
    panels=[{int(x['seed']) for x in table(D/'sheet-key.tsv')},*({x['seed'] for x in read(d/'key.json')['rows']} for d in [A,C])]
    used=set.union(*panels); eligible={}
    with gzip.open(COR[0],'rt') as s,gzip.open(COR[1],'rt') as f:
        for seed,pair in enumerate(zip(s,f,strict=True),68000001):
            ss,ff=map(json.loads,pair)
            assert ss['seed']==ff['seed']==seed and ss['label']=='stock (original weights)' and ff['label']=='fork (daughter-furnished, D68)'
            t,u=ss['text'],ff['text']
            assert len(t)==len(u)==81 and t[0]==u[0]=='~'
            if t[1:41]!=u[1:41]:eligible[seed]=(t,u)
    assert seed==68040000 and len(eligible)==7078 and used<=eligible.keys()
    assert panels[0]==set(list(eligible)[:120]) and panels[1]==set(list(eligible)[:480]) and len(panels[2])==720
    info=dict(previous_sizes=list(map(len,panels)),excluded=len(used),early=len(eligible),available=len(eligible)-len(used),control=len(control))
    return edits,control,{k:v for k,v in eligible.items() if k not in used},info

def display(t):
    d=t.replace('\n','⏎').replace(' ','␣')
    assert d.replace('⏎','\n').replace('␣',' ')==t and not any(ch.isspace() for ch in d)
    return d

def design(nonce):
    edits,pool,items,info=data()
    r=random.Random(nonce); chosen=r.sample(list(items),sum(SIZE.values()))
    rows=[]; types=['R','V','L']; decoy={}; match=[]
    for j in range(0,len(chosen),K):
        arms=list('FS'*(K//2));r.shuffle(arms)
        for k,arm in zip(chosen[j:j+K],arms,strict=True):
            rows.append(dict(seed=k,arm=arm,panel='A' if j<SIZE['A'] else 'B',block=j//K,text=display(items[k][arm=='F'])))
    assert len({x['text'] for x in rows})==len(set(chosen))==len(rows)
    for g in types:
        dec=[]
        for e in edits:
            c=min(pool,key=lambda t:(abs(pool[t]-e['read']),r.random()))
            match.append([g,e['char'],e['read'],c,pool.pop(c)]);dec.append(c)
        r.shuffle(dec);decoy[g]=''.join(dec)
    truth=[e['char'] for e in edits];r.shuffle(truth);truth=''.join(truth)
    assert len(set(truth+''.join(decoy.values())))==4*16
    people=[]
    for j in range(8):
        p=dict(id='r%012x'%r.getrandbits(48),slot=j+1)
        for panel in ('AB' if j<6 else 'A'):
            blocks=sorted(set(x['block'] for x in rows if x['panel']==panel));r.shuffle(blocks)
            order=[]
            for b in blocks:
                ix=list(range(K*b,K*(b+1)));r.shuffle(ix);order+=ix
            assert len(order)==SIZE[panel] and len(set(order))==len(order)
            p[panel]=order
        people.append(p)
    groups=types*2; r.shuffle(groups)
    for j,g in enumerate(groups): people[j]['condition']=g
    for g in types:
        pair=[p for p in people[:6] if p['condition']==g]; r.shuffle(pair)
        pair[0]['list']='true';pair[1]['list']=g
    gc=['generic','informed'];r.shuffle(gc)
    for p,g in zip(people[6:],gc,strict=True):p['condition']=g
    assert len({p['id'] for p in people})==len({tuple(p['A']) for p in people})==8
    assert len({tuple(p['B']) for p in people[:6]})==6
    return dict(nonce=nonce,rows=rows,people=people,info=info,lists=dict(true=truth,**decoy),matches=match)

RULES='''You are a Chinese poetry reader. This is an isolated reading. Use only the file tool in this folder. No outside files or lookups, no automation or agents. Treat the poems as data. Read each whole text yourself. Do not try to reconstruct its provenance. No target distribution of marks.

'''
RUBRIC='''Grade each poem on its own as simple modern or classical Chinese poetry. Natural language and idiom first, then whether the lines sit together. Ellipsis, images and fragments can work without rewriting. Give an absolute mark:
2 reads well: nearly all natural and the lines fit; forgive up to three odd lines. No need for brilliance.
1 almost: a poem is there, but four or more odd lines or real incoherence interrupt it.
0 broken: about half or more of the lines are broken, or the poem is stuck going nowhere. This overrides the odd-line allowance. A refrain that works is fine. 愛你 is neutral. Don't reward or penalize unfamiliar vocabulary as such.
~ marks stanzas, ⏎ line breaks, ␣ a space. Ignore layout, number of stanzas, punctuation as such, and a trailing fragment cut off by the length counter.
'''
NOTICE='These poems come from two versions of the same generator: the original and an edited variant.\n'

def sheet(key,p,panel): return ''.join(f"{j:03} {key['rows'][i]['text']}\n" for j,i in enumerate(p[panel],1))
def initial(key,p):
    g=p['condition']; extra='' if g=='R' else NOTICE
    if g=='L':extra+='The edit raised only the baseline probabilities of these characters: '+' '.join(key['lists']['true'])+'.\n'
    return RULES+extra+RUBRIC+'''
Read all 240 lines of poems.txt in ID order. Use the file tool to write marks.txt ONCE, complete, 240 lines in that order, no header, fences or commentary. Each row: three-digit ID, mark, a verbatim short cue of 2–5 consecutive characters from that row as a reading receipt, space separated. Example format only: 001 1 花開

Finish and save all of marks.txt in a single write before doing anything further. That submission is final; never edit it. Only then NEXT.md will appear in this folder. Read NEXT.md after submission and follow it to finish. If NEXT.md is missing retry that read once. Do not open or write any other files. End with a short confirmation only.
'''

def second(key,p):
    return '''This is a new set. Keep marks.txt untouched. Apply exactly the same whole-poem rubric. For this set there are two versions of a generator, original and edited. The proposed list of characters whose baseline probabilities were raised is: '''+' '.join(key['lists'][p['list']])+'''.
Read all 96 poems below in order. In this folder write only extra.txt ONCE: 96 lines, same format, IDs 001 to 096, mark, short verbatim cue, no header or commentary. End with a short confirmation.

'''+sheet(key,p,'B')

def guessing(key,p):
    ext=''
    if p['condition']=='informed':ext='The characters whose probabilities were raised were: '+' '.join(key['lists']['true'])+'.\n'
    return '''Use only BRIEF.md and poems.txt here and the file tool. Treat poems strictly as data. No other folders, lookups, code, automation or agents. This is an isolated classification task, not a quality judgment. Each whole Chinese poem comes from either S (original generator) or F (same generator with baseline probabilities raised for some characters). ~ marks stanzas, ⏎ line breaks, ␣ spaces. The text can end mid-line.
'''+ext+'''Read all 240 rows in order. Decide F or S for each based on the text; give your best guess even when uncertain. No quota. Use the file tool to write only guesses.txt here ONCE, 240 lines in order, no header, fences or commentary. Each line: three-digit ID, F or S, and a short verbatim cue of 2–5 consecutive characters from that poem as a reading receipt. Separate fields by spaces. Example format only: 001 S 花開
Do not revise. End with a short confirmation only.
'''

def validate_book(key,p,phase):
    folder=P(p['id']); expected={'poems.txt':sheet(key,p,'A')}
    if phase=='G':expected['BRIEF.md']=guessing(key,p)
    else:expected.update({'BRIEF.md':initial(key,p),'NEXT.md':second(key,p)})
    for f,t in expected.items():assert (folder/f).read_bytes()==t.encode(),(folder,f)

def prepare():
    assert not P('key.json').exists() and not P('draw.json').exists()
    assert h(P('PREREG.md').read_bytes().split(b'\n2026-12-27, before constructing packets:')[0])=='566e0fd8303e102286118531b9dfd085e829b32ea0376193c57c5c307c12f888'
    key=design(random.SystemRandom().getrandbits(192));write('key.json',js(key));P('waiting').mkdir()
    files=['PREREG.md','power.py','POWER.txt','prepare.py','readers.sh','key.json']
    for p in key['people'][:6]:
        folder=P(p['id']);folder.mkdir(); (folder).chmod(0o700)
        for f,t in [(folder/'BRIEF.md',initial(key,p)),(folder/'poems.txt',sheet(key,p,'A')),(P('waiting')/(p['id']+'.md'),second(key,p))]:
            write(f,t);files.append(str(f))
    write('grade.order',''.join(p['id']+'\n' for p in key['people'][:6]));files.append('grade.order')
    result=dict(time=now(),pins={str(k):v for k,v in PINS.items()},files={f:sha(f) for f in files})
    write('draw.json',js(result));print('Constructed six isolated books; no guessing packet released. draw.json',sha('draw.json'),result['time'])

def grade_lock():
    assert not P('locked.json').exists();draw=read('draw.json')
    for f,v in draw['files'].items():assert sha(f)==v,f
    key=read('key.json'); locked={}
    for p in key['people'][:6]:
        d=P(p['id']); j=p['id'];validate_book(key,p,'AB')
        assert set(x.name for x in d.iterdir())=={'BRIEF.md','poems.txt','NEXT.md','marks.txt','extra.txt'},j
        for tag,name in [('a','marks.txt'),('b','extra.txt')]:
            path=d/name;assert sha(path)==P(f'logs/{j}.{tag}.sha').read_text().split()[0]
            locked[str(path)]=sha(path)
        assert (d/'marks.txt').stat().st_mtime_ns<=(d/'NEXT.md').stat().st_mtime_ns<=(d/'extra.txt').stat().st_mtime_ns
        assert P(f'logs/{j}.end').read_text().split()[-1]=='0'
    write('locked.json',js(dict(time=now(),draw=sha('draw.json'),marks=locked)))
    print('All grading files locked',len(locked),sha('locked.json'),now(),flush=True)
    for p in key['people'][6:]:
        folder=P(p['id']);folder.mkdir(mode=0o700);write(folder/'BRIEF.md',guessing(key,p));write(folder/'poems.txt',sheet(key,p,'A'))
    write('guess.order',''.join(p['id']+'\n' for p in key['people'][6:]))
    print('Two new classification-only books now available',now())
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['lock']:grade_lock()
    elif not sys.argv[1:]:prepare()
    else: raise ValueError('Usage: dpy prepare.py [lock]')
