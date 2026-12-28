"""D178. From this run dir, use the campaign dpy prepare.py, once. No reader launch."""
import sys
sys.dont_write_bytecode = True
import datetime, hashlib, json, os, random, itertools, re
from pathlib import Path
from copy import copy
from collections import Counter

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '20261227-burn-D108'
OLDV = OLD.with_name(OLD.name+'-v')
CAMPAIGN = Path('dispatcher')
CARD = CAMPAIGN/'tasks/D178.md'
W = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
H = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PRE = '41e757d46a4a3af63e1f3b47d98938a9b789eb95771eea4f97a808113df972ec'
TASK = 'b8d5026aa6fd131e4c51ce49cd365ae8f551e788ae1175b6fe13bd396263fa45'
OM = 'cdc3d5de3f21af793afdfe538afe186a28d16901ee658231078aec812260d232'
OS = 'a200fd326601d35377c3faab297e3b852e67cf0f070762e54e08c3ae3a134ab1'
OL = 'b02d3dba999931aeea850809b8936eb23e2b0b98b25e798eb8037f1fd4507b56'
SEEDS = range(917802001,917802121)
ARMS = ('OFF','ON')
CONDITIONS = 'AGCU'
ALL = list(itertools.product(SEEDS,ARMS))
BOOKS = [c+str(i) for c in CONDITIONS for i in range(2)]

def stamp(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f): return Path(f).read_text(encoding='utf8')
def loadj(f): return json.loads(read(f))
def js(o): return json.dumps(o,ensure_ascii=False,sort_keys=True,indent=1)+'\n'
def create(f,t):
    with Path(f).open('x',encoding='utf8') as out: out.write(t)
def checkbase():
    assert __debug__ and HERE==Path.cwd()
    assert sha('PREREG.md')==PRE and sha(W)==H
    assert sha(OLD/'manifest.json')==OM and sha(OLD/'seal.json')==OS
    assert sha(OLD/'texts.json')==loadj(OLD/'manifest.json')['inputs']['texts.json']

def draw():
    sys.path.insert(0,str(HERE.parents[1]/'tools'))
    from common import load, WDIR
    import torch
    assert Path(WDIR)/'model.safetensors' == W
    on = load(threads=1)
    assert torch.get_num_threads()==1 and on.embed.device.type=='cpu' and '~' in on.id
    off = copy(on)
    def cut(x,name,index):
        z = on._scores(x,name,index)
        if name=='pointer': return torch.full_like(z,-torch.inf)
        return z
    off._scores = cut
    a,b = {},{}
    x=torch.tensor([on.encode('~我愛你。我愛你。')])
    with torch.no_grad():
        on.forward(x,a); off.forward(x,b)
    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a if k!='copy')
    assert a['copy'].sum()>0 and b['copy'].count_nonzero()==0
    def pair(seed):
        t={arm:m.generate('~',80,temperature=0.85,seed=seed).replace('\n','⏎') for arm,m in zip(ARMS,(off,on))}
        assert all(v.startswith('~') and len(v)==81 and '＊' not in v for v in t.values())
        return t
    old=loadj(OLD/'texts.json'); first=min(map(int,old))
    assert first==810812001 and pair(first)==old[str(first)]
    assert not set(SEEDS).intersection(map(int,old))
    print(stamp(),'D108 anchor and isolated pointer intervention passed. Generating fresh books.',flush=True)
    text={str(s):pair(s) for s in SEEDS}
    ritual=on.generate('~',80,temperature=0.85,seed=20261227)+'\n'
    checkbase()
    return text,ritual,dict(torch=str(torch.__version__),threads=torch.get_num_threads(),device=str(on.embed.device),
        cached_equal=len(a)-1,on_mass=a['copy'].sum().item(),off_mass=b['copy'].sum().item(),
        anchor_seed=first,anchor_matched=len(ARMS),anchor_sha=sha(OLD/'texts.json'),sampler_sha=sha(W.parents[2]/'daughter.py'))

# Use D108 basic rubric verbatim. Only per-display instructions vary.
def base():
    f='r426bdb1192/BRIEF.md'
    assert sha(OLD/f)==loadj(OLD/'manifest.json')['inputs'][f]
    b,sep,_=read(OLD/f).partition('The sheet has ')
    assert sep and '0 = broken.' in b and '愛你 counts neither for nor against.' in b
    return b

def prompt(c):
    assert c in CONDITIONS
    if c=='A':
        ins='The sheet has 120 independently displayed poems. Grade each poem on the absolute scale. Return 120 lines, one per ID, in order. Fields: three-digit ID, grade, cue.'
    else:
        extra=' Then choose the poem you would rather hand to a reader. Prefer natural Chinese first, then how the lines fit together; choose A or B even when close.' if c=='C' else ''
        col=' choice A or B,' if c=='C' else ''
        ins='The sheet has 60 pairs. For each pair grade both poems on the absolute scale (both can have the same grade).'+extra+' Return 60 lines, one per ID, in order. Fields: three-digit ID, grade of A, grade of B,'+col+' cue from A, cue from B.'
    return base()+ins+' Give one short verbatim cue per poem: 2–6 consecutive Chinese characters from it (no internal spaces). Separate fields by one space. No header, explanations or markdown.\n\nUse the file tool to write votes.txt, check for missing IDs, and finish with a short confirmation only. Do not change judgements after writing.\n'

def design(nonce):
    rng=random.Random(nonce)
    seeds=list(SEEDS); rng.shuffle(seeds)
    books={b:[] for b in BOOKS}; dyads=[]
    for p,h in itertools.product(range(2),repeat=2):
        # x and y are opposite singleton allocations; h indexes the arm on side A.
        # Randomly permuted pairs within stratum give uniform bipartite matches.
        for _ in range(15):
            x,y=seeds.pop(),seeds.pop()
            dyads.append([p,h,x,y])
            for j,(s,t) in enumerate(((x,y),(y,x))):
                left=[s,ARMS[h]]; right=[s,ARMS[1-h]]; unrelated=[t,ARMS[1-h]]
                books[f'G{p}'].append([left,right])
                books[f'U{j}'].append([left,unrelated])
                books[f'A{j}'].extend([[left],[unrelated]])
    assert not seeds
    for b in BOOKS:
        if b[0]!='C': rng.shuffle(books[b])
    for j in range(2): books[f'C{j}']=books[f'G{j}']
    perm=BOOKS.copy(); rng.shuffle(perm)
    schedule=[[f'r{rng.getrandbits(48):012x}',b] for b in perm]
    assert len({n for n,b in schedule})==len(BOOKS)
    return dict(nonce=nonce,schedule=schedule,books=books,dyads=dyads)

def sheet(rows,text):
    parts=[]
    for i,row in enumerate(rows,1):
        for side,(s,a) in enumerate(row):
            flag=' '+('AB'[side]) if len(row)>1 else ''
            parts.append(f'{i:03d}{flag}  '+text[str(s)][a])
    return '\n'.join(parts)+'\n'

def prepare():
    checkbase(); assert sha(CARD)==TASK
    assert not Path('manifest.json').exists() and not Path('sessions').exists()
    start=stamp(); text,ritual,run=draw()
    k=design(int.from_bytes(os.urandom(16),'big'))
    create('texts.json',js(text)); create('poem.txt',ritual); create('key.json',js(k))
    create('order.txt',''.join(n+'\n' for n,b in k['schedule']))
    files=['PREREG.md','prepare.py','texts.json','poem.txt','key.json','order.txt']
    Path('sessions').mkdir(mode=0o700)
    for n,b in k['schedule']:
        folder=Path('sessions')/n; folder.mkdir(mode=0o700)
        rows=k['books'][b]; words=[text[str(s)][a] for row in rows for s,a in row]
        assert len(set(words))==len(words)==120, 'STOP: repeated poem in one session'
        for fn,t in [('poems.txt',sheet(rows,text)),('BRIEF.md',prompt(b[0]))]:
            create(folder/fn,t); files.append(str(folder/fn))
    run.update(start=start,locked=stamp(),task_sha=TASK,weights_start=H,weights_end=sha(W),inputs={f:sha(f) for f in files})
    assert run['weights_end']==H
    create('manifest.json',js(run))
    print(stamp(),'Inputs sealed. No launch.',sha('manifest.json'),flush=True)

if __name__=='__main__': prepare()
