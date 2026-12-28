"""D129 stock poems; run via the burn's dpy in this directory. Reused verbatim: D81 Writer."""
import sys
sys.dont_write_bytecode = True
import hashlib, gzip, json, os, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
D81 = HERE.parent/'20261225-burn-D81'
sys.path.insert(0, str(HERE.parents[1]/'tools'))
sys.path.insert(0, str(D81))
from common import load, WDIR
from daughter import rms_norm
import ast, math, torch
F32,F64=torch.float32,torch.float64
torch.set_num_threads(1)
torch.set_grad_enabled(False)
BASE, PLAN = 1291227001, 16384
FILE = Path('stock.jsonl.gz')
WEIGHT = Path(WDIR)/'model.safetensors'
LOCK = '01f6e0bb2a9767dab9e2ba5154bd206b8e97aada4e89b602663526a167ab422a'
EXPECT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
SOURCE = '4e8ee7872cfdff98d25ce4ab95ff3ac0e3cd79f344800fb7c23a563e5627a912'
FAMS = ('音君心新今金盡雲琴親信尋','夢聲生風等曾更疼成能燈冷逢')
PUN = '~＊。，？！\n '

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Tee:
    def __init__(self,file):
        self.file = open(file,'w',buffering=1,encoding='utf8')
        self.out = sys.stdout
    def write(self,v):
        self.out.write(v); self.file.write(v); return len(v)
    def flush(self):
        self.out.flush(); self.file.flush()

def check(ok,msg):
    print(('PASS ' if ok else 'FAIL ')+msg,flush=True)
    if not ok: raise AssertionError(msg)

def gate(when):
    for p,d in [(WEIGHT,EXPECT),('PREREG.md',LOCK),(D81/'prepare.py',SOURCE)]:
        actual=digest(p)
        check(actual==d, f'{when} SHA256 {Path(p).name} {actual}')

def stock():
    try:
        m=load(threads=1)
    except Exception as e:
        Path('blocked.txt').write_text('blocked: '+str(e)+'\n'); raise
    check(torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and os.nice(0)>=15,
          f'model dtype={m.embed.dtype} threads={torch.get_num_threads()} device={m.embed.device} nice={os.nice(0)} torch={torch.__version__} vocab={len(m.vocab)}')
    return m

def families(m):
    labels = m.W['descriptors'][96:115].argmax(dim=0)+96
    labels[m.encode(PUN)] = -1
    labels[m.encode('兒而耳二')] = 115
    check((labels>0).sum()==376 and m.id['~']==0,'primary rows 96-114, er separate; 376 Han')
    for n,f in zip((108,110),FAMS):
        text=m.decode((labels==n).nonzero().flatten().tolist())
        check(set(text)==set(f),f'D81 row {n} = {f} ({len(f)}); vocabulary order {text}')
    return labels

def write_sample(m):
    src=D81/'prepare.py'
    assert digest(src)==SOURCE
    tree=ast.parse(src.read_text())
    node,=[q for q in tree.body if isinstance(q,ast.ClassDef) and q.name=='Writer']
    scope=dict(torch=torch,F32=F32,F64=F64,rms_norm=rms_norm,math=math)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),scope)
    Writer=scope['Writer']
    print('Using D81 Writer AST only (module has unrelated run-specific cwd guard); see DEVIATIONS.md')
    start=time.monotonic()
    names=['stock.jsonl.gz','sample.json','poem.txt']
    assert not any(Path(f).exists() for f in names)
    wide=Writer(m,torch.float64); fast=Writer(m,torch.float32)
    texts=[]; replays=0
    for block in range(0,PLAN,1024):
        for offset in range(block,block+1024,128):
            seq=range(BASE+offset,BASE+offset+128)
            ids,near=fast.batch(seq)
            if near:
                replays+=len(near)
                ids[near]=wide.batch([seq[i] for i in near])[0]
            texts.extend(m.decode(u) for u in ids.tolist())
        spent=time.monotonic()-start
        print(f'stock through {len(texts)} in {spent:.2f}s; replayed {replays} near races',flush=True)
        if spent>=900: break
    n=len(texts)
    print(f'Fresh sample n={n} planned={PLAN} seeds {BASE}..{BASE+n-1} starter ~ plus 80 T=0.85 pointer ON id 1 masked; D81 float32 + float64 replay within 0.001 of race winner')
    checks=[(n-1)*j//15 for j in range(16)]
    good=0
    for k in checks:
        ref=m.generate('~',80,temperature=.85,seed=BASE+k)
        good+=int(ref==texts[k])
    double=[m.decode(a) for a in wide.batch([BASE+k for k in checks])[0].tolist()]
    check(good==16 and double==[texts[k] for k in checks],f'stock generate() = batch = double on {good}/16 spread poems; offsets {checks}')
    assert all(len(t)==81 and t[0]=='~' and '＊' not in t and set(t)<=set(m.vocab) for t in texts)
    with FILE.open('wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
        for t in texts: g.write((json.dumps(t,ensure_ascii=False)+'\n').encode())
    poem=m.generate('~',80,temperature=.85,seed=20261227)
    Path('poem.txt').write_text(poem+'\n')
    print('Separate ritual poem.txt seed=20261227 SHA256',digest('poem.txt'))
    info=dict(n=n,first_seed=BASE,corpus_sha=digest(FILE),registration=digest('PREREG.md'),replay=replays,generator=digest('sample.py'))
    Path('sample.json').write_text(json.dumps(info,indent=2)+'\n')
    print('stock.jsonl.gz',info)
    return info

def phase1():
    sys.stdout=tee=Tee('sample.log')
    try:
        print('D129 | stock generation',time.strftime('%F %T %Z'))
        gate('before generation'); m=stock(); families(m)
        write_sample(m); gate('after generation')
        print('GENERATION COMPLETE',time.strftime('%F %T %Z'))
    finally:
        sys.stdout=tee.out; tee.file.close()

if __name__=='__main__': phase1()
