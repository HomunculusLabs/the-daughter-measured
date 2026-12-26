"""Shared constants/stock gates and an independent line parser for D98-v."""
import sys,os,hashlib,json,re,time
from pathlib import Path
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261225-burn-D98-v'
orig=here.parent/'20261225-burn-D98'
archive=here.parent/'20261225-wave7-D53'/'poems.jsonl.gz'
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
log=(orig/'output.txt').read_text()
START=time.monotonic()
def tick(*a): print('elapsed=%.2fs'%(time.monotonic()-START),*a,flush=True)
def gate(msg):
    h=sha(weight);print('weights',msg,h,flush=True)
    assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and log.count(h)==4
    assert sha('PREREG.md')=='c83cc51f012142c70274d69d5f916af376ee736652a56b2fe14f8e40e47bb4b1'
def model():
    gate('START')
    sys.path.insert(0,str(here.parent.parent/'tools'))
    try:
        from common import load,torch
        m=load(threads=1)
    except Exception as ex:
        print('blocked:',repr(ex),flush=True); raise
    torch.set_grad_enabled(False)
    print('CPU',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),m.embed.dtype,flush=True)
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.dtype==torch.double and m.embed.device.type=='cpu'
    return m

def rows(name):return [json.loads(line) for line in (orig/('pairs-'+name+'.jsonl')).read_text().split('\n') if line]
letters='嗎呢誰';ban=frozenset('嗎呢誰何怎麼哪');stop=frozenset('嗎呢吧啊呀啦嘛麼誰的了也我吾你妳汝君她他們')
delim=re.compile('[。？！，~\n]')
def lines(t):
    start=0; fresh=True; prev=False
    for match in delim.finditer(t):
        j=match.start(); ch=t[j]; w=t[start:j].replace(' ','')
        if w:
            yield (w,ch,j,fresh,prev,start)
            fresh=False
        if ch=='~': fresh=True
        if ch=='？':prev=True
        start=j+1

def metrics(a,b,d):
    q=b[-1] in letters
    uptake=d=='。' and b!=a and ban.isdisjoint(b) and not (set(b)-stop).isdisjoint(a)
    return q, q and a!=b, '我' in b, uptake, uptake and '我' in b, d=='？'

def endpoint(a,t):
    nxt=next(lines(t),None)
    return (True,*metrics(a,*nxt[:2])) if nxt else (False,)*7

def ci(mu,se,scale=100,digits=3):
    return f'{scale*mu:+.{digits}f} [{scale*(mu-1.96*se):+.{digits}f}, {scale*(mu+1.96*se):+.{digits}f}]'
