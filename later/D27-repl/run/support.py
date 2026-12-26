"""D27-repl: shared I/O, gates and stock reference. All paths relative to this run except read-only inputs."""
import sys
sys.dont_write_bytecode = True
import os, hashlib, time, copy, datetime
from pathlib import Path
import torch
BASE = Path.cwd()
sys.path.insert(0, str(BASE.parents[1] / 'tools'))
import common
WPATH = Path(common.WDIR)/'model.safetensors'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = '56fca5f29e960758e176607d89b031caba2c6129f7d91d2d2e4a642fa67b5b20'
M = 5000
K = 80
TEMP = .85
DT = torch.float64
ARMS = ('on','off','free','held')
ANCHOR = 2700001
FRESH = 322792001
T0 = time.monotonic()
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def say(*what):
    print(*what,flush=True)
def stamp(label):
    say(label,datetime.datetime.now().astimezone().isoformat(timespec='seconds'),f'elapsed_s={time.monotonic()-T0:.2f}')
def assure(label):
    w, r = digest(WPATH), digest('PREREG.md')
    stamp(label)
    say('weights sha256',w,'PREREG.md sha256',r)
    assert w==PIN and r==REG

def start(label):
    assure(label+' START')
    model=common.load(threads=1)
    assert torch.get_num_threads()==1 and model.embed.dtype==DT and model.embed.device.type=='cpu'
    say('torch',torch.__version__, 'threads',torch.get_num_threads(),'nice', os.nice(0),'CPU float64; model source sha256',digest(Path(common.ROOT)/'daughter.py'))
    assert model.c['vocab']==384 and model.c['width']==128 and model.id['~']==0 and model.id['＊']==1
    return model

def gen(s):
    return torch.Generator().manual_seed(s)

def cool(raw):
    # A global rescaling of the raw mass cancels at any fixed temperature.
    log=raw.log()
    log[...,1]=-torch.inf
    return torch.softmax(log/TEMP,-1)

def combine(p, q, mode):
    if mode=='on': return p
    if mode=='off': return q
    assert mode in ('free','held')
    word, boundary = (p,q) if mode=='free' else (q,p)
    other = word[...,1:]
    return torch.cat((boundary[...,:1], other / other.sum(-1,keepdim=True) * (1-boundary[...,:1])),dim=-1)

def stock(m,ids):
    cache={}
    raw=m.forward(ids,cache).exp()
    c=cache['copy']
    vocab=raw.scatter_add(-1,ids[:,None,:].expand_as(c),-c)
    assert vocab.min()>0
    return cool(raw),cool(vocab),c,vocab

def without_pointer(m):
    # Independent reference for OFF: remove pointer before softmax in stock forward.
    off=copy.copy(m)
    def scores(h, name, ix):
        val=m._scores(h,name,ix)
        if name=='pointer': val.fill_(-torch.inf)
        return val
    off._scores=scores
    return off

def targets(m):
    return [m.id[i] for i in '~。你愛\n ']

def archive(path, data):
    tmp=Path(path+'.partial')
    torch.save(data,tmp)
    tmp.replace(path)
    say('saved',path,'sha256',digest(path))

def take(path):
    return torch.load(path,weights_only=True,map_location='cpu')

def depth(x):
    place=torch.arange(x.shape[1])
    return place-(place*(x==0)).cummax(dim=1).values

def record(buf,model,ids,selected,cp,latev=None,cues=None):
    # selected: [poem,step,reader,target]. Save all copy positions for ON periods;
    # for the deletion and rotation interventions retain unscaled vocabulary component at late periods.
    b={'ids':ids.clone()}
    if selected is not None:
        b['pred']=selected.contiguous()
        if cp is not None:
            query=ids[:,:K]
            period=(query==model.id['。'])
            b['budget']=cp.sum(-1)
            b['tildecopy']=(cp*(query[:,None,:]==0)).sum(-1)
            b['pointers']=cp[period]
            if latev.ndim==3:
                late=period & (depth(query)>=41)
                b['base']=latev[late]
            else:
                b['base']=latev
            if cues is not None: b['cues']=cues
    buf.append(b)

def finish(prefix,arm,buf):
    data={k:torch.cat([b[k] for b in buf]) for k in buf[0]}
    assert data['ids'].shape==(M,K+1) and (data['ids'][:,0]==0).all() and not (data['ids']==1).any()
    archive(f'{prefix}-{arm}.pt',data)

def check_stock(m, off, ids, on, cut, cp, arm, lower, reference=True):
    """Full reference replay for given poems plus proper-prefix causality checks."""
    errors=[]
    def comp(a,b):
        errors.append((a-b).abs().max().item())
    if reference:
        ref_on,ref_cut,ref_cp,_=stock(m,ids[:,:K])
        comp(ref_on,on);comp(ref_cut,cut);comp(ref_cp,cp)
    comp(cool(off.forward(ids[:,:K]).exp()),cut)
    probs=combine(on,cut,arm)
    for j,row in enumerate(ids):
        length=1+(j*23+7)%K
        x=row[None,:length]
        p,q,c,_=stock(m,x)
        comp(on[j,length-1],p[0,-1]);comp(cut[j,length-1],q[0,-1]);comp(cp[j,length-1,:length],c[0,-1])
        comp(cool(off.forward(x)[0,-1].exp()),cut[j,length-1])
        if reference:
            ref=combine(ref_on[j],ref_cut[j],arm)
            comp(probs[j],ref)
            g=gen(lower+j)
            draws=torch.cat([torch.multinomial(v,1,generator=g) for v in ref])
            assert torch.equal(row[1:],draws)
    assert max(errors)<1e-9
    return max(errors)
