"""Generation and same-prefix interventions for D85. Run with dpy stream.py (or dpy analyze.py).
No condition labels or analysis printed here. Only derived data are cached, never model tensors.
Single-step K/V cache and exponential variates patterned on D38/dial.py; rebuild at each slide.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, math, random, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR
import torch
from daughter import rms_norm
sys.stdout.reconfigure(line_buffering=True)
torch.set_grad_enabled(False)
D = torch.float64
N, L, B, FIRST, TEMP = 576, 640, 24, 850001, .85
CUTS = list(range(129, L+1, 64))
PROBE = [0,7,31,63]
PHASE = {b+i:i for b in CUTS for i in PROBE}
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHTS = Path(WDIR)/'model.safetensors'
NON = '~＊\n 。，？！'
MARKERS = ['early','first','old','cross','roll','disrupted']
TRACK = 'C H Hraw Hv top posterior'.split()
SHOCK = 'Cf Cp Cc Hf Hp Hc HkeepC Hfv Hcv Hrawf Hrawp Hrawc TVfp TVfc TVpc lost mass_kept top_same uniquely_lost delta_unique'.split()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def entropy(q):
    return torch.special.entr(q).sum(-1)

def sample_dist(p):
    lp = p.log()
    lp[:,1] = -torch.inf
    return (lp/TEMP).softmax(-1)

def parts(branch,slots,ctx):
    return branch + torch.zeros_like(branch).scatter_add_(1,ctx,slots)

def tv(q,p):
    return (q-p).abs().sum(-1)*.5

class Cache:
    """If reset=True take the whole window, else append just its newest token.
    Keys are shifted in half of their channels. Noncausal entries never contribute.
    """
    def __init__(self,m,b):
        self.m = m
        self.W = m.W
        self.b = b
        self.buf = {}
        self.prev = {}
        self.future = torch.ones(128,128,dtype=torch.bool).triu_(1)
    def put(self,n,k,x):
        if n not in self.buf:
            self.buf[n] = torch.empty((self.b,128,128),dtype=D)
        mem = self.buf[n]
        mem[:,k:k+x.size(1)] = x
        return mem[:,:k+x.size(1)]
    def score(self,h,n,i,k,last=False):
        W = self.W
        key = h @ W[n+'.k'].T
        prev = self.prev[n] if k else key.new_zeros(self.b,1,64)
        shifted = torch.cat([prev,key[:,:-1,:64]],dim=1)
        self.prev[n] = key[:,-1:,:64].clone()
        keys = self.put(n,k,torch.cat([shifted,key[:,:,64:]],dim=-1))
        t = keys.size(1)
        q = (h[:,-1:] if last else h) @ W[n+'.q'].T
        a = q @ keys.transpose(1,2) / math.sqrt(128) + W['position.'+str(i)][t-q.size(1):t,:t]
        if q.size(1)>1:
            a.masked_fill_(self.future[k:t,:t],-torch.inf)
        return a
    def forward(self,ctx,reset=False,off=False):
        m,W = self.m,self.W
        t = ctx.size(1)
        k = 0 if reset else t-1
        x = m.embed[ctx[:,k:]]
        for layer in range(2):
            h,add = rms_norm(x),0
            for i in range(2):
                n = f'layers.{layer}.heads.{i}'
                a = self.score(h,n,i,k).softmax(-1)
                v = self.put(n+'.v',k,h @ W[n+'.v'].T)
                add = add + (a @ v) @ W[n+'.o'].T
            x = x+add
            x = x + (rms_norm(x) @ W[f'layers.{layer}.first'].T).relu() @ W[f'layers.{layer}.second'].T
        h = rms_norm(x)
        logits = h[:,-1] @ m.unembed.T + W['bias'][t-1]
        if off:
            return logits.softmax(-1), h.new_zeros(self.b,t)
        ptr = self.score(h,'pointer',2,k,last=True)[:,0]
        both = torch.cat([logits,ptr],-1).softmax(-1)
        return both[:,:384],both[:,384:]

def check(m,ctx,branch,slots,off):
    cache = {}
    p = m.forward(ctx,cache)[:,-1].exp()
    c = cache['copy'][:,-1]
    if off:
        p -= torch.zeros_like(p).scatter_add_(1,ctx,c)
        p /= p.sum(1,keepdim=True)
        c = torch.zeros_like(c)
    err = max(float((p-parts(branch,slots,ctx)).abs().max()),float((c-slots).abs().max()))
    assert err<1e-8,err
    return err

def intervention(v,c,ctxfull,vc,cc,ctx):
    t = ctx.size(1)
    cf = c.sum(-1)
    lost = c[:,:128-t].sum(-1)
    remain = c[:,-t:]
    kept = remain.sum(-1)
    pf = parts(v,c,ctxfull)
    # PRUNE conditions the full joint softmax on all but its old copy slots.
    pp = parts(v,remain,ctx)/(1-lost[:,None])
    # Redistribute the FULL copy mass over kept slots, leaving branch weights fixed.
    mix = parts(v,remain*(cf/kept)[:,None],ctx)
    pc = parts(vc,cc,ctx)
    assert float((pp.sum(-1)-1).abs().max())<1e-9
    qf,qp,qc,qmix = map(sample_dist,(pf,pp,pc,mix))
    vanish = torch.zeros_like(v).scatter_(1,ctxfull,1).scatter_(1,ctx,0)
    old = (qf*vanish).sum(1)
    return torch.stack([cf,kept/(1-lost),cc.sum(1),entropy(qf),entropy(qp),entropy(qc),entropy(qmix),
                        entropy(sample_dist(v)),entropy(sample_dist(vc)),entropy(pf),entropy(pp),entropy(pc),
                        tv(qf,qp),tv(qf,qc),tv(qp,qc),lost,kept,(qf.argmax(1)==qc.argmax(1)).double(),old,
                        old-(qc*vanish).sum(1)],dim=1)

def variates(seedlist,n):
    # Same exponential race as stock torch.multinomial(p, 1), stream checked vs generate().
    e = torch.empty(len(seedlist),n,384,dtype=D)
    for row,seed in zip(e,seedlist):
        g = torch.Generator().manual_seed(seed)
        for v in row:
            v.exponential_(1,generator=g)
    return e

def generate(m,e,off,index,gate=False):
    b,n,_ = e.shape
    data = torch.empty(b,n,len(TRACK),dtype=D)
    ids = torch.zeros(b,n+1,dtype=torch.long)
    run = Cache(m,b)
    twin = Cache(m,b)
    probes = []
    err = 0.
    point = 0
    cuts = []
    for s in range(1,n+1):
        reset = (s-point==129)
        if reset:
            point += 64
            cuts.append(s)
        ctx = ids[:,point:s]
        v,c = run.forward(ctx,reset=reset,off=off)
        if gate and s in (1,2,30,65,126,127,128,129,130,136,160,191,192,193,194,404,575,576,577,578,640):
            err = max(err,check(m,ctx[:2],v[:2],c[:2],off))
        p = parts(v,c,ctx)
        q = sample_dist(p)
        nxt = (q/e[:,s-1]).argmax(-1)
        ids[:,s] = nxt
        post = 1 - (v.gather(1,nxt[:,None])/p.gather(1,nxt[:,None]))[:,0]
        data[:,s-1] = torch.stack([c.sum(1),entropy(q),entropy(p),entropy(sample_dist(v)) if not off else entropy(q),q.amax(1),post],1)
        if not off and (s in CUTS or (index<96 and s in PHASE)):
            fctx = ids[:,s-128:s]
            vf,cf = twin.forward(fctx,reset=True)
            if gate and s in (129,577,640):
                err = max(err,check(m,fctx[:2],vf[:2],cf[:2],False))
            probes.append(intervention(vf,cf,fctx,v,c,ctx))
    assert cuts == [x for x in CUTS if x<=n]
    assert not (ids==1).any()
    assert torch.isfinite(data).all()
    if probes:
        p = torch.stack(probes,1).view(b,len(cuts),-1,len(SHOCK))
        assert torch.isfinite(p).all()
        if index<96:
            assert float(p[:,:,-1,SHOCK.index('TVfc')].amax()) < 1e-8
    else:
        p = None
    return ids,data,p,err

def assignment():
    order = list(range(540))
    r = random.Random(851077)
    r.shuffle(order)
    arms = []
    for j in range(20):
        rows = MARKERS[:5]*5 + MARKERS[5:]*2
        r.shuffle(rows)
        arms.extend(rows)
    return list(zip(order,arms))

def rolling(m,ids,e,index):
    which = [u-index for u,a in assignment() if a=='roll' and index<=u<index+B]
    if not which:
        return {}
    cache = Cache(m,len(which))
    twin = ids[which,:593].clone()
    z = e[which]
    for s in range(577,593):
        ctx = twin[:,s-128:s]
        v,c = cache.forward(ctx,reset=True)
        if s in (577,592):
            check(m,ctx[:1],v[:1],c[:1],False)
        twin[:,s] = (sample_dist(parts(v,c,ctx))/z[:,s-1]).argmax(-1)
    return {j+index: m.decode(buf[561:593].tolist()) for j,buf in zip(which,twin)}

def sheet(text,roll):
    lines = []
    for n,(u,a) in enumerate(assignment(),1):
        start = dict(early=17,first=97,old=609,cross=561,roll=561,disrupted=97)[a]
        s = roll[u] if a=='roll' else text[u][start:start+32]
        if a=='disrupted':
            letters = [ch for ch in s if ch not in NON]
            random.Random(6002001+u).shuffle(letters)
            s = ''.join(ch if ch in NON else letters.pop() for ch in s)
        assert len(s)==32
        lines.append(f'{n:03} '+s.replace('\n','⏎'))
    assert len(roll)==100 and len(lines)==540
    return '\n'.join(lines)+'\n'

def manifestfile(i):
    return Path(f'blocks/rows-{i:03d}.pt')

def gates(m):
    assert [m.c[k] for k in ['width','period','layers','heads','vocab']]==[128,128,2,2,384]
    assert m.id['~']==0 and m.id['＊']==1
    bias = (m.W['bias']-m.W['bias'][0]).abs().amax().item()
    pos = [(m.W[f'position.{i}'][1:,1:] - m.W[f'position.{i}'][:-1,:-1]).tril().abs().amax().item() for i in range(3)]
    assert max([bias]+pos)<1e-8
    print('gate shift absolute max: bias',bias,'position',pos)
    seedids,data,_,err = generate(m,variates(range(1,25),80),False,0,True)
    anchor = data[:,:,0].mean().item()
    assert f'{anchor:.3f}'=='0.261'
    assert m.decode(seedids[0].tolist())==m.generate('~',80,TEMP,1)
    print(f'gate D01 seeds 1..24 80-draw C={anchor:.3f} stock vs fast 80 chars exact. Max probability discrepancy {err:.3g}')

def prepare():
    t0 = time.monotonic()
    print('D85 | starting sha256',sha(WEIGHTS),'PREREG',sha('PREREG.md'),'stream.py',sha('stream.py'))
    assert sha(WEIGHTS)==EXPECTED
    m = load(threads=1)
    print('gate CPU',torch.get_num_threads(),'torch',torch.__version__,'dtype',m.embed.dtype,'temperature',TEMP)
    assert torch.get_num_threads()==1 and m.embed.dtype==D and m.embed.device.type=='cpu'
    gates(m)
    Path('blocks').mkdir(exist_ok=True)
    roll,alltext,hashes = {},[],{}
    for i in range(0,N,B):
        file = manifestfile(i)
        if file.exists():
            saved = torch.load(file,weights_only=True)
            assert saved['id']==i and saved['code']==sha('stream.py') and saved['weight']==EXPECTED
        else:
            e = variates(range(FIRST+i,FIRST+i+B),L)
            x,a,probe,e1 = generate(m,e,False,i,i==0)
            y,b,_,e2 = generate(m,e,True,i,i==0)
            extra = rolling(m,x,e,i)
            saved = dict(id=i,code=sha('stream.py'),weight=EXPECTED,ids=torch.stack([x,y]),meas=torch.stack([a,b]),
                         probe=probe,roll=extra,errs=[e1,e2])
            torch.save(saved,file.with_suffix('.part'))
            file.with_suffix('.part').replace(file)
        if i==0:
            assert max(saved['errs'])<1e-8
            print('gate around slides vs forward, ON and OFF (subtract copy) max errors',saved['errs'])
            ref = m.generate('~',L,TEMP,FIRST)
            assert m.decode(saved['ids'][0,0].tolist())==ref
            print('gate stock generate exact seed',FIRST,'draws',L,'cuts',CUTS)
        roll.update(saved['roll'])
        alltext.extend(m.decode(row) for row in saved['ids'][0].tolist())
        hashes[str(file)] = sha(file)
        print('cache',i+B,'/',N,'elapsed',round(time.monotonic()-t0,1),'s')
    lines = sheet(alltext,roll)
    f = Path('sheet.txt')
    if f.exists():
        assert lines==f.read_text()
    else:
        f.write_text(lines)
    hashes['sheet.txt'] = sha(f)
    print('sheet 540 rows sha256',sha(f))
    assert sha(WEIGHTS)==EXPECTED
    Path('cache.json').write_text(json.dumps(hashes,indent=1)+'\n')
    print('GATES PASS ending sha256',sha(WEIGHTS))
    return m

if __name__=='__main__':
    prepare()
