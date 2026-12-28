"""D125 generation and reference checks. Incremental KV derived from the lane's
D77 simulate.py. Only finite H0 score biases and pointer participation vary.
Run via dpy writer.py or as part of dpy analyze.py.
"""
import sys, os, hashlib, math, copy, gzip, json, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
assert Path.cwd()==HERE
os.environ['TMPDIR']=str(HERE)
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR, torch as th
from daughter import rms_norm

WFILE=Path(WDIR)/'model.safetensors'
WT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FIRST,N,T,TEMP,V = 271250000,1024,80,0.85,384
LAYERS={'keep':(), 'L0':(0,), 'L1':(1,), 'both':(0,1)}
SWITCH=('on','off')
CELLS=tuple(h+'_'+s for s in SWITCH for h in LAYERS)
CORNERS=tuple(c for c in CELLS if c.split('_')[0] in ('keep','both'))
PAGES=HERE/'pages.jsonl.gz'; LOG=HERE/'generation.txt'
D=th.float64

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_checked():
    assert sha(WFILE)==WT
    try:
        m=load(threads=1)
    except Exception as e:
        (HERE/'blocked.txt').write_text('blocked: '+repr(e)+'\n')
        raise
    assert th.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==D
    assert [m.c[k] for k in ['width','vocab','layers','heads','period']]==[128,384,2,2,128]
    assert m.vocab[:2]==['~','＊']
    return m

def sampler(p):
    lp=p.log(); lp[...,1]=-math.inf
    return (lp/TEMP).softmax(-1)

def ref(m,cell,shift=0.,tap=None):
    """Reference uses the shipped code. Subtract only the named head bias
    (future stays -inf); off means -inf slot scores before joint softmax."""
    h,s=cell.split('_'); cut={f'layers.{l}.heads.0' for l in LAYERS[h]}
    z=copy.copy(m); base=z._scores
    def scores(x,name,index):
        a=base(x,name,index)
        if name=='pointer':
            if tap is not None: tap['x']=x
            if s=='off': return th.full_like(a,-math.inf)
        elif name in cut:
            n=x.size(1); assert index==0
            a=a-m.W['position.0'][:n,:n]
        if index==0 and shift: a=a+shift
        return a
    z._scores=scores
    return z

def noise(seeds):
    z=th.empty((len(seeds),T,V),dtype=D)
    for i,seed in enumerate(seeds): z[i].exponential_(1.,generator=th.Generator().manual_seed(seed))
    return z

class Fast:
    """Paired exponential races, one shifted key stream for each head."""
    def __init__(self,m):
        w=m.W; self.m=m; self.params=[]
        for l in range(2):
            def stack(c): return th.cat([w[f'layers.{l}.heads.{h}.{c}'].T for h in range(2)],1 if c!='o' else 0).contiguous()
            self.params.append((th.cat([stack(c) for c in 'qkv'],1),stack('o'),w[f'layers.{l}.first'].T.contiguous(),w[f'layers.{l}.second'].T.contiguous()))
        self.ptr=th.cat([w['pointer.q'],w['pointer.k']]).T.contiguous()
        self.pos=th.stack([w['position.0'],w['position.1']]); self.scale=math.sqrt(128)
    def draw(self,cell,race,check=False):
        h,s=cell.split('_'); live=s=='on'; b=len(race); m=self.m
        def mat(*shape):return th.empty(*shape,dtype=D)
        # Only j<=t is addressed at each step, including in lagged keys.
        pos=[self.pos.clone(),self.pos.clone()]
        for l in LAYERS[h]: pos[l][0].tril_().zero_()
        ids=th.zeros((b,T+1),dtype=th.long)
        keys=[mat(b*2,T,128) for l in range(2)]; values=[th.empty_like(k) for k in keys]
        lag=[th.zeros(b*2,64,dtype=D) for l in range(2)]
        pkeys=mat(b,T,128); plag=th.zeros(b,64,dtype=D)
        if check: probs=mat(b,T,V); slots=th.zeros((b,T,T),dtype=D)
        for t in range(T):
            u=t+1; x=m.embed[ids[:,t]]
            for l,(pack,out,first,second) in enumerate(self.params):
                q,k,v=[a.reshape(2*b,128) for a in (rms_norm(x)@pack).chunk(3,-1)]
                keys[l][:,t,:64]=lag[l]; keys[l][:,t,64:]=k[:,64:]; lag[l]=k[:,:64]
                values[l][:,t]=v
                raw=th.bmm(keys[l][:,:u],q.unsqueeze(2)).reshape(b,2,u)/self.scale
                a=(raw+pos[l][:,t,:u]).softmax(-1)
                x=x+th.bmm(a.reshape(b*2,1,u),values[l][:,:u]).reshape(b,256)@out
                x=x+(rms_norm(x)@first).relu()@second
            x=rms_norm(x); v=x@m.unembed.T+m.W['bias'][t]
            if live:
                q,k=(x@self.ptr).chunk(2,-1)
                pkeys[:,t,:64]=plag; pkeys[:,t,64:]=k[:,64:]; plag=k[:,:64]
                c=th.bmm(pkeys[:,:u],q.unsqueeze(2)).squeeze(-1)/self.scale + m.W['position.2'][t,:u]
                mix=th.cat([v,c],1).softmax(-1)
                p=mix[:,:V].scatter_add(1,ids[:,:u],mix[:,V:])
                if check: slots[:,t,:u]=mix[:,V:]
            else: p=v.softmax(-1)
            if check: probs[:,t]=p
            ids[:,u]=(sampler(p)/race[:,t]).argmax(-1)
        if check: return ids,probs,slots
        return ids

def validate(m,fast,say):
    ids,p,c=fast.draw('keep_on',noise(range(1,25)),True)
    cache={}; p0=m.forward(ids[:,:T],cache).exp(); c0=cache['copy']
    err=max((p-p0).abs().max().item(),(c-c0).abs().max().item()); assert err<1e-9
    x=ids[:,:T]; match=th.zeros_like(c,dtype=th.bool)
    match[:,:,1:]=x[:,:,None]==x[:,None,:-1]; match=match.tril()[:,20:]; elig=match.any(-1)
    hit=match.gather(2,c[:,20:].argmax(-1,keepdim=True)).squeeze(-1)
    g=float(c.sum(-1).mean()); rate=float(hit[elig].double().mean())
    say(f'D09 seeds 1..24 stock raw gate={g:.3f} induction t=20..79 {int(hit.sum())}/{int(elig.sum())}={rate:.3f} forward/slots max_abs={err:.3g}')
    assert (f'{g:.3f}',f'{rate:.3f}')==('0.261','0.808')
    seeds=[FIRST,FIRST+N-1]; race=noise(seeds)
    for cell in CELLS:
        seq,p,c=fast.draw(cell,race,True); inp=seq[:,:T]; a={}; b={}
        z=ref(m,cell); y=z.forward(inp,a).exp()
        plus=ref(m,cell,shift=5.).forward(inp,b).exp()
        errs=[(p-y).abs().max(),(y-plus).abs().max(),(a['copy']-c).abs().max()]
        if cell=='keep_on': errs.append((y-m.forward(inp).exp()).abs().max()); z=m
        for l in range(2):
            for i in range(2):
                name=f'layers.{l}.heads.{i}'; r=a[name]
                assert not bool(r.triu(1).any()) and bool((r[:,1,:2]>0).all())
                errs.extend([(r.sum(-1)-1).abs().max(),(r-b[name]).abs().max()])
        assert bool(c.any())==cell.endswith('_on') and not bool(c.triu(1).any())
        exact=sum(z.generate('~',T,temperature=TEMP,seed=seed)==m.decode(row) for seed,row in zip(seeds,seq.tolist()))
        worst=float(max(errs)); say(f'{cell} exact generate={exact}/{len(seeds)} max_abs prob,slots,normalization,H0+5 control={worst:.3g} causal all heads live')
        assert worst<1e-9 and exact==len(seeds)
    say('reference, shifted key writer and causal gates PASS')

@th.inference_mode()
def generate(m):
    with LOG.open('w',encoding='utf8',buffering=1) as log:
        def say(msg):print(msg,file=log);print(msg,flush=True)
        say('writer.py sha256 '+sha(__file__)); say('PREREG.md sha256 '+sha('PREREG.md'))
        say('weights start sha256 '+sha(WFILE)); assert sha(WFILE)==WT
        say(f'D125 on/off x keep L0H0 L1H0 both: position.0 only, position.1 and position.2 intact; dpy CPU torch={th.__version__} float64 threads={th.get_num_threads()}')
        say(f'prompt ~ draws={T} temp={TEMP} mask=1 seeds {FIRST}..{FIRST+N-1} n={N} per arm generated steps={N*T} arms={len(CELLS)}')
        fast=Fast(m); validate(m,fast,say)
        tic=time.monotonic()
        with gzip.GzipFile(filename=str(PAGES),mode='wb',mtime=0) as out:
            for lo in range(0,N,64):
                seeds=range(FIRST+lo,FIRST+lo+64); race=noise(seeds)
                for cell in CELLS:
                    ids=fast.draw(cell,race)
                    assert not (ids==1).any() and not ids[:,0].any()
                    for seed,row in zip(seeds,ids.tolist()):
                        line=json.dumps([seed,cell,m.decode(row)],ensure_ascii=False,separators=(',',':'))
                        out.write((line+'\n').encode())
                if (lo+64)%128==0:print('all arms',lo+64,'of',N,'elapsed',round(time.monotonic()-tic,1),flush=True)
        say('pages.jsonl.gz sha256 '+sha(PAGES)); say('weights end sha256 '+sha(WFILE)); assert sha(WFILE)==WT
        say('D125 generation PASS')

def retrieve(m):
    lines=LOG.read_text().splitlines()
    assert lines[0]=='writer.py sha256 '+sha(__file__) and lines[1]=='PREREG.md sha256 '+sha('PREREG.md')
    assert lines[-3]=='pages.jsonl.gz sha256 '+sha(PAGES) and lines[-2]=='weights end sha256 '+WT and lines[-1]=='D125 generation PASS'
    rows={c:[] for c in CELLS}
    with gzip.open(PAGES,'rt',encoding='utf8') as src:
        for line in src:
            seed,c,text=json.loads(line); ids=m.encode(text)
            assert seed==FIRST+len(rows[c]) and len(ids)==T+1 and ids[0]==0 and 1 not in ids and m.decode(ids)==text
            rows[c].append(ids)
    assert all(len(r)==N for r in rows.values())
    return {c:th.tensor(r) for c,r in rows.items()}

if __name__=='__main__':
    with th.inference_mode():
        m=load_checked();generate(m);retrieve(m)
