"""D114-v, verify each path by teacher forcing stock Daughter.forward and drawing again.
Use recovered joint vocabulary (subtract copy), a prefix dictionary and a scalar
circular walk in copy slots. No import of D114 code; no writes to its directory.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, hashlib, json, math, time
from collections import defaultdict, Counter
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D114-v'
src=here.with_name('20261227-burn-D114')
sys.path.insert(0,str(here.parents[1]))
from tools.common import load,WDIR
import torch
from torch import float64 as fp

def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def log(*x): print(*x,file=out,flush=True)
W=Path(WDIR)/'model.safetensors'
HASH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
SEP=set('~。？！ ，\n')
# Streaming overlap: update a prefix character's successor histogram, then query the current character.
def risks(text):
    seen=defaultdict(Counter); prev=None
    for k,ch in enumerate(text[:-1]):
        if ch=='~': seen.clear()
        if ch in SEP: prev=None; continue
        if prev is not None: seen[prev][ch]+=1
        prev=ch
        blocked={x for x,times in seen[ch].items() if times>1}
        if blocked: yield k,blocked

def fixture():
    assert list(risks('~我我我我我'))==[(3,{'我'}),(4,{'我'})]
    assert list(risks('~月兒 月兒。月~月兒'))==[(7,{'兒'})]
    assert list(risks('~我你。我他。我你。我他。我。'))[-1][1]=={'你','他'}
    for b in SEP:
        assert list(risks('~花'+b+'兒花'+b+'兒花兒'))==[]
    assert list(risks('~花兒花兒~花兒'))==[]
    log('Prefix fixtures PASS, including multiple candidates and overlap')

def remove(text,masses,uniform,banned):
    # Split the slot containing the start; take the suffix, later slots, earlier slots, then prefix.
    ja=[(j,p) for j,p in enumerate(masses) if text[j] not in SEP]
    total=math.fsum(p for j,p in ja if text[j] in banned)
    eligible=math.fsum(p for j,p in ja)
    assert 0<total<=eligible
    skip=uniform*eligible
    for i,(j,p) in enumerate(ja):
        if p>skip: break
        skip-=p
    else: raise AssertionError('no start')
    cycle=[(j,p-skip)]+ja[i+1:]+ja[:i]+[(j,skip)]
    deleted=[0.]*len(masses); rest=total
    for k,size in cycle:
        dec=min(rest,size); deleted[k]+=dec; rest-=dec
        if rest<=0: break
    err=abs(math.fsum(deleted)-total)
    assert err<1e-10 and all(0<=d<=p+1e-15 and (not d or ch not in SEP) for d,p,ch in zip(deleted,masses,text))
    return deleted,err

def transform(p):
    # The common normalization of the remaining mass cancels after temperature and masking.
    assert p.min()>=-1.e-13
    u=p.clamp_min(0).pow(1/.85); u[...,1]=0
    return u/u.sum(-1,keepdim=True)

def replay(m,rows):
    T=80; V=len(m.vocab); n=len(rows); b=n*4
    texts=[s for r in rows for s in r['text']]
    assert V==384 and len(texts)==b and all(len(s)==81 and s.startswith('~') and '＊' not in s for s in texts)
    full=torch.tensor([m.encode(s) for s in texts]); x=full[:,:-1]; y=full[:,1:]
    assert not (full==1).any()
    cache={}; stock=m.forward(x,cache).exp(); slot=cache['copy']
    assert slot.triu(1).abs().max()==0
    # The saved paths, not a reimplementation of the worker's fast decoder, supply stock prefixes.
    dest=x[:,None,:].expand(-1,T,-1)
    copies=torch.zeros_like(stock).scatter_add_(2,dest,slot)
    floor=stock-copies
    ban=torch.zeros_like(stock,dtype=torch.bool); arc=torch.zeros_like(slot)
    err=0.; multi=0
    for i,text in enumerate(texts):
        seed=rows[i//4]['seed']; starts=torch.rand(T,generator=torch.Generator().manual_seed(seed+2000000000),dtype=fp).tolist()
        for t,victims in risks(text):
            idx=[m.id[v] for v in victims]; ban[i,t,idx]=True; multi+=len(idx)>1
            walk,miss=remove(text,slot[i,t,:t+1].tolist(),starts[t],victims)
            err=max(miss,err); arc[i,t,:t+1]=torch.tensor(walk,dtype=fp)
    cut=torch.zeros_like(stock).scatter_add_(2,dest,arc)
    veto=copies*ban
    err=max(err,(cut.sum(-1)-veto.sum(-1)).abs().max().item()); assert err<1e-10
    assert (cut[:,:,[m.id[ch] for ch in SEP]]==0).all()
    assert (cut-copies).max()<1.e-13 and (veto-copies).max()<=0
    deletion=torch.zeros_like(stock); deletion[1::4]=copies[1::4]; deletion[2::4]=veto[2::4]; deletion[3::4]=cut[3::4]
    assert torch.equal(deletion[2::4]*ban[2::4],deletion[2::4])
    p=transform(stock-deletion)
    norm=(p.sum(-1)-1.).abs().max().item(); assert norm<1.e-12
    assert torch.allclose(transform(floor[1::4]),p[1::4],rtol=0,atol=1.e-12)
    # Torch's one-sample multinomial uses exponential noise. Re-draw a contiguous row per step for each seed.
    draws=torch.empty((n,T,V),dtype=fp)
    for i,row in enumerate(rows):
        gen=torch.Generator().manual_seed(row['seed'])
        for step in range(T): draws[i,step].exponential_(generator=gen)
    outids=(p.reshape(n,4,T,V)/draws[:,None]).argmax(-1).reshape(b,T)
    assert torch.equal(outids,y),('nonreplay',rows[0]['seed'],torch.nonzero(outids!=y)[:5])
    # Check every column of the JSONL, with the source's last three diagnostics defined only for stock histories.
    expected=torch.tensor([v for row in rows for v in row['stats']],dtype=fp)
    real=torch.zeros_like(expected)
    kept=(slot.sum(-1)-deletion.sum(-1))/(1.-deletion.sum(-1))
    real[:,0]=ban.any(-1).sum(-1); real[:,1]=veto.sum((-2,-1)); real[:,2]=deletion.sum((-2,-1))
    real[:,3]=(cut*ban).sum((-2,-1)); real[:,4]=copies[:,:,[i for i,ch in enumerate(m.vocab) if ch not in SEP]].sum((-2,-1))
    real[:,5]=ban.gather(2,y[...,None]).sum((-2,-1)); real[:,6]=(ban*p).sum((-2,-1))
    real[:,7]=slot.sum((-2,-1)); real[:,8]=kept.sum(-1)
    for k,sub in enumerate((veto,cut,copies),9):
        real[::4,k]=(ban[::4]*transform(stock[::4]-sub[::4])).sum((-2,-1))
    delta=(real-expected).abs().max().item()
    assert delta<1e-10,(rows[0]['seed'],delta)
    return real.reshape(n,4,-1).sum(0),err,delta,norm,multi

@torch.inference_mode()
def main():
    t0=time.monotonic(); log('D114-v prereg',digest(here/'PREREG.md'),'D114 prereg',digest(src/'PREREG.md'))
    log('before SHA256',digest(W)); assert digest(W)==HASH
    m=load(threads=1)
    log('torch',torch.__version__,'device',m.embed.device,'dtype',m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0))
    assert m.embed.dtype==fp and torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    rows=[json.loads(s) for s in (src/'poems.jsonl').read_text().splitlines()]
    assert [x['seed'] for x in rows]==list(range(114272001,114275073))
    log('poems.jsonl',digest(src/'poems.jsonl'),'N',len(rows),'seeds',rows[0]['seed'],rows[-1]['seed'],'bare ~ 80 steps at 0.85')
    fixture()
    assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(src/'poem.txt').read_text()
    log('ritual seed 20261227 exact')
    saved=m.W['position.2']
    try:
        for ix,arm in enumerate(('stock','off')):
            if ix: m.W['position.2']=torch.full_like(saved,-torch.inf)
            for row in rows[:8]: assert m.generate('~',80,.85,row['seed'])==row['text'][ix]
            log('reference generate()',arm,'8/8 PASS')
    finally: m.W['position.2']=saved
    total=torch.zeros((4,12),dtype=fp); e=d=f=mult=0
    for k in range(0,len(rows),8):
        stat,ee,dd,ff,mm=replay(m,rows[k:k+8]); total+=stat; e=max(e,ee); d=max(d,dd); f=max(f,ff); mult+=mm
        if (k+8)%512==0: log('replayed through',k+8,'elapsed seconds',round(time.monotonic()-t0,2))
    n=len(rows)*80
    log('all causal forward paths and seed redraws PASS',4*len(rows),'texts',4*n,'draws; zero mismatches; simultaneous completion sets with multiple ids',mult)
    log('maximum aggregate raw deletion error',e,'normalization error',f,'per-record max abs stats deviation',d,'sign removal 0')
    for label,a in zip(('stock','off','gate','random'),total):
        log(label,'at-risk',int(a[0]),'completions',int(a[5]),'mean probability',f'{a[6]/a[0]:.5f}','overlap',f'{a[3]/a[1]:.6f}','deleted',f'{a[2]/n:.6f}')
    log('on stock at risk: stock, gate, random, off',*[f'{total[0,i]/total[0,0]:.5f}' for i in (6,9,10,11)])
    log('after SHA256',digest(W)); assert digest(W)==HASH
    log('PASS end model checks')

if __name__=='__main__':
    with open('replay.txt','w') as out: main()
    print('Full forward replay passed.')
