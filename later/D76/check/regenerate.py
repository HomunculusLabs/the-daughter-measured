"""Independent D76-v generation; dpy regenerate.py. No import from D76.
Use precomposed bilinear operators applied to a history of normalized states.
Use exponentiated, *unnormalized* bid weights through to the sampler.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, json, math, time, os
from collections import Counter
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261225-burn-D76-v'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR
import torch as th
th.set_num_threads(1)
th.set_default_dtype(th.float64)
th.set_grad_enabled(False)
original=here.with_name('20261225-burn-D76')
weights=Path(WDIR)/'model.safetensors'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
ourpre='dc481a1961843f9454566aced31818d63d5dd73361c821d2e63d4761e34897ba'
origpre='278b26ed76fd4906032a0fc0afbc41844ab319d62086d9e9b74d8026974ac22f'
splits={'anchor':(1,24,.85),'fit':(76013001,1024,.85),'test':(76023001,512,.85),'transport':(76033001,256,1.)}
def check(tag):
    for name,f,h in [('weights',weights,expected),('D76-v prereg',here/'PREREG.md',ourpre),('D76 prereg',original/'PREREG.md',origpre)]:
        actual=sha(f)
        print(tag,name,actual,flush=True)
        assert actual==h
def rng(seed):return th.Generator(device='cpu').manual_seed(seed)
def norm(y):return y/th.sqrt(th.mean(y*y,dim=1,keepdim=True)+1e-6)

def generator(stock):
    w=stock.W
    QK={}; VO={}
    # Precompute Q_half^T K_half / sqrt(d), and V^T O^T
    for key in w:
        if key.endswith('.q'):
            name=key[:-2]
            q,k=w[key],w[name+'.k']
            QK[name]=th.cat([x.T@y/math.sqrt(128) for x,y in zip(q.chunk(2),k.chunk(2))],dim=1)
            if name!='pointer':VO[name]=(w[name+'.o']@w[name+'.v']).T.contiguous()
    assert len(QK)==5 and len(VO)==4
    lookup=w['descriptors'].T@w['input.meaning'].T+w['input.word'].T
    # Each frame is (history of normalized residuals), not cached K/Vs.
    def run(seeds,temp,forced=None):
        b=len(seeds); n=80 if forced is None else forced.size(1)
        gen=list(map(rng,seeds))
        ids=th.zeros((b,n+1),dtype=th.long)
        if forced is not None: ids[:,:n]=forced
        history=th.empty(3,b,n,128)
        raw=th.empty(b,n,384); genprob=th.empty_like(raw); slot=th.zeros(b,n,n); gate=th.empty(b,n)
        def bid(name,table,depth):
            prev,cur=(state@QK[name]).chunk(2,dim=-1)
            hist=history[depth,:,:t+1]
            score=(hist@cur.unsqueeze(2)).squeeze(2)
            if t:score[:,1:]+=(hist[:,:t]@prev.unsqueeze(2)).squeeze(2)
            return score+w['position.'+str(table)][t,:t+1]
        for t in range(n):
            res=lookup[ids[:,t]]
            for ell in (0,1):
                state=norm(res)
                history[ell,:,t]=state
                layer=f'layers.{ell}.'
                for h in (0,1):
                    head=layer+'heads.'+str(h)
                    att=bid(head,h,ell).softmax(1)
                    pooled=th.bmm(att.unsqueeze(1),history[ell,:,:t+1]).squeeze(1)
                    res=res+pooled@VO[head]
                res=res+(norm(res)@w[layer+'first'].T).clamp_min(0)@w[layer+'second'].T
            state=norm(res)
            history[2,:,t]=state
            copy=bid('pointer',2,2).exp()
            lex=(state@w['output.word']+(state@w['output.meaning'])@w['descriptors']+w['bias'][t]).exp()
            c=copy.sum(1);den=lex.sum(1)+c
            slot[:,t,:t+1]=copy/den[:,None]
            gate[:,t]=c/den
            lex.scatter_add_(1,ids[:,:t+1],copy)
            raw[:,t]=lex/den[:,None]
            lex[:,1]=0
            sampling=lex.pow(1/temp)
            sampling/=sampling.sum(1,keepdim=True)
            genprob[:,t]=sampling
            if forced is None:
                ids[:,t+1]=th.stack([th.multinomial(row,1,generator=g) for g,row in zip(gen,sampling)]).ravel()
        # Entire sequence through unmodified stock. Ground truth is its raw joint mass.
        cache={}
        lp=stock.forward(ids[:,:n],cache)
        true=cache['copy'].sum(-1)
        stockraw=lp.exp();lp[:,:,1]=-th.inf
        stockdraw=(lp/temp).softmax(-1)
        for name,a,b0 in [('slot',slot,cache['copy']),('merged',raw,stockraw),('sampler',genprob,stockdraw),('gate',gate,true)]:
            err(name,a,b0)
        if forced is not None or seeds[0]==splits['test'][0]:
            for u in range(n):
                single={}
                step=stock.forward(ids[:1,:u+1],single)
                err('prefix_merged',step[0,-1].exp(),raw[0,u]);err('prefix_g',single['copy'][0,-1].sum(),gate[0,u])
        return ids, true
    return run
errors=Counter()
def err(name,a,b):
    maximum=(a-b).abs().max().item(); assert maximum<1e-9,(name,maximum)
    errors[name]=max(maximum,errors[name])

def main():
    start=time.monotonic()
    check('independent generation start')
    model=load(threads=1)
    assert model.embed.device.type=='cpu' and th.get_num_threads()==1 and model.embed.dtype==th.float64
    assert model.id['~']==0 and model.id['＊']==1 and model.id['。']==2
    print(th.__version__,model.c,'device',model.embed.device,'threads',th.get_num_threads(),'nice',os.nice(0),flush=True)
    f=generator(model)
    probe=th.tensor([model.encode(('~我愛你。＊愛你。\n'*16)[:128]),model.encode('愛'*128),model.encode('＊'*128)])
    f([90,91,92],.85,probe)
    print('Full period probe: repeated including unknown, all 愛, all ＊, PASS',flush=True)
    path=here/'poem.txt'
    path.write_text(model.generate('~',80,.85,20261225))
    assert sha(path)==sha(original/'poem.txt')
    print('ritual 20261225',sha(path))
    rows=0; seen=set()
    for label,(first,size,temp) in splits.items():
        strings=[];tot=0.
        for i in range(0,size,64):
            seeds=range(first+i,first+min(i+64,size))
            ids,g=f(seeds,temp)
            assert not (ids==1).any()
            strings.extend(model.decode(x) for x in ids.tolist())
            tot+=float(g.sum())
        for ix in [0,1,size//2,size-1]:
            assert model.generate('~',80,temp,first+ix)==strings[ix]
        overlap=len(seen & set(strings));seen.update(strings)
        file=here/(label+'.json')
        file.write_text(json.dumps(strings,ensure_ascii=False))
        mean=tot/size/80
        if label=='anchor':assert format(mean,'.3f')=='0.261'
        else: rows+=size*80
        print(f'{label}: seeds={first}..{first+size-1} T={temp:.2f} poems={size} steps={size*80} literal stock matches 4/4; duplicate with previous sets={overlap}; g mean={mean:.8f} round={mean:.3f} sha256={sha(file)} elapsed={time.monotonic()-start:.1f}s',flush=True)
    print('non-anchor rows',rows,'independent vs stock max absolute errors (tolerance 1e-9)',dict(errors),flush=True)
    check('independent generation end')
    print('Independent generation PASS',flush=True)
if __name__=='__main__':
    with open('regeneration.txt','w',buffering=1) as log:
        sys.stdout=log
        main()
