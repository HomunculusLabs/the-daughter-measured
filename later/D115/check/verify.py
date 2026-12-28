"""Recreate D115's statistics from the saved texts and stock forward, without calling any D115 code. Use campaign dpy in this directory."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, gzip, hashlib, os, time, itertools, datetime, math
import torch
here=Path.cwd()
assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D115-v'
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import load, WDIR, Daughter
root=here.parent/'20261227-burn-D115'
prior=root.parent/'20261225-burn-D39-repl'
wd=Path(WDIR); wt=wd/'model.safetensors'; config=wd/'config.json'; impl=wd.parents[1]/'daughter.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted(root.iterdir())+[wt,config,impl,prior/'output.txt',here/'PREREG.md',here/'verify.py']
dig={str(p):sha(p) for p in files}
start=time.monotonic()
logfile=open('output.txt','w',buffering=1)
def log(*args):
    print(*args,file=logfile); print(*args,flush=True)
log('D115-v start',datetime.datetime.now().astimezone().isoformat())
for p,d in dig.items(): log(d,p)
assert sha(wt)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert sha(root/'PREREG.md')=='1eed62a4910feb0f67071c3e7826ec8daf278a188c9200a164b104ab8b25ca03'
assert sha(here/'PREREG.md')=='a01c2c90c470453e05b016c62a0e224aece99c1c4c01646cb9d1b6d751384eb7'
receipt=(root/'output.txt').read_text()
for p in [impl,config,wt,root/'PREREG.md',root/'analyze.py',root/'report.py',root/'panel.pt']:
    assert sha(p) in receipt
for ln in receipt.splitlines():
    if ln.startswith('PRIOR '): assert ln.split('D39-repl ')[1] in (prior/'output.txt').read_text()
for key in ['PREREG.md','analyze.py','output.txt','report.py','brief.md']:
    log('source mtime',key,datetime.datetime.fromtimestamp((root/key).stat().st_mtime).astimezone().isoformat())
assert (root/'PREREG.md').stat().st_mtime < (root/'analyze.py').stat().st_mtime < (root/'output.txt').stat().st_mtime
assert receipt.count(sha(wt))==2 and receipt.count(sha(root/'PREREG.md'))==2
assert sha(root/'panel.pt')=='b0433ef3c627c7402fd2c68b753e89fa58abeffa19e2d0ed6ffb8e3ce48a1b5d'
N,L,K,FIRST,BS=1024,80,384,115390001,8
both=(0,1); temps=(0.85,0.50); labels='DCS'; eps=1e-9
assert N%(2*BS)==0
Z=torch.float64
book=torch.load(root/'panel.pt',map_location='cpu',weights_only=True)
assert (book['N'],book['T'],book['first'],book['plan'],book['code'])==(N,L,FIRST,sha(root/'PREREG.md'),sha(root/'analyze.py'))
cols=book['order']; J=len(cols)
assert len(set(cols))==J
log('dimensions',N,L,K,'columns',J,cols)

# No custom attention or writer. On independent copies remove the specified
# tensors before initialization, and set the pointer position tensor to -inf
# for the no-copy forward (does not affect any attention-head tensor).
def readers():
    ref=load(threads=1)
    assert (ref.id['~'],ref.id['＊'],len(ref.id),ref.c['heads'])==(0,1,K,2)
    log('stock',torch.__version__,ref.embed.dtype,ref.embed.device,torch.get_num_threads(),'threads nice',os.nice(0))
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and ref.embed.dtype==Z and ref.embed.device.type=='cpu'
    models={}
    for r,k in itertools.product(both,'I'+labels):
        if r and k=='I': models[r,k]=ref; continue
        tensors={a:v.clone() for a,v in ref.W.items()}
        for f in {'D':['descriptors'],'C':['bias'],'S':['input.word','output.word'],'I':[]}[k]:
            tensors[f]=torch.zeros_like(ref.W[f])
        if not r: tensors['position.2'].fill_(-torch.inf)
        models[r,k]=Daughter(tensors,json.loads(config.read_text()))
    for r in both:
        assert torch.equal(models[r,'D'].embed,ref.W['input.word'].T)
        assert torch.equal(models[r,'D'].unembed,ref.W['output.word'].T)
        assert torch.equal(models[r,'C'].unembed,ref.unembed) and torch.equal(models[r,'C'].embed,ref.embed)
        assert torch.allclose(ref.embed-models[r,'D'].embed,models[r,'S'].embed,atol=1e-13,rtol=0)
        assert torch.allclose(ref.unembed-models[r,'D'].unembed,models[r,'S'].unembed,atol=1e-13,rtol=0)
    return models

def dist(lp,temp):
    x=lp/temp
    x[:,:,1]=-torch.inf
    return x.softmax(-1)

def get_pages(g,h,m):
    p=root/f'pages-g{g}-h{h}.jsonl.gz'
    payload=gzip.decompress(p.read_bytes()); hh=hashlib.sha256(payload).hexdigest()
    assert f'{p.name} uncompressed sha256 {hh}' in receipt
    lines=[json.loads(l) for l in payload.splitlines()]; assert len(lines)==N
    assert [s for s,_ in lines]==list(range(FIRST,FIRST+N))
    pages=torch.tensor([[m.id[ch] for ch in text] for _,text in lines])
    assert pages.shape==(N,L+1) and not pages[:,0].any() and not pages.eq(1).any()
    assert torch.equal(book['ids'][g,h],pages)
    sample=(0,1,N//2,N-1)
    for i in sample:
        seed,text=lines[i]; assert m.generate('~',L,temps[h],seed)==text
    log(p.name,hh,'seeds',lines[0][0],lines[-1][0],'T',f'{temps[h]:.2f}','page validation, panel ids & generate exact',len(sample),'sample indices',sample)
    return pages

# Derive copy rescue from *normalized* stock cache, not per-word raw logits.
# Probability = (1 - gate) * p_vocab + copied. The log increment consists
# of log(1 - gate) plus log(1 + copied / ((1 - gate) * p_vocab)).
def rescue(off,slots,x,seen):
    g=slots.sum(-1,keepdim=True)
    v=1-g
    assert v.min()>0
    pt=torch.zeros_like(off).scatter_add(-1,x.unsqueeze(1).expand_as(slots),slots)
    assert torch.equal(pt.gt(0),seen)
    return (pt/(v*off.exp())).log1p(),(-g).log1p().expand_as(off)

# Full paths through the six sequential hybrid changes, not factorial weights.
def hybrid(cost):
    lookup={}
    for switch in itertools.product(both,repeat=3):
        a,b,c=(cost[r,k] for r,k in zip(switch,labels))
        lookup[switch]=((a>0)&((a-b)>eps)&((a-c)>eps)).to(torch.int8)
    score={k:torch.zeros_like(lookup[0,0,0]) for k in labels}
    for seq in itertools.permutations(range(3)):
        state=[0]*3
        for idx in seq:
            old=lookup[tuple(state)]; state[idx]=1
            score[labels[idx]]+=lookup[tuple(state)]-old
    return {'phi'+k:score[k].double()/6 for k in labels}

maxerr={}; firststep={}; ties=[0,0]
def err(k,x):
    v=float(x.abs().max()); assert math.isfinite(v)
    maxerr[k]=max(maxerr.get(k,0.),v)
    assert v<1e-10,(k,v)

def run_block(mod,g,h,pages,s0):
    x=pages[:,:L]; y=pages[:,1:]; b=x.shape[0]
    seen=(x.unsqueeze(-1)==torch.arange(K)).to(torch.int32).cumsum(1,dtype=torch.int32).bool()
    cacheI={}; cacheC={}
    intact={r:mod[r,'I'].forward(x,cacheI if r else None) for r in both}
    qw,qc=(dist(intact[1],t) for t in temps)
    qgen=dist(intact[g],temps[h])
    for i in range(b):
        rng=torch.Generator().manual_seed(FIRST+s0+i)
        chosen=torch.cat([torch.multinomial(row,1,generator=rng) for row in qgen[i]])
        assert torch.equal(chosen,y[i]),('stored writer path',g,h,s0+i)
    for q in [qw,qc,qgen]:
        err('q mass',q.sum(-1)-1); assert not q[:,:,1].any()
    cost={}; z={'mass':torch.ones_like(qc)}
    for r in both:
        err('raw mass',intact[r].exp().sum(-1)-1)
        for k in labels:
            alt=mod[r,k].forward(x,cacheC if r and k=='C' else None)
            err('raw mass',alt.exp().sum(-1)-1)
            cost[r,k]=intact[r]-alt
            if k=='C' and not r: c0=alt
        ranks,order=torch.stack([cost[r,k] for k in labels],-1).sort(dim=-1,descending=True)
        nobody=ranks[...,0]<=0; tie=(~nobody)&(ranks[...,0]-ranks[...,1]<=eps)
        ties[r]+=int(tie.sum())
        for j,k in enumerate(labels):
            s=k+str(r)
            z['w'+s]=(order[...,0]==j)&~(tie|nobody)
            z['h'+s]=cost[r,k]
            other=torch.where(order[...,0]==j,ranks[...,1],ranks[...,0])
            z['m'+s]=cost[r,k]-other.relu()
        z['tie'+str(r)]=tie; z['none'+str(r)]=nobody
        z['close'+str(r)]=z['wD'+str(r)]&(z['mD'+str(r)]<=.1)
        z['wonH'+str(r)]=cost[r,'D']*z['wD'+str(r)]
        for t,q in enumerate([qw,qc]):
            prompt=(q[:,0]*z['wD'+str(r)][:,0]).sum(1)
            firststep.setdefault((t,r),float(prompt[0])); err('first-step invariance',prompt-firststep[t,r])
    a,u=rescue(intact[0],cacheI['copy'],x,seen)
    c,v=rescue(c0,cacheC['copy'],x,seen)
    z['Cnum']=a-c; z['Cnorm']=u-v
    err('census rescue split',cost[1,'C']-cost[0,'C']-z['Cnum']-z['Cnorm'])
    err('first numerator',z['Cnum'][~seen]); err('intact copy formula',intact[1]-intact[0]-a-u)
    for k,j in ('CD','DC','SD','DS'):
        z[k+j]=z['w'+k+'0']&z['w'+j+'1']
    z['gain']=~z['wD0']&z['wD1']; z['loss']=z['wD0']&~z['wD1']
    z.update(hybrid(cost))
    err('permutation sum',sum(z['phi'+k] for k in labels)-z['wD1'].double()+z['wD0'].double())
    assert set(z)==set(cols)
    return z,seen,qw,qc,y

# Fully separate binning by history, seed half, first/repeat. Columns
# summed as q-weighted prefix outcomes, with effective support from sum q².
def arm(models,g,h,pages,bank):
    tab={k:torch.empty((N,J),dtype=Z) for k in ('emit','warm','cold','first','repeat')}
    for s in range(0,N,BS):
        sl=slice(s,s+BS)
        z,seen,qw,qc,y=run_block(models,g,h,pages[sl],s)
        roi=bank[h,int(s>=N//2)]
        for j,col in enumerate(cols):
            f=z[col]
            tab['emit'][sl,j]=f.gather(-1,y[:,:,None]).squeeze(-1).double().mean(-1)
            tab['warm'][sl,j]=(qw*f).sum(-1).mean(-1)
            d=qc*f
            tab['cold'][sl,j]=d.sum(-1).mean(-1)
            for u,key in enumerate(('first','repeat')):
                val=d*(seen if u else ~seen)
                tab[key][sl,j]=val.sum(-1).mean(-1)
                roi[u,j]+=val.sum(0)
        for u,m in enumerate([~seen,seen]): roi[u,J]+=(qc*m).square().sum(0)
        if (s+BS)%(N//2)==0: log('G',g,'h',h,'rescored',s+BS,'elapsed',round(time.monotonic()-start,1))
        del z,seen,qw,qc,y
    err('status split',tab['cold']-tab['first']-tab['repeat'])
    assert set(tab)==set(book['data'][g,h])
    for key in tab: err('seed table '+key,tab[key]-book['data'][g,h][key])
    log('G',g,'h',h,'draws reproduced from stock forward',N*L,'rows checked',N,'fields in each',J,'tables',len(tab))
    return tab

def compare_matches(g,bank):
    assert cols[0]=='mass'
    result={}
    specs=[('pool',slice(None),N),('halfA',0,N//2),('halfB',1,N//2)]
    for group,sub,n in specs:
        rows=bank[:,sub].sum(1) if group=='pool' else bank[:,sub]
        for mode in (['joint','rep','new'] if group=='pool' else ['joint']):
            groupkeys=list(itertools.product(both,{'rep':(1,),'new':(0,)}.get(mode,both)))
            vv=torch.stack([rows[idx] for idx in groupkeys]).flatten(-2)
            mass=vv[:,0]; valid=(mass>0).all(0)
            ns=int(valid.sum()); common=mass[:,valid].min(0).values
            overlap=float(common.sum())/(L*n)
            weights=common/common.sum(); estimated={}
            saved,oldn,old=book['matched'][g][group,mode]
            assert oldn==ns and abs(overlap-saved)<1e-12 and set(old)==set(groupkeys)
            for i,k in enumerate(groupkeys):
                avg=(vv[i,:J,valid]/mass[i,valid])@weights
                err('matched tables',avg-old[k]); estimated[k]=avg
            log('MATCH G%d'%g,group,mode,'minimum overlap %',f'{100*overlap:.4f}','positive strata',ns,'all columns checked')
            result[group,mode]=(overlap,ns,estimated)
    assert set(result)|{('pool','ess5')}==set(book['matched'][g])
    torch.save(bank.sum(1),f'pooled{g}.pt')
    log('pending Kish support check: independent bin sums',g,sha(here/f'pooled{g}.pt'))
    return result

@torch.inference_mode()
def main():
    m=readers(); synth={}; matched={}
    for g in both:
        bank=torch.zeros(2,2,2,J+1,L,K,dtype=Z)
        for h in both:
            pages=get_pages(g,h,m[g,'I'])
            synth[g,h]=arm(m,g,h,pages,bank)
        matched[g]=compare_matches(g,bank); del bank
    assert set(synth)==set(book['data'])==set(book['ids'])
    log('independent re-scoring: paths',len(synth)*N,'draws',len(synth)*N*L,'candidate entries per reader',len(synth)*N*L*K,'seed-table scalars',sum(t.numel() for a in synth.values() for t in a.values()),'matched-table scalars excluding Kish sensitivity',sum(t.numel() for a in matched.values() for _,_,v in a.values() for t in v.values()))
    log('ties by reader',ties,'step one expected D share q,r',firststep)
    for key,e in maxerr.items(): log('max error',key,f'{e:.7g}')
    ritual=m[1,'I'].generate('~',L,temperature=.85,seed=20261227)
    assert (root/'poem.txt').read_text()==ritual+'\n' and json.dumps(ritual,ensure_ascii=False) in receipt
    log('poem exact 20261227',json.dumps(ritual,ensure_ascii=False))
    fresh=load(threads=1); assert all(torch.equal(t,m[1,'I'].W[k]) for k,t in fresh.W.items())
    for key,val in dig.items(): assert sha(Path(key))==val
    torch.save({'data':synth,'matched':matched,'cols':cols,'hashes':dig},'rederived.pt')
    log('stock reload and pre/post input hashes unchanged',sha(wt),'original prereg',sha(root/'PREREG.md'))
    log('FULL STOCK REPLAY PASS',round(time.monotonic()-start,1),'s; rederived.pt',sha(here/'rederived.pt'))

if __name__=='__main__': main()
