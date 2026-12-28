"""D120. CPU, read-only. Stock loader and D73's pinned incremental sampler;
new fixed-page replay reads native attention, replaces a summand after OV.
"""
import sys
sys.dont_write_bytecode=True
import os, time, csv, hashlib, copy
from pathlib import Path
import torch as t
import torch.nn.functional as F
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from common import load, WDIR, poem
from daughter import rms_norm

D73=Path('../20261225-burn-D73'); WEIGHT=Path(WDIR)/'model.safetensors'
PR=Path('PREREG.md'); HASH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
T=80; V=384; N=1536; SEED=1202701000; LATE=12; OLD=4; BATCH=16
HEAD='layers.0.heads.1'; SIGNS='~＊。\n，？！ '; DELIMS='。？！\n~'
t.set_grad_enabled(False); t.set_default_dtype(t.float64)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def hashgate(stage):
    h=sha(WEIGHT); print(stage,'weight SHA256',h,'PREREG SHA256',sha(PR),flush=True)
    assert h==HASH

def init():
    hashgate('start'); m=load(threads=1)
    print('D120 EIM-1 | L0H1 | torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),'dtype',m.embed.dtype,'device',m.embed.device,m.c,flush=True)
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and len(m.vocab)==V
    assert len(set(m.encode(SIGNS)))==8 and m.id['＊']==1
    return m

def verify(errs,k,value,tol=1e-9):
    e=float(value.abs().max()); assert e<tol,(k,e); errs[k]=max(errs[k],e)

def report_errors(errors):
    print('GATES max absolute errors (tol 1e-9)')
    for k,v in sorted(errors.items()): print(k,'%.8g'%v)

def pagepair(z): return z.reshape(-1,2,*z.shape[1:]).flip(1).reshape_as(z)

def table(m,errs):
    W=m.W; desc=W['descriptors']; scale=(m.embed.square().mean(-1,True)+1e-6).sqrt()
    def ov(h): return h @ W[HEAD+'.v'].T @ W[HEAD+'.o'].T
    def part(idx): return ov((W['input.meaning'][:,idx] @ desc[idx,:]).T / scale)
    keep=t.tensor([c not in SIGNS for c in m.vocab]); final=desc[96:115].argmax(0)
    assert keep.sum()==376 and (desc[96:115][:,keep].max(0).values>0).all()
    src=F.one_hot(final,19)*keep[:,None]; tags=(desc[:96].T>0)&keep[:,None]
    tbl={'old':ov(rms_norm(m.embed)),'sound':part(slice(96,128)),'final':part(slice(96,115)),
         'rest':part(slice(115,128)),'tags':part(slice(0,96))}
    tbl['han']=tbl['sound']*keep[:,None]
    verify(errs,'ov split sound = final + rest',tbl['sound']-tbl['final']-tbl['rest'])
    verify(errs,'ov split old = word + tags + sound',tbl['old']-ov(W['input.word'].T/scale)-tbl['tags']-tbl['sound'])
    g=t.Generator().manual_seed(1202702); subsets=[]
    for k in range(24):
        idx=t.randperm(96,generator=g)[:32].sort().values
        name='tag%02d'%k; tbl[name]=part(idx); subsets.append((name,idx.tolist()))
    Path('controls.tsv').write_text(''.join(key+'\t'+','.join(map(str,idx))+'\n' for key,idx in subsets))
    print('Full sound 96..127; final 96..114; rest 115..127; tags 0..95; 24 subsets of 32, seed 1202702; sha256',sha('controls.tsv'))
    print('labels rows 96..114 counts',src.sum(0).tolist(),'total',int(src.sum()))
    return keep,final,src,tags,tbl

def attention(m,h,layer,num):
    n=f'layers.{layer}.heads.{num}'; W=m.W
    a=m._scores(h,n,num).softmax(-1)
    return a,(a@(h@W[n+'.v'].T))@W[n+'.o'].T

def layer0(m,ids,tab,errs):
    emb=m.embed[ids]; h=rms_norm(emb)
    _,companion=attention(m,h,0,0); a,head=attention(m,h,0,1)
    verify(errs,'stock head via token lookup',head-a@tab['old'][ids])
    aold=t.tril(a,diagonal=-OLD)
    return emb+(companion+head),head,aold

def logits(m,x):
    W=m.W
    for l in [0,1]:
        if l:
            h=rms_norm(x); x=x+(attention(m,h,1,0)[1]+attention(m,h,1,1)[1])
        x=x+((rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T)
    h=rms_norm(x)
    return h@m.unembed.T+W['bias'][:x.size(1)],h

def mixed(m,ids,logit,h):
    # Raw probability, only needed for gates and descriptive mass. The pointer
    # contribution is identically zero on the common unseen support.
    ptr=m._scores(h,'pointer',2); p=t.cat((logit,ptr),-1).softmax(-1)
    return p[...,:V].scatter_add(2,ids[:,None,:].expand(-1,ids.size(1),-1),p[...,V:])

def direct_gates(m,ids,logit,h,off_logit,off_h,ok,aold,tab,errs):
    z=copy.copy(m); z.W=dict(m.W); z.W[HEAD+'.v']=t.zeros_like(m.W[HEAD+'.v'])
    cache={}; lp=m.forward(ids,cache); lp0=z.forward(ids)
    verify(errs,'stock logP vs native',lp-mixed(m,ids,logit,h).log())
    verify(errs,'off logP vs native V zero',lp0-mixed(m,ids,off_logit,off_h).log())
    verify(errs,'aold vs stock cached a',t.tril(cache[HEAD],diagonal=-OLD)-aold)
    assert not cache['copy'].isnan().any()
    for name,l,v in [('stock',lp,logit),('off',lp0,off_logit)]:
        cond=(l.masked_fill(~ok,-t.inf)).softmax(-1)
        verify(errs,name+' unseen mixed vs vocabulary',cond-v.masked_fill(~ok,-t.inf).softmax(-1))
    # Construct values another way: explicitly remove rows before V at the
    # true original divisor. Weight by cached QK and sum near/far separately.
    W=m.W; E=m.embed[ids]; sc=(E.square().mean(-1,True)+1e-6).sqrt(); orig=cache[HEAD]
    near=orig-aold
    for label,n in [('sound',96),('final',96)]:
        k=128 if label=='sound' else 115
        rem=t.cat((W['descriptors'][:n],t.zeros_like(W['descriptors'][n:k]),W['descriptors'][k:]))
        modified=(W['input.word']+W['input.meaning']@rem).T[ids]/sc
        expected=(near@(E/sc@W[HEAD+'.v'].T)+aold@(modified@W[HEAD+'.v'].T))@W[HEAD+'.o'].T
        verify(errs,label+' removal vs direct masked value',expected-(orig@tab['old'][ids]-aold@tab[label][ids]))

def make_pages(m,errs):
    # Only sampler is reused. No helper that writes artifacts to D73 is called.
    assert sha(D73/'core.py')=='c48baf22f37a5b63c68677f9b2e385e61200fc9bca5052c50d87ed70d845d4d4'
    sys.path.insert(0,str(D73.resolve()))
    from core import sampler
    print('D73 sampler sha256',sha(D73/'core.py'),'fresh seeds',SEED,'through',SEED+N-1,'~ + 80 at 0.85',flush=True)
    pages=[]
    for j in range(0,N,64):
        ids,lp=sampler(m,SEED+j,min(64,N-j)); pages.append(ids)
        verify(errs,'sampler logP all fresh pages',lp-m.forward(ids[:,:T]))
        if j in (0,N-64):
            for k in (0,1,63): assert m.decode(ids[k].tolist())==poem(m,SEED+j+k)
        if (j+64)%384==0: print('stock pages',j+64,flush=True)
    data=t.cat(pages); assert data.shape==(N,T+1) and (data[:,0]==0).all() and not (data==1).any()
    text=''.join(m.decode(row).replace('\n','⏎').replace(' ','␠')+'\n' for row in data.tolist()); Path('fresh.txt').write_text(text)
    print('stock generate matches sampler 6/6; fresh.txt sha256',sha('fresh.txt'))
    Path('poem.txt').write_text(poem(m,20261227)+'\n'); print('poem.txt seed 20261227 separate',sha('poem.txt'))
    return data

if __name__=='__main__':
    m=init(); hashgate('end')
