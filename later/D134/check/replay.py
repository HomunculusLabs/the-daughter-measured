"""D134-v. Generate independently, recompute laws and compare by seed. No imports from the target."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D134-v'
os.environ['TMPDIR']=os.environ['XDG_CACHE_HOME']=str(here)
sys.path.insert(0,str(here.parents[1]/'tools'))
import hashlib,csv,gzip,json,time,math,array,traceback,itertools,re
import torch
from common import load,Daughter,WDIR,ROOT
from daughter import rms_norm
from torch.nn.functional import linear

remote=here.with_name('20261227-burn-D134')
source=(remote/'output.txt').read_text()
weight=Path(WDIR)/'model.safetensors'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
hashw='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
hashp='70832878f277f1bf6d1e93a7d444cc8730f311b67e5b8df2e9a952091e6a0125'
hashv='77cf5a9be9f9b181a24aa577bd7756c8689228c68030f4cc60226a9bb9f09212'
start=time.monotonic()
def say(*s):
    print(*s,file=log,flush=True)
    print(*s,flush=True)

def pins(flag):
    assert sha(weight)==hashw and sha(remote/'PREREG.md')==hashp and sha(here/'PREREG.md')==hashv
    for key in [hashw,hashp]: assert source.count(key)==2
    say('SHA256',flag,'model',hashw,'D134 prereg',hashp,'verification prereg',hashv)

arms='stock T8m G8m D32 I32 O32 Rest Tag32 Sound32 Tag96 Row Split'.split()
first=134270000
nfree,nlaw,steps,batch=2048,1024,80,128
D='descriptors'

def encode(a):
    # a is a stack of scale groups; the last dimension is always a group.
    m=torch.maximum(-a.amin(-1),a.amax(-1)).unsqueeze(-1)
    delta=torch.where(m>0,m/127,torch.ones_like(m))
    q=torch.round(a/delta)
    assert q.abs().max()<=127 and delta.dtype==torch.float32 and delta.isfinite().all()
    c=q.to(torch.int8)
    decoded=delta*c
    assert ((decoded-a).abs() <= delta*0.5001).all()
    return decoded,c.nbytes,delta.nbytes

def pack(one,arm,cfg):
    w={}; nbytes=0;scbytes=0
    fine={'D32':D,'I32':'input.word','O32':'output.word'}.get(arm)
    for name,raw in one.items():
        x=raw.float()
        if name=='bias': x=x[:1]
        if arm=='G8m' or name==fine or (arm=='Rest' and name!=D):
            z,n,s=encode(x.unfold(-1,32,32))
        elif name==D and arm=='Row':
            z,n,s=encode(x)
        elif name==D and arm=='Split':
            top,n0,s0=encode(x[:96].ravel()); bot,n1,s1=encode(x[96:].ravel())
            z,n,s=torch.cat([top,bot]),n0+n1,s0+s1
        else:
            z,n,s=encode(x.ravel())
            if name==D and arm in {'Sound32','Tag32','Tag96'}:
                region=slice(0,96) if arm.startswith('Tag') else slice(96,128)
                size=96 if arm=='Tag96' else 32
                block,_,sb=encode(x[region].unfold(-1,size,size))
                z.view_as(x)[region]=block.flatten(1)
                s+=sb # overwrite corresponding codes, keep the global scale
        nbytes+=n;scbytes+=s
        w[name]=z.view_as(x).repeat(raw.shape[0]//x.shape[0],1)
        assert w[name].size()==raw.size()
    pay=nbytes+scbytes
    diff=(w[D].double()-one[D]); rmse=[v.square().mean().sqrt().item() for v in diff.split([96,32])]
    line=f'PACK {arm} codes={nbytes} scales={scbytes//4} scale_bytes={scbytes} payload={pay} '
    assert line in source and f'ERROR {arm} tag_RMSE={rmse[0]:.9f} sound_RMSE={rmse[1]:.9f}' in source
    say(line,f'tag_RMSE={rmse[0]:.9f} sound_RMSE={rmse[1]:.9f}')
    return Daughter(w,cfg,torch.float32),pay

def paired_random(offset):
    seeds=range(first+offset,first+offset+batch)
    return torch.stack([torch.empty(steps*384,dtype=torch.float64).exponential_(generator=torch.Generator().manual_seed(seed)).view(steps,384) for seed in seeds])

def sampler(logp):
    logp=logp/0.85
    logp[...,1]=-math.inf
    return torch.softmax(logp,-1).to(torch.float64)

# Cache each attention module separately, keeping the previous raw key half.
# Project each query, key and value in its own linear call. No fused KV tables.
class History:
    def __init__(self,model,path,table,ptr=False):
        W=model.W
        self.Q,self.K=[W[path+'.'+c] for c in 'qk']
        self.bias=W['position.'+str(table)]
        self.saved=self.K.new_zeros(batch,64)
        self.keys=self.K.new_empty(batch,steps,128)
        self.ptr=ptr
        if not ptr:
            self.V=W[path+'.v'];self.O=W[path+'.o']
            self.value=torch.empty_like(self.keys)
    def step(self,state,i):
        q=linear(state,self.Q); k=linear(state,self.K)
        self.keys[:,i]=torch.cat([self.saved,k[:,64:]],1)
        self.saved=k[:,:64]
        upto=i+1
        dot=torch.bmm(q[:,None],self.keys[:,:upto].transpose(1,2)).squeeze(1)
        scores=dot/math.sqrt(q.size(-1))+self.bias[i,:upto]
        if self.ptr:return scores
        self.value[:,i]=linear(state,self.V)
        y=torch.bmm(scores.softmax(-1)[:,None],self.value[:,:upto]).squeeze(1)
        return linear(y,self.O)

def compose(m,noise,keep):
    ptr=History(m,'pointer',2,True)
    modules=[(History(m,f'layers.{i}.heads.0',0),History(m,f'layers.{i}.heads.1',1),m.W[f'layers.{i}.first'],m.W[f'layers.{i}.second']) for i in range(2)]
    words=torch.full((batch,steps+1),m.id['~'],dtype=torch.int64)
    trace=[]
    for t in range(steps):
        x=m.embed.index_select(0,words[:,t])
        for left,right,up,down in modules:
            h=rms_norm(x)
            x=x+(left.step(h,t)+right.step(h,t))
            x=x+linear(torch.relu(linear(rms_norm(x),up)),down)
        h=rms_norm(x)
        logits=linear(h,m.unembed)+m.W['bias'][t]
        joint=torch.cat([logits,ptr.step(h,t)],1).softmax(1)
        vocab,copy=joint.split([384,t+1],dim=1)
        extra=torch.zeros_like(vocab).scatter_add_(1,words[:,:t+1],copy)
        lp=torch.log(vocab+extra)
        if keep:trace.append(lp)
        words[:,t+1]=torch.argmax(sampler(lp)/noise[:,t],dim=1)
    assert not (words==1).any()
    return words,torch.stack(trace,dim=1) if keep else None

def rescore(m,x,noise,trace,arm,offset):
    # Verify every freely chosen token against the stock reader code on its own page.
    direct=m.forward(x[:,:-1]); err=0
    if trace is not None:
        err=(direct-trace).abs().max().item()
        assert err<(1e-10 if arm=='stock' else 1e-4)
    mismatch=(sampler(direct)/noise).argmax(2)!=x[:,1:]
    if mismatch.any():
        say('DIRECT CHOICE DISAGREEMENT',arm,first+offset,mismatch.nonzero().tolist())
        raise AssertionError('investigate discrepancy')
    return err

def law(m,page):
    p=sampler(m.forward(page[:,:-1]))
    assert (p[...,1]==0).all()
    p[...,1]=p[...,0]  # move token zero to the start of the retained slice
    p=p[...,1:]
    assert p.min()>0 and torch.isfinite(p.max())
    return p/p.sum(-1,keepdim=True)

def distances(p,q):
    tv=(p-q).abs().sum((1,2))/(2*steps)
    kl=(p*(p.log()-q.log())).sum((1,2))
    return torch.stack([tv,kl],-1)

def measures(text,stock):
    # Native string operations rather than indexing a tensor of pairs.
    distinct=len(set(zip(text,text[1:])))
    same=sum(1 for _ in itertools.takewhile(lambda pair:pair[0]==pair[1],zip(text,stock)))
    return distinct,text.count('愛你'),text.count('~'),text.count('。~'),text[:-1].count('。'),same

@torch.inference_mode()
def run():
    pins('start')
    for p in [remote/'analyze.py',remote/'poem_stats.tsv.gz',remote/'poem.txt',Path(ROOT)/'daughter.py',Path(WDIR)/'config.json',here.parents[1]/'tools'/'common.py']:
        assert sha(p) in source;say('Bound source',p.name,sha(p))
    assert (remote/'PREREG.md').stat().st_mtime < (remote/'analyze.py').stat().st_mtime < (remote/'output.txt').stat().st_mtime
    say('PREREG timestamp precedes analyze.py and output.txt. D134 extends D86 mask amendment.')
    stock=load(threads=1)
    assert torch.get_num_threads()==1 and stock.embed.device.type=='cpu' and stock.embed.dtype==torch.float64 and os.nice(0)>=15
    say(torch.__version__,'cpu threads',torch.get_num_threads(),'nice',os.nice(0))
    assert stock.id['~']==0 and stock.id['＊']==1 and len(stock.vocab)==384
    cfg=json.loads((Path(WDIR)/'config.json').read_text())
    assert stock.W['bias'].unique(dim=0).shape==(1,384)
    clean={};sentinel=0
    for key,x in stock.W.items():
        assert torch.equal(x,x.float().double())
        if key.startswith('position.'):
            idx=torch.triu_indices(*x.shape,offset=1)
            assert torch.all(x[idx[0],idx[1]]==-100000)
            sentinel+=idx.size(1)
            clean[key]=x.clone();clean[key][idx[0],idx[1]]=0
        else:clean[key]=x
    stripped=Daughter(clean,cfg)
    prompts=torch.arange(384).view(3,128).flip(1)
    assert torch.equal(stock.forward(prompts),stripped.forward(prompts)) and sentinel==24384
    say('Cleared strictly future -100000 entries',sentinel,'max logP change on reversed alphabet 3x128 = 0; bias duplicated, one row charged.')
    models={'stock':stock}; sizes={}
    for arm in arms[1:]:models[arm],sizes[arm]=pack(clean,arm,cfg)
    assert all(sizes[k]==sizes['D32'] for k in ('I32','O32')) and sizes['Tag96']==sizes['Sound32']
    for k,v in models['D32'].W.items():
        assert torch.equal(v,models['G8m' if k==D else 'T8m'].W[k])
        assert torch.equal(models['Rest'].W[k],models['T8m' if k==D else 'G8m'].W[k])
    for label,r in [('Tag32',slice(96,None)),('Tag96',slice(96,None)),('Sound32',slice(None,96))]:
        assert torch.equal(models[label].W[D][r],models['T8m'].W[D][r])
    (here/'bytes.json').write_text(json.dumps(sizes))
    say('D134 vs D86: temp 0.85, ＊ id 1 masked after mixing; all 80 steps from ~;','seeds',first,'through',first+nfree-1,'stock poems',nlaw,'prefixes',nlaw*steps)
    assert stock.generate('~',steps,temperature=0.85,seed=20261227)==(remote/'poem.txt').read_text()
    say('poem.txt exact stock generate seed=20261227')
    pages={a:torch.empty(nfree,steps+1,dtype=torch.long) for a in arms}
    score={a:torch.empty(nlaw,2,dtype=torch.double) for a in arms}
    for offset in range(0,nfree,batch):
        noise=paired_random(offset); assert noise.amin()>0 and noise.amax().isfinite()
        for a,m in models.items():
            words,trace=compose(m,noise,offset==0)
            pages[a][offset:offset+batch]=words
            err=rescore(m,words,noise,trace,a,offset)
            if offset==0:
                say('cache/direct',a,'first',steps*batch,'steps max |Δlp|',err,'0 draw mismatches')
                if a=='stock':
                    for i in range(0,batch,16):assert stock.decode(words[i].tolist())==stock.generate('~',steps,0.85,first+i)
                    say('Library generate stock check 8/8')
            if offset<nlaw:
                if a=='stock':
                    refwords=words
                    p=law(stock,refwords)
                    q=p
                else:q=law(m,refwords)
                score[a][offset:offset+batch]=distances(p,q)
                # Re-expand zero probability and check first split on identical histories.
                expanded=torch.cat([q[:,:,:1],torch.zeros_like(q[:,:,:1]),q[:,:,1:]],-1)
                forced=torch.argmax(expanded/noise,-1)
                def shared(tokens):return (tokens==refwords[:,1:]).cumprod(-1).sum(-1)
                assert torch.equal(shared(forced),shared(words[:,1:]))
                del q,expanded,forced
        say('paired run',offset+batch,'/',nfree,'elapsed sec',round(time.monotonic()-start,2))
    say('ALL direct draw checks passed',nfree*steps,'per arm;',len(arms)*nfree*steps,'overall; shared splits verified on',len(arms)*nlaw,'pages')
    assert not score['stock'].any()
    with gzip.open(remote/'poem_stats.tsv.gz','rt') as f:
        data=csv.reader(f,delimiter='\t');fields=next(data)
        assert fields=='arm seed distinct_count 愛你 marks closed eligible same_prefix mean_tv seq_kl'.split()
        expected=list(data)
    assert len(expected)==len(arms)*nfree
    reference=[stock.decode(row[1:]) for row in pages['stock'].tolist()]
    cursor=0;tv_err=0.;kl_err=0.
    with gzip.open('regenerated.tsv.gz','wt',newline='') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n');wr.writerow(fields)
        for a,pg in pages.items():
            fingerprint=hashlib.sha256(array.array('H',pg.ravel().tolist()).tobytes()).hexdigest()
            eq=cl=elig=0
            for i,row in enumerate(pg.tolist()):
                summary=measures(stock.decode(row[1:]),reference[i]);cl+=summary[3];elig+=summary[4];eq+=int(summary[5]==steps)
                saved=expected[cursor];cursor+=1
                assert len(saved)==len(fields) and saved[:2]==[a,str(first+i)] and tuple(map(int,saved[2:8]))==summary,(saved,summary)
                pair=['','']
                if i<nlaw:
                    pair=score[a][i].tolist()
                    tv_err=max(tv_err,abs(pair[0]-float(saved[8]))); kl_err=max(kl_err,abs(pair[1]-float(saved[9])))
                    assert max(abs(v-float(o)) for v,o in zip(pair,saved[8:]))<1e-11
                else:assert saved[8:]==pair
                wr.writerow([a,first+i,*summary,*pair])
            bound=f'PAGES {a} seed_order_including_prompt_uint16_native_sha256={fingerprint} closed={cl}/{elig} exact={eq}/{nfree}'
            say(bound);assert bound in source
    say('Original poem_stats.tsv.gz checked all rows',cursor,'all discrete fields exact; law rows',len(arms)*nlaw,'max TV error',tv_err,'max KL error',kl_err)
    fresh=load(threads=1);assert all(torch.equal(x,fresh.W[k]) for k,x in stock.W.items())
    assert torch.equal(stock.embed,fresh.embed) and torch.equal(stock.unembed,fresh.unembed)
    pins('end');say('Model replay PASS')

if __name__=='__main__':
    with open('output.txt','w') as log:
        try:run()
        except Exception:
            traceback.print_exc(file=log);raise
