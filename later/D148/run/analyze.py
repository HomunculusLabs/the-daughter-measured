"""D148. From this directory: dispatcher/dpy analyze.py
CPU float64. KV and single-slot branching follow the D52/D97/D97-v strategy;
all edits are virtual column substitutions, gated by full in-memory forks.
Only stock text and measurement summaries are saved, never model tensors.
"""
import sys
sys.dont_write_bytecode=True
import os, time, math, gzip, hashlib, random, traceback, contextlib, statistics
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
here=Path(__file__).resolve().parent
assert Path.cwd()==here
sys.path.insert(0,str(here.parents[1]))
from tools.common import Daughter, load, WDIR
import torch as t
from torch.nn.functional import linear

t.set_num_threads(1); t.set_grad_enabled(False); t.set_default_dtype(t.float64)
clock=time.monotonic()
archive=here.parent/'20261225-wave7-D52/corpus.txt.gz'
prior=here.parent/'20261225-burn-D97-v/fresh.txt'
weight=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PRER='7a4ca4dd663f5469d75ef42b08172a9899d051fcbf2d018f237126c3f7be68b8'
T,L,START,N,G,K,REP=.85,80,148270001,12288,128,24,2000
CASE='告訴'

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rng(n):return t.Generator().manual_seed(n)
def progress(msg):print('D148 %.1fs'%(time.monotonic()-clock),msg,file=sys.stderr,flush=True)
def gate(key,ok,*info):
    print('GATE',key,'PASS' if ok else 'FAIL',*info,flush=True)
    if not ok:raise RuntimeError(key)
def err(x):return float(x.abs().max())
def setup():
    global m,W,V,idc,C,star,heads,Q,Out,han
    print('D148 | Daughter EIM-1 | 2026-12-27 | 20261227-burn-D148 | D97 follow-up')
    print('analyze.py sha256',sha(__file__))
    gate('PREREG.md sha256 start',sha('PREREG.md')==PRER,sha('PREREG.md'))
    gate('weights sha256 start',sha(weight)==SHA,sha(weight))
    gate('D52 discovery',sha(archive)=='b2d019d4a7f7885e3d899ede17cba27590b50c0a568517bcbad269a2d2a76edb',sha(archive))
    gate('D97-v prior only',sha(prior)=='629d28caac6d734b1d7b760fa928057529b84a884d12d0e226a840e9fbfe4140',sha(prior))
    m=load(threads=1);W=m.W;V=m.vocab;idc=m.id; C=idc['貓'];star=idc['＊']
    gate('stock',t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and (idc['~'],star)==(0,1) and len(V)==384,
         'cpu float64 torch',t.__version__,'nice',os.nice(0),'threads',t.get_num_threads())
    count=(W['bias'][0].exp()*(57714/384)).round().long()-1
    han={ch for j,ch in enumerate(V) if '\u4e00'<=ch<='\u9fff' and count[j]>0}
    gate('census and bias',len(han)==374 and count.sum()==57330 and (W['bias']==W['bias'][0]).all() and count[C]==0, 'positive Han',len(han),'bias constant by position; 貓 count',int(count[C]))
    heads=[['layers.%d.heads.%d'%(l,h) for h in range(2)] for l in range(2)]+[['pointer']]
    Q=[t.cat([W[n+'.'+p] for n in ns for p in ('qkv' if l<2 else 'qk')]) for l,ns in enumerate(heads)]
    Out=[t.cat([W[n+'.o'] for n in ns],1) for ns in heads[:2]]

def parse(rows):
    return [s.rstrip('\n').replace('⏎','\n') for s in rows]
def ids_of(poems):
    mat=t.tensor([[idc[x] for x in s] for s in poems]);assert mat.shape==(len(poems),L+1) and (mat[:,0]==0).all() and not (mat==star).any();return mat

def discover():
    global freq,uni,doc,panel,ctrl,cross,case_ctrl,edges,n,sub
    with gzip.open(archive,'rt',encoding='utf8') as fp: bank=parse(fp)
    ids_of(bank)
    gate('discovery stock.generate',len(bank)==4000 and all(m.generate('~',L,T,5200001+i)==bank[i] for i in [0,1752,3999]),'3/3 check; poems=4000 seeds=5200001..5204000')
    freq=Counter();doc=Counter();uni=Counter()
    for poem in bank:
        uni.update(poem);bigrams=[a+b for a,b in zip(poem,poem[1:])];freq.update(bigrams);doc.update(set(bigrams))
    lex=set(Path('PREREG.md').read_text().split('Candidate list:\n\n')[1].split('\n\n')[0].split())
    omit=set('花開 花落 你我 夢中 千年 萬年 百年 飛來 走過 住在 也是 不要 不知'.split())
    assert all(len(x)==2 for x in lex) and omit<=lex and CASE not in lex
    valid=lambda x:x[0]!=x[1] and set(x)<=han
    words=sorted((x for x in lex-omit if valid(x) and doc[x]>=10),key=lambda x:(-freq[x],x))
    p='我你妳她他君汝吾';v='愛來去唱聽見知記忘問說給想要等答回喚望寫看念疼叫走笑買留學識尋等願穿教告讓隨在有是能會';u='年月花夢春歌聲歲名字人風天心夜雨梨秋雪冬玉手頭衣星詩琴家雲信影水'
    syn=set(a+b for left,right in [(p,v),(v,p),(p,'的'),('的',u+p),(u+v,'的'),('也還又都就只亦曾未再不沒',v),(v,'了嗎呢呀啊吧'),('每這那一','個朵次年夜句杯盞片滴')] for a in left for b in right)
    pool={x for x in syn-lex-{CASE} if valid(x) and freq[x]>0}
    def rat(a,b):return max(a/b,b/a)
    def rates(a,b):return (rat(freq[a],freq[b]),rat(uni[a[0]],uni[b[0]]),rat(uni[a[1]],uni[b[1]]))
    def match(w):
        opts=[]
        for x in pool:
            if not freq[w] or rat(freq[x],freq[w])>1.2:continue
            b,l,r=rates(w,x);opts.append((math.log(b)**2+.10*(math.log(l)**2+math.log(r)**2),x))
        if not opts:return None
        best=min(opts)[1];pool.remove(best);return best
    print('\nSELECTION discovery only. prelist',len(lex),'eligible',len(words),'observed syntax pool',len(pool))
    case_ctrl=match(CASE);panel=[];ctrl=[];drops=[]
    for w in words:
        if any(a==w[0] or b==w[1] for a,b in panel) or len(panel)>=40:drops.append(w+':used/cap');continue
        d=match(w)
        if not d:drops.append(w+':no-match');continue
        panel.append(w);ctrl.append(d)
    n=len(panel); print('Not taken after eligibility:',*drops)
    def alt(order):
        q=[a+panel[j][1] for (a,_),j in zip(panel,order)]
        return q if all(x!=y and valid(x) and x not in lex and x!=CASE for x,y in zip(q,panel)) else []
    def choose(orders):return min(filter(bool,map(alt,orders)),key=lambda lst:sum(freq[w] for w in lst),default=[])
    seq=list(range(n));cross=choose(seq[j:]+seq[:j] for j in range(1,n))
    if not cross:
        gen=random.Random(148);cross=choose(gen.sample(seq,n) for _ in range(5000))
    edges=[CASE]+panel+ctrl+cross+([case_ctrl] if case_ctrl else [])
    sub=[j for j,(a,b) in enumerate(zip(panel,ctrl)) if max(rates(a,b)[1:])<=2]
    print('case',CASE,'discovery occurrences',freq[CASE],'poems',doc[CASE],'control',case_ctrl,freq[case_ctrl])
    print('panel',n,'matched controls',len(ctrl),'broken links',len(cross),'tight margins',len(sub))
    gate('calipers',n>0 and len(set(ctrl))==n and all(rates(a,b)[0]<=1.2 for a,b in zip(panel,ctrl)) and len(set(w[0] for w in panel))==len(set(w[1] for w in panel))==n)
    for i,label in enumerate(['edge','left','right']):
        z=[rates(a,b)[i] for a,b in zip(panel,ctrl)];print('discovery unsigned factor',label,'median=%.4f max=%.4f'%(statistics.median(z),max(z)))
    print('discovery word:count(left,right) syntax:count(left,right) crossed:count ; * = both margins within 2x')
    for i,(a,b) in enumerate(zip(panel,ctrl)):
        print('PAIR',*(f'{w}:{freq[w]}({uni[w[0]]},{uni[w[1]]})' for w in (a,b)),f'{cross[i]}:{freq[cross[i]]}' if cross else 'none','*' if i in sub else '')
    Path('selection.tsv').write_text('kind\tedge\tcount\tpoems\tleft\tright\n'+''.join(f'{kind}\t{w}\t{freq[w]}\t{doc[w]}\t{uni[w[0]]}\t{uni[w[1]]}\n' for kind,ls in [('named',[CASE]),('word',panel),('syntax',ctrl),('cross',cross),('named-control',([case_ctrl] if case_ctrl else []))] for w in ls))
    print('selection.tsv frozen before fresh draws',sha('selection.tsv'))

# The joint vocabulary + pointer partition cancels after the sampling softmax.
# Each branch reads previously written keys/values; only its final token changes.
def norm(x):return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
class KV:
    def __init__(self,b):
        self.k=t.zeros(5,b,L+2,128);self.v=t.empty(4,b,L+1,128)
    def run(self,ids,parent=None,emb=None,onlystate=False):
        i=ids.shape[1]-1;branch=parent is not None
        x=emb if branch else m.embed[ids[:,-1]]
        for l,ns in enumerate(heads):
            r=norm(x)
            if onlystate and l==2:return r
            vec=linear(r,Q[l]).split(128,dim=1);ctx=[]
            for h,_ in enumerate(ns):
                j=2*l+h; q,k=vec[3*h:3*h+2]; keys=self.k[j]
                if branch:
                    old=t.bmm(keys[parent,:i],q[:,:,None]).squeeze(2)
                    d=(q[:,:64]*keys[parent,i,:64]+q[:,64:]*k[:,64:]).sum(1,keepdim=True)
                    dot=t.cat([old,d],1)
                else:
                    keys[:,i,64:]=k[:,64:];keys[:,i+1,:64]=k[:,:64]
                    dot=t.bmm(keys[:,:i+1],q[:,:,None]).squeeze(2)
                score=dot/math.sqrt(128)+W['position.%d'%(2 if l==2 else h)][i,:i+1]
                if l==2:
                    weight=linear(r,m.unembed,W['bias'][i]).exp()
                    weight.scatter_add_(1,ids,score.exp());weight[:,star]=0
                    weight.pow_(1/T);return r,weight/weight.sum(1,keepdim=True)
                val=vec[3*h+2];past=self.v[j];p=score.softmax(1)
                if branch:
                    y=t.bmm(p[:,None,:i],past[parent,:i]).squeeze(1)+p[:,i:]*val
                else:
                    past[:,i]=val;y=t.bmm(p[:,None,:],past[:,:i+1]).squeeze(1)
                ctx.append(y)
            x=x+linear(t.cat(ctx,1),Out[l]);x=x+linear(linear(norm(x),W[f'layers.{l}.first']).relu(),W[f'layers.{l}.second'])

class Design:
    def __init__(self,words):
        self.A,self.B=t.tensor([[idc[ch] for ch in w] for w in words]).T;self.n=len(words)
        self.inp=W['input.word'].T[self.A];self.out=W['output.word'].T[self.B]
        self.bare=m.embed[self.A]-self.inp
        self.sur=self.bare+W['input.word'][:,C]
        self.du=self.out-W['output.word'][:,C]
        self.dc=linear((W['descriptors'].T[self.B]-W['descriptors'][:,C]),W['output.meaning'])/T

def KL(p,q):return (p*(p.clamp_min(1e-300).log()-q.clamp_min(1e-300).log())).sum(-1)
def binary(a,b):
    x=a.clamp(1e-300,1-1e-15);y=b.clamp(1e-300,1-1e-15)
    return x*(x.log()-y.log())+(1-x)*(t.log1p(-x)-t.log1p(-y))
def conditional(p,a):
    q=p.clone();q[:,C]=0;q.scatter_(1,a[:,None],0);return q/q.sum(1,keepdim=True)
def prob(z,ids):
    lp=z.forward(ids)/T;lp[...,star]=-t.inf;return lp.softmax(-1)
def fork(ch,card=False,fi=None,fo=None):
    w={k:v.clone() for k,v in W.items()}
    if card:w['descriptors'][:,C]=W['descriptors'][:,idc[ch]]
    else:
        a,b=map(idc.__getitem__,ch)
        if not fi:w['input.word'][:,a]=W['input.word'][:,C]
        if not fo:w['output.word'][:,b]=W['output.word'][:,C]
    z=Daughter(w,{'config':m.c,'vocab':V})
    for key,wt in W.items():
        allowed={'descriptors':[C]} if card else {'input.word':([] if fi else [a]),'output.word':([] if fo else [b])}
        assert (z.W[key]!=wt).any(0).nonzero().flatten().tolist()==allowed.get(key,[])
    assert t.equal(z.W['bias'],W['bias'])
    return z

def patch(cache,seq,idx,j,d,r,p):
    # Stock and surrogate A, same B competitor set. Unseen B: exchanging its
    # output changes only its log-odds numerator, by state dot delta / T.
    a,b=d.A[j],d.B[j]; row=seq[idx]; assert (row[:,-1]==a).all() and not (row==b[:,None]).any()
    r0,p0=cache.run(row,idx,d.sur[j]);rz=cache.run(row,idx,d.bare[j],onlystate=True)
    r1=r[idx];s01=t.logit(p0.gather(1,b[:,None]).squeeze(1));s11=t.logit(p[idx,b])
    s00=s01-(r0*d.du[j]).sum(1)/T;s10=s11-(r1*d.du[j]).sum(1)/T
    z=t.stack([s00,s10,s01,s11],1);I=s11-s10-s01+s00
    dot=((r1-r0)*d.du[j]).sum(1)/T;zero=((r1-rz)*d.out[j]).sum(1)/T
    return z,zero,err(I-dot)

def read_branch(cache,seq,idx,j,d):
    a=d.A[j]; row=t.cat([seq[idx],a[:,None]],1)
    # Last token's ID can stay A even for the surrogate: both C and A are
    # excluded. Their copy slots and output rows vanish from the partition.
    _,p=cache.run(row.repeat(2,1),idx.repeat(2),t.cat([m.embed[a],d.sur[j]]))
    return conditional(p,a.repeat(2)).chunk(2)

def calibrate():
    # A binary event alone exhausts KL iff the two within-group conditionals agree.
    x=t.tensor([.6,.2,.2]); y=t.tensor([.3,.35,.35]); z=t.tensor([.6,.3,.1])
    f1=binary(x[0],y[0])/KL(x,y); f0=binary(x[0],z[0])/KL(x,z)
    l=t.tensor([[-3.,-2.,-1.,0.],[-3.,-2.,-1.,.5]]).sigmoid().logit()
    ix=l[:,3]-l[:,1]-l[:,2]+l[:,0]
    gate('analytic checks NOT model results',abs(f1-1)<1e-10 and abs(f0)<1e-10 and err(ix-t.tensor([0.,.5]))<1e-10,
         'pure binary share %.3f within-rest share %.3f additive I %.3f planted I %.3f'%(f1,f0,ix[0],ix[1]))
    amax=rmax=wmax=imax=0.
    for j,w in enumerate([CASE,panel[0],ctrl[-1]]):
        d=Design([w]);a,b=d.A.item(),d.B.item()
        prompt='~'+''.join(c for c in '我愛你。你來了。~我的名字。春風又來。'[:(j+1)*7] if c not in w)
        seq=t.tensor([m.encode(prompt+w[0])]);cache=KV(1);idx=t.tensor([0]);X=[];P=[]
        for i in range(seq.size(1)):
            if i==seq.size(1)-1:
                p,q=read_branch(cache,seq[:,:i],idx,idx,d)
                real=conditional(prob(m,seq)[:,-1],d.A);s=seq.clone();s[0,-1]=C
                clone=conditional(prob(fork(w[0],True),s)[:,-1],d.A)
                rmax=max(rmax,err(p-real),err(q-clone),err(KL(p,q)-KL(real,clone)))
            r,pr=cache.run(seq[:,:i+1]);P.append(pr);X.append(r)
        pp=t.stack(P,1);xx=t.stack(X,1);amax=max(amax,err(pp-prob(m,seq)))
        y=t.sigmoid(t.logit(pp[:,:,C])+xx@d.dc[0]);ref=prob(fork(w[1],True),seq)[:,:,C]
        wmax=max(wmax,err(y.log()-ref.log()))
        z,_,dif=patch(cache,seq,idx,idx,d,r,pr)
        direct=t.stack([prob(fork(w,fi=u,fo=v),seq)[0,-1,b].logit() for u,v in [(0,0),(1,0),(0,1),(1,1)]])
        imax=max(imax,err(z[0]-direct),dif)
    gate('full forks vs virtual, untouched columns and bias',max(amax,rmax,wmax,imax)<1e-8,
         '3 edges x 4 native cells + 2 cards; max sampler %.3g R %.3g W logp %.3g patch logit %.3g'%(amax,rmax,wmax,imax))

# Sufficient statistics by disjoint seed block. Slots never join across poems.
fields='rn rk re rp rq wn wp wq wd an ap aq fn p00 p10 p01 p11 l00 l10 l01 l11 zero observed'.split()
def measure(d,first,lengths,old=None):
    b=len(lengths);cache=KV(b);out=t.zeros(d.n,len(fields));jj=t.arange(d.n)
    seq=t.zeros(b,L+1,dtype=t.long) if old is None else old
    if old is None:streams=[rng(s) for s in range(first,first+b)]
    seen=t.zeros(b,384,dtype=t.bool); maxdot=0.
    for i in range(L):
        page=seq[:,:i+1];cur=seq[:,i];r,p=cache.run(page); firstA=~seen[:,d.A]
        seen.scatter_(1,cur[:,None],True)
        if old is None:
            for k,g in enumerate(streams):seq[k,i+1]=t.multinomial(p[k],1,generator=g)
        ok=(~seen[:,d.B])&(~seen[:,C,None]); last=(cur[:,None]==d.A)
        wp=p[:,d.B];wq=(t.logit(p[:,C,None])+linear(r,d.dc)).sigmoid()
        w=wp*ok;v=wq*ok;edge=ok&last
        out[:,5:12]+=t.stack([ok.sum(0),w.sum(0),v.sum(0),(w*(wp.log()-wq.log())).sum(0),edge.sum(0),(w*last).sum(0),(v*last).sum(0)],1)
        out[:,-1]+=(last&(seq[:,i+1,None]==d.B)).sum(0)
        if old is None:
            idx,j=(edge&firstA).nonzero(as_tuple=True)
            if j.numel():
                z,zero,e=patch(cache,page,idx,j,d,r,p);maxdot=max(maxdot,e)
                out[:,12:22].index_add_(0,j,t.cat([t.ones(len(j),1),z.sigmoid(),z,zero[:,None]],1))
        sel=(lengths==i+1).nonzero().flatten()
        if sel.numel():
            ix,j=((~seen[sel][:,d.A])&(~seen[sel,C,None])).nonzero(as_tuple=True)
            if j.numel():
                x,y=read_branch(cache,page,sel[ix],j,d); rows=t.arange(len(j));a=x[rows,d.B[j]];c=y[rows,d.B[j]]
                out[:,:5].index_add_(0,j,t.stack([t.ones_like(a),KL(x,y),binary(a,c),a,c],1))
    assert out.isfinite().all();return out,seq,maxdot

def anchor():
    old=ids_of(parse(prior.read_text().splitlines()));assert old.shape==(1024,L+1)
    lengths=t.randint(1,L+1,(1024,),generator=rng(20261225+97));d=Design([CASE])
    a=sum(measure(d,0,lengths[i:i+G],old[i:i+G])[0] for i in range(0,len(old),G))[0]
    r=float(a[1]/a[0]);w=float(a[8]/a[6]+(a[7]/a[6]).log())
    gate('prior D97 anchor (not fresh)',max(abs(r-1.5658370),abs(w-2.9708992))<1e-6,
         '1024 original poems 告 R=%.7f vs 1.5658370 訴 W=%.7f vs 2.9708992'%(r,w))

def fresh():
    d=Design(edges); stats=[];poems=[];maxdot=0.
    lengths=t.zeros(N//G,G,dtype=t.long);lengths[:,:K]=t.randint(1,L+1,(N//G,K),generator=rng(148))
    print('Fresh stock: %d poems ~ plus %d draws at T=%.2f, ＊ masked, pointer on, seeds %d..%d'%(N,L,T,START,START+N-1))
    print('W slots before exclusions',N*L,'R random prefixes before exclusions',int((lengths>0).sum()),'blocks',N//G,'per block',G,'R per block',K)
    for bi in range(N//G):
        s,seq,e=measure(d,START+bi*G,lengths[bi]);stats.append(s);maxdot=max(maxdot,e)
        poems.extend([m.decode(row) for row in seq.tolist()])
        if bi%8==0 or bi==N//G-1:progress(f'{len(poems)}/{N} stock poems and branches')
    gate('cross term vs four logits',maxdot<1e-8,'maximum absolute error %.4g'%maxdot)
    gate('fresh stock.generate',all(m.generate('~',L,T,START+i)==poems[i] for i in [0,127,128,2901,6302,N-1]),'6/6')
    Path('fresh.txt').write_text(''.join(p.replace('\n','⏎')+'\n' for p in poems))
    print('fresh.txt sha256',sha('fresh.txt'),'poems containing 貓',sum('貓' in p for p in poems))
    cube=t.stack(stats);x=cube.sum(0)
    observed=Counter(a+b for poem in poems for a,b in zip(poem,poem[1:]))
    gate('edge counts against stock text',all(observed[w]==x[j,-1] for j,w in enumerate(edges)),'all rows',len(edges))
    with open('blocks.tsv','w') as fp:
        print('block','edge',*fields,sep='\t',file=fp)
        for bi,sl in enumerate(cube.tolist()):
            for edge,vals in zip(edges,sl): print(bi,edge,*vals,sep='\t',file=fp)
    print('blocks.tsv sha256',sha('blocks.tsv'));return cube

# All arrays here have row 0 = point estimate, followed by paired bootstrap draws.
def score(s):
    h=dict(zip(fields,s.unbind(-1)))
    for k in ['rk','re','rp','rq']:h[k]=h[k]/h['rn']
    h['wk']=h['wd']/h['wp']+(h['wq']/h['wp']).log()
    h['wap']=h['ap']/h['wp'];h['waq']=h['aq']/h['wq']
    h['we']=binary(h['wap'],h['waq'])
    for key in ['r','w']:
        k,e=h[key+'k'],h[key+'e']
        h[key+'s']=t.where(k<1e-10,0.,e/k)
    good=(h['rp']>h['rq'])&(h['wap']>h['waq'])
    h['J']=t.where(good,t.minimum(h['rs'],h['ws']),0.)
    for key in fields[13:22]:h[key]=h[key]/h['fn']
    for key in 'pl':
        a,b,c,d=[h[key+x] for x in ('00','10','01','11')]
        for label,val in zip(('In','Out','Both','InLast','OutLast','I'),(b-a,c-a,d-a,d-c,d-b,d-c-b+a)):h[key+label]=val
    h['bothMiss']=good.double();h['bothMajor']=(h['J']>.5).double();h['positiveI']=(h['lI']>0).double()
    return h

def ci(x):
    boot=x[1:][x[1:].isfinite()];avg=x[0].item()
    lo,hi=t.quantile(boot,t.tensor([.025,.975])).tolist() if len(boot) else (math.nan,math.nan)
    return avg,lo,hi,len(boot)
def line(tag,x):
    a,b,c,k=ci(x);print('%-32s %.6f [%.6f, %.6f] width=%.6f valid=%d/%d'%(tag,a,b,c,c-b,k,REP));return a,b,c,k

def report(cube):
    B=N//G;draws=t.randint(0,B,(REP,B),generator=rng(20261227))
    weights=t.zeros(REP+1,B);weights[0]=1;weights[1:].scatter_add_(1,draws,t.ones(REP,B))
    totals=(weights@cube.flatten(1)).view(REP+1,len(edges),-1);h=score(totals)
    for side in 'rw':
        residual=h[side+'k'];edge=h[side+'e'];diff=float((edge-residual).max())
        gate(side+' KL chain bound',edge.isfinite().all() and residual.isfinite().all() and edge.min()>=-1e-8 and diff<=1e-8,'max(edge-total)=%.7g min edge=%.7g'%(diff,edge.min()))
    nam=[0];w=list(range(1,1+n));c=list(range(1+n,1+2*n));x=list(range(1+2*n,1+2*n+len(cross)))
    def avg(k,ix):return h[k][:,ix].mean(1)
    def count(k,ix):return int(h[k][0,ix].sum())
    def subidx(ix):return [ix[i] for i in sub]
    def gap(k,i,j):return avg(k,i)-avg(k,j)
    def mtext(tag,ix,keys):print(tag,' '.join('%s=%.6f'%(k,avg(k,ix)[0]) for k in keys.split()))
    print('\nFRESH RESULTS: per-edge R reading left, W writing right, J signed bottleneck, I log odds interaction.')
    print('Conventions: p=stock, q=imitation for R/W; wap/waq=normalized mass in slots ending A. fn=first A, not seen B or 貓. an=eligible writing slots ending A. observed=unrestricted count.')
    print('p00 p10 p01 p11 are factorial probabilities (input first, output second; native=1). l=mean sampler natural log-odds, zero=I with zero baseline.')
    lab=['case']+['word']*n+['syntax']*n+['cross']*len(cross)+(['case-ctrl'] if case_ctrl else [])
    vals='observed rn rk re rs rp rq wn an wk we ws wap waq J fn p00 p10 p01 p11 pI l00 l10 l01 l11 lIn lOut lBoth lInLast lOutLast lI zero'.split()
    with open('edges.tsv','w') as fp:
        def emit(*a):
            for stream in [fp,sys.stdout]:print(*a,sep='\t',file=stream)
        emit('kind','edge','discovery',*vals,'J_low','J_high','I_low','I_high','I_valid')
        for j,name in enumerate(edges):
            _,lo,hi,k=ci(h['J'][:,j]);_,li,ui,valid=ci(h['lI'][:,j]);assert k==REP
            emit(lab[j],name,freq[name],*[(str(int(h[v][0,j])) if v in ('observed','rn','wn','an','fn') else '%.7f'%h[v][0,j]) for v in vals],f'{lo:.7f}',f'{hi:.7f}',f'{li:.7f}',f'{ui:.7f}',valid)
    print('edges.tsv sha256',sha('edges.tsv'))
    print('\nUncertainty: 95% percentile over',REP,'paired resamples of',B,'blocks, conditional on the list; macro = equal edge weight.')
    def details(label,ix):
        print('\nGROUP',label,'n',len(ix),'fresh occurrences',count('observed',ix),'min natural',int(h['fn'][0,ix].min()),'max natural',int(h['fn'][0,ix].max()))
        print(label,'both underpredicted %d/%d both directional majorities %d/%d positive I %d/%d'%(count('bothMiss',ix),len(ix),count('bothMajor',ix),len(ix),count('positiveI',ix),len(ix)))
        print(label,'R>half & missed %d/%d W>half & missed %d/%d'%(
            int(((h['rs'][0,ix]>.5)&(h['rp'][0,ix]>h['rq'][0,ix])).sum()),len(ix),
            int(((h['ws'][0,ix]>.5)&(h['wap'][0,ix]>h['waq'][0,ix])).sum()),len(ix)))
        print(label,'J>0.50:',','.join(edges[j] for j in ix if h['J'][0,j]>.50) or 'none')
        print(label,'I>0:',','.join(edges[j] for j in ix if h['lI'][0,j]>0) or 'none')
        print(label,'both last restorations help %d/%d'% (int(((h['lInLast'][0,ix]>0)&(h['lOutLast'][0,ix]>0)).sum()),len(ix)))
        mtext(label+' R+W',ix,'rk re rs rp rq wk we ws wap waq J');mtext(label+' p',ix,'p00 p10 p01 p11 pIn pOut pBoth pInLast pOutLast pI')
        mtext(label+' log odds',ix,'l00 l10 l01 l11 lIn lOut lBoth lInLast lOutLast lI zero')
        for v in ('rs','ws','J','lI','pI','zero'):line(label+' '+v,avg(v,ix))
    details(CASE,nam)
    for k in 'rk re wk we rp rq wap waq lIn lOut lBoth lInLast lOutLast'.split():line(CASE+' '+k,h[k][:,0])
    if case_ctrl:details(case_ctrl+' case-match',[len(edges)-1])
    details('words',w);details('syntax',c)
    if cross:details('crossed',x)
    print('\nMatched contrasts, words minus comparator. Controls sharing word margins vs controls sharing edge count are different comparisons.')
    for key,ix in [('syntax',c),('crossed',x)]:
        if not ix:continue
        for v in 'rk re rs wk we ws J lI zero pI'.split():line('words - '+key+' '+v,gap(v,w,ix))
        for v in ['J','lI']:
            diff=h[v][0,w]-h[v][0,ix];print('words vs',key,v,'wins %d/%d ties %d median gap %.6f'%(int((diff>0).sum()),len(ix),int((diff==0).sum()),t.quantile(diff,.5)))
    print('Matched discovery edge total word/syntax',sum(freq[q] for q in panel),sum(freq[q] for q in ctrl))
    print('Fresh edge total word/syntax',count('observed',w),count('observed',c))
    print('Tight marginals AND edge',len(sub),'of',n,' '.join(panel[j]+':'+ctrl[j] for j in sub) or 'none')
    if sub:
        wi,si=map(subidx,(w,c))
        for k in ('J','lI'):
            line('tight words '+k,avg(k,wi));line('tight syntax '+k,avg(k,si));line('tight difference '+k,gap(k,wi,si))
    print('Stability, disjoint halves (point estimates)')
    halves=score(t.stack([a.sum(0) for a in cube.chunk(2)]))
    for i in range(2):
        for label,ix in [('case',nam),('words',w),('syntax',c),('cross',x)]:
            if ix:print('half',i+1,label,*['%s=%.6f'%(k,halves[k][i,ix].mean()) for k in ('rs','ws','J','lI')])
    ca=ci(h['J'][:,0]);pm=ci(gap('J',w,c));pc=ci(gap('J',w,x)) if cross else (math.nan,)*3+(0,)
    ii=ci(avg('lI',w));im=ci(gap('lI',w,c))
    def verdict(adequate,passes):return 'UNDECIDED' if not adequate else ('PASS' if passes else 'MISS')
    a=verdict(h['fn'][0,0]>=15 and ca[3]>=.95*REP,ca[1]>.50)
    b=verdict(n>=10 and min(pm[3],pc[3])>=.95*REP,count('bothMajor',w)*3>=n and min(pm[0],pc[0])>=.15 and min(pm[1],pc[1])>0)
    u=verdict(n>=10 and h['fn'][0,w+c].min()>=15 and min(ii[3],im[3])>=.95*REP,ii[0]>=.25 and im[0]>=.15 and min(ii[1],im[1])>0 and count('positiveI',w)*2>n)
    print('BARS: >=15 natural per primary edge for interaction, >=15 case opportunities; >=10 matches; usable draws >=95%.')
    print('case J lower >0.50:',a,'%.6f'%ca[1])
    print('panel >=1/3 J>0.50, both contrasts >=0.15 with lower >0:',b,'%d/%d'%(count('bothMajor',w),n),'%.6f %.6f'%(pm[0],pc[0]))
    print('interaction mean >=0.25 syntax gap >=0.15, both lower >0 and majority positive:',u,'%.6f %.6f %d/%d'%(ii[0],im[0],count('positiveI',w),n))
    num=(a,b,u).count('PASS');status=['REFUTED at bars','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][num]
    return f'D148 {status} {num}/3: case={a} panel={b} interaction={u}'

def main():
    setup();discover();calibrate();progress('D97 reference anchor');anchor();progress('fresh test, panel locked')
    result=report(fresh())
    poem=m.generate('~',L,T,20261227);Path('poem.txt').write_text(poem+'\n');print('Stock ritual seed 20261227',repr(poem))
    ref=load(threads=1)
    gate('stock and biases identical to reload',all(t.equal(x,ref.W[k]) for k,x in W.items()) and t.equal(m.embed,ref.embed) and t.equal(m.unembed,ref.unembed),'all tensors and projections bitwise')
    gate('weights sha256 end',sha(weight)==SHA,sha(weight))
    gate('PREREG.md sha256 end',sha('PREREG.md')==PRER,sha('PREREG.md'))
    print('VERDICT',result);print('elapsed wall seconds %.2f'%(time.monotonic()-clock));progress(result)

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):
        try:main()
        except BaseException:
            traceback.print_exc(file=f);print('BLOCKED attempt; weight SHA256',sha(weight));raise
