"""D98, optional post hoc sign-slot intervention from EXPLORATORY.md. Run after analyze.py."""
import sys,time
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,itertools,io,contextlib
sys.path.insert(0,str(Path.cwd().parent.parent/'tools'))
from common import load,torch,WDIR
from circuit import Tail,temper,local,K
from natural import continuation,FEATURES,MARKS,lineiter

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
weights=Path(WDIR)/'model.safetensors'
main=Path('output.txt'); old=main.read_text().split('\nD98 EXPLORATORY sign-slot experiment')[0]
assert 'GATES PASS.' in old and 'VERDICT' in old and old.count(sha(weights))==2
assert sha('pairs-U.jsonl')=='5612a9c0872c90bf3d40100479db7662247606ba4a02fea3928ae0a859a8a119'
rows=list(map(json.loads,open('pairs-U.jsonl'))); assert len(rows)==4096
m=load(threads=1);torch.set_grad_enabled(False); engine=Tail(m); idx=m.id
G=torch.Generator().manual_seed(98026)
W=sha(weights); start=time.monotonic(); n=0; err=0.; checked=0; outputs=[]

def intervene(page,noise):
    # Process q->d and d->q simultaneously. b holds the actual sequence at all times.
    global err,checked
    h,j=page.shape; sz=2*h; b=engine.prefill(page.repeat(2,1)); g=noise.repeat(2,1,1)
    token=torch.tensor([idx['？']]*h+[idx['。']]*h); reward=token.flip(0); original=token.clone()
    finished=torch.zeros(sz,dtype=torch.bool); lexical=finished.clone(); ids=[]
    for step in range(K):
        b,o=engine.step(b,token)
        assert (b['id'][:,j]==original).all()
        scatter=b['id'].clone();scatter[:,j]=reward
        scores=torch.cat((o['vlog'],o['ptr']),1).softmax(1)
        edited=scores[:,:384].scatter_add(1,scatter,scores[:,384:])
        if step in (0,2) and j%9==0:
            ix=[0,h]; c={}; clean=m.forward(b['id'][ix],cache=c)[:,-1].exp()
            w=c['copy'][:,-1,j]; clean[torch.arange(2),original[ix]]-=w;clean[torch.arange(2),reward[ix]]+=w
            err=max(err,(clean-edited[ix]).abs().max().item()); checked+=2
        probs=temper(edited.log()); token=(probs/g[:,step]).argmax(1); ids.append(token)
        marks=ismark[token]; finished|=(marks&lexical); lexical|=~marks&(token!=idx[' '])
        if finished.all():break
    alltext=[m.decode(z) for z in torch.stack(ids,1).tolist()]
    return alltext[:h],alltext[h:]

ismark=torch.tensor([ch in MARKS for ch in m.vocab])
replayed=0
for j,bypos in itertools.groupby(rows,key=lambda d:d['position']):
    ls=list(bypos)
    for startrow in range(0,len(ls),64):
        batch=ls[startrow:startrow+64]; n+=len(batch)
        noise=torch.empty((len(batch),K,384),dtype=torch.double).exponential_(generator=G)
        ids=torch.tensor([m.encode(d['prefix']) for d in batch]);assert ids.shape[1]==j
        if j%16==0 and startrow==0:
            b0=engine.prefill(ids[:1])
            for sign,tag in [('？','q'),('。','d')]:
                assert engine.rollout(b0,sign,noise[:1])[0]==batch[0][tag];replayed+=1
        qd,dq=intervene(ids,noise)
        for d,x,y in zip(batch,qd,dq):
            outputs.append([continuation(d['source'],text) for text in (d['q'],x,y,d['d'],d['qoff'],d['doff'])])
    if j%10==0: print('slot experiment',j,n,flush=True)
assert checked>=8 and err<1e-9 and replayed>=4 and n==4096
out=torch.tensor(outputs,dtype=torch.double);report=io.StringIO()
with contextlib.redirect_stdout(report):
    print('\nD98 EXPLORATORY sign-slot experiment, post hoc. Plan',sha('EXPLORATORY.md'),'extra.py',sha('extra.py'))
    print('weights START',W)
    print('U pairs',n,'clean continuations replayed',replayed,'probability checks',checked,'max error',err)
    print('order input/copied slot: ？？ ？。 。？ 。。 . Contributions in pp, averaged across both orders (paired normal 95%).')
    for f in ('complete','qsign','Q','diffQ','我','uptake'):
        a,b,c,d,e,h=out[:,:,FEATURES.index(f)].T
        inp=(a+b-c-d)/2; slot=(a-b+c-d)/2; assert (inp+slot==a-d).all()
        print(f, ' '.join('%.3f%%'%float(100*z.mean()) for z in (a,b,c,d)), 'total',local(a-d),'input',local(inp),'slot',local(slot),'on-minus-off',local(a-d-e+h))
        if f=='qsign':assert int(a.sum())==739 and int(d.sum())==272 and int(e.sum())==344 and int(h.sum())==288
    def parse(t):
        l=next(lineiter(t),None)
        return (t[:l[2]],l[1]) if l else (None,None)
    net=matched=plus=minus=0; ex=[]
    for d in rows:
        q,s=parse(d['q']); p,t=parse(d['d']); v=int(s=='？')-int(t=='？'); net+=v
        if q is not None and q==p:
            matched+=v; plus+=int(v==1); minus+=int(v==-1)
            if v==1 and t=='。':ex.append((d['seed'],d['source'],q+s,p+t))
    print('Under shared races, clean ？ vs 。 net extra ？:',net,'of which same generated prefix before that boundary',matched,'(gains',plus,'losses',minus,')','share=%.3f%%'%(100*matched/net))
    print('lowest seed with same generated prefix + mark flip',repr(min(ex)))
    assert W==sha(weights); print('weights END',sha(weights),'GATES PASS; main verdict unchanged. elapsed %.2fs'%(time.monotonic()-start))
main.write_text(old+report.getvalue());print(report.getvalue())
