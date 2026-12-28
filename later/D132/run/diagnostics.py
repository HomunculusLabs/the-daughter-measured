"""Exploratory natural punctuation, opener enumeration, full-sequence path check.
Run using dpy diagnostics.py AFTER dpy analyze.py, in the same directory.
"""
import sys
sys.dont_write_bytecode=True
import csv, json, time, io
from pathlib import Path
import torch
import analyze as a
from analyze import log, gate, step, Prefix, D, T, N, measure, norm, replay, BS, compare, sha

def rows(path):
    with open(path) as f:yield from csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)

def complete_pair(pre,trail):
    # Two real endpoint sign states per layer derived by full stock forward.
    # Recompute full affected sequences. Replace just column j+1 of attention
    # logits with a second _scores() run, so its predecessor half is from B.
    ids=torch.tensor([a.m.encode(pre+s+trail) for s in (N,T)])
    j=len(pre); n=ids.shape[1];cache={};raw=a.m.forward(ids,cache).exp()
    x=a.m.embed[ids];sign=[]
    for l,(_,v) in enumerate(a.mlps):
        y=norm(x);sign.append(y[:,j].clone())
        at=0
        for head in a.heads[2*l:2*l+2]:at=at+cache[head.key]@(y@head.v)@head.o
        x=x+at+cache[f'layers.{l}.mlp']@v
    sign.append(norm(x)[:,j].clone())
    literal=torch.arange(8)%2;delayed=(torch.arange(8)//2)%2;copy=torch.arange(8)//4
    mixed=ids[literal];x=a.m.embed[mixed]
    for l,(u,v) in enumerate(a.mlps):
        y=norm(x);yalt=y.clone();yalt[:,j]=sign[l][delayed];write=0
        compare('full literal state',y[:,j],sign[l][literal],1e-10)
        for h,head in enumerate(a.heads[2*l:2*l+2]):
            raw1=a.m._scores(y,head.key,h);raw2=a.m._scores(yalt,head.key,h)
            raw1[:,:,j+1]=raw2[:,:,j+1]
            write=write+raw1.softmax(-1)@(y@head.v)@head.o
        x=x+write;x=x+(norm(x)@u).relu()@v
    y=norm(x);yp=y.clone();yp[:,j]=sign[2][copy]
    scores=a.m._scores(yp,'pointer',2)
    mass=torch.cat([y@a.m.unembed.T+a.W['bias'][:n],scores],2).softmax(2)
    pr=mass[:,:,:384].scatter_add(2,mixed[:,None].expand(-1,n,-1),mass[:,:,384:])
    compare('full endpoint raw',pr[[0,7],j+1:],raw[:,j+1:],1e-10)
    hot=(pr[:,j+1:,a.word].log()/a.TEMP).softmax(-1)
    return (hot@(a.img[a.word].double()-a.person[a.word].double()))*100

def full_check(data):
    with open('paths.tsv') as f:paths=[row.split('\t')[1] for row in f.read().splitlines()[1:]]
    idx=range(0,256,32);selected=[data[i] for i in idx];texts=[x[1] for x in selected]
    p=Prefix(texts);letters=[paths[i] for i in idx]
    target=torch.stack([complete_pair(s,h) for s,h in zip(texts,letters)])
    nodes=[step(p,[],s) for s in (N,T)];res=torch.zeros_like(target)
    for h in range(8):
        past=[nodes[h%2]]
        for k,ids in enumerate(torch.tensor([a.m.encode(s) for s in letters]).T):
            node=step(p,past,ids[:,None],shift=nodes[h//2%2],ptr=nodes[h//4]);past.append(node)
            res[:,h,k]=node.y[:,0,0]
    compare('full sequence 8 exchanges',res,target,1e-8)
    log('PASS full-sequence vs cache, 8 source combinations x 4 horizons x',len(selected),'prefixes, max Y error %.6g pp'%a.ERR['full sequence 8 exchanges'])

def exact(data):
    indices=torch.where(a.word)[0]; vals=[];chars=[]
    def repeat(x,ids):return x.prob.gather(2,ids[:,:,None]).squeeze(2)*100
    for i in range(0,len(data),8):
        p=Prefix([s for _,s,_ in data[i:i+8]]);ids=indices[None].expand(p.B,-1)
        n,t=(step(p,[],s) for s in (N,T));pn,pt=n.prob[:,:,indices].transpose(1,2),t.prob[:,:,indices].transpose(1,2)
        n1,t1=step(p,[n],ids),step(p,[t],ids); w=(pt+pn)/2
        d=w*(t1.y-n1.y);y=pt*t1.y-pn*n1.y
        rep=w.squeeze(2)*(repeat(t1,ids)-repeat(n1,ids))
        im=a.img[indices];pe=a.person[indices];oth=~(im|pe)
        vals.append(torch.cat([d[:,:,:3].sum(1),y[:,:,:1].sum(1),(y-d)[:,:,:1].sum(1),
                              d[:,oth,:1].sum(1),rep[:,im].sum(1,keepdim=True),d[:,im,1:2].sum(1)-rep[:,im].sum(1,keepdim=True)],1))
        chars.append(torch.stack([d[:,:,0].mean(0),w[:,:,0].mean(0)],1))
    allx=torch.cat(vals);allchars=torch.stack(chars).mean(0)
    log('EXPLORATORY first',len(data),'pages: exact enumeration of all',len(indices),'word openers at k=1 vs MC')
    old=list(rows('primary.tsv'))[:len(data)]; assert all(int(x['seed'])==record[0] for x,record in zip(old,data))
    for j,key in enumerate(('matched.Y','matched.I','matched.P','own.Y','mediated.Y','other.Y','repeatOpeningImage','differentImageAfterImage')):
        x=allx[:,j];m=float(x.mean());additional=''
        if j<6:
            y=torch.tensor([float(r['1:'+key]) for r in old],dtype=D)
            additional='MC %+.4f exact-MC %+.4f SE_diff %.4f'%(y.mean(),(x-y).mean(),(x-y).std()/len(x)**.5)
        log(key,'exact %+.4f'%m,additional)
    for tag,sg in [('positive',1),('negative',-1)]:
        order=(allchars[:,0]*sg).argsort(descending=True)[:10]
        log('opening contributions',tag,'ordered by weighted Y (pp), each with probability weight in %')
        for i in order:
            c,w=allchars[i].tolist();log(a.m.vocab[int(indices[i])],'contrib %+.4f weight %.4f%%'%(c,100*w))

def fmetrics(t,n):
    d=t.y-n.y
    off=measure(t.z,0)-measure(n.z,0)
    return torch.stack([d[:,:,0],d[:,:,1],d[:,:,2],d[:,:,4]-d[:,:,5],d[:,:,4],d[:,:,5],t.y[:,:,6],n.y[:,:,6],off[:,:,0]],2)

def summary(x):
    return ' '.join(label+' %+.4f'%v for label,v in zip(('Y','I','P','uncondY','uncondI','uncondP','Tword','Nword','offY'),x.tolist()))

def investigate(data):
    log('EXPLORATORY k=2-4 pooled queries. Y = I minus P given word; uncond includes all outputs; Tword and Nword are %; offY conditional.')
    combined=[];tokens=[]
    for group in ('naturalT','naturalN'):
        subs=data[group]; acc=[];ids=torch.tensor([a.m.encode(s) for _,_,s in subs])
        expected=list(rows(group+'.tsv'))
        for j in range(0,len(subs),BS):
            p=Prefix([s for _,s,_ in subs[j:j+BS]]);forced=ids[j:j+BS].T.unsqueeze(2)
            t,n=(replay(p,c,forced) for c in (T,N))
            acc.append(torch.cat([fmetrics(t[k],n[k]) for k in (2,3,4)],1))
        x=torch.cat(acc);ref=torch.tensor([[float(r[str(k)+':。~vs。⏎.Y']) for k in (2,3,4)] for r in expected],dtype=D)
        compare('natural ledger Y',x[:,:,0],ref,1e-8)
        combined.append(x);tokens.append(ids);log(group,'all',x.shape[0],'pages',summary(x.mean((0,1))))
    x=torch.cat(combined);ids=torch.cat(tokens);w=a.word[ids];clean=w.long().cumprod(1)[:,1:].bool()
    dot=ids[:,1:]==a.m.id['。'];nw=~w[:,1:];other=nw&~dot;back=~nw&~clean
    log('pooled',len(x),'pages',clean.numel(),'steps',summary(x.mean((0,1))))
    assert (clean.int()+dot+other+back==1).all()
    b=a.Boot({(1,'total'):x[:,:,0].mean(1),(1,'raw') :x[:,:,3].mean(1)},13209)
    log('pooled 95% page bootstrap (descriptive, groups pooled)',a.pretty(b(1,'total')),'unconditional',a.pretty(b(1,'raw')))
    for label,where in [('unbroken',clean),('at 。',dot),('at another nonword',other),('on a word after break',back),('at any nonword',nw),('on any word',~nw)]:
        z=x[where];log(label,len(z),'steps contribution to overall Y %+.4f'%(z[:,0].sum()/clean.numel()),summary(z.mean(0)))
    log('same-prefix stress test: third input after two fixed words on four-word pages; swap third only at k=3 on both sides')
    subs=data['four'];acc=[]
    for j in range(0,len(subs),BS):
        sub=subs[j:j+BS];p=Prefix([s for _,s,_ in sub]);ids=torch.tensor([a.m.encode(s) for _,_,s in sub]);alt=torch.tensor(a.m.encode('。，')).view(1,2).expand(len(sub),-1)
        t,n=(replay(p,c,ids.T[:2].unsqueeze(2)) for c in (T,N));v=torch.cat((ids[:,2:3],alt),1)
        acc.append(fmetrics(step(p,t,v),step(p,n,v)))
    x=torch.cat(acc);b=a.Boot({(1,str(i)):x[:,i,0] for i in range(3)},13210)
    for i,tag in enumerate(('third word','。','，')):log(tag,len(x),'Y',a.pretty(b(1,str(i))),'difference from third word',a.pretty(b(1,str(i))-b(1,'0')),summary(x[:,i].mean(0)))

if __name__=='__main__':
    orig=Path('output.txt').read_bytes();assert orig.endswith(b'COMPLETE\n') and b'Exploratory addendum' not in orig
    a.receipt=io.StringIO();log('\n=== Exploratory addendum AFTER registered outcomes | diagnostics.py ===')
    log('base output sha256',sha('output.txt'),'diagnostics.py',sha(__file__))
    a.initialize();data={}
    for q in rows('sites.tsv'):data.setdefault(q['group'],[]).append((int(q['seed']),json.loads(q['prefix_json']),json.loads(q['original_next_json'])))
    full_check(data['main']);exact(data['main'][:256]);investigate(data)
    log('PASS natural matched Y vs ledger, max_abs_err %.6g'%a.ERR['natural ledger Y'])
    gate(sha(a.WEIGHTS)==a.PIN,'end supplement weights sha256',sha(a.WEIGHTS));log('SUPPLEMENT COMPLETE')
    assert Path('output.txt').read_bytes()==orig
    with open('output.txt','a') as f:f.write(a.receipt.getvalue())
    print(a.receipt.getvalue())
