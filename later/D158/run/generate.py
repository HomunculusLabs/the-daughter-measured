"""D158. Common start, stock prefix cache and four stochastic branches. Only local files written."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, gzip, json, re, time, hashlib, math, statistics
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
os.environ['TMPDIR']=str(HERE)
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import load, WDIR
from daughter import rms_norm
import torch
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN='5ae4ebad03d0d57d2e29534ab36bd0ba599d2b8423bcc06d125704e7b2c13ab4'
WEIGHTS=Path(WDIR)/'model.safetensors'
OLD=HERE.parent/'20261225-burn-D47-repl.cut1'
I='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
P='我你妳君'; SEP='。，？！\n'; BLOCK=SEP+'~ ＊'
FIRST=1582700001; SEED=15827027; N=4096; LIMIT=40; TEMP=.85; DT=torch.float64
ARMS='IOAB'; SHA=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
clock=time.monotonic

def manifest():
    w=SHA(WEIGHTS); reg=SHA('PREREG.md')
    assert w==PIN and reg==PLAN
    return dict(weights=w,PREREG=reg,generate=SHA(__file__))

def log(*args):
    line=' '.join(map(str,args)); print(line,flush=True)
    with open('generation.log','a',encoding='utf8') as f: f.write(line+'\n')

def readgz(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return [json.loads(s) for s in f]

def writegz(path,items):
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0,compresslevel=3) as f:
        for rec in items:f.write((json.dumps(rec,ensure_ascii=False,separators=(',',':'))+'\n').encode())

def old_stanzas(text):
    # Paired list: completion is determined by what followed the substring, not its position after filtering.
    st=text.replace(' ','').split('~'); out=[]
    for j,s in enumerate(st):
        pieces=re.split('[。，？！\n]',s)
        lines=[w for w in pieces if w]
        if not lines:continue
        if j==len(st)-1 and pieces[-1]:lines.pop()
        out.append(lines)
    return out

def assoc(texts,drop):
    numer=denom=weight=0.; mixed=nq=0
    for text in texts:
        hits=[[],[]]
        for c in old_stanzas(text)[drop:]:
            if len(c)>=2 and not set(P).intersection(c[0]):
                hits[int(c[0][0] not in I)].append(int(any(w in P for w in c[1])))
        u,v=map(len,hits); nq+=u+v
        if min(u,v)>0:
            mixed+=1
            wt=1/(1/u+1/v)
            numer+=wt*sum(hits[0])/u;denom+=wt*sum(hits[1])/v;weight+=wt
    log('cut1 drop-first-nonempty',drop,'eligible',nq,'mixed',mixed,
        'weight %.4f I %.2f%% O %.2f%% diff %.2f pp RR %.4f'%(weight,numer/weight*100,denom/weight*100,100*(numer-denom)/weight,numer/denom))
    return f'{numer/denom:.4f}'

def premise(model):
    path=OLD/'new-on.jsonl.gz'; receipt=json.loads((OLD/'new-on.jsonl.receipt.json').read_text()); oldlog=(OLD/'output.txt').read_text()
    assert receipt['data']==SHA(path) and receipt['weights']==PIN and receipt['source']==SHA(OLD/'sampler.py')
    assert receipt['arm']=='on' and receipt['base']==847310001 and receipt['count']==12000
    log('Premise D47-repl.cut1 (NOT the later redo) archived stock sha256',SHA(path),'seeds',receipt['base'],'..',receipt['base']+receipt['count']-1)
    texts=readgz(path)
    assert len(texts)==12000 and all(t.startswith('~') and len(t)==81 and '＊' not in t for t in texts)
    assert old_stanzas('~~ 月。你？~我，。\n愛~君 呢。花')==[['月','你'],['我','愛'],['君呢']]
    checks=[0,601,6200,len(texts)-1];ok=sum(texts[j]==model.generate('~',80,TEMP,receipt['base']+j) for j in checks)
    log('cut1 natural stock generate spot check',f'{ok}/{len(checks)}',checks);assert ok==len(checks)
    refs=['0.8941','0.9032']; actual=[assoc(texts,d) for d in (0,1)]
    good=(actual==refs and all('RR '+x in oldlog for x in refs))
    log('cut1 log + independently parsed archive:', 'PASS' if good else 'MISMATCH', 'vs task',*refs)

def writer(logp):
    y=logp/TEMP; y[...,1]=-torch.inf; return y.softmax(-1)

def uniforms(*shape,g):return torch.rand(shape,generator=g,dtype=DT)

def choice(weights,u):
    # Works on unnormalized weights too. Search right avoids zero-mass prefix when u=0.
    c=weights.cumsum(-1); tot=c[:,-1:]; assert bool((tot>0).all())
    at=torch.minimum(u[:,None]*tot,torch.nextafter(tot,torch.zeros_like(tot)))
    return torch.searchsorted(c,at.contiguous(),right=True).squeeze(-1)

class Net:
    """Preproject layer zero, combine value/read matrices. Shift the first half-key everywhere."""
    def __init__(self,m):
        self.m=m; self.W=w=m.W; self.v=len(m.vocab); self.d=m.c['width']; self.r=self.d//2
        self.inp=m.embed.contiguous(); self.out=m.unembed.t().contiguous();self.proj=[];self.mlp=[]
        self.positions=[w[f'position.{j}'] for j in range(3)]
        for l in range(2):
            rows=[]
            for h in range(2):
                key=f'layers.{l}.heads.{h}.'
                rows.extend([w[key+'q'].t()/math.sqrt(self.d),w[key+'k'].t(),w[key+'v'].t()@w[key+'o'].t()])
            self.proj.append(torch.cat(rows,1))
            self.mlp.append([w[f'layers.{l}.{x}'].t().contiguous() for x in ('first','second')])
        self.lookup=rms_norm(self.inp)@self.proj[0]
        self.ptr=torch.cat([w['pointer.q'].t()/math.sqrt(self.d),w['pointer.k'].t()],1)
        self.word=torch.tensor([c not in BLOCK for c in m.vocab]);self.img=torch.tensor([c in I for c in m.vocab]);self.person=torch.tensor([c in P for c in m.vocab]);self.non=self.word&~self.person; self.other=self.non&~self.img
        self.order=torch.cat([torch.where(mask)[0] for mask in [self.person,self.non,~self.word]])
        self.space=m.id[' '];self.dot=m.id['。'];self.tilde=m.id['~']
        assert self.order.unique().numel()==self.v and self.img.sum()==len(I)==51 and self.person.sum()==4 and self.tilde==0
        assert not (self.img&self.person).any() and set(I+P+BLOCK)<=set(m.vocab) and m.vocab[1]=='＊'
    def ordered(self,p,u):return self.order[choice(p.index_select(1,self.order),u)]
    def pperson(self,p):return p[:,self.person].sum(1)/p[:,self.word].sum(1)

class Cache:
    def __init__(self,net,n,cap):
        self.net=net;d=net.d
        self.ids=torch.empty(n,cap,dtype=torch.long)
        # One extra row for the left half of the next key.
        self.K=torch.empty(5,n,cap+1,d,dtype=DT);self.K[:,:,0,:net.r]=0
        self.V=torch.empty(4,n,cap,d,dtype=DT)
    def branch(self,index,size,length):
        z=Cache(self.net,len(index),size)
        z.ids[:,:length]=self.ids[:,:length].index_select(0,index)
        # Slice before selection, so no copy of unused prefix capacity.
        for i in range(5):
            z.K[i,:,:length+1]=self.K[i,:,:length+1].index_select(0,index)
            if i<4:z.V[i,:,:length]=self.V[i,:,:length].index_select(0,index)
        return z
    def step(self,idx,t):
        a=self.net;self.ids[:,t]=idx
        def scores(slot,h,q,k):
            keys=self.K[slot];keys[:,t+1,:a.r]=k[:,:a.r];keys[:,t,a.r:]=k[:,a.r:]
            return torch.bmm(keys[:,:t+1],q.unsqueeze(2)).squeeze(2)+a.positions[h][t,:t+1]
        x=a.inp.index_select(0,idx)
        for l,(u,v) in enumerate(a.mlp):
            proj=rms_norm(x)@a.proj[l] if l else a.lookup.index_select(0,idx)
            reads=[]
            for h,part in enumerate(proj.chunk(2,1)):
                slot=2*l+h; q,k,vo=part.chunk(3,1);self.V[slot,:,t]=vo
                att=scores(slot,h,q,k).softmax(1)
                reads.append(torch.bmm(att.unsqueeze(1),self.V[slot,:,:t+1]).squeeze(1))
            x=x+(reads[0]+reads[1]);x=x+(rms_norm(x)@u).relu()@v
        x=rms_norm(x);q,k=(x@a.ptr).chunk(2,1)
        both=torch.cat([x@a.out+a.W['bias'][t],scores(4,2,q,k)],1).softmax(1)
        prob=both[:,:a.v].scatter_add(1,self.ids[:,:t+1],both[:,a.v:])
        return writer(prob.log())

def sources(net,seeds,check=False):
    n=len(seeds);c=Cache(net,n,80)
    race=torch.empty(n,80,net.v,dtype=DT)
    for row,s in zip(race,seeds): row.exponential_(generator=torch.Generator().manual_seed(s))
    idx=torch.zeros(n,dtype=torch.long);trace=[]
    for t in range(80):
        probs=c.step(idx,t)
        if check: trace.append(probs)
        idx=(probs/race[:,t]).argmax(1)
    poem=torch.cat([c.ids,idx[:,None]],1)
    if check:
        ref=writer(net.m.forward(c.ids));err=(ref-torch.stack(trace,1)).abs().max().item()
        good=sum(net.m.generate('~',80,TEMP,s)==net.m.decode(row) for row,s in zip(poem.tolist(),seeds))
        log('incremental writer stock forward max abs %.5g'%err,'stock generate agreement',f'{good}/{n}')
        assert err<1e-10 and good==n
    return poem

def openings(net,p,g):
    n=len(p);r=torch.where(net.other)[0]; k=len(r)
    ranked=r[p[:,r].argsort(dim=1,descending=True,stable=True)]
    coin=uniforms(n,(k+1)//2,g=g)<.5
    assignment=coin.repeat_interleave(2,dim=1)[:,:k] ^ (torch.arange(k)%2==1)
    A=torch.zeros_like(p,dtype=torch.bool).scatter_(1,ranked,assignment);B=net.other&~A
    assert torch.all((A|B)==net.other) and not (A&B).any()
    ans=[];mass=[]
    for mask in [net.img,net.other,A,B]:
        z=p*mask;idx=choice(z,uniforms(n,g=g));ans.append(idx);mass.append(z.sum(1))
        assert torch.all(z[torch.arange(n),idx]>0)
    choices=torch.stack(ans,1);masses=torch.stack(mass,1)
    assert torch.max((masses[:,2]+masses[:,3]-masses[:,1]).abs())<1e-12
    return choices,masses,p.gather(1,choices)

def forced(c,t,x,u):
    # Cache is overwritten from t for natural decoding afterwards; no future slots are ever read.
    net=c.net;seq=[x];p=c.step(x,t);dot=torch.full_like(x,net.dot)
    single=net.pperson(c.step(dot,t+1))
    for j in range(3):
        idx=net.ordered(p*net.non,u[:,j]);seq.append(idx);p=c.step(idx,t+j+1)
    seq.append(dot);p=c.step(dot,t+4);haz=[]
    for j in range(4):
        haz.append(net.pperson(p))
        if j<3:
            idx=net.ordered(p*net.non,u[:,j+3]);seq.append(idx);p=c.step(idx,t+5+j)
    seq=torch.stack(seq,1);h=torch.stack(haz,1)
    assert net.non[seq[:,:4]].all() and net.non[seq[:,5:]].all() and (seq[:,4]==net.dot).all()
    return seq,torch.cat([single[:,None],h],1)

def natural(c,t,x,noise):
    net=c.net;rows=len(x);active=torch.arange(rows)
    out=torch.full((rows,LIMIT),-1,dtype=torch.long);out[:,0]=x
    idx=x;parent=active//4;phase=torch.zeros_like(active);counter=torch.zeros_like(active)
    rb=torch.zeros(rows,dtype=DT)
    for j in range(1,LIMIT):
        p=c.step(idx,t+j-1)
        idx=net.ordered(p,noise[parent,phase,counter]);out[active,j]=idx
        w=net.word[idx]; mark=(~w)&(idx!=net.space)
        stop=(idx==net.tilde)|((phase==2)&mark)
        reach=(phase==1)&w
        rb[active[reach]]=net.pperson(p[reach])
        change=((phase==0)&mark)|reach
        phase=phase+change.long();counter=torch.where(change,0,counter+1)
        if j==LIMIT-1 or stop.all():break
        if stop.any():
            keep=torch.where(~stop)[0]
            active=active[keep];parent=parent[keep];idx=idx[keep];phase=phase[keep];counter=counter[keep]
            # Compact in place in smaller index space, retaining all keys up to this draw.
            n=len(keep);end=t+j
            c.ids[:n,:end]=c.ids[:,:end].index_select(0,keep);c.ids=c.ids[:n]
            for h in range(5):
                c.K[h,:n,:end+1]=c.K[h,:,:end+1].index_select(0,keep)
                if h<4:c.V[h,:n,:end]=c.V[h,:,:end].index_select(0,keep)
            c.K=c.K[:,:n];c.V=c.V[:,:n]
    return out,rb

def batch(net,poems,which,pos,g):
    n=len(which);t=pos+1; c=Cache(net,n,t)
    for j in range(t):p=c.step(poems[which,j],j)
    assert (poems[which,pos]==net.tilde).all()
    opens,mass,probs=openings(net,p,g)
    c=c.branch(torch.arange(n).repeat_interleave(4),t+LIMIT,t)
    x=opens.flatten()
    probe,h=forced(c,t,x,uniforms(n,6,g=g).repeat_interleave(4,dim=0))
    out,rb=natural(c,t,x,uniforms(n,3,LIMIT,g=g))
    def text(row):return net.m.decode([v for v in row if v>=0])
    a=list(zip(map(text,out.tolist()),rb.tolist(),map(text,probe.tolist()),h.tolist(),probs.flatten().tolist()))
    return [[i,pos,r,a[j*4:j*4+4]] for j,(i,r) in enumerate(zip(which.tolist(),mass.tolist()))]

def replay(net,poems,records):
    # Replay selected natural and forced paths on the unmodified full forward; compare all stored scores.
    errs=[];m=net.m
    for i,pos,ms,arms in records:
        prefix=poems[i,:pos+1].tolist();t=len(prefix)
        p=writer(m.forward(torch.tensor([prefix])))[0,-1]
        errs.extend([abs(float(p[net.img].sum())-ms[0]),abs(float(p[net.other].sum())-ms[1])])
        for text,rb,probe,h,prob in arms:
            assert text[0]==probe[0];errs.append(abs(float(p[m.id[text[0]]])-prob))
            ref=writer(m.forward(torch.tensor([prefix+m.encode(probe)])))[0,t+4:]; assert len(ref)==4
            dose=writer(m.forward(torch.tensor([prefix+m.encode(text[0]+'。')])))[0,-1:]
            errs.extend((net.pperson(torch.cat([dose,ref]))-torch.tensor(h,dtype=DT)).abs().tolist())
            nxt=re.search('[。，？！\n][ 。，？！\n]*([^~ 。，？！\n])',text)
            if nxt:
                at=nxt.start(1);score=writer(m.forward(torch.tensor([prefix+m.encode(text[:at])])))[0,-1:]
                errs.append(abs(net.pperson(score).item()-rb))
            else:assert rb==0
    log('stock path replay, prefixes',len(records),'4 arms, score checks',len(errs),'max abs %.6g'%max(errs));assert max(errs)<1e-10

@torch.inference_mode()
def main():
    t0=clock();Path('generation.log').write_text('');stamp=manifest()
    log('D158 pre',stamp);m=load(threads=1)
    log('CPU threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,'dtype',m.embed.dtype)
    assert torch.get_num_threads()==1 and m.embed.dtype==DT
    premise(m)
    net=Net(m)
    log('D47 images',len(I),I,'persons',len(P),P,'other words',net.other.sum().item())
    log('fresh source poems',N,'seeds',FIRST,'..',FIRST+N-1,'stock starter ~ steps 80 temperature',TEMP,'id 1 masked; intervention RNG',SEED,'cap',LIMIT,'incl draw one')
    z=statistics.NormalDist().inv_cdf(1-.05/6)+statistics.NormalDist().inv_cdf(.8)
    log('planning (no clustering, neutral pairing) n=18000 simultaneous 80%% MDE %.4f pp'%(z*math.sqrt(.5/18000)*100))
    sources(net,[FIRST+i for i in (0,17,261,2560,N-1)],True)
    src=[]
    for a in range(0,N,128):
        src.append(sources(net,range(FIRST+a,FIRST+min(N,a+128))))
        if a==0 or (a+128)%1024==0:log('sources',a+128,'elapsed %.2f'%(clock()-t0))
    poems=torch.cat(src); texts=[m.decode(r) for r in poems.tolist()]
    writegz('poems.jsonl.gz',texts);assert readgz('poems.jsonl.gz')==texts
    assert all('＊' not in s and s[0]=='~' and len(s)==81 for s in texts)
    log('fresh starts including any final ~',sum(s.count('~') for s in texts),'elapsed %.2f'%(clock()-t0))
    g=torch.Generator().manual_seed(SEED);allrows=[];audit=[]
    for pos in range(81):
        rows=torch.where(poems[:,pos]==0)[0]
        for subset in rows.split(96):
            if not len(subset):continue
            records=batch(net,poems,subset,pos,g)
            if pos in (0,3,10,23,39,52,69,80) and subset[0]==rows[0]:audit.extend(records[:2])
            allrows.extend(records)
        if pos%5==0:log('through mark position',pos,'prefixes',len(allrows),'elapsed %.2f'%(clock()-t0))
    assert len(allrows)==int((poems==0).sum())
    replay(net,poems,audit)
    writegz('trials.jsonl.gz',allrows);assert readgz('trials.jsonl.gz')==[[i,p,r,[list(a) for a in arms]] for i,p,r,arms in allrows]
    sample=m.generate('~',80,TEMP,20261227);Path('poem.txt').write_text(sample+'\n',encoding='utf8')
    log('poem.txt stock seed 20261227 sha256',SHA('poem.txt'))
    assert manifest()==stamp
    log('generation PASS elapsed %.2f s'%(clock()-t0),'post',stamp)
    Path('receipt.json').write_text(json.dumps(dict(code=stamp,files={p:SHA(p) for p in ['generation.log','poems.jsonl.gz','trials.jsonl.gz','poem.txt']}),indent=2)+'\n')

if __name__=='__main__':main()
