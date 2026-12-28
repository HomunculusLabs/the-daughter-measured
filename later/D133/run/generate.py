"""D133 model stage. From this run directory: dpy generate.py first, dpy analyze.py after locking marks.
No unmasked results on stdout. Raw texts are private to the scoring stage. Adapted incremental K/V
machinery from D85, with nested pointer pauses, aligned phases and matched-clock continuation.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, json, math, time, random, datetime
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load,WDIR
from daughter import rms_norm
import torch
sys.stdout.reconfigure(line_buffering=True)
torch.set_grad_enabled(False)
D=torch.float64
WEIGHT=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PR='cb6833ff7244d4fad35d37779e5ffbbe507e34e533d6122b81e0f10ba353bf77'
MUTES=(0,8,32,64,128)
BASE,DONOR,LIMIT,TARGET,COHORT=13327001,13347001,960,240,48
TEMP=.85

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,text):
    f=Path(p)
    if f.exists(): assert f.read_text()==text,p
    else:
        tmp=f.with_suffix(f.suffix+'.part'); tmp.write_text(text); tmp.replace(f)

def seal(p,paths): save(p,''.join(f'{sha(x)}  {x}\n' for x in paths))

def window(t): return 65+t%64

def races(seeds,length,start=None):
    e=torch.empty((len(seeds),length,384),dtype=D)
    if start is None: start=[0]*len(seeds)
    scrap=torch.empty(384,dtype=D)
    for row,s,t in zip(e,seeds,start,strict=True):
        g=torch.Generator().manual_seed(s)
        for _ in range(t): scrap.exponential_(generator=g)
        for slot in row: slot.exponential_(generator=g)
    return e

class Cache:
    def __init__(self,m,b):
        self.m,self.b,self.w=m,b,m.W
        self.buf,self.prev={},{}
        self.future=torch.ones(128,128,dtype=torch.bool).triu_(1)
    def append(self,k,start,x):
        if k not in self.buf: self.buf[k]=torch.empty((self.b,128,128),dtype=D)
        end=start+x.size(1)
        mem=self.buf[k]; mem[:,start:end]=x
        return mem[:,:end]
    def score(self,x,start,n,h,last=False):
        k=x@self.w[n+'.k'].T
        lag=self.prev[n] if start else k.new_zeros(self.b,1,64)
        self.prev[n]=k[:,-1:,:64].clone()
        delayed=torch.cat((lag,k[:,:-1,:64]),dim=1)
        k=self.append(n,start,torch.cat((delayed,k[:,:,64:]),dim=2))
        q=(x[:,-1:] if last else x)@self.w[n+'.q'].T
        t=k.size(1)
        a=q@k.transpose(1,2)/math.sqrt(128)+self.w['position.'+str(h)][t-q.size(1):t,:t]
        if q.size(1)>1: a.masked_fill_(self.future[start:t,:t],-torch.inf)
        return a
    def read(self,ctx,reset):
        t=ctx.size(1); start=0 if reset else t-1
        x=self.m.embed[ctx[:,start:]]
        for l in range(2):
            h=rms_norm(x); add=0
            for head in range(2):
                n=f'layers.{l}.heads.{head}'
                a=self.score(h,start,n,head).softmax(-1)
                v=self.append(n+'.v',start,h@self.w[n+'.v'].T)
                add=add+(a@v)@self.w[n+'.o'].T
            x=x+add
            x=x+(rms_norm(x)@self.w[f'layers.{l}.first'].T).relu()@self.w[f'layers.{l}.second'].T
        h=rms_norm(x)
        logits=h[:,-1]@self.m.unembed.T+self.w['bias'][t-1]
        ptr=self.score(h,start,'pointer',2,True)[:,0]
        both=torch.cat((logits,ptr),dim=1).softmax(-1)
        mix=both[:,:384]+torch.zeros_like(logits).scatter_add_(1,ctx,both[:,384:])
        return mix,logits

def draw(p,r):
    z=p.log(); z[:,1]=-torch.inf
    return ((z/TEMP).softmax(-1)/r).argmax(-1)

class Gate:
    def __init__(self): self.err=0; self.n=0; self.cuts=0
    def check(self,m,ctx,mix,logits):
        cache={}
        true=m.forward(ctx,cache)[:,-1].exp()
        vocab=true-torch.zeros_like(true).scatter_add_(1,ctx,cache['copy'][:,-1])
        vocab/=vocab.sum(1,keepdim=True)
        self.err=max(self.err,(mix-true).abs().max().item(),(logits.softmax(-1)-vocab).abs().max().item())
        self.n+=len(mix); self.cuts+=len(mix)*(ctx.size(1)==65)
        assert self.err<1e-8,self.err

def stock(m,seeds,n,gate=None):
    b=len(seeds); buf=torch.zeros(b,n+1,dtype=torch.long); cache=Cache(m,b)
    e=races(seeds,n); at=0
    for i in range(1,n+1):
        cut=(i-at==129)
        if cut: at+=64
        ctx=buf[:,at:i]
        mix,logits=cache.read(ctx,cut)
        if gate and (cut or i in (1,2,64,65,128,130,191,192,480,639,640)):
            gate.check(m,ctx[:2],mix[:2],logits[:2])
        buf[:,i]=draw(mix,e[:,i-1])
    assert not (buf==1).any()
    return [m.decode(x) for x in buf.tolist()]

def encounter(s):
    # s includes starter. Return first 1-based alarm index and LAST rolling count (for controls).
    seen={}; flags=[0]*len(s); value=0; first=None
    for i in range(4,len(s)):
        word=s[i-3:i+1]; flags[i]=int(i-seen.get(word,-1000)<=32); seen[word]=i
        value+=flags[i]
        if i>=64:
            value-=flags[i-64]
            if first is None and value>=32: first=i
    return first,value

def continue_batch(m,sources,gate=None):
    # For each row prefill at identical page length 65 and force the unequal prefix tails.
    # At j==phase, generated token 1 consumes the original race at absolute position t+1.
    b=len(sources); phases=[r['t']%64 for r in sources]
    k=len(MUTES); n=b*k
    e=races([r['seed'] for r in sources],256,[r['t'] for r in sources])
    cache=Cache(m,n); all_ids=torch.zeros((n,128+256),dtype=torch.long)
    for i,(r,ph) in enumerate(zip(sources,phases)):
        ids=m.encode(r['source'][r['t']-ph-64:r['t']+1]); assert len(ids)==65+ph
        all_ids[i*k:(i+1)*k,:len(ids)]=torch.tensor(ids)
    phase=torch.tensor(phases); page=0
    dur=torch.tensor(MUTES).repeat(b)
    ar=torch.arange(b)
    for j in range(max(phases)+256):
        if j and not j%64: page+=64
        ctx=all_ids[:,page:65+j]
        mix,logits=cache.read(ctx,j%64==0)
        offset=j-phase
        off=offset.repeat_interleave(k)<dur
        p=torch.where(off[:,None],logits.softmax(-1),mix)
        if gate:
            a=j-phases[0]
            if a in (0,1,7,8,9,31,32,33,63,64,65,127,128,129,255) or j%64 in (0,63):
                gate.check(m,ctx[:k],mix[:k],logits[:k])
                # Compare actual sampled draws (not just logits) on each side of release to stock.forward.
                if 0<=a<256:
                    ck={}; raw=m.forward(ctx[:k],ck)[:,-1].exp()
                    base=raw-torch.zeros_like(raw).scatter_add_(1,ctx[:k],ck['copy'][:,-1])
                    use=torch.where((a<dur[:k])[:,None],base/base.sum(1,keepdim=True),raw)
                    assert torch.equal(draw(use,e[0,a]),draw(p[:k],e[0,a]))
        race=e[ar,offset.clamp(0,255)].repeat_interleave(k,0)
        result=draw(p,race)
        all_ids[:,65+j]=torch.where((offset>=0).repeat_interleave(k),result,all_ids[:,65+j])
    assert not (all_ids==1).any()
    result=[]
    for i,(r,ph) in enumerate(zip(sources,phases)):
        o=65+ph; t=r['t']
        branches={str(d):m.decode(all_ids[i*k+arm,o:o+(d+128 if d else 256)].tolist()) for arm,d in enumerate(MUTES)}
        for d in MUTES: assert branches[str(d)][:d]==branches['128'][:d]
        overlap=r['source'][t+1:t+257]
        assert branches['0'].startswith(overlap)
        result.append(dict(**r,branches=branches))
    return result

def grade_sheet(rows):
    # Derive a reproducible opaque assignment. Don't expose assignment sequence in the progress log.
    rng=random.Random(533880133)
    parts=[]; key=[]
    assert len(rows)%24==0
    for begin in range(0,len(rows),24):
        block=[]
        for a,types in enumerate(([0,8,128]*4,[0,8,128,-1]*3)):
            rng.shuffle(types)
            for r,d in zip(rows[begin+a:begin+24:2],types,strict=True):
                assert r['type']==('case','control')[a]
                m=max(d,0); y=r['branches'][str(m)][m+64:m+96]
                if d<0:
                    chars=[x for x in y if '\u4e00'<=x<='\u9fff']; rng.shuffle(chars)
                    y=''.join(chars.pop() if '\u4e00'<=c<='\u9fff' else c for c in y)
                assert len(y)==32
                block.append((r['seed'],r['type'],d,y))
        rng.shuffle(block)
        for seed,g,d,y in block:
            code=len(parts)+1
            parts.append(f'{code:03d} '+y.replace('\n','⏎'))
            key.append(f'{code:03d}\t{seed}\t{g}\t{d}')
    return '\n'.join(parts)+'\n','\n'.join(key)+'\n'

def run():
    start=time.monotonic()
    assert sha('PREREG.md')==PR and sha(WEIGHT)==PIN
    print('pre gates',PR,sha(WEIGHT),'source',sha('generate.py'))
    m=load(threads=1); gate=Gate()
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==D and m.id['~']==0 and m.id['＊']==1
    total=0; donor=0; left=[]; rows=[]; steps=[]; chunks=[]; why='target'; all_screens=[]; rejections=[]
    def progress(text): print(text,round(time.monotonic()-start,2),'s',flush=True)
    for cohort in range(TARGET//COHORT):
        begin=time.monotonic()
        while len(left)<COHORT and total<LIMIT:
            keys=list(range(BASE+total,BASE+total+24))
            batch=stock(m,keys,640,gate if total==0 else None)
            if total==0:
                assert batch[0]==m.generate('~',640,TEMP,BASE)
                progress('stock exact, cut gates passed')
            for seed,s in zip(keys,batch):
                hit,_=encounter(s); all_screens.append([seed,hit])
                if hit is not None: left.append(dict(seed=seed,t=hit,source=s,type='case'))
            total+=len(keys)
        count=(min(len(left),COHORT)//12)*12
        if not count: why='screen limit'; break
        cases=left[:count]; left=left[count:]; controls={}
        todo=list(range(count))
        while todo:
            ids=todo[:24]; todo=todo[24:]
            keys=list(range(DONOR+donor,DONOR+donor+len(ids)))
            batch=stock(m,keys,max(cases[i]['t'] for i in ids)); donor+=len(ids)
            for key,s,i in zip(keys,batch,ids):
                t=cases[i]['t']; first,last=encounter(s[:t+1])
                if first is None and last<16: controls[i]=dict(seed=key,t=t,source=s,type='control')
                else: todo.append(i); rejections.append((key,t,first,last))
        sources=[r for i in range(count) for r in [cases[i],controls[i]]]
        progress(f'cohort {cohort+1} prefixes ready')
        chunk=[]
        for j in range(0,len(sources),8):
            chunk.extend(continue_batch(m,sources[j:j+8],gate if j==0 and cohort==0 else None))
        name=f'cohort-{cohort+1}.jsonl'; save(name,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chunk))
        chunks.append(name); rows.extend(chunk)
        steps.append(time.monotonic()-begin); progress(f'cohort {cohort+1} continuations cached')
        if count<COHORT: why='screen limit'; break
        now=datetime.datetime.now().astimezone()
        budget=(now.replace(hour=12,minute=43,second=0,microsecond=0)-now).total_seconds()
        if (now.isoformat()[:10]=='2026-12-27' and budget<sum(steps)/len(steps) and len(rows)<TARGET*2): why='clock contingency'; break
    assert len(rows)>=96
    assert gate.err<1e-8 and gate.cuts>0
    sheet,key=grade_sheet(rows)
    save('key.tsv',key); save('sheet.txt',sheet)
    save('poem.txt',m.generate('~',80,TEMP,20261227)+'\n')
    assert sha(WEIGHT)==PIN and sha('PREREG.md')==PR
    record=dict(chunks=chunks,screens=all_screens,rejected=rejections,donors=donor,pairs=len(rows)//2,stop=why,
                CPU=torch.get_num_threads(),dtype=str(m.embed.dtype),version=torch.__version__,stock_exact=BASE,
                checked=gate.n,cut_rows=gate.cuts,error=gate.err,pre=PIN,post=sha(WEIGHT),prereg=PR)
    save('receipts.json',json.dumps(record,indent=1)+'\n')
    seal('sealed.sha256',['PREREG.md','generate.py','RUBRIC.txt','receipts.json','poem.txt',*chunks,'sheet.txt','key.tsv'])
    progress('PASS start/end hashes, distributions, branch nesting, stock overlap')
    print('sheet rows',len(sheet.splitlines()),'sheet sha',sha('sheet.txt'),'key sha',sha('key.tsv'),'sealed sha',sha('sealed.sha256'))

if __name__=='__main__': run()
