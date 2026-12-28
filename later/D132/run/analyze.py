"""D132. Run from this directory as dpy analyze.py. Local receipts only."""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, itertools, json, math, random, time
from pathlib import Path
from types import SimpleNamespace as Bag
from collections import defaultdict, Counter
import torch
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR, poem
from daughter import rms_norm as norm

torch.set_grad_enabled(False)
D = torch.float64
OLD = HERE.parent/'20261225-burn-D84'
DATA = HERE.parent/'20261225-burn-D47-repl'/'fresh-on.jsonl.gz'
WEIGHTS = Path(WDIR)/'model.safetensors'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
SOURCE = 'a59b488ed5249a5f1a06a44a80a8d88812e84b0ad790facd9f6b26715f80f463'
FIRST = 374700001
IM = '月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
PE = '我你妳君'
NON = '~＊。，？！\n '
T,N = '~','\n'
FIX = '月花我你的愛'
TEMP = .85
PAGES,R,BS,NPATCH = 1536,12,24,384
OUTCOMES = ['Y','I','P','IvsP','rawI','rawP','word','InonP','InoNames']
PATCHES = {'L0H0':(), 'L0n86':(86,), 'L1n113':(128+113,), 'L1n4':(128+4,),
           'eight':(128+4,86,108,33,128+113,61,122,128+100)}
START=time.monotonic()
ERR=defaultdict(float)
COUNTS=Counter()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rng(seed):return torch.Generator().manual_seed(seed)
def log(*args):
    print(*args, file=receipt, flush=True)
def note(*args):print('elapsed %.1fs'%(time.monotonic()-START),*args,flush=True)
def gate(ok,*args):
    log('PASS' if ok else 'FAIL',*args)
    if not ok:raise AssertionError(args)
def compare(key,a,b,tol=1.e-7):
    e=float((a-b).abs().max()); COUNTS[key]+=a.numel()
    assert math.isfinite(e) and e<tol,(key,e)
    ERR[key]=max(ERR[key],e)
def member(chars):return torch.tensor([x in chars for x in m.vocab])

def initialize():
    global m,W,heads,mlps,img,person,word,features
    log('D132 | EIM-1 | 2026-12-27 | D84 follow-up | D47-repl pages')
    log('sha256 script',sha(__file__),'PREREG',sha('PREREG.md'))
    gate(sha(WEIGHTS)==PIN,'start weights sha256',sha(WEIGHTS))
    gate(sha(DATA)==SOURCE,'stock corpus sha256',sha(DATA))
    m=load(threads=1);W=m.W
    gate(m.embed.shape==(384,128) and m.embed.dtype==D and m.embed.device.type=='cpu' and torch.get_num_threads()==1,'load CPU float64 threads=1; 384 x 128; torch',torch.__version__)
    img=member(IM);person=member(PE);word=~member(NON)
    derived=(W['descriptors'][[32,33,34,35,36,37,38,92]]>.3).any(0)|member('月花雪風雨雲星霜春秋冬山水夜晚梨桃荷蝶')
    gate(int(img.sum())==51 and int(person.sum())==4 and int(word.sum())==376 and torch.equal(derived,img) and not (img&person).any() and 1 not in m.encode(FIX),'51 images',IM,'4 persons',PE,'376 words excluding',repr(NON))
    gate(W['descriptors'][:,m.encode('~\n。？！')].diff(dim=1).abs().max().item()==0,'~ ⏎ 。 ？ ！ have identical descriptors')
    features=torch.stack((word,img,person,img&~member('月花梨枝')),1).double()
    def head(name,j):
        return Bag(key=name,q=W[name+'.q'].T,k=W[name+'.k'].T,pos=W[f'position.{j}'],
                   v=W[name+'.v'].T if j!=2 else None,o=W[name+'.o'].T if j!=2 else None)
    heads=[head(f'layers.{l}.heads.{i}',i) for l in (0,1) for i in (0,1)]+[head('pointer',2)]
    mlps=[(W[f'layers.{l}.first'].T,W[f'layers.{l}.second'].T) for l in (0,1)]

# One disjoint selection per source poem. Natural checks use the actual marker's site.
def get_pages():
    g=random.Random(13201);seen=set();used=set();groups={}
    with gzip.open(DATA,'rt',encoding='utf8') as f:corpus=[json.loads(s) for s in f]
    gate(len(corpus)==12000 and all(len(s)==81 and s[0]==T and '＊' not in s and set(s)<=set(m.vocab) for s in corpus),'12000 bare ~ +80 stock poems, temperature 0.85; source seeds',FIRST,FIRST+len(corpus)-1)
    for kind in ('primary','natural'):
        with (OLD/(kind+'-sites.tsv')).open() as f:
            seen.update(json.loads(row['prefix_json']) for row in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
    blocked=set(seen)
    # Don't inadvertently reuse a page with a natural-sign alternative as its last token.
    seen.update(x[:-1] for x in blocked if x[-1] in (T,N))
    def sites(s,group):
        for j in range(12,len(s)):
            if s[j-1]!='。' or s[:j] in seen:continue
            if group in ('main','four'):
                if s[j] in NON or not any(x not in NON for x in s[:j].rsplit(T,1)[-1]):continue
                if group=='four' and (len(s)<j+4 or any(x in NON for x in s[j:j+4])):continue
                yield j,s[j:j+4]
            elif s[j]==(T if group=='naturalT' else N) and j+5<=len(s) and s[j+1] not in NON:
                yield j,s[j+1:j+5]
    with open('sites.tsv','w') as f:
        print('group\tseed\tprefix_length\tprefix_json\toriginal_next_json',file=f)
        for name,lim in [('main',PAGES),('four',512),('naturalT',512),('naturalN',512)]:
            rows=[]
            for i,s in enumerate(corpus):
                if i in used:continue
                options=list(sites(s,name))
                if not options:continue
                j,after=g.choice(options);pre=s[:j]
                rows.append((FIRST+i,pre,after));seen.add(pre);used.add(i)
                print(name,FIRST+i,j,json.dumps(pre,ensure_ascii=False),json.dumps(after,ensure_ascii=False),sep='\t',file=f)
                if len(rows)==lim:break
            groups[name]=rows
            log('pages',name,len(rows),'of target',lim,'all four words',sum(len(h)==4 and not set(h)&set(NON) for _,_,h in rows),'length range', (min(len(x[1]) for x in rows),max(len(x[1]) for x in rows)) if rows else None)
    n=sum(map(len,groups.values()));pres={s for rows in groups.values() for _,s,_ in rows}
    gate(n==len(pres)==len(used) and not pres&blocked and len(groups['main'])==PAGES and len(groups['four'])==512,'disjoint seeds and unique page prefixes',n,'D84 overlap',len(pres&blocked))
    replays=[rows[i] for rows in groups.values() if rows for i in (0,-1)]
    gate(all(poem(m,seed)==corpus[seed-FIRST] for seed,_,_ in replays),'stock generate replays',len(replays),'of',len(replays))
    return groups

# B pages, R shared continuations. Store the prefix up to and including 。 once per page.
# All suffix positions use their true absolute indices, not the length of a padded row.
class Prefix:
    def __init__(self,texts):
        self.texts=texts;B=self.B=len(texts); self.length=t=torch.tensor(list(map(len,texts)))
        self.idx=torch.arange(B); L=int(t.max()); assert L+5<=128
        self.ids=torch.tensor([m.encode(s)+[0]*(L-len(s)) for s in texts]); assert not self.ids.eq(1).any()
        self.K=[];self.V=[];self.delay=[];self.pos={}
        self.bias=[W['bias'][t+d,None,:] for d in range(5)]
        for d in range(5):
            for j,h in enumerate(heads):
                pp=h.pos[t+d,:L].masked_fill(torch.arange(L)>=t[:,None],-torch.inf)
                tail=h.pos[(t+d)[:,None],t[:,None]+torch.arange(d+1)]
                self.pos[d,j]=torch.cat((pp,tail),1).unsqueeze(1)
        def stash(x,j):
            h=heads[j]; kk=x@h.k
            self.delay.append(kk[self.idx,t-1,None,:64])
            keys=torch.cat([torch.nn.functional.pad(kk[:,:-1,:64],(0,0,1,0)),kk[:,:,64:]],dim=-1)
            self.K.append(keys.transpose(1,2))
            if j==4:return
            v=x@h.v;self.V.append(v)
            score=(x@h.q)@self.K[j]/math.sqrt(128)+h.pos[:L,:L]
            a=score.masked_fill(torch.ones(L,L,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
            return (a@v)@h.o
        x=m.embed[self.ids]
        for l,(u,v) in enumerate(mlps):
            y=norm(x);x=x+(stash(y,2*l)+stash(y,2*l+1)); x=x+(norm(x)@u).relu()@v
        stash(norm(x),4)

def dots(a,b):return (a*b).sum(-1,keepdim=True)

def attention(p,history,s,r,j,shift=None,ptr=None):
    """Current query only. history[0] supplies literal sign memory; shift supplies
    only delayed half of the first word's key; ptr supplies both pointer halves.
    history[1:] contains the actual (possibly intervened) states of forced words.
    """
    h=heads[j];d=len(history); q=r@h.q; s.K[j]=r@h.k
    if j!=4:s.V[j]=r@h.v
    before=q@p.K[j]; prev=p.delay[j]; tail=[]
    for i,node in enumerate(history+[s]):
        if i==0 and ptr is not None:node=ptr
        key=node.K[j]
        tail.append(dots(q[:,:,:64],prev)+dots(q[:,:,64:],key[:,:,64:]))
        prev=(shift.K[j] if i==0 and shift is not None else key)[:,:,:64]
    sc=torch.cat([before]+tail,2)/math.sqrt(128)+p.pos[d,j]
    if j==4:return sc
    a=sc.softmax(2); width=before.size(2)
    y=a[:,:,:width]@p.V[j]
    for i,node in enumerate(history+[s]):y=y+a[:,:,width+i:width+i+1]*node.V[j]
    return y@h.o

def scatter(p,history,s,scores):
    width=p.ids.size(1); r=s.ident.size(1)
    addr=torch.cat([p.ids[:,None].expand(-1,r,-1)]+[node.ident.expand(-1,r).unsqueeze(2) for node in history+[s]],2)
    assert addr.shape==scores.shape
    return torch.zeros_like(s.z).scatter_add_(2,addr,scores.exp())

def measure(z,c,policy=False):
    # Vocab and copy masses share a denominator, which cancels before temperature.
    mass=(z+c).pow(1/TEMP);mass[:,:,1]=0
    w,i,b,nn=(mass@features).unbind(-1);den=mass.sum(2)
    y=100*torch.stack(((i-b)/w,i/w,b/w,i/(i+b),i/den,b/den,w/den,i/(w-b),nn/w),-1)
    if policy:return y,mass*word/w[:,:,None]
    return y

def step(p,hist,ids,shift=None,ptr=None,patch=None,donor=None,read_as=None):
    if isinstance(ids,str):ids=torch.full((p.B,1),m.id[ids],dtype=torch.long)
    s=Bag(ident=ids,K={},V={},acts=[],writes=[])
    x=m.embed[ids if read_as is None else torch.full_like(ids,m.id[read_as])]
    for l,(u,v) in enumerate(mlps):
        y=norm(x)
        for j in (2*l,2*l+1):
            o=attention(p,hist,s,y,j,shift=shift)
            if j==0 and patch=='L0H0':o=donor.writes[0]
            s.writes.append(o)
        x=x+(s.writes[-2]+s.writes[-1]); act=(norm(x)@u).relu()
        if patch:
            for index in PATCHES[patch]:
                if index//128==l:act[:,:,index%128]=donor.acts[l][:,:,index%128]
        s.acts.append(act);x=x+act@v
    s.final=norm(x);s.z=(s.final@m.unembed.T+p.bias[len(hist)]).exp()
    s.scores=attention(p,hist,s,s.final,4,ptr=ptr)
    s.c=scatter(p,hist,s,s.scores)
    s.y,s.prob=measure(s.z,s.c,True)
    return s

def alt_pointer(p,hist,s,other):
    score=attention(p,hist,s,s.final,4,ptr=other)
    return measure(s.z,scatter(p,hist,s,score))

def check(p,seq,indices):
    # Compare cached suffix with unpadded stock .forward, including copy by position.
    for i in indices:
        j=len(p.texts[i]);r=(i*7)%seq[-1].ident.size(1)
        tail=[int(node.ident[i,r%node.ident.size(1)]) for node in seq]
        full=torch.tensor([m.encode(p.texts[i])+tail]);cache={}
        raw=m.forward(full,cache)[0,j:].exp()
        for d,node in enumerate(seq):
            k=r%node.ident.size(1);a=node.z[i,k]+node.c[i,k];ref=raw[d]
            compare('stock raw probability',a/a.sum(),ref,1e-9)
            prob=(ref[word].log()/TEMP).softmax(0)
            compare('stock word sampler',node.prob[i,k,word],prob,1e-9)
            score=node.scores[i,k].exp();c=torch.cat([score[:j],score[p.ids.size(1):]])/a.sum()
            compare('stock pointer',c,cache['copy'][0,j+d,:j+d+1],1e-9)
            for l in (0,1):compare('stock ReLUs',node.acts[l][i,k],cache[f'layers.{l}.mlp'][0,j+d],1e-9)
            hot=ref.pow(1/TEMP);hot[1]=0;hot/=hot.sum()
            compare('stock unconditional image',node.y[i,k,4]/100,hot[img].sum(),1e-9)
            COUNTS['stock query positions']+=1

# Tables consist of per-PAGE means, never independent copies of a page in the bootstrap.
def pack(tbl,k,label,v):
    if v.ndim==2:v=v.mean(1)
    assert v.ndim==1 and torch.isfinite(v).all(),label
    tbl[(k,label)]=v

def vector(tbl,k,label,arr,lim=3):
    for j,kind in enumerate(OUTCOMES[:lim]):pack(tbl,k,label+'.'+kind,arr[:,:,j])

def contribution(z):
    # keys are bits literal=1, delayed=2, pointer=4. Sum over 6 orders.
    ret=[]
    for bit in (1,2,4):
        ret.append(sum((z[i|bit]-z[i])*(2 if i.bit_count()!=1 else 1) for i in range(8) if not i&bit)/6)
    compare('source sum',sum(ret),z[7]-z[0]);return ret

def fixed_metrics(tbl,k,t,n,w):
    vector(tbl,k,'T',w*t.y,9);vector(tbl,k,'N',w*n.y,9)
    vector(tbl,k,'matched',w*(t.y-n.y),9)
    vector(tbl,k,'off',w*(measure(t.z,0)-measure(n.z,0)),4)
    v=measure(t.z,n.c);c=measure(n.z,t.c)
    vocab=.5*((t.y-c)+(v-n.y));pointer=.5*((t.y-v)+(c-n.y))
    compare('output allocation',vocab+pointer,t.y-n.y)
    vector(tbl,k,'vocabBank',w*vocab);vector(tbl,k,'copyBank',w*pointer)

def patch_batch(p,base,first,ids):
    tab={}
    for name in PATCHES:
        for at in ('sign','word'):
            yh=[]; later=[]
            for i in (0,1):
                if at=='sign':
                    alt=step(p,[],base[i].ident,patch=name,donor=base[1-i]);yh.append(alt.y)
                    later.append(step(p,[alt],ids).y)
                    if i==0:compare('same endpoint sign patch',step(p,[],base[i].ident,patch=name,donor=base[i]).y,base[i].y)
                else:
                    later.append(step(p,[base[i]],ids,patch=name,donor=first[1-i]).y)
                    if i==1:compare('same endpoint word patch',step(p,[base[i]],ids,patch=name,donor=first[i]).y,first[i].y)
            for k,src,swaps in [(0,base,yh),(1,first,later)]:
                if not swaps:continue
                loss=src[1].y-swaps[1];rescue=swaps[0]-src[0].y
                for label,arr in [('loss',loss),('rescue',rescue),('score',(loss+rescue)/2)]:
                    vector(tab,k,name+'.'+at+'.'+label,arr,2)
    for k,states in enumerate((base,first)):
        for name in ('L0n86','L1n113','L1n4'):
            l,i=divmod(PATCHES[name][0],128)
            for letter,state in zip(('N','T'),states):pack(tab,k,name+'.'+letter+'.activation',state.acts[l][:,:,i])
    return tab

def primary_batch(rows,gen,do_patch,do_check):
    p=Prefix([pre for _,pre,_ in rows]);B=p.B;tab={};ptab={}
    n0,t0=base=[step(p,[],c) for c in (N,T)]
    fixed_metrics(tab,0,t0,n0,1.)
    placebo=step(p,[],N);compare('same sign sham',placebo.y,n0.y)
    readN=step(p,[],T,read_as=N);compare('same ID read-as at sign',readN.prob,n0.prob,1e-9)
    # Store 4 histories with crossing of literal and shifted attention sources.
    mem=[[base[j&1]] for j in range(4)];sham=[readN]
    beforeT=t0.prob;beforeN=n0.prob; L0=L1=torch.ones(B,R,dtype=D)
    paths=[]
    for k in range(1,5):
        u=torch.rand(B,R,generator=gen,dtype=D)
        if k==1:u=(torch.arange(R)+u)/R
        # Independent equal prior on sign of the first choice vs of later choices.
        q=(L1[:,:,None]*beforeT+L0[:,:,None]*beforeN)/(L1+L0)[:,:,None]
        compare('proposal normalization',q.sum(-1),1.,1e-9)
        cdf=q.cumsum(2);ids=(cdf<u[:,:,None]).sum(2)
        assert word[ids].all();paths.append(ids)
        tn=[torch.gather(mat.expand(B,R,-1),2,ids[:,:,None]).squeeze(2) for mat in (beforeT,beforeN)]
        if k==1:
            a=(tn[0]-tn[1])/(tn[0]+tn[1]);opener=ids
        else:L1=L1*tn[0];L0=L0*tn[1]
        b=(L1-L0)/(L1+L0)
        rT=((1+a)*(1+b))[:,:,None];rN=((1-a)*(1-b))[:,:,None];w=(1+a*b)[:,:,None]
        z={};states=[]
        for j in range(4):
            # Sign label used by scatter follows the literal slot; it is never a word.
            # For mixed reads only conditional metrics enter the source calculation.
            bit=j&1;s=step(p,mem[j],ids,shift=base[j>>1],ptr=base[bit]);states.append(s)
            z[j+4*bit]=s.y[:,:,:4];z[j+4*(1-bit)]=alt_pointer(p,mem[j],s,base[1-bit])[:,:,:4]
            mem[j].append(s)
        n,t=states[0],states[-1];beforeT,beforeN=t.prob,n.prob
        if k==1:
            compare('same token after N',step(p,[n0],ids).y,n.y)
            if do_patch:ptab=patch_batch(p,base,[n,t],ids)
        sham.append(step(p,sham,ids)); compare('same ID read-as post',sham[-1].prob,n.prob,1e-9)
        fixed_metrics(tab,k,t,n,w)
        delta=t.y-n.y;pair=t.y+n.y; own=rT*t.y-rN*n.y
        first=a[:,:,None]*pair;later=b[:,:,None]*pair
        compare('continuation sum',w*delta+first+later,own)
        for label,v in [('own',own),('mediated',first+later),('first',first),('later',later),('forceT',rT*delta),('forceN',rN*delta)]:vector(tab,k,label,v,3)
        pack(tab,k,'meanWeightT',rT.squeeze(-1));pack(tab,k,'meanWeightN',rN.squeeze(-1))
        pack(tab,k,'historyTVproxy',(a+b).abs())
        vals=contribution(z)
        for label,val in zip(('literal','delayed','directPtr'),vals):vector(tab,k,label,w*val,4)
        vector(tab,k,'literalMinusHalf',w*(vals[0]-.5*delta[:,:,:4]))
        # Group-weighted diagnostic pieces; report ratios only after pooling pages.
        for group,mask in [('image',img[opener]),('person',person[opener]),('other',~(img|person)[opener])]:
            wl=w*mask[:,:,None];pack(tab,k,group+'.p',wl.squeeze(2));vector(tab,k,group,wl*delta)
    if do_check:
        for j in (0,3):check(p,mem[j],range(B))
    for label in ('matched.Y','matched.I','matched.P','own.Y','mediated.Y','literal.Y','delayed.Y','directPtr.Y','off.Y','vocabBank.Y','copyBank.Y','first.Y','later.Y'):
        tab[(5,label)]=sum(tab[(k,label)] for k in (2,3,4))/3
    return tab,ptab,torch.stack(paths,2)

# Held-out original continuations. Unlike primary, these may contain punctuation.
def replay(p,symbol,tokens):
    hist=[step(p,[],symbol)]
    for ids in tokens:hist.append(step(p,hist,ids))
    return hist

def controls_batch(rows,four):
    tab={};suffix=torch.tensor([m.encode(h) for _,_,h in rows]);tokens=suffix.T.unsqueeze(2)
    assert len(tokens)==4
    for prechar in ('。？！' if four else '。'):
        p=Prefix([s[:-1]+prechar for _,s,_ in rows]);t=replay(p,T,tokens)
        for other in ('\n。？！' if four and prechar=='。' else '\n'):
            n=replay(p,other,tokens);label=prechar+'~vs'+prechar+('⏎' if other==N else other)
            for k,(s,u) in enumerate(zip(t,n)):vector(tab,k,label,s.y-u.y,4)
            if four and other==N and prechar=='。':
                fid=torch.tensor(m.encode(FIX))[None].expand(len(rows),-1)
                t1=step(p,t[:1],fid);n1=step(p,n[:1],fid)
                for j,c in enumerate(FIX):vector(tab,1,'force'+c,(t1.y-n1.y)[:,j:j+1],4)
        if not four:check(p,t,range(min(1,p.B)))
    return tab

def merge(tables):
    return {key:torch.cat([tab[key] for tab in tables]) for key in tables[0]}

def archive(table,rows,label):
    with open(label+'.tsv','w') as f:
        print('seed',*[str(k)+':'+a for k,a in table],sep='\t',file=f)
        for row,vals in zip(rows,torch.stack(list(table.values()),1).tolist()):print(row[0],*['%.12g'%v for v in vals],sep='\t',file=f)

def main():
    initialize();groups=get_pages();note('sampling')
    gen=rng(13202);mainrows=groups['main'];tabs=[];patches=[]
    with open('paths.tsv','w') as f:
        print('seed\tshared_paths',file=f)
        for offset in range(0,PAGES,BS):
            rows=mainrows[offset:offset+BS];a,b,h=primary_batch(rows,gen,offset<NPATCH,offset==0)
            tabs.append(a)
            if b:patches.append(b)
            for row,x in zip(rows,h.tolist()):print(row[0],*[m.decode(z) for z in x],sep='\t',file=f)
            if offset==0 or (offset+BS)%192==0:note('primary',offset+len(rows),'/',PAGES)
    tables={'primary':merge(tabs),'patch':merge(patches)}
    archive(tables['primary'],mainrows,'primary');archive(tables['patch'],mainrows[:NPATCH],'patch')
    for label,rows in list(groups.items())[1:]:
        if rows:
            z=merge([controls_batch(rows[j:j+BS],label=='four') for j in range(0,len(rows),BS)])
            archive(z,rows,label);tables[label]=z;note('controls',label,len(rows))
    log('main sample',PAGES,'paths/page',R,'batch',BS,'site RNG 13201 path RNG 13202; fixed 4 word draws not raw free generation')
    log('stock queries checked',COUNTS['stock query positions'])
    for label,err in ERR.items():log('PASS',label,'nvalues',COUNTS[label],'max_abs_err','%.6g'%err)
    gate(COUNTS['stock query positions']>=16*2*5,'stock gates cover both signs through k=4 on first',BS,'primary pages')
    log('Data ledger hashes:')
    for path in sorted(HERE.glob('*.tsv')):log(path.name,sha(path))
    report(tables)
    seed=20261227
    Path('poem.txt').write_text(poem(m,seed)+'\n');log('poem.txt stock seed',seed)
    gate(sha(WEIGHTS)==PIN,'end weights sha256',sha(WEIGHTS))
    log('COMPLETE');note('complete')

# Percentile CIs from the joint resampled PAGE means; column order deterministic.
class Boot:
    def __init__(self,tab,seed):
        self.tab=tab;self.n=n=len(next(iter(tab.values())))
        x=torch.stack(list(tab.values()),1)
        ids=torch.randint(n,(2000,n),generator=rng(seed))
        counts=torch.zeros(2000,n,dtype=D).scatter_add_(1,ids,torch.ones_like(ids,dtype=D))
        means=torch.cat((x.mean(0,keepdim=True),counts@x/n),0)
        self.data=dict(zip(tab,means.T))
    def __call__(self,k,label):return self.data[k,label]

def ci(a,conf=.95):
    cut=(1-conf)/2
    bounds=torch.quantile(a[1:],torch.tensor([cut,1-cut],dtype=D))
    return float(a[0]),float(bounds[0]),float(bounds[1])

def pretty(a,conf=.95):
    x,l,h=ci(a,conf);return f'{x:+.4f} [{l:+.4f}, {h:+.4f}]'

def line(b,k,label,suffixes):
    log('k=%s'%(k if k!=5 else '2-4'),label,' '.join(s+' '+pretty(b(k,label+'.'+s)) for s in suffixes))

def result(a):
    m0,lo,hi=ci(a,.975)
    return 'SUPPORTED' if lo>1 else ('REFUTED' if hi<1 else 'UNRESOLVED')

def report(tables):
    b=Boot(tables['primary'],13203)
    log('\n=== Decision | paired pages, 2000 bootstrap draws; seeds 13203-13207 ===')
    log('T=。~ and N=。⏎ ; k = shared words read; k=0 predicts opening. Y=I-P points; I,P in % conditional on word.')
    log('95% descriptive unless 97.5% indicated. Bar +1.00 balance point. Power shift z=2.24 + 0.84 (80%).')
    sense=ci(b(0,'matched.I'))[1]>5 and ci(b(0,'matched.Y'))[1]>0
    log('Initial sensitivity (I lower>5 pp, Y lower>0)',sense,'I',pretty(b(0,'matched.I')),'Y',pretty(b(0,'matched.Y')))
    for k,title in [(1,'survival'),(5,'sustained')]:
        data=tables['primary'][k,'matched.Y'];a=b(k,'matched.Y')
        se=float(data.std()/math.sqrt(b.n));mde=(2.24+.84)*se
        log(title,'97.5%',pretty(a,.975),'SD %.4f SE %.4f approx80_shift %.4f'%(float(data.std()),se,mde),'verdict',result(a) if sense else 'SENSITIVITY FAIL')
        planted=(a-a[0])+2
        log('artificial centered sample +2 (statistic check only)',pretty(planted,.975),result(planted))
    log('literal bet', 'SUPPORTED' if sense and result(b(1,'matched.Y'))=='SUPPORTED' and ci(b(1,'literalMinusHalf.Y'))[1]>0 else 'NOT SUPPORTED', 'literal minus half Y',pretty(b(1,'literalMinusHalf.Y')))
    log('\n=== Matched text | T and N incl identical histories, mean policy weights; IvsP = mean I/(I+P), raw = unconditional at query ===')
    for k in range(5):
        for label in ('T','N','matched'):line(b,k,label,OUTCOMES)
    log('InonP excludes persons from denominator. InoNames excludes 月花梨枝 from image numerator only.')
    log('\n=== Word-only intervening policy. own = matched + mediated; mediated = first + later; matched = mean(forceT,forceN). ===')
    for k in range(1,5):
        for label in ('own','matched','mediated','first','later','forceT','forceN'):line(b,k,label,OUTCOMES[:3])
        log('k='+str(k),'weight T',pretty(b(k,'meanWeightT')),'N',pretty(b(k,'meanWeightN')),'history TV',pretty(b(k,'historyTVproxy')))
    log('\n=== Route A+B+C=matched: literal attention, delayed predecessor key, pointer sign keys. Alternate allocation vocabBank+copyBank=matched. off mutes pointer at read only. ===')
    for k in range(5):
        for label in (('literal','delayed','directPtr','literalMinusHalf') if k else ())+('vocabBank','copyBank','off'):line(b,k,label,OUTCOMES[:3])
    log('Means across k=2-4:')
    for k,label in tables['primary']:
        if k==5:log('k=2-4',label,pretty(b(k,label)))
    log('\n=== Conditional on shared opener category under the pooled history law (ratio of pooled means) ===')
    for k in range(1,5):
        for cat in ('image','person','other'):
            den=b(k,cat+'.p'); log('k='+str(k),cat,'weight',pretty(den),' '.join(l+' '+pretty(b(k,cat+'.'+l)/den) for l in OUTCOMES[:3]))
    log('\n=== D84 patches. First',NPATCH,'pages. k = outcome distance. sign or word = intervention site. Positive = T-helping. Nonadditive. ===')
    log('eight',PATCHES['eight'],'0-based flattened layer index: unit = index mod 128')
    z=Boot(tables['patch'],13204)
    for k,place in [(0,'sign'),(1,'sign'),(1,'word')]:
        for name in PATCHES:
            key=name+'.'+place
            log('k='+str(k),key, *(x+' score '+pretty(z(k,key+'.score.'+x))+' loss %+.4f rescue %+.4f'%(float(z(k,key+'.loss.'+x)[0]),float(z(k,key+'.rescue.'+x)[0])) for x in ('Y','I')))
    for k in (0,1):
        for name in ('L0n86','L1n113','L1n4'):
            aa=[z(k,name+'.'+q+'.activation') for q in ('T','N')]
            log('k='+str(k),name,'ReLU means T %.6f N %.6f difference'%(float(aa[0][0]),float(aa[1][0])),pretty(aa[0]-aa[1]))
    log('\n=== Held-out pages (diagnostics). Four: original unbroken continuation, plus held-out/predecessor signs, and identical fixed first token. Natural: actual recorded next 4 IDs; not word-filtered after the first. ===')
    for j,label in enumerate(('four','naturalT','naturalN')):
        if label not in tables:continue
        z=Boot(tables[label],13205+j);log(label,z.n)
        for k,l in z.tab:
            if not l.endswith('.Y'):continue
            key=l.split('.')[0];line(z,k,key,OUTCOMES[:4])
            if k==4:log('k=2-4',key,'Y',pretty(sum(z(h,l) for h in (2,3,4))/3))

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as receipt:main()
