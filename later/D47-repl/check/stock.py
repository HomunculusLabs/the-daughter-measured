"""Independent verification of archived samples and sign comparisons. Run in verifier dir via dpy."""
import sys
sys.dont_write_bytecode=True
import hashlib,os,copy,json,gzip,time,re
from pathlib import Path
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load,WDIR
R=Path('../20261225-burn-D47-repl')
O=Path('../20261224-wave6-D47')
T=Path('../20261224-wave5-D42')
weights=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='7515214e0bd818a8df6c8cc9a90192ebe1c4aa25e7bd36dbf9345f3ae165dbd3'
myreg='e6a4c08465ce2a32a09557c8a4564448e04289bf6011e60f1e8f4768e3ad204e'
IMG='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
PPL='我你妳君'
D=torch.float64
now=time.monotonic
start=now()

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gate():
    for path,want in [(weights,PIN),(R/'PREREG.md',reg),(Path('PREREG.md'),myreg)]:
        assert sha(path)==want,str(path)
        print(path.name,want)

def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as f: s=list(map(json.loads,f))
    assert all(x[0]=='~' and '＊' not in x and len(x)==81 for x in s)
    return s

def corpus(name,arm):
    if name=='NEW': return read(R/('fresh-'+arm+'.jsonl.gz'))
    if name=='D47': return read(O/('poems-fresh-'+arm+'.jsonl.gz'))
    return read(T/('poems-'+arm+'.jsonl.gz'))+read(T/('poems-fresh-'+arm+'.jsonl.gz'))

def boots(n,B,seed):
    # independent multinomial bootstrap via indexed addition
    g=torch.Generator().manual_seed(seed)
    mat=torch.zeros(B+1,n,dtype=D); mat[0]=1.
    for chunk in mat[1:].split(50):
        choice=torch.randint(n,chunk.shape,generator=g)
        chunk.scatter_add_(1,choice,torch.ones_like(chunk))
    return mat

def fmt(x,dec=4,mul=1.):
    x=x*mul
    q=torch.quantile(x[1:],torch.tensor([.025,.975],dtype=D))
    return f'{x[0]:.{dec}f} [{q[0]:.{dec}f}, {q[1]:.{dec}f}]'

def site_lists(pages,seed):
    # candidate after period belongs to the same stanza iff a nonempty clause precedes it there
    rng=torch.Generator().manual_seed(seed)
    stuff=[[],[]]
    for page in pages:
        xx=[]; yy=[]
        for s in re.finditer('~([^~]*)',page):
            tokens=list(re.finditer(r'[^。，？！\n ]+',s[1]))
            if not tokens: continue
            t0=s.start(1)+tokens[0].start()
            if page[max(t0-2,0):t0]=='。~': yy.append(t0)
            xx.extend(s.start(1)+t.start() for t in tokens[1:] if s[1][t.start()-1]=='。')
        stuff[0].append(xx);stuff[1].append(yy)
    result=[]
    for per in stuff:
        u=torch.rand(sum(map(len,per)),dtype=D,generator=rng).tolist(); cursor=0; rows=[]
        for i,ls in enumerate(per):
            if ls:
                p=min(zip(u[cursor:cursor+len(ls)],ls))[1]
                rows.append((i,p));cursor+=len(ls)
        assert cursor==len(u)
        result.append(rows)
    return result

def compare_signs(m,label):
    new=label=='NEW'; texts=corpus(label,'on'); n=len(texts)
    inside,boundary=site_lists(texts,374712551 if new else 20261274)
    print(label,'inside',len(inside),'between',len(boundary),flush=True)
    assert (len(inside),len(boundary))==((11533,10768) if new else (9592,8914))
    # Act directly on sign IDs for the global intervention. No word copy target changes.
    # Separately test equivalence against the learned-column intervention.
    d=m.W['descriptors']; assert d[:,m.id['~']].equal(d[:,m.id['。']])
    alt=copy.copy(m); e=m.W['input.word'].clone(); e[:,m.id['~']]=e[:,m.id['。']]
    alt.embed=(e+m.W['input.meaning']@d).T
    assert alt.embed[m.id['~']].equal(m.embed[m.id['。']])
    word=[i for i,c in enumerate(m.vocab) if c not in '＊~。，？！\n ']
    ids=[m.id[c] for c in IMG];assert set(ids)<=set(word)
    def mass(lp):
        # Calculate joint image and word mass before conditioning, not softmax on a narrowed vocabulary
        p=(lp/.85).softmax(-1)
        return p[...,ids].sum(-1)/p[...,word].sum(-1)
    for i,t in boundary[::max(1,len(boundary)//12)]:
        p=texts[i][:t]; f=lambda a,s: mass(a.forward(torch.tensor([a.encode(s)]))[0,-1])
        assert abs(f(alt,p)-f(m,p.replace('~','。')))<1e-12
        # Isolate the current sign using unused id 1 as a stand-in with period embedding.
        local=copy.copy(m);local.embed=m.embed.clone();local.embed[1]=m.embed[m.id['。']]
        assert abs(f(local,p[:-1]+'＊')-f(m,p[:-1]+'。'))<1e-12
    print('descriptor equality and current/global conditional copy-destination invariance spot checks PASS',flush=True)
    W=boots(n,2000 if new else 1000,374712501 if new else 20261224)
    def run(sites,styles):
        # Calculate effects on exact-length batches. Original bin assigned before intervention.
        out=torch.zeros(n,8,len(styles)+1,dtype=D)
        batches={}
        for i,t in sites:
            s=texts[i][:t]; b=(t-1)//10;out[i,b,0]=1
            for j,trans in enumerate(styles):
                z=trans(s);batches.setdefault(len(z),[]).append((i,b,j+1,z))
        for L in sorted(batches):
            entries=batches[L]
            for a in range(0,len(entries),40):
                sub=entries[a:a+40]; ii,bb,jj,ss=zip(*sub)
                X=torch.tensor([m.encode(s) for s in ss]);assert X.shape[1]==L
                out[list(ii),list(bb),list(jj)]=mass(m.forward(X)[:,-1])
        return (W@out.flatten(1)).reshape(-1,8,len(styles)+1)
    noop=lambda x:x
    b=run(boundary,[noop,lambda x:x.replace('~','。')]+([lambda x:x[:-1]+'。'] if new else []))
    print('boundary comparisons done',now()-start,flush=True)
    a=run(inside,[noop,lambda x:x+'~']+([lambda x:x+'。'] if new else []))
    mix=b[:,:,0]/b[:,:,0].sum(1,keepdim=True)
    def avg(t):
        assert (t[:,:,0]>0).all()
        return torch.einsum('bd,bdf->fb',mix/t[:,:,0],t[:,:,1:])
    B=avg(b);A=avg(a)
    names={'base_image':A[0],'insert_image':A[1],'intact_image':B[0],'global_image':B[1],'insert_gain':A[1]-A[0],'global_drop':B[0]-B[1]}
    if new:names.update(current_image=B[2],secondPeriod_image=A[2])
    txt=(R/'output.txt').read_text().split('site seed ')[2 if new else 1]
    for key,v in names.items():
        s=key+(' % ' if 'image' in key else ' pp ')+fmt(v,4,100)
        print(s,'|',fmt(v,2,100),flush=True);assert s in txt,s
        if 'image' not in key: assert torch.quantile(v[1:],.025)>.07
    print(label,'site comparisons + CIs PASS at',now()-start,flush=True)

def replay(m,label,arm,seed,full=True):
    pages=corpus(label,arm); n=len(pages)
    if label=='NEW':
        offsets=[0,477,3070,7124,11999,1251,5320,9499,99,100,5999,6000,10850]
    elif label=='D47':offsets=[0,2071,5574,8211,9999,5000]
    else:offsets=[i+j for i in (0,10000) for j in (0,2071,5574,8211,9999,5000)]
    for i in offsets:
        assert m.generate('~',80,.85,seed+i)==pages[i],(label,arm,i)
    print(label,arm,'stock generate spots',len(offsets),'of',n,'offsets',offsets,'all match',flush=True)
    if not full:return
    mismatches=0
    for first in range(0,n,48):
        x=torch.tensor([m.encode(s) for s in pages[first:first+48]])
        lp=m.forward(x[:,:80]);lp[:,:,1]=-torch.inf
        p=(lp/.85).softmax(2)
        draws=torch.stack([torch.multinomial(poem,1,generator=torch.Generator().manual_seed(seed+first+k)).squeeze(1) for k,poem in enumerate(p)])
        mismatches+=(draws!=x[:,1:]).sum().item()
        if first==0:assert not mismatches
    print(label,arm,'seed range',seed,seed+n-1,'multinomial causal draw mismatches',f'{mismatches}/{n*80}','elapsed',now()-start,flush=True)
    assert mismatches==0

@torch.inference_mode()
def main():
    gate(); m=load(threads=1)
    assert m.embed.dtype==D and torch.get_num_threads()==1 and os.nice(0)>=15
    print('stock',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'~ + 80 at 0.85 id 1 masked',flush=True)
    # equivalent copy cut by changing only the in-memory log prior of all pointer destinations
    off=copy.copy(m);off.W=dict(m.W);off.W['position.2']=torch.full_like(m.W['position.2'],-torch.inf)
    x=torch.tensor([m.encode('~我愛你。我愛你。~')]); c={};off.forward(x,c);assert not c['copy'].any()
    assert m.generate('~',80,.85,20261225)+'\n'==(R/'poem.txt').read_text()
    for a,model in [('on',m),('off',off)]:
        replay(model,'NEW',a,374700001,False);replay(model,'D42',a,4200001,False)
    compare_signs(m,'NEW')
    for label,base in [('D47',4700001),('NEW',374700001)]:
        for a,model in [('on',m),('off',off)]:replay(model,label,a,base)
    compare_signs(m,'D47')
    gate();print('Stock audit PASS',flush=True)

if __name__=='__main__':
    with Path('stock.log').open('w',buffering=1) as fh:
        sys.stdout=fh;main()
