"""D92. Run via the campaign dpy from this directory. No weight edits or writes.
First run: make sheet, corpora and measurement arrays. Then lock both masked
rating files, and run report.py using dpy for the unblinded output.txt.
"""
import sys, os, copy, hashlib, time, random, json, gzip, math, re
from pathlib import Path
sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
assert Path.cwd() == P
sys.path.insert(0, str(P.parent.parent))
from tools.common import WDIR, load
from daughter import rms_norm
import torch
torch.set_grad_enabled(False)
start = time.monotonic()
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHTS = Path(WDIR)/'model.safetensors'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*a): print(f'{time.monotonic()-start:.1f}s', *a, flush=True)
assert sha(WEIGHTS)==SHA
m = load(threads=1)
assert m.embed.device.type=='cpu' and torch.get_num_threads()==1
W, E, ID, V = m.W, m.embed, m.id, m.vocab
N, T, S0, TEMP = 1536, 64, 92000001, 0.85
BATCH = 192
D, L = E.shape[1], len(V)
FLOAT = torch.float64
assert (D,L,ID['~'],ID['＊'])==(128,384,0,1)
fit='妳你她我他汝吾們'
pro=fit+'君'
sep='~。，？！\n '
old='何亦未之與此若猶而兮於者'
new='那呢啊就沒吧個很啦哪怎嘛'
old40='何亦未之無猶兮侯昔'
new40='的了著嗎呢吧啊呀啦嘛麼這那裡裏在是'
pairs='你的名:字 我聽:見 我記:得 我喜:歡 花:兒 明:月 一:年 白:髮 甚:麼 眼:淚 春:風 今:夜 梨:花 冬:天 我想:你 你愛:我'.split()
def ids(s): return torch.tensor([ID[c] for c in s])
ids(old+new+sep+pro+old40+new40+''.join(pairs).replace(':',''))
row85=''.join(c for i,c in enumerate(V) if W['descriptors'][85,i]>.3)
assert set(row85)==set('侯之何無汝兮昔吾未亦君猶今誰也')
X=E[ids(fit)]; H=X-X.mean(0)
_,s,vt=torch.linalg.svd(H,full_matrices=False)
v=vt[0]*torch.sign(H[fit.index('我')]@vt[0])
coord=(E-X.mean(0))@v
var=100*(s[0]**2/s.square().sum()).item()
assert round(var,1)==28.9 and [round(float(coord[ID[c]]),2) for c in '吾我君']==[-.65,.26,-.51]
pron=torch.isin(torch.arange(L),ids(pro))
def directions():
    gen=torch.Generator().manual_seed(92031)
    rng=random.Random(92032)
    pool={c:[i for i,x in enumerate(V) if abs(i-ID[c])<=20 and x not in sep+pro+'＊'] for c in fit}
    for j in range(39):
        z=torch.randn(D,generator=gen,dtype=FLOAT)
        yield f'I{j:02}',z/z.norm(),''
        chosen=[]
        for c in fit: chosen.append(rng.choice([i for i in pool[c] if i not in chosen]))
        q=E[chosen]; u=torch.linalg.svd(q-q.mean(0),full_matrices=False)[2][0]
        yield f'G{j:02}',u,m.decode(chosen)
controls=list(directions())
assert all(abs(z.norm().item()-1)<1e-12 for _,z,_ in controls)
def move(u,a,where='all'):
    # A new activation lookup, no mutation of m or m.W. Same unembed on all arms.
    rows={'all':torch.ones(L,dtype=torch.bool),'pr':pron,'non':~pron}[where]
    n=copy.copy(m); n.embed=E+rows[:,None]*(a*u)
    return n

def pr(lp):
    lp=lp.clone(); lp[...,1]=-torch.inf
    return (lp/TEMP).softmax(-1)

heads=[f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]
def cached(n,seeds,check=False):
    # D08/D40-style exact batched sampler. Preserve the stock per-seed draw stream.
    b=len(seeds); khalf=D//2
    g=[torch.Generator().manual_seed(seed) for seed in seeds]
    out=torch.zeros((b,T+1),dtype=torch.long)
    store=lambda:torch.empty(b,T,D,dtype=FLOAT)
    K={k:store() for k in heads+['pointer']}; U={k:store() for k in heads}
    prev={k:torch.zeros(b,khalf,dtype=FLOAT) for k in K}
    def score(h,k,i,t):
        key=h@W[k+'.k'].T
        K[k][:,t,:khalf]=prev[k]; K[k][:,t,khalf:]=key[:,khalf:]
        prev[k]=key[:,:khalf]
        return ((K[k][:,:t+1]@(h@W[k+'.q'].T)[:,:,None]).squeeze(-1)/math.sqrt(D)
                +W[f'position.{i}'][t,:t+1])
    checkp=[]
    for t in range(T):
        x=n.embed[out[:,t]]
        for l in range(2):
            h=rms_norm(x); add=0
            for i in range(2):
                k=f'layers.{l}.heads.{i}'
                a=score(h,k,i,t).softmax(-1)
                U[k][:,t]=h@W[k+'.v'].T
                add=add+(a[:,None]@U[k][:,:t+1])[:,0]@W[k+'.o'].T
            x=x+add
            x=x+(rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
        x=rms_norm(x)
        both=torch.cat([x@n.unembed.T+W['bias'][t],score(x,'pointer',2,t)],-1).softmax(-1)
        p=pr(both[:,:L].scatter_add(1,out[:,:t+1],both[:,L:]).log())
        if check: checkp.append(p)
        for j in range(b): out[j,t+1]=torch.multinomial(p[j],1,generator=g[j])
    assert not (out==1).any()
    if check:
        err=(pr(n.forward(out[:,:T]))-torch.stack(checkp,1)).abs().max().item()
        assert err<1e-9,err
        for j,seed in enumerate(seeds): assert n.generate('~',T,TEMP,seed)==n.decode(out[j].tolist())
        return err
    return out

meta=dict(sha_start=sha(WEIGHTS),prereg=sha('PREREG.md'),script=sha('analyze.py'),torch_version=str(torch.__version__),
          V=V,S0=S0,T=T,N=N,temperature=TEMP,fit=fit,pro=pro,sep=sep,old=old,new=new,old40=old40,new40=new40,row85=row85,
          pairs=pairs,coord={c:float(coord[ID[c]]) for c in pro},var=var,norm=E.norm(dim=-1).median().item(),
          gap=float(coord[ids('我你妳')].mean()-coord[ids('吾汝')].mean()),
          control_fit={k:x for k,_,x in controls},threads=torch.get_num_threads(),nice=os.nice(0))
checks={}
for arm,n,k in [('B',m,6),('O',move(v,-.2),2),('M',move(v,.2),2),('I00-',move(controls[0][1],-.2),1)]:
    checks[arm]=(k,cached(n,range(S0,S0+k),True))
meta['checks']=checks
log('SHA / D03 / vocab / stock+steered cached-vs-ordinary generation and probability checks PASS')

def generate(n,count):
    return torch.cat([cached(n,range(S0+i,S0+min(i+BATCH,count))) for i in range(0,count,BATCH)])

def sheet(corpus):
    # Uniform group assignment without showing the same seed twice. Randomized blocks against drift.
    r=random.Random(92052); idx=list(range(N)); r.shuffle(idx)
    def excerpt(seq):
        text=m.decode(seq.tolist()); loc=[p.end() for p in re.finditer('[^'+re.escape(sep)+']+['+re.escape(sep)+']',text)]
        return text[:loc[min(2,len(loc)-1)]] if loc else text
    pages=[]; answer=[]
    for b in range(12):
        arms=list('BOM'*10+'XXX'); r.shuffle(arms)
        for arm in arms:
            i=idx.pop(); txt=excerpt(corpus['B' if arm=='X' else arm][i])
            if arm=='X':
                ch=[c for c in txt if c not in sep]; r.shuffle(ch)
                txt=''.join(ch.pop() if c not in sep else c for c in txt)
            pages.append(txt.replace('\n','⏎')); answer.append((b,arm,S0+i))
    body='\n'.join(pages)+'\n'
    if Path('sheet.txt').exists(): assert Path('sheet.txt').read_text()==body
    else: Path('sheet.txt').write_text(body)
    return answer

BOM={'B':m,'O':move(v,-.20),'M':move(v,.20)}
main={}
for a,n in BOM.items():
    main[a]=generate(n,N); log('main batch ready',len(main))
answer=sheet(main); meta['sheet']=sha('sheet.txt'); log('MASKED SHEET READY')
Path('poem.txt').write_text(m.generate('~',80,.85,20261225)+'\n')
meta['poem']=sha('poem.txt')
page=main['B'][:128,:T].contiguous()
no_pron=(pron[page].long().cumsum(1)==0)
meta['no_pron']=int(no_pron.sum()); meta['past_pron']=int((~no_pron).sum())
meta['coord_sd']=coord[page].std().item()
stock=pr(m.forward(page))

def fixed(n,extra=False):
    # Sums per page, before aggregation over pages; identical indices at every offset.
    cache={} if extra else None
    raw=n.forward(page,cache)
    p=pr(raw)
    data=dict(tot=p.sum(1),tv=(stock-p).abs().sum(-1).mean(1)/2,
              no=(p*no_pron[:,:,None]).sum(1))
    if extra:
        cp=cache['copy']
        copied=torch.zeros_like(p).scatter_add_(2,page[:,None,:].expand(-1,T,-1),cp)
        pure=raw.exp()-copied
        assert pure.min()>=-1e-13 and (pure.sum(-1)+cp.sum(-1)-1).abs().max()<1e-11
        data['vocab']=pr(pure.clamp_min(0).log()).sum(1)
        data['copy']=cp.sum(-1).mean(1)
    return data

def cues(n):
    targets=ids(''.join(x[-1] for x in pairs))
    prompts=[ids('~'+x.split(':')[0]) for x in pairs]
    inp=torch.nn.utils.rnn.pad_sequence(prompts,batch_first=True)
    return pr(n.forward(inp)[torch.arange(len(pairs)),[len(x)-1 for x in prompts]])[:,targets].log().clone()

allfixed={}; allcues={}
with gzip.open('corpus.jsonl.gz','wt',encoding='utf8') as f:
    def submit(label,n,seq,extra=False):
        for j,arr in enumerate(seq.tolist()):
            f.write(json.dumps([label,S0+j,m.decode(arr)],ensure_ascii=False,separators=(',',':'))+'\n')
        allfixed[label]=fixed(n,extra); allcues[label]=cues(n)
    for label,n in BOM.items(): submit(label,n,main[label],True)
    for d in [.1,.4]:
        for a,sgn in [('O',-1),('M',1)]:
            n=move(v,d*sgn); submit(a+str(round(10*d)),n,generate(n,384),True)
    for where in ['pr','non']:
        for a,sgn in [('O',-1),('M',1)]: allfixed[a+where]=fixed(move(v,.2*sgn,where),True)
    log('Doses and fixed diagnostic arms ready')
    for j,(label,u,_) in enumerate(controls):
        for a,sgn in [('O',-1),('M',1)]:
            n=move(u,.2*sgn); submit(label+a,n,generate(n,192))
        if (j+1)%6==0: log('control pairs',j+1,'/',len(controls))
assert sha(WEIGHTS)==SHA
meta.update(sha_end=sha(WEIGHTS),elapsed=time.monotonic()-start)
# Data, not model tensors. Keep the arm key out of stdout and the reader sheet.
torch.save(dict(meta=meta,answer=answer,fixed=allfixed,cues=allcues),'measurements.pt')
log('analysis arrays and corpus saved; SHA unchanged. Report only AFTER ratings locked.')
