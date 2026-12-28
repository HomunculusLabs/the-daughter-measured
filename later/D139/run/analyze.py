"""D139: same-page counterfactuals, no training. Run from this directory with
dispatcher/dpy analyze.py
Only output.txt, the TSVs and poem.txt are created here.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, json, math, random, re, time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR, torch
from daughter import rms_norm
T0 = time.monotonic()
WPATH = Path(WDIR) / 'model.safetensors'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PREREG = '00503b4fb89108e640e2b90885f85b7058aff002539c5a63a5847ca6d05e09d2'
N = '聲音 夢想 回憶 眼淚 白髮 身影 歌曲 心意 月光 春風 雨水 星星 花朵 信紙 衣袖 家門'.split()
K = len(N)
X = N + '年年 日日 夜夜 天天 時時 小貓'.split()
Y = N + ['名字', '小貓']
A = '你的 我的 她的 你有 我有 你愛 我愛'.split()
MODES = ['sampler-ON', 'sampler-OFF', 'raw-ON', 'raw-OFF']
TARGET = '。你的年年。我的名字'
OD = ~torch.eye(K, dtype=torch.bool)
# from D89's frozen inputs, not derived by looking for repetitions here
BANKS = [
 ('D53','20261225-wave7-D53/poems.jsonl.gz',53000001,290000,'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'),
 ('D08','20261224-wave2-D08/corpus-fresh.jsonl.gz',1001,19000,'208e70df1de5a9433b626cb072766acda2e9422e0149a96bd6c7e4e1c69c596c'),
 ('D26','20261224-wave4-D26/corpus.jsonl.gz',26000001,20000,'4bf375461793ae262a0c22bc71847e7ecb7c20eeaf3157ac65d8ede03961702f'),
 ('D40','20261224-wave5-D40/corpus.jsonl.gz',40000001,20000,'9cc0fd14fde235053b33e1d8bab2df22476b3da58a155b0b13f57acca9245bd7'),
 ('D41','20261224-wave5-D41/corpus.jsonl.gz',41000001,20000,'e817edfa7885103e066cf8aa6c0b23a5ab2f2dd055f469bfe32a08e399dda193'),
 ('D47','20261224-wave6-D47/poems-fresh-on.jsonl.gz',4700001,10000,'f2a98b47a67e70d4d0c144b542129c03ebcf1a2219a93033d587642eab060295'),
 ('D68','20261225-xmas-D68/stock-poems.jsonl.gz',68000001,40000,'d59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4')]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def say(*args):
    print(*args, file=LOG, flush=True)


def progress(s):
    print(f'{time.monotonic()-T0:.2f}s {s}', flush=True)


def gate(s, ok):
    say('GATE', s, 'PASS' if ok else 'FAIL')
    if not ok:
        raise ValueError(s)


def tsv(name, rows):
    with open(name, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerows(rows)
    say('file', name, 'rows_ex_header', len(rows)-1, 'sha256', sha(name))


def archives(m):
    # Exact lookahead detects overlapping windows. A is the first two characters.
    patt = re.compile(r'(?=([你我]的)(..)。(我的)(..))', re.DOTALL)
    found = Counter()
    gen = random.Random(139261)
    elig, nat, opp = [], [], []
    total = replay = 0
    seen_ranges = []
    for bank, rel, first, size, pin in BANKS:
        path = HERE.parent / rel
        h = sha(path)
        assert h == pin and all(first+size<=i or first>=j for i,j in seen_ranges)
        seen_ranges.append((first,first+size))
        vocab = set(m.vocab) - {'＊'}
        n = hit = 0
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for k,line in enumerate(f):
                seed = first+k
                p = json.loads(line)
                if bank == 'D68':
                    assert p['label']=='stock (original weights)' and p['seed']==seed
                    p = p['text']
                assert len(p)==81 and p[0]=='~' and set(p)<=vocab
                if k in (0,size-1):
                    assert p == m.generate('~',80,temperature=0.85,seed=seed)
                    replay += 1
                for match in patt.finditer(p):
                    a,x,_,y = match.groups()
                    if x in X and y in Y:
                        found[a,x,y] += 1
                if bank == 'D26':
                    stops = [j for j in range(8,65) if p[j]=='。' and not any(ch in p[:j+1] for ch in '年名字')]
                    if stops:
                        j = gen.choice(stops)
                        elig.append((seed,p[:j+1]))
                if bank != 'D53':
                    j = p.find(TARGET[:4])
                    if 0 <= j <= len(p)-len(TARGET):
                        nat.append((seed,p[:j+1]))
                        while 0 <= j <= len(p)-len(TARGET):
                            opp.append(p[:j]+TARGET)
                            j = p.find(TARGET[:4],j+1)
                hit += TARGET in p
                n += 1
        assert n == size
        say(bank, rel, h, 'n', n, 'seeds', first, first+n-1, 'exact D89 poems', hit)
        total += n
    gate(f'archived stock {total} recheck {total-BANKS[0][3]} first+last replay {replay}/{2*len(BANKS)}', total==419000 and replay==14)
    prim = gen.sample(elig,128)
    aux = random.Random(139892).sample(nat,64)
    overlap = len({k for k,p in prim} & {k for k,p in aux})
    say('eligible primary',len(elig),'first trigger poems',len(nat),'overlap drawn seeds',overlap)
    pages = [('primary',prim),('transport',aux)]
    tab = [['panel','seed','emitted_stop_index','history_json']]
    for panel,rows in pages:
        assert len(set(k for k,p in rows))==len(rows) and all(p.endswith('。') for k,p in rows)
        if panel=='primary': assert all(not set(p)&set('年名字') for k,p in rows)
        tab += [[panel,k,len(p)-1,json.dumps(p, ensure_ascii=False)] for k,p in rows]
        say(panel,'pages',len(rows),'unique strings',len(set(p for k,p in rows)), 'prior 名字',sum('名字' in p for k,p in rows),'prior 年年',sum('年年' in p for k,p in rows),'stop min/max',min(len(p)-1 for k,p in rows),max(len(p)-1 for k,p in rows))
    tsv('pages.tsv',tab)
    unseen = OD & torch.tensor([[not (found[A[0],x,y] or found[A[1],x,y]) for y in N] for x in N])
    say('Archive exact windows without initial 。: ordinary U/M',*[sum(found[a,x,y] for x in N for y in N if x!=y) for a in A[:2]], 'pairs unseen',f'{int(unseen.sum())}/{int(OD.sum())}', 'held-out U/M',*[found[a,'年年','名字'] for a in A[:2]], '小貓 either slot both arms ordinary partner',sum(found[a,'小貓',x]+found[a,x,'小貓'] for x in N for a in A[:2]))
    return pages,opp,found,unseen


@contextmanager
def scores(m, off=False):
    """Capture normalized inputs for extension, or independently mask pointer logits."""
    memo = {}
    stock = m._scores
    assert '_scores' not in vars(m)
    def wrapped(h,name,idx):
        z = stock(h,name,idx)
        if off:
            return torch.full_like(z,-torch.inf) if name=='pointer' else z
        if idx==0 or name=='pointer': memo[name]=h
        if name=='pointer': memo['ptrscores']=z
        return z
    m._scores = wrapped
    try:
        yield memo
    finally:
        del m._scores


def law(lp):
    z = lp / 0.85
    z[...,1] = -torch.inf
    return z.log_softmax(-1)


def anchor(m,opp):
    assert len(opp)==693
    opp = sorted(opp,key=len)
    acc=[]
    for start in range(0,len(opp),24):
        batch = opp[start:start+24]
        ids = torch.tensor([m.encode(s.ljust(len(batch[-1]),'~')) for s in batch])
        pos = torch.tensor([len(s)-1 for s in batch])[:,None]+torch.arange(-6,0)
        rows = torch.arange(len(batch))[:,None]
        yy = ids[rows,pos+1]
        assert (yy == torch.tensor(m.encode(TARGET[4:]))).all()
        def last6():
            lp = m.forward(ids[:,:-1])[rows,pos]
            return law(lp).gather(-1,yy[...,None]).squeeze(-1).sum(-1).exp()
        on = last6()
        with scores(m,True): off = last6()
        acc.append(torch.stack([on,off],-1))
    res = torch.cat(acc).sum(0)
    say('D89 exact sum from 。你的年 across', len(opp),'stock opportunities:', 'ON %.6f OFF %.6f ratio %.6f' % (res[0],res[1],res[0]/res[1]))
    gate('D89 recheck matched before new measurements', (res-torch.tensor([6.534480,3.069844], dtype=torch.double)).abs().max()<2e-6)


def laws(on, off):
    # input [batch, queries, V], output batch x mode x queries x V
    return torch.stack([law(on),law(off),on,off],dim=1)


def read_base(m,ids,memo,stock_lp):
    # ...。 a1 a2 X1 X2 。 我 的 ; last 3 queries ask for 我, 的/也, Y1.
    T=ids.shape[1]
    logits = memo['pointer'][:,-3:] @ m.unembed.T + m.W['bias'][T-3:T]
    off = logits.log_softmax(-1)
    lp = laws(stock_lp[:,-3:],off)
    def parts(z):
        return torch.stack([z[:,:,0,m.id['我']],z[:,:,1,m.id['的']],z[:,:,1,m.id['也']]],-1)
    # Score-preserving counterfactual: relocate just the planted pronoun's copy mass.
    labels=ids.clone()
    assert all(m.vocab[v] in '你我她' for v in labels[:,-7].tolist())
    labels[:,-7]=m.id['她']
    mix=torch.cat([logits,memo['ptrscores'][:,-3:]],-1).softmax(-1)
    V=len(m.vocab)
    relab=mix[...,:V].scatter_add(-1,labels[:,None,:].expand(-1,3,-1),mix[...,V:]).log()
    swapped=parts(laws(relab,off))[...,:2].sum(-1)
    y1 = lp[:,:,2,[m.id[y[0]] for y in Y]]
    return parts(lp),swapped,y1


def branches(m,ids,memo):
    """Each possible Y1 is an alternative next character, not a sibling's history.
    Use cached prefix keys/values plus the one new self slot for each alternative.
    The first half of each new key is the previous (prefix-final) projection.
    """
    W=m.W
    B,T=ids.shape
    first=torch.tensor([m.id[y[0]] for y in Y])
    second=torch.tensor([m.id[y[1]] for y in Y])
    x=m.embed[first].expand(B,-1,-1)
    def attend(p,h,name,head):
        q=h @ W[name+'.q'].T
        past=p @ W[name+'.k'].T
        cur=h @ W[name+'.k'].T
        history_key=torch.cat([torch.nn.functional.pad(past[:,:-1,:64],(0,0,1,0)),past[:,:,64:]],-1)
        prev=q @ history_key.transpose(1,2)
        last=(q[:,:,:64]*past[:,-1:,:64]).sum(-1)+(q[:,:,64:]*cur[:,:,64:]).sum(-1)
        return torch.cat([prev,last.unsqueeze(-1)],-1)/math.sqrt(128)+W[f'position.{head}'][T,:T+1]
    for layer in range(2):
        h=rms_norm(x)
        p=memo[f'layers.{layer}.heads.0']
        add=0
        for head in range(2):
            name=f'layers.{layer}.heads.{head}'
            a=attend(p,h,name,head).softmax(-1)
            v=W[name+'.v'].T
            val=a[:,:,:T] @ (p @ v) + a[:,:,T:]*(h @ v)
            add=add+val @ W[name+'.o'].T
        x=x+add
        x=x+(rms_norm(x) @ W[f'layers.{layer}.first'].T).relu() @ W[f'layers.{layer}.second'].T
    h=rms_norm(x)
    logits=h @ m.unembed.T + W['bias'][T]
    ptr=attend(memo['pointer'],h,'pointer',2)
    mix=torch.cat([logits,ptr],-1).softmax(-1)
    V=len(m.vocab)
    labels=torch.cat([ids[:,None,:].expand(-1,len(Y),-1),first[None,:,None].expand(B,-1,1)],-1)
    on=mix[:,:,:V].scatter_add(-1,labels,mix[:,:,V:]).log()
    lp=laws(on,logits.log_softmax(-1))
    return lp[:,:,torch.arange(len(Y)),second]


def predict(m,texts,extend):
    ids=torch.tensor([m.encode(t) for t in texts])
    assert (ids!=1).all()
    with scores(m) as memo:
        lp=m.forward(ids)
    parts, relabel, begin=read_base(m,ids,memo,lp)
    return parts,relabel,(begin+branches(m,ids,memo) if extend else None)


def checks(m,pages):
    errs=torch.zeros(4,dtype=torch.double)
    count=0
    # Independent full forward on explicitly extended sequences in both arms.
    for _,pool in pages:
        for _,p in [min(pool,key=lambda r:len(r[1])),max(pool,key=lambda r:len(r[1]))]:
            stems=[p+a+x+'。我的' for x in (X[0],X[11],'年年','小貓') for a in A[:2]]
            parts,r,y=predict(m,stems,True)
            for i,s in enumerate(stems):
                ids=torch.tensor([m.encode(s+w[0]) for w in Y])
                c={}
                on=m.forward(ids,cache=c)[:,-4:]
                with scores(m,True): off=m.forward(ids)[:,-4:]
                assert (on.exp().sum(-1)-1).abs().max()<1e-12 and (off.exp().sum(-1)-1).abs().max()<1e-12
                all_lp=laws(on,off)
                direct=torch.stack([all_lp[:,:,0,m.id['我']],all_lp[:,:,1,m.id['的']],all_lp[:,:,1,m.id['也']]],-1)
                errs[0]=max(errs[0],(direct-parts[i]).abs().max())
                tokens=ids[:,-1]
                j=torch.arange(len(Y))
                first=all_lp[j,:,2,tokens]
                second=all_lp[j,:,3,torch.tensor([m.id[w[1]] for w in Y])]
                errs[1]=max(errs[1],(first+second-y[i].T).abs().max())
                # Independent relocation using the composition from stock cache.
                rr=on.exp()
                mass=c['copy'][:,-4:,-8]
                rr[:,:,m.id[s[-7]]]-=mass
                rr[:,:,m.id['她']]+=mass
                reloc=laws(rr.log(),off)
                rr_lp=reloc[:,:,0,m.id['我']]+reloc[:,:,1,m.id['的']]
                errs[2]=max(errs[2],(rr_lp-r[i]).abs().max())
                count+=len(Y)
    for i,x in enumerate(N):
        urls=[a+x+'。' for a in A[:2]]
        for ch in '我的'+N[(i+1)%K]:
            ids=torch.tensor([m.encode(s[-3:]) for s in urls])
            z=m.forward(ids)[:,-1,m.id[ch]]
            errs[3]=max(errs[3],(z[0]-z[1]).abs())
            urls=[s+ch for s in urls]
    say('explicit extensions',count,'max errors parts/full-Y/relabel/last-three blind',*[f'{e:.3g}' for e in errs.tolist()])
    gate('reader incl branch vs bare forward and independent pointer mute; suffix-only ratio 1',errs.max()<1e-8)
    # Validate balanced subtraction and its sensitivity on synthetic log scores.
    g=torch.Generator().manual_seed(139)
    test=torch.randn((3,len(X),1),generator=g,dtype=torch.double)+torch.randn((3,1,len(Y)),generator=g,dtype=torch.double)
    null_i=decomp(test)[3]
    test[:,K,K]+=math.log(2)
    boosted=decomp(test)[3]
    gate('synthetic additive grid 1.000000 planted 2.000000',null_i.abs().max()<1e-12 and (boosted-math.log(2)).abs().max()<1e-12)


def panel(m,label,rows):
    # complete U,M crossed grid; for other controls only the transition into 我的.
    n=len(rows)
    def buf(*dims): return torch.full((n,*dims),torch.nan,dtype=torch.double)
    part=buf(len(X),len(A),4,3)
    y=buf(len(X),2,4,len(Y))
    relab=buf(len(X),2,4)
    tilde=buf(len(X),2,4)
    for i,(_,p) in enumerate(rows):
        for start in range(0,len(X),11):
            xx=X[start:start+11]
            sl=slice(start,start+len(xx))
            s=[p+a+x+'。我的' for x in xx for a in A[:2]]
            q,r,z=predict(m,s,True)
            part[i,sl,:2]=q.view(len(xx),2,4,3)
            relab[i,sl]=r.view(len(xx),2,4)
            y[i,sl]=z.view(len(xx),2,4,len(Y))
            t=[p[:-1]+'~'+a+x+'。我的' for x in xx for a in A[:2]]
            u=[p+a+x+'。我的' for x in xx for a in A[2:]]
            base,_,_=predict(m,t+u,False)
            tilde[i,sl]=base[:len(t),:,:2].sum(-1).view(len(xx),2,4)
            part[i,sl,2:]=base[len(t):].view(len(xx),5,4,3)
        if (i+1)%32==0: progress(f'{label} {i+1}/{n} pages scored')
    gate(label+' all scores finite and legal',all(torch.isfinite(t).all() and t.max()<=0 for t in (part,y,relab,tilde)))
    gate(label+' relabel inert when pointer off',(relab[...,1::2]-part[:,:,:2,1::2,:2].sum(-1)).abs().max()<1e-12)
    return part,y,relab,tilde


def decomp(grid):
    # [page, X, Y] arbitrary log scores; temporal controls have no overlapping partners.
    b=grid[:,:K,:K][:,OD].mean(-1)
    ex=grid[:,K,:K].mean(-1)-b
    ey=grid[:,:K,K].mean(-1)-b
    special=grid[:,K,K]-b-ex-ey
    rep=grid[:,K+1:K+5,K]-grid[:,K+1:K+5,:K].mean(-1)-ey[:,None]
    return b,ex,ey,special,special-rep.mean(-1)


class Intervals:
    def __init__(self,n):
        g=torch.Generator().manual_seed(13927)
        ids=torch.randint(n,(4096,n),generator=g)
        self.w=torch.zeros((4096,n),dtype=torch.double).scatter_add_(1,ids,torch.ones_like(ids,dtype=torch.double))/n
    def __call__(self,name,d):
        assert d.ndim==1 and torch.isfinite(d).all()
        n=len(d)
        se=float(d.std())/math.sqrt(n)
        lo,hi=(self.w @ d).quantile(torch.tensor([0.025,0.975],dtype=torch.double)).exp().tolist()
        point=float(d.mean().exp())
        say(f'  {name}: {point:.5f}× [{lo:.5f}, {hi:.5f}]  log={float(d.mean()):+.6f} SE={se:.6f} detectable={math.exp(2.8*se):.5f}× positive_pages={int((d>0).sum())}/{n}')
        return point,lo,hi


def means(z):
    return [float(t.exp().mean()) for t in z]


def describe(label,rows,arrays,found,unseen,ledger):
    part,y,relab,tilde=arrays
    ci=Intervals(len(rows))
    results=[]
    for j,mode in enumerate(MODES):
        say('\n====',label,mode,'====')
        q=part[:,:,:,j]
        joint=q[...,:2].sum(-1)  # [page,X,arm]
        wo, de, ye=q[:,:K].unbind(-1)
        l=joint[:,:K]
        s=l[:,:,0]-l[:,:,1]
        v1=l[:,:,3]-l[:,:,4]
        v2=l[:,:,5]-l[:,:,6]
        say('Arithmetic over pages and ordinary X: P(我), P(的|我), P(我的), P(我也); latter two joint')
        for ai,a in enumerate(A):
            z=means([wo[:,:,ai],de[:,:,ai],l[:,:,ai],wo[:,:,ai]+ye[:,:,ai]])
            say(' ',a,*[f'{w:.8f}' for w in z], f'P(我的)={z[2]*100:.5f}%')
        say('Geometric ratios within paired pages: [95% page bootstrap]; detectable=exp(2.8 log-SE)')
        def contrast(name,d): return ci(name,d.mean(1))
        S=contrast('S 我的 U/M',s)
        pos=int((s.mean(0)>0).sum())
        say('  switch positive X',f'{pos}/{K}', 'min/max',*[f'{float(w.exp()):.5f}×' for w in (s.mean(0).min(),s.mean(0).max())])
        contrast('我 U/M',wo[:,:,0]-wo[:,:,1])
        contrast('的 given 我 U/M',de[:,:,0]-de[:,:,1])
        contrast('我也 U/M',wo[:,:,0]+ye[:,:,0]-wo[:,:,1]-ye[:,:,1])
        contrast('switch 我的 vs 我也',de[:,:,0]-de[:,:,1]-ye[:,:,0]+ye[:,:,1])
        contrast('我的 U/她的',l[:,:,0]-l[:,:,2])
        contrast('我的 M/她的',l[:,:,1]-l[:,:,2])
        contrast('我的 你有/我有',v1)
        contrast('我的 你愛/我愛',v2)
        contrast('我的 average verb switch',.5*(v1+v2))
        spec=contrast('S / verb switch',s-.5*(v1+v2))
        absolute=contrast('我的 U / average 你-verb',l[:,:,0]-.5*(l[:,:,3]+l[:,:,5]))
        contrast('的 given 我 U / average 你-verb',de[:,:,0]-.5*(de[:,:,3]+de[:,:,5]))
        contrast('的 given 我 switch / verb switch',de[:,:,0]-de[:,:,1]-.5*(de[:,:,3]-de[:,:,4]+de[:,:,5]-de[:,:,6]))
        contrast('S first sign ~',tilde[:,:K,0,j]-tilde[:,:K,1,j])
        r=relab[:,:K,0,j]-relab[:,:K,1,j]
        contrast('S with only local pronoun copy relabeled',r)
        contrast('S / relabeled S',s-r)
        if j%2==0:
            off=part[:,:K,:2,j+1,:2].sum(-1)
            contrast('S pointer ON/OFF',s-off[:,:,0]+off[:,:,1])
        cond=y[:,:,:,j,:]
        f=joint[:,:,:2,None]+cond
        gap=f[:,:,0]-f[:,:,1]
        pairs=gap[:,:K,:K][:,OD]
        stay=cond[:,:K,0,:K]-cond[:,:K,1,:K]
        say('  arithmetic P(我的Y) ordinary U,M',*[f'{a:.10g}' for a in means([f[:,:K,arm,:K][:,OD] for arm in (0,1)])])
        full=contrast('我的Y U/M',pairs)
        contrast('Y given 我的 U/M',stay[:,OD])
        passed=int((pairs.mean(0)>0).sum())
        say('  positive pair means',f'{passed}/{pairs.shape[1]}','Y-only positive',f'{int((stay[:,OD].mean(0)>0).sum())}/{pairs.shape[1]}')
        nnov=int(unseen.sum())
        if nnov:
            nov=gap[:,:K,:K][:,unseen]
            posnov=int((nov.mean(0)>0).sum())
            novel=contrast('我的Y archive-unseen U/M',nov)
            say('  unseen positive pair means',f'{posnov}/{nnov}')
        else:
            novel=(0,0,0);posnov=0
        ci('小貓 as X, 我的 U/M',joint[:,-1,0]-joint[:,-1,1])
        for text,d in [('小貓 as X, 我的Y U/M',gap[:,-1,:K]),('小貓 as Y, 我的Y U/M',gap[:,:K,-1])]:
            contrast(text,d)
            say('  positive partners',f'{int((d.mean(0)>0).sum())}/{K}')
        b1=bool(S[0]>=1.25 and S[1]>1 and pos>=12)
        b2=bool(spec[0]>=1.10 and spec[1]>1 and absolute[1]>1)
        b3=bool(full[0]>=1.25 and full[1]>1 and passed>=.75*pairs.shape[1] and nnov>=pairs.shape[1]/2 and novel[0]>=1.25 and novel[1]>1 and posnov>=.75*nnov)
        say('  bars switch/specificity/completed',b1,b2,b3,'switch direction', 'REFUTED' if S[2]<1 else ('positive' if S[1]>1 else 'unclear'))
        say('Held out. Arithmetic probabilities q(我的), q(名字|我的), q(我的名字) by arm at 年年:')
        for arm in range(2):
            z=means([joint[:,K,arm],cond[:,K,arm,K],f[:,K,arm,K]])
            say(' ',A[arm],*[f'{w:.8f}' for w in z],*[f'{w*100:.5f}%' for w in z])
        sx=joint[:,K,0]-joint[:,K,1]
        ci('年年: 我的 U/M',sx)
        ci('年年: 我的 U/M vs ordinary S',sx-s.mean(1))
        ci('年年: 名字 given 我的 U/M',cond[:,K,0,K]-cond[:,K,1,K])
        ci('年年: 我的名字 U/M',gap[:,K,K])
        for tag,grid,cg in [('U',f[:,:,0],cond[:,:,0]), ('M',f[:,:,1],cond[:,:,1]), ('U/M',gap,cond[:,:,0]-cond[:,:,1])]:
            b,ex,ey,I,dtime=decomp(grid)
            assert (I-decomp(cg)[3]).abs().max()<1e-10
            assert (grid[:,K,K]-(b+ex+ey+I)).abs().max()<1e-10
            say(f'  {tag} geometric ordinary {float(b.mean().exp()):.9g} exact {float(grid[:,K,K].mean().exp()):.9g}')
            ci(tag+' exact / ordinary',grid[:,K,K]-b)
            ci(tag+' 年年 row excess',ex)
            ci(tag+' 名字 column excess',ey)
            ir=ci(tag+' interaction I',I)
            rt=ci(tag+' I vs doubled times',dtime)
            if tag=='U': iu,tu=ir,rt
            if tag=='U/M': di=ir
        binding=bool(iu[0]>=1.25 and iu[1]>1 and di[0]>=1.25 and di[1]>1 and tu[1]>1)
        say('  positive special binding',binding,'residual check by conditional Y PASS')
        results.append(((b1,b2,b3),S,binding))
        if j<2:
            for ix,x in enumerate(X):
                for iy,w in enumerate(Y):
                    if ix<K and iy<K and ix==iy: continue
                    ledger.append([label,mode,x,w,found[A[0],x,w],found[A[1],x,w],
                        *[f'{float(v.exp().mean()):.12g}' for v in (joint[:,ix,0],joint[:,ix,1],f[:,ix,0,iy],f[:,ix,1,iy])],
                        *[f'{float(v.mean().exp()):.12g}' for v in (joint[:,ix,0]-joint[:,ix,1],cond[:,ix,0,iy]-cond[:,ix,1,iy],gap[:,ix,iy])]])
    return results


@torch.inference_mode()
def main():
    say('D139 | 20261227-burn-D139 | Daughter EIM-1 | PREREG.md',sha('PREREG.md'),'analyze.py',sha('analyze.py'))
    say('weights start sha256',sha(WPATH))
    gate('locked protocol & read-only source',sha('PREREG.md')==PREREG and sha(WPATH)==PIN)
    m=load(threads=1)
    say('torch',torch.__version__,'python',sys.version.split()[0], 'dtype',m.embed.dtype,'device',m.embed.device,'threads',torch.get_num_threads())
    gate('CPU float64 threads=1',torch.get_num_threads()==1 and m.embed.dtype==torch.double and m.embed.device.type=='cpu')
    assert K==16 and len(set(N))==K and all(not (set(x)&set(y)) for x in N for y in N if x!=y)
    chars=set(''.join(X+Y+A)+'我也。~')
    gate('panel in vocabulary including all controls',chars<=set(m.vocab)-{'＊'} and all(len(w)==2 for w in X+Y+A) and not set(''.join(N))&set('年名字'))
    say('ordinary',len(N),*N,'ordered unequal pairs',int(OD.sum()),'held out / temporal / novelty',*X[K:],*Y[K:])
    say('arms',*A,'sampler 0.85 masked id 1; raw T=1 unmasked. 4096 paired resamples; bars 1.25×, 1.10×, 12/16, 75%.')
    census=(m.W['bias'][0].exp()*57714/384).round().long()-1
    say('D17 implied count 貓',int(census[m.id['貓']]),'sum',int(census.sum()))
    gate('D17 count check',census[m.id['貓']]==0 and census.sum()==57330)
    progress('reading frozen archives')
    pages,opp,found,unseen=archives(m)
    progress('D89 anchor')
    anchor(m,opp)
    checks(m,pages)
    progress('all scorer checks passed')
    ledger=[['panel','mode','X','Y','archive_U','archive_M','mean_q我的_U','mean_q我的_M','mean_q我的Y_U','mean_q我的Y_M','geo_我的_U/M','geo_Ygiven我的_U/M','geo_我的Y_U/M']]
    for label,rows in pages:
        data=panel(m,label,rows)
        out=describe(label,rows,data,found,unseen,ledger)
        if label=='primary': primary=out
    tsv('pairs.tsv',ledger)
    (on,s,b),(off,_,bo)=primary[:2]
    verdict='SUPPORTED' if all(on) else ('PARTIAL' if any(on) or all(off) else 'NOT SUPPORTED')
    say('PRIMARY registered stock productive switch:',verdict, 'stock bars',f'{sum(on)}/3', 'OFF bars',f'{sum(off)}/3','stock direction REFUTED',s[2]<1,'positive special binding ON/OFF',b,bo)
    poem=m.generate('~',80,temperature=.85,seed=20261227)
    Path('poem.txt').write_text(poem,encoding='utf-8')
    say('poem.txt bare ~ seed 20261227 sha256',sha('poem.txt'))
    say('weights end sha256',sha(WPATH),'PREREG.md',sha('PREREG.md'))
    gate('weights and prereg unchanged, overrides removed',sha(WPATH)==PIN and sha('PREREG.md')==PREREG and '_scores' not in vars(m))
    say('D139 COMPLETE | ALL INTEGRITY GATES PASS')
    progress('complete: '+verdict)


if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as LOG:
        main()
